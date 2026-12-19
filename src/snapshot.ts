import { deserializeTurboEmbedding } from './binary.js';
import { SharedScaleCalibration } from './calibration.js';
import { assertCompatible, assertEmbedding, assertProfile } from './types.js';
import type { PackedRows } from './packed.js';
import type { Profile, TurboBits } from './types.js';

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
const HEADER = 20;
const AVX1 = 0x41565831;
const AVX2 = 0x41565832;
const AVX3 = 0x41565833;
const IMPLICIT_IDS = 0x80;
const CHUNK_BYTES = 1024 * 1024;
const MAX_BYTES = 0xffffffff;
const table = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let i = 0; i < 8; i++) n = (n >>> 1) ^ (n & 1 ? 0xedb88320 : 0);
  return n >>> 0;
});

export interface SnapshotOptions {
  /** Defaults to AVX2 for uncalibrated indexes and AVX3 for calibrated indexes. */
  format?: 'avx1' | 'avx2' | 'avx3';
}

function updateCrc(crc: number, data: Uint8Array, end = data.length): number {
  for (let i = 0; i < end; i++) crc = (crc >>> 8) ^ table[(crc ^ data[i]) & 255];
  return crc;
}

export function assertId(id: string): void {
  if (
    typeof id !== 'string' ||
    !id.length ||
    id.length > 65535 ||
    /[\uD800-\uDFFF]/u.test(id) ||
    encoder.encode(id).length > 65535
  )
    throw new RangeError('Expected a nonempty Unicode ID of at most 65535 UTF-8 bytes');
}

function layout(
  p: Profile,
  model: string,
  rows: PackedRows,
  { format = p.calibration ? 'avx3' : 'avx2' }: SnapshotOptions,
) {
  if (format !== 'avx1' && format !== 'avx2' && format !== 'avx3')
    throw new RangeError('Unknown snapshot format');
  if ((format === 'avx3') !== !!p.calibration)
    throw new RangeError('Shared-scale calibration requires AVX3, and AVX3 requires calibration');
  const legacy = format === 'avx1';
  const modelBytes = encoder.encode(model);
  const codeBytes = Math.ceil((p.dimensions * p.bits) / 8);
  const recordBytes = (legacy ? 16 : 8) + codeBytes;
  let sequential = !legacy && rows.size > 0;
  if (sequential) {
    let ordinal = 0;
    for (const id of rows.keys()) {
      if (id !== String(ordinal++)) {
        sequential = false;
        break;
      }
    }
  }
  const scratch = sequential ? undefined : new Uint8Array(65535);
  let size =
    HEADER + modelBytes.length + (p.calibration?.byteLength ?? 0) + 4 + rows.size * recordBytes;
  if (scratch) {
    for (const id of rows.keys()) size += 2 + encoder.encodeInto(id, scratch).written;
  }
  if (size > MAX_BYTES) throw new RangeError('Snapshot exceeds 4 GiB');
  return { legacy, modelBytes, codeBytes, recordBytes, sequential, scratch, size };
}

export function encodeSnapshot(
  p: Profile,
  model: string,
  rows: PackedRows,
  options: SnapshotOptions,
  write?: (chunk: Uint8Array) => void,
): Uint8Array {
  const { legacy, modelBytes, codeBytes, recordBytes, sequential, scratch, size } = layout(
    p,
    model,
    rows,
    options,
  );
  let remaining = size;
  let out = new Uint8Array(write ? Math.min(CHUNK_BYTES, remaining) : remaining);
  let view = new DataView(out.buffer);
  let pos = HEADER + modelBytes.length;
  let crc = 0xffffffff;
  view.setUint32(0, legacy ? AVX1 : p.calibration ? AVX3 : AVX2);
  view.setUint16(4, p.dimensions, true);
  out[6] = p.bits;
  const rotation = p.rotation === 'dense' ? 0 : p.rotation === 'mixed' ? 2 : 1;
  out[7] = rotation | (sequential ? IMPLICIT_IDS : 0);
  view.setUint32(8, p.rotationSeed, true);
  view.setUint32(12, rows.size, true);
  view.setUint32(16, modelBytes.length, true);
  out.set(modelBytes, HEADER);
  if (p.calibration) {
    p.calibration.write(view, pos);
    pos += p.calibration.byteLength;
  }

  function ensure(bytes: number) {
    if (pos + bytes <= out.length) return;
    crc = updateCrc(crc, out, pos);
    write!(out.subarray(0, pos));
    remaining -= pos;
    out = new Uint8Array(Math.min(CHUNK_BYTES, remaining));
    view = new DataView(out.buffer);
    pos = 0;
  }
  for (const id of rows.keys()) {
    const idBytes = scratch ? encoder.encodeInto(id, scratch).written : 0;
    ensure((sequential ? 0 : 2 + idBytes) + recordBytes);
    if (scratch) {
      view.setUint16(pos, idBytes, true);
      out.set(scratch.subarray(0, idBytes), pos + 2);
      pos += 2 + idBytes;
    }
    if (legacy) {
      out[pos] = rotation === 0 ? 0x54 : rotation === 1 ? 0x48 : 0x4d;
      out[pos + 1] = p.bits;
      view.setUint16(pos + 2, p.dimensions, true);
      view.setUint32(pos + 4, p.rotationSeed, true);
      pos += 8;
    }
    view.setFloat64(pos, rows.copyCodes(id, out, pos + 8), true);
    pos += 8 + codeBytes;
  }
  ensure(4);
  view.setUint32(pos, (updateCrc(crc, out, pos) ^ 0xffffffff) >>> 0, true);
  const result = out.subarray(0, pos + 4);
  write?.(result);
  return result;
}

export function decodeSnapshot<T>(
  buf: Uint8Array,
  expectedModel: string | undefined,
  create: (profile: Profile, model: string) => { value: T; rows: PackedRows },
): T {
  if (!(buf instanceof Uint8Array) || buf.length < HEADER + 4 || buf.length > MAX_BYTES)
    throw new RangeError('Invalid snapshot length');
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const magic = view.getUint32(0);
  if (magic !== AVX1 && magic !== AVX2 && magic !== AVX3)
    throw new RangeError('Unknown snapshot format or version');
  const legacy = magic === AVX1;
  const end = buf.length - 4;
  if ((updateCrc(0xffffffff, buf, end) ^ 0xffffffff) >>> 0 !== view.getUint32(end, true))
    throw new RangeError('Snapshot checksum mismatch');
  const sequential = !legacy && (buf[7] & IMPLICIT_IDS) !== 0;
  const rotation = sequential ? buf[7] & ~IMPLICIT_IDS : buf[7];
  if (rotation > 2) throw new RangeError('Invalid rotation tag');
  let profile: Profile = {
    dimensions: view.getUint16(4, true),
    bits: buf[6] as TurboBits,
    rotation: rotation === 0 ? 'dense' : rotation === 2 ? 'mixed' : 'hadamard',
    rotationSeed: view.getUint32(8, true),
  };
  assertProfile(profile);
  const count = view.getUint32(12, true);
  const modelLength = view.getUint32(16, true);
  if (modelLength > 65535 || HEADER + modelLength > end)
    throw new RangeError('Invalid model length');
  let pos = HEADER + modelLength;
  const model = decoder.decode(buf.subarray(HEADER, pos));
  if (expectedModel !== undefined && expectedModel !== model)
    throw new Error('Snapshot model mismatch');
  if (magic === AVX3) {
    const length = 4 * (profile.dimensions + 1);
    if (pos + length > end) throw new RangeError('Truncated shared-scale calibration');
    const calibration = SharedScaleCalibration.read(
      view,
      pos,
      profile.dimensions,
      profile.rotation,
      profile.rotationSeed,
    );
    profile = { ...profile, calibration };
    pos += length;
  }
  const codeBytes = Math.ceil((profile.dimensions * profile.bits) / 8);
  const rowSize = (legacy ? 16 : 8) + codeBytes;
  const available = end - pos;
  if (sequential ? count * rowSize !== available : count > Math.floor(available / (3 + rowSize)))
    throw new RangeError('Invalid record count');
  const { value, rows } = create(profile, model);
  if (count) rows.reserve(count);
  for (let i = 0; i < count; i++) {
    let id: string;
    if (sequential) {
      id = String(i);
    } else {
      if (pos + 2 > end) throw new RangeError('Truncated ID length');
      const len = view.getUint16(pos, true);
      pos += 2;
      if (!len || pos + len + rowSize > end) throw new RangeError('Invalid snapshot row');
      id = decoder.decode(buf.subarray(pos, pos + len));
      if (rows.has(id)) throw new RangeError('Duplicate snapshot ID');
      pos += len;
    }
    if (legacy) {
      const v = deserializeTurboEmbedding(buf.subarray(pos, pos + rowSize));
      assertCompatible(profile, v);
      rows.set(id, v);
    } else {
      const v = {
        ...profile,
        norm: view.getFloat64(pos, true),
        data: buf.subarray(pos + 8, pos + rowSize),
      };
      assertEmbedding(v);
      rows.set(id, v);
    }
    pos += rowSize;
  }
  if (pos !== end) throw new RangeError('Trailing snapshot bytes');
  return value;
}
