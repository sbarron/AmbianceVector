import { assertEmbedding, assertProfile } from './types.js';
import type { TurboBits, TurboQuantizedEmbedding } from './types.js';

const HEADER = 16;
const DENSE = 0x54;
const HADAMARD = 0x48;
const MIXED = 0x4d;

export function getTurboStorageSize(v: TurboQuantizedEmbedding): number {
  assertEmbedding(v);
  return HEADER + v.data.length;
}

/** AmbianceCLI dense records retain the original 0x54 tag and 16-byte header. */
export function serializeTurboEmbedding(v: TurboQuantizedEmbedding): Uint8Array {
  const out = new Uint8Array(getTurboStorageSize(v));
  const view = new DataView(out.buffer);
  out[0] = v.rotation === 'dense' ? DENSE : v.rotation === 'mixed' ? MIXED : HADAMARD;
  out[1] = v.bits;
  view.setUint16(2, v.dimensions, true);
  view.setUint32(4, v.rotationSeed, true);
  view.setFloat64(8, v.norm, true);
  out.set(v.data, HEADER);
  return out;
}

/** Copies the codes so a caller cannot mutate a restored vector through the input buffer. */
export function deserializeTurboEmbedding(buf: Uint8Array): TurboQuantizedEmbedding {
  if (!(buf instanceof Uint8Array) || buf.length < HEADER)
    throw new RangeError('Truncated vector header');
  if (buf[0] !== DENSE && buf[0] !== HADAMARD && buf[0] !== MIXED)
    throw new RangeError('Unknown vector tag');
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const profile = {
    bits: buf[1] as TurboBits,
    dimensions: view.getUint16(2, true),
    rotationSeed: view.getUint32(4, true),
    rotation:
      buf[0] === DENSE
        ? ('dense' as const)
        : buf[0] === MIXED
          ? ('mixed' as const)
          : ('hadamard' as const),
  };
  assertProfile(profile);
  const v = { ...profile, norm: view.getFloat64(8, true), data: buf.subarray(HEADER) };
  assertEmbedding(v);
  return { ...v, data: new Uint8Array(v.data) };
}
