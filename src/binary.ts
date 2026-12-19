import { assertEmbedding, assertProfile } from './types.js';
import type { SharedScaleCalibration } from './calibration.js';
import type { TurboBits, TurboQuantizedEmbedding } from './types.js';

const HEADER = 16;
const DENSE = 0x54;
const HADAMARD = 0x48;
const MIXED = 0x4d;
const CALIBRATED = 0x80;
const FINGERPRINT_BYTES = 8;

export function getTurboStorageSize(v: TurboQuantizedEmbedding): number {
  assertEmbedding(v);
  return HEADER + v.data.length + (v.calibration ? FINGERPRINT_BYTES : 0);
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
  if (v.calibration) {
    out[0] |= CALIBRATED;
    view.setBigUint64(HEADER, BigInt('0x' + v.calibration.fingerprint), true);
  }
  out.set(v.data, out.length - v.data.length);
  return out;
}

/** Copies the codes so a caller cannot mutate a restored vector through the input buffer. */
export function deserializeTurboEmbedding(
  buf: Uint8Array,
  calibration?: SharedScaleCalibration,
): TurboQuantizedEmbedding {
  if (!(buf instanceof Uint8Array) || buf.length < HEADER)
    throw new RangeError('Truncated vector header');
  const tag = buf[0] & ~CALIBRATED;
  if (tag !== DENSE && tag !== HADAMARD && tag !== MIXED)
    throw new RangeError('Unknown vector tag');
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const calibrated = (buf[0] & CALIBRATED) !== 0;
  if (calibrated !== (calibration !== undefined))
    throw new RangeError('Record requires a matching calibration profile');
  if (
    calibrated &&
    (buf.length < HEADER + FINGERPRINT_BYTES ||
      view.getBigUint64(HEADER, true).toString(16).padStart(16, '0') !== calibration?.fingerprint)
  )
    throw new RangeError('Record calibration fingerprint mismatch');
  const profile = {
    bits: buf[1] as TurboBits,
    dimensions: view.getUint16(2, true),
    rotationSeed: view.getUint32(4, true),
    rotation:
      tag === DENSE
        ? ('dense' as const)
        : tag === MIXED
          ? ('mixed' as const)
          : ('hadamard' as const),
    ...(calibration && { calibration }),
  };
  assertProfile(profile);
  const v = {
    ...profile,
    norm: view.getFloat64(8, true),
    data: buf.subarray(HEADER + (calibrated ? FINGERPRINT_BYTES : 0)),
  };
  assertEmbedding(v);
  return { ...v, data: new Uint8Array(v.data) };
}
