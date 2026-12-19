import { SharedScaleCalibration } from './calibration.js';

export type TurboBits = 2 | 3 | 4;
export type Rotation = 'dense' | 'hadamard' | 'mixed';
export type Vector = readonly number[] | Float32Array | Float64Array;

export interface Profile {
  readonly dimensions: number;
  readonly bits: TurboBits;
  readonly rotationSeed: number;
  readonly rotation: Rotation;
  readonly calibration?: SharedScaleCalibration;
}

export interface TurboQuantizedEmbedding extends Profile {
  readonly data: Uint8Array;
  readonly norm: number;
}

export interface DistanceLookupTable extends Profile {
  readonly bias?: number;
  readonly table: Float64Array;
  readonly numLevels: number;
}

export function assertProfile(p: Profile): void {
  const { dimensions: d, bits, rotationSeed, rotation } = p;
  if (bits !== 2 && bits !== 3 && bits !== 4) throw new RangeError('Expected 2, 3 or 4 bits');
  if (!Number.isInteger(rotationSeed) || rotationSeed < 0 || rotationSeed > 0xffffffff)
    throw new RangeError('Seed must be a uint32');
  if (rotation !== 'dense' && rotation !== 'hadamard' && rotation !== 'mixed')
    throw new RangeError('Unknown rotation');
  if (!Number.isInteger(d) || d < 1 || d > (rotation === 'dense' ? 2048 : 32768))
    throw new RangeError('Unsupported dimensions for this rotation');
  if (rotation === 'mixed' && d !== 384 && d !== 768 && d !== 1536)
    throw new RangeError('Mixed rotation requires 384, 768 or 1536 dimensions');
  const cal = p.calibration;
  if (
    cal !== undefined &&
    (!(cal instanceof SharedScaleCalibration) ||
      cal.dimensions !== d ||
      cal.rotation !== rotation ||
      cal.rotationSeed !== rotationSeed)
  )
    throw new RangeError('Incompatible shared-scale calibration for this profile');
  if (rotation === 'hadamard' && (d & (d - 1)) !== 0)
    throw new RangeError('Hadamard dimensions must be a power of two');
}

export function assertCompatible(a: Profile, b: Profile): void {
  if (
    a.dimensions !== b.dimensions ||
    a.bits !== b.bits ||
    a.rotationSeed !== b.rotationSeed ||
    a.rotation !== b.rotation ||
    a.calibration?.fingerprint !== b.calibration?.fingerprint
  )
    throw new RangeError('Incompatible vector dimensions, bits, rotation, seed or calibration');
}

export function assertEmbedding(v: TurboQuantizedEmbedding): void {
  assertProfile(v);
  if (!Number.isFinite(v.norm) || v.norm < 0) throw new RangeError('Invalid norm');
  if (!(v.data instanceof Uint8Array) || v.data.length !== Math.ceil((v.dimensions * v.bits) / 8))
    throw new RangeError('Invalid packed payload length');
  const spare = v.data.length * 8 - v.dimensions * v.bits;
  if (spare && (v.data[v.data.length - 1] & ((1 << spare) - 1)) !== 0)
    throw new RangeError('Nonzero padding bits');
}

export function isTurboQuantized(value: unknown): value is TurboQuantizedEmbedding {
  try {
    assertEmbedding(value as TurboQuantizedEmbedding);
    return true;
  } catch {
    return false;
  }
}

export function normOf(x: Vector, expected: number): number {
  if (!Array.isArray(x) && !(x instanceof Float32Array) && !(x instanceof Float64Array))
    throw new TypeError('Expected a numeric vector');
  if (x.length !== expected) throw new RangeError('Wrong vector dimensions');
  let squared = 0;
  for (let i = 0; i < x.length; i++) {
    if (!Number.isFinite(x[i])) throw new RangeError('Vector values must be finite');
    squared += x[i] * x[i];
  }
  if (!Number.isFinite(squared)) throw new RangeError('Vector norm overflow');
  const norm = Math.sqrt(squared);
  return norm < 1e-12 ? 0 : norm;
}
