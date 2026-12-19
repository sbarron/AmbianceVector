import type { Rotation } from './types.js';

/** Immutable statistics in the rotated, sqrt(d)-scaled coordinate system. */
export class SharedScaleCalibration {
  readonly #mean: Float32Array;
  readonly dimensions: number;
  readonly scale: number;
  readonly fingerprint: string;

  constructor(
    readonly rotation: Rotation,
    readonly rotationSeed: number,
    mean: Float32Array,
    scale: number,
  ) {
    this.#mean = new Float32Array(mean);
    this.dimensions = mean.length;
    this.scale = Math.fround(scale);
    let squared = 0;
    for (const x of this.#mean) squared += x * x;
    // A mean of rotated unit vectors has length at most sqrt(d) after scaling.
    if (!(squared <= this.dimensions * 1.00001 && this.scale > 0 && this.scale <= 1.00001))
      throw new RangeError('Invalid shared-scale calibration');
    const bytes = new Uint8Array(this.byteLength);
    this.write(new DataView(bytes.buffer), 0);
    let hash = 0xcbf29ce484222325n;
    for (const byte of bytes) hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 0x100000001b3n);
    this.fingerprint = hash.toString(16).padStart(16, '0');
    Object.freeze(this);
  }

  get byteLength(): number {
    return 4 * (this.dimensions + 1);
  }
  meanAt(i: number): number {
    return this.#mean[i];
  }

  write(view: DataView, pos: number): void {
    for (const value of this.#mean) {
      view.setFloat32(pos, value, true);
      pos += 4;
    }
    view.setFloat32(pos, this.scale, true);
  }

  static read(view: DataView, pos: number, dimensions: number, rotation: Rotation, seed: number) {
    const mean = new Float32Array(dimensions);
    for (let i = 0; i < dimensions; i++, pos += 4) mean[i] = view.getFloat32(pos, true);
    return new SharedScaleCalibration(rotation, seed, mean, view.getFloat32(pos, true));
  }
}
