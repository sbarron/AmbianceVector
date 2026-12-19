import { assertCompatible, assertEmbedding, assertProfile, normOf } from './types.js';
import type {
  DistanceLookupTable,
  Rotation,
  TurboBits,
  TurboQuantizedEmbedding,
  Vector,
} from './types.js';
import { rotate } from './rotation.js';
import { SharedScaleCalibration } from './calibration.js';

// Lloyd-Max codebooks for N(0,1)
// ─────────────────────────────────────────────────
// Optimal scalar quantizer centroids and decision boundaries for a standard Gaussian.
// After rotation, unit-norm vectors have per-coordinate variance ≈ 1/d,
// so we scale by sqrt(d) before quantizing to map into N(0,1) territory.

/** 2-bit (4 levels) Lloyd-Max for N(0,1) */
const LLOYD_MAX_2BIT = {
  /** Decision boundaries (3 values, implicitly -∞ on left, +∞ on right) */
  boundaries: [-0.9816, 0.0, 0.9816],
  /** Reconstruction centroids (4 values, one per code 0-3) */
  centroids: [-1.51, -0.4528, 0.4528, 1.51],
  numLevels: 4,
};

/** 3-bit (8 levels) Lloyd-Max for N(0,1) */
const LLOYD_MAX_3BIT = {
  boundaries: [
    -1.74792749152829, -1.0499572798618, -0.50054973007873, 0, 0.50054973007873, 1.0499572798618,
    1.74792749152829,
  ],
  centroids: [
    -2.15194570454424, -1.34390927851235, -0.75600528121126, -0.24509417894619, 0.24509417894619,
    0.75600528121126, 1.34390927851235, 2.15194570454424,
  ],
  numLevels: 8,
};

/** 4-bit (16 levels) Lloyd-Max for N(0,1) */
const LLOYD_MAX_4BIT = {
  boundaries: [
    -2.401, -1.844, -1.437, -1.099, -0.7996, -0.5224, -0.2582, 0.0, 0.2582, 0.5224, 0.7996, 1.099,
    1.437, 1.844, 2.401,
  ],
  centroids: [
    -2.733, -2.069, -1.618, -1.256, -0.9424, -0.6568, -0.3881, -0.1284, 0.1284, 0.3881, 0.6568,
    0.9424, 1.256, 1.618, 2.069, 2.733,
  ],
  numLevels: 16,
};

const codebooks = { 2: LLOYD_MAX_2BIT, 3: LLOYD_MAX_3BIT, 4: LLOYD_MAX_4BIT };

function getCodebook(bits: TurboBits) {
  return codebooks[bits];
}

// Index a continuous MSB-first bit stream, including transposed 16-row tiles.
export function readThreeBits(data: Uint8Array, i: number, offset = 0, stride = 1): number {
  const bit = 3 * i;
  const pos = offset + (bit >>> 3) * stride;
  const shift = 5 - (bit & 7);
  if (shift >= 0) return (data[pos] >>> shift) & 7;
  return ((data[pos] << -shift) | (data[pos + stride] >>> (8 + shift))) & 7;
}

function quantizeScalar(value: number, boundaries: number[]): number {
  // Binary search through sorted boundaries
  let lo = 0;
  let hi = boundaries.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (value > boundaries[mid]) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/**
 * Pack quantization codes into a compact Uint8Array.
 * - 4-bit: 2 codes per byte (high nibble = even index, low nibble = odd index)
 * - 3-bit: 8 codes per 3 bytes, with the first code in the top 3 bits
 * - 2-bit: 4 codes per byte (bits 6-7 = idx 0, bits 4-5 = idx 1, bits 2-3 = idx 2, bits 0-1 = idx 3)
 */
function packCodes(codes: Uint8Array, bits: TurboBits): Uint8Array {
  const dim = codes.length;
  if (bits === 3) {
    const packed = new Uint8Array(Math.ceil((dim * 3) / 8));
    for (let i = 0; i < dim; i++) {
      const bit = i * 3,
        pos = bit >>> 3,
        shift = 5 - (bit & 7);
      if (shift >= 0) packed[pos] |= codes[i] << shift;
      else {
        packed[pos] |= codes[i] >>> -shift;
        packed[pos + 1] |= codes[i] << (8 + shift);
      }
    }
    return packed;
  }
  if (bits === 4) {
    const packed = new Uint8Array(Math.ceil(dim / 2));
    for (let i = 0; i < dim; i += 2) {
      const high = codes[i] << 4;
      const low = i + 1 < dim ? codes[i + 1] : 0;
      packed[i >> 1] = high | low;
    }
    return packed;
  } else {
    // 2-bit
    const packed = new Uint8Array(Math.ceil(dim / 4));
    for (let i = 0; i < dim; i += 4) {
      let byte = 0;
      for (let j = 0; j < 4 && i + j < dim; j++) {
        byte |= (codes[i + j] & 0x03) << (6 - j * 2);
      }
      packed[i >> 2] = byte;
    }
    return packed;
  }
}

/**
 * Unpack quantization codes from a compact Uint8Array.
 */
function unpackCodes(packed: Uint8Array, dimensions: number, bits: TurboBits): Uint8Array {
  const codes = new Uint8Array(dimensions);
  if (bits === 3) {
    for (let i = 0; i < dimensions; i++) codes[i] = readThreeBits(packed, i);
  } else if (bits === 4) {
    for (let i = 0; i < dimensions; i += 2) {
      const byte = packed[i >> 1];
      codes[i] = (byte >> 4) & 0x0f;
      if (i + 1 < dimensions) {
        codes[i + 1] = byte & 0x0f;
      }
    }
  } else {
    // 2-bit
    for (let i = 0; i < dimensions; i += 4) {
      const byte = packed[i >> 2];
      for (let j = 0; j < 4 && i + j < dimensions; j++) {
        codes[i + j] = (byte >> (6 - j * 2)) & 0x03;
      }
    }
  }
  return codes;
}

function unitRotated(x: Vector, norm: number, seed: number, mode: Rotation) {
  const unit = new Float64Array(x.length);
  if (norm === 0) return unit;
  for (let i = 0; i < x.length; i++) unit[i] = x[i] / norm;
  return rotate(unit, seed, mode);
}

/** Fit once on representative document vectors and reuse across bit depths. */
export function fitSharedScale(
  samples: Iterable<Vector>,
  {
    dimensions,
    seed = 42,
    rotation = 'dense',
  }: { dimensions: number; seed?: number; rotation?: Rotation },
): SharedScaleCalibration {
  assertProfile({ dimensions, bits: 2, rotation, rotationSeed: seed });
  const mean = new Float64Array(dimensions);
  const m2 = new Float64Array(dimensions);
  const root = Math.sqrt(dimensions);
  let count = 0;
  for (const vector of samples) {
    const norm = normOf(vector, dimensions);
    if (norm === 0) continue;
    const row = unitRotated(vector, norm, seed, rotation);
    count++;
    for (let i = 0; i < dimensions; i++) {
      const x = row[i] * root;
      const delta = x - mean[i];
      mean[i] += delta / count;
      m2[i] += delta * (x - mean[i]);
    }
  }
  if (!count) throw new RangeError('Calibration needs a nonzero document vector');
  let variance = 0;
  for (const sum of m2) {
    const std = Math.fround(Math.sqrt(Math.max(sum / count, 1e-16)));
    variance += std * std;
  }
  return new SharedScaleCalibration(
    rotation,
    seed,
    Float32Array.from(mean),
    Math.sqrt(variance / dimensions),
  );
}

/** Encode a single vector. Dense mode preserves AmbianceCLI's original encoding. */
export function turboQuantize(
  x: Vector,
  bits: TurboBits = 4,
  rotationSeed = 42,
  rotation: Rotation = 'dense',
  calibration?: SharedScaleCalibration,
): TurboQuantizedEmbedding {
  const dimensions = x.length;
  const profile = {
    dimensions,
    bits,
    rotationSeed,
    rotation,
    ...(calibration === undefined ? {} : { calibration }),
  };
  assertProfile(profile);
  const norm = normOf(x, dimensions);
  const codes = new Uint8Array(dimensions);
  if (norm) {
    const rotated = unitRotated(x, norm, rotationSeed, rotation);
    const boundaries = getCodebook(bits).boundaries;
    const scale = Math.sqrt(dimensions);
    for (let i = 0; i < dimensions; i++) {
      const x = rotated[i] * scale;
      codes[i] = quantizeScalar(
        calibration ? (x - calibration.meanAt(i)) / calibration.scale : x,
        boundaries,
      );
    }
  }
  return { ...profile, data: packCodes(codes, bits), norm };
}

export function turboDequantize(v: TurboQuantizedEmbedding): number[] {
  assertEmbedding(v);
  const { data, bits, dimensions, rotationSeed, rotation, norm } = v;
  if (norm === 0) return new Array(dimensions).fill(0);
  const codes = unpackCodes(data, dimensions, bits);
  const { centroids } = getCodebook(bits);
  const invScale = 1 / Math.sqrt(dimensions);
  const cal = v.calibration;
  const rotated = Float64Array.from(
    codes,
    (code, i) => (cal ? cal.meanAt(i) + cal.scale * centroids[code] : centroids[code]) * invScale,
  );
  return Array.from(rotate(rotated, rotationSeed, rotation, true), (x) => x * norm);
}

/** Build once per query. Only stored vectors are quantized. */
export function buildDistanceLookupTable(
  query: Vector,
  bits: TurboBits = 4,
  rotationSeed = 42,
  rotation: Rotation = 'dense',
  calibration?: SharedScaleCalibration,
): DistanceLookupTable {
  const dimensions = query.length;
  const profile = {
    dimensions,
    bits,
    rotationSeed,
    rotation,
    ...(calibration === undefined ? {} : { calibration }),
  };
  assertProfile(profile);
  const rotated = unitRotated(query, normOf(query, dimensions), rotationSeed, rotation);
  const { numLevels, centroids } = getCodebook(bits);
  const table = new Float64Array(dimensions * numLevels);
  const scale = Math.sqrt(dimensions),
    invDim = 1 / dimensions;
  if (calibration) {
    let bias = 0;
    for (let i = 0; i < dimensions; i++) {
      const x = rotated[i] / scale;
      bias += x * calibration.meanAt(i);
      const scaled = x * calibration.scale;
      for (let c = 0; c < numLevels; c++) table[i * numLevels + c] = scaled * centroids[c];
    }
    return { ...profile, table, numLevels, bias };
  }
  for (let i = 0; i < dimensions; i++) {
    const coordinate = rotated[i] * scale;
    for (let code = 0; code < numLevels; code++)
      table[i * numLevels + code] = coordinate * centroids[code] * invDim;
  }
  return { ...profile, table, numLevels };
}

/** Legacy raw dot estimate. Use turboCosineSimilarity for normalized scores. */
export function turboApproxDotProduct(
  lut: DistanceLookupTable,
  v: TurboQuantizedEmbedding,
): number {
  assertEmbedding(v);
  assertCompatible(lut, v);
  if (
    lut.numLevels !== 1 << v.bits ||
    !(lut.table instanceof Float64Array) ||
    lut.table.length !== v.dimensions * lut.numLevels ||
    (v.calibration ? !Number.isFinite(lut.bias) : lut.bias !== undefined)
  )
    throw new RangeError('Invalid lookup table');
  return scoreValidated(lut, v);
}

// Raw dot product before correcting for the reconstructed length.
export function scoreValidated(lut: DistanceLookupTable, v: TurboQuantizedEmbedding): number {
  if (v.norm === 0) return 0;
  const { data, bits, dimensions } = v;
  const { table, numLevels } = lut;
  let dotProduct = 0;

  if (bits === 3) {
    for (let i = 0; i < dimensions; i++) dotProduct += table[i * 8 + readThreeBits(data, i)];
  } else if (bits === 4) {
    // 4-bit: 2 codes per byte
    for (let i = 0; i < dimensions; i += 2) {
      const byte = data[i >> 1];
      const code0 = (byte >> 4) & 0x0f;
      dotProduct += table[i * numLevels + code0];
      if (i + 1 < dimensions) {
        const code1 = byte & 0x0f;
        dotProduct += table[(i + 1) * numLevels + code1];
      }
    }
  } else {
    // 2-bit: 4 codes per byte
    for (let i = 0; i < dimensions; i += 4) {
      const byte = data[i >> 2];
      for (let j = 0; j < 4 && i + j < dimensions; j++) {
        const code = (byte >> (6 - j * 2)) & 0x03;
        dotProduct += table[(i + j) * numLevels + code];
      }
    }
  }

  return dotProduct + (lut.bias ?? 0);
}

/** Inverse length of the decoded direction. Rotation preserves length, so the
 * packed codes alone suffice. Skip padding and never score a zero vector. */
export function inverseLength(v: TurboQuantizedEmbedding): number {
  if (v.norm === 0) return 0;
  const { bits, dimensions, data } = v;
  const c = getCodebook(bits).centroids;
  let squared = 0;
  for (let i = 0; i < dimensions; i++) {
    const code =
      bits === 4
        ? (data[i >>> 1] >>> (4 - ((i & 1) << 2))) & 15
        : bits === 3
          ? readThreeBits(data, i)
          : (data[i >>> 2] >>> (6 - ((i & 3) << 1))) & 3;
    const value = v.calibration ? v.calibration.meanAt(i) + v.calibration.scale * c[code] : c[code];
    squared += value * value;
  }
  return squared === 0 ? 0 : 1 / Math.sqrt(squared / dimensions);
}

export function cosineScore(dot: number, correction: number): number {
  return correction === 0 ? 0 : Math.max(-1, Math.min(1, dot * correction));
}

/** Cosine with the reconstructed vector. Does not need the original embedding. */
export function turboCosineSimilarity(
  lut: DistanceLookupTable,
  v: TurboQuantizedEmbedding,
): number {
  return cosineScore(turboApproxDotProduct(lut, v), inverseLength(v));
}

export function turboSearchSimilarities(
  query: Vector,
  stored: readonly TurboQuantizedEmbedding[],
  bits: TurboBits = 4,
  rotationSeed = 42,
  rotation: Rotation = 'dense',
  calibration?: SharedScaleCalibration,
): { index: number; similarity: number }[] {
  const lut = buildDistanceLookupTable(query, bits, rotationSeed, rotation, calibration);
  return stored
    .map((v, index) => ({ index, similarity: turboCosineSimilarity(lut, v) }))
    .sort((a, b) => b.similarity - a.similarity);
}

export function calculateTurboQuantizationError(
  original: Vector,
  quantized: TurboQuantizedEmbedding,
): {
  meanAbsoluteError: number;
  rootMeanSquareError: number;
  cosineSimilarity: number;
} {
  normOf(original, quantized.dimensions);
  const reconstructed = turboDequantize(quantized);
  const dim = original.length;

  let sumAbsErr = 0;
  let sumSqErr = 0;
  let dotProduct = 0;
  let normOrig = 0;
  let normRecon = 0;

  for (let i = 0; i < dim; i++) {
    const err = Math.abs(original[i] - reconstructed[i]);
    sumAbsErr += err;
    sumSqErr += err * err;
    dotProduct += original[i] * reconstructed[i];
    normOrig += original[i] * original[i];
    normRecon += reconstructed[i] * reconstructed[i];
  }

  const denom = Math.sqrt(normOrig) * Math.sqrt(normRecon);

  return {
    meanAbsoluteError: sumAbsErr / dim,
    rootMeanSquareError: Math.sqrt(sumSqErr / dim),
    cosineSimilarity: denom > 0 ? dotProduct / denom : Number(normOrig === normRecon),
  };
}
