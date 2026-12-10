import type { Rotation } from './types.js';

// Keep PRNG state transitions and dense arithmetic identical to the original codec.
class SeededRNG {
  private s: Uint32Array;

  constructor(seed: number) {
    // SplitMix32 to expand a single seed into 4 state words
    this.s = new Uint32Array(4);
    let z = seed >>> 0;
    for (let i = 0; i < 4; i++) {
      z = (z + 0x9e3779b9) >>> 0;
      let t = z ^ (z >>> 16);
      t = Math.imul(t, 0x85ebca6b);
      t = t ^ (t >>> 13);
      t = Math.imul(t, 0xc2b2ae35);
      t = t ^ (t >>> 16);
      this.s[i] = t >>> 0;
    }
  }

  /** Returns a uniform uint32 */
  private next(): number {
    const s = this.s;
    const result = ((Math.imul(s[1], 5) << 7) | (Math.imul(s[1], 5) >>> 25)) * 9;
    const t = s[1] << 9;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 11) | (s[3] >>> 21);
    return result >>> 0;
  }

  /** Returns a uniform float in [0, 1) */
  uniform(): number {
    return this.next() / 4294967296;
  }

  /** Returns a standard Gaussian sample via Box-Muller */
  gaussian(): number {
    let u1 = this.uniform();
    const u2 = this.uniform();
    // Avoid log(0)
    while (u1 === 0) u1 = this.uniform();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
}

// ─────────────────────────────────────────────────
// Rotation matrix generation & caching
// ─────────────────────────────────────────────────

/** Cache rotation matrices keyed by "seed-dim" to avoid regenerating */
const rotationCache = new Map<string, Float64Array>();
const CACHE_MAX_ENTRIES = 4;

/**
 * Generate a random orthogonal matrix via modified Gram-Schmidt on a random Gaussian matrix.
 * O(d^3) setup amortized across queries and writes.
 */
function generateOrthogonalMatrix(dim: number, seed: number): Float64Array {
  const key = `${seed}-${dim}`;
  const cached = rotationCache.get(key);
  if (cached) return cached;

  const rng = new SeededRNG(seed);
  const matrix = new Float64Array(dim * dim);

  // Fill with random Gaussian entries
  for (let i = 0; i < dim * dim; i++) {
    matrix[i] = rng.gaussian();
  }

  // Modified Gram-Schmidt orthogonalization (row-major: row i = matrix[i*dim .. (i+1)*dim-1])
  for (let i = 0; i < dim; i++) {
    const iOff = i * dim;

    // Subtract projections onto all previous rows
    for (let j = 0; j < i; j++) {
      const jOff = j * dim;
      let dot = 0;
      for (let k = 0; k < dim; k++) {
        dot += matrix[iOff + k] * matrix[jOff + k];
      }
      for (let k = 0; k < dim; k++) {
        matrix[iOff + k] -= dot * matrix[jOff + k];
      }
    }

    // Normalize
    let norm = 0;
    for (let k = 0; k < dim; k++) {
      norm += matrix[iOff + k] * matrix[iOff + k];
    }
    norm = Math.sqrt(norm);
    if (norm < 1e-10) {
      // Degenerate row — extremely unlikely, but handle it
      throw new Error(`Degenerate row ${i} during orthogonalization (seed=${seed})`);
    }
    for (let k = 0; k < dim; k++) {
      matrix[iOff + k] /= norm;
    }
  }

  // Evict oldest entry if cache is full
  if (rotationCache.size >= CACHE_MAX_ENTRIES) {
    const firstKey = rotationCache.keys().next().value;
    if (firstKey !== undefined) {
      rotationCache.delete(firstKey);
    }
  }
  rotationCache.set(key, matrix);

  return matrix;
}

/**
 * Apply rotation matrix R to a vector: result = R * v
 * R is row-major: result[i] = sum_k R[i*dim + k] * v[k]
 */
function applyRotation(
  matrix: Float64Array,
  v: number[] | Float64Array,
  dim: number,
): Float64Array {
  const result = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    const iOff = i * dim;
    let sum = 0;
    for (let k = 0; k < dim; k++) {
      sum += matrix[iOff + k] * v[k];
    }
    result[i] = sum;
  }
  return result;
}

// The sign sequence depends only on dimension and seed, never on a vector.
const signCache = new Map<string, Int8Array>();
function getSigns(n: number, seed: number) {
  const key = seed + ':' + n;
  let signs = signCache.get(key);
  if (!signs) {
    const rng = new SeededRNG(seed);
    signs = new Int8Array(3 * n);
    for (let i = 0; i < signs.length; i++) signs[i] = rng.uniform() < 0.5 ? -1 : 1;
    if (signCache.size >= CACHE_MAX_ENTRIES) signCache.delete(signCache.keys().next().value!);
    signCache.set(key, signs);
  }
  return signs;
}

export function clearRotationCache(): void {
  signCache.clear();
  rotationCache.clear();
}

// Three independent random sign flips interleaved with normalized Walsh–Hadamard
// transforms. H is self-inverse. To invert H D3 H D2 H D1, reverse the rounds
// and apply each sign flip after the butterfly instead of before it.
function butterfly(x: Float64Array, width: number): void {
  for (let half = 1; half < width; half *= 2) {
    for (let i = 0; i < x.length; i += 2 * half) {
      for (let k = i; k < i + half; k++) {
        const a = x[k],
          b = x[k + half];
        x[k] = a + b;
        x[k + half] = a - b;
      }
    }
  }
  const scale = 1 / Math.sqrt(width);
  if (width !== x.length) {
    // Tensor product of H(width) with the symmetric orthogonal reflection
    // I - 2/3 * 11^T. The factors act on different axes and commute, so
    // this whole step is self-inverse, including the 1/sqrt(width) scale.
    for (let i = 0; i < width; i++) {
      const a = x[i],
        b = x[i + width],
        c = x[i + 2 * width];
      const projection = (2 / 3) * (a + b + c);
      x[i] = (a - projection) * scale;
      x[i + width] = (b - projection) * scale;
      x[i + 2 * width] = (c - projection) * scale;
    }
    return;
  }
  for (let i = 0; i < x.length; i++) x[i] *= scale;
}

export function rotate(
  x: Float64Array,
  seed: number,
  mode: Rotation,
  inverse = false,
): Float64Array {
  const n = x.length;
  if (mode === 'hadamard' || mode === 'mixed') {
    const width = mode === 'mixed' ? n / 3 : n;
    const signs = getSigns(n, seed);
    for (let pass = 0; pass < 3; pass++) {
      const offset = n * (inverse ? 2 - pass : pass);
      if (inverse) butterfly(x, width);
      for (let i = 0; i < n; i++) x[i] *= signs[offset + i];
      if (!inverse) butterfly(x, width);
    }
    return x;
  }
  const matrix = generateOrthogonalMatrix(n, seed);
  if (!inverse) return applyRotation(matrix, x, n);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) out[i] += matrix[j * n + i] * x[j];
  }
  return out;
}
