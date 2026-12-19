import { buildDistanceLookupTable, turboQuantize } from './codec.js';
import { deserializeTurboEmbedding, serializeTurboEmbedding } from './binary.js';
import { assertId, decodeSnapshot, encodeSnapshot, type SnapshotOptions } from './snapshot.js';
import { PackedRows, type Backend } from './packed.js';
import type { SharedScaleCalibration } from './calibration.js';
export type { SharedScaleCalibration } from './calibration.js';
export type { SnapshotOptions } from './snapshot.js';
export type { Backend } from './packed.js';
import { compare } from './top-k.js';
import { assertCompatible, assertProfile, normOf } from './types.js';
import type { Profile, Rotation, TurboBits, Vector } from './types.js';
import type { SearchResult } from './top-k.js';

export type {
  Profile,
  Rotation,
  TurboBits,
  TurboQuantizedEmbedding,
  Vector,
  DistanceLookupTable,
} from './types.js';
export type { SearchResult } from './top-k.js';
export { fuseRankings, type FusionOptions } from './fusion.js';
export { isTurboQuantized } from './types.js';
export { clearRotationCache } from './rotation.js';
export {
  deserializeTurboEmbedding,
  serializeTurboEmbedding,
  getTurboStorageSize,
} from './binary.js';
export {
  buildDistanceLookupTable,
  calculateTurboQuantizationError,
  fitSharedScale,
  turboApproxDotProduct,
  turboCosineSimilarity,
  turboDequantize,
  turboQuantize,
  turboSearchSimilarities,
} from './codec.js';

export interface IndexOptions {
  dimensions: number;
  bits?: TurboBits;
  seed?: number;
  /** Auto can use SIMD or direct scoring, depending on support and the filter. */
  backend?: Backend;
  rotation?: Rotation;
  /** Fit with fitSharedScale on a representative sample before adding documents. */
  calibration?: SharedScaleCalibration;
  /** Include the encoder, revision and normalization recipe when exchanging indexes. */
  model?: string;
}

export interface SearchOptions {
  limit?: number;
  /** Only these IDs can enter the shortlist. Unknown IDs are ignored. */
  allowedIds?: ReadonlySet<string>;
  /** Rerank only this many candidates. The caller supplies original vectors on demand. */
  rerank?: { candidates: number; getVector: (id: string) => Vector };
}

export class VectorIndex {
  #rows: PackedRows;
  readonly #profile: Profile;
  readonly #model: string;
  #writingSnapshot = false;

  #assertMutable() {
    if (this.#writingSnapshot) throw new Error('Cannot mutate index during snapshot export');
  }

  constructor({
    dimensions,
    bits = 4,
    calibration,
    seed = calibration?.rotationSeed ?? 42,
    rotation = calibration?.rotation ?? 'dense',
    model = '',
    backend = 'auto',
  }: IndexOptions) {
    this.#profile = Object.freeze({
      dimensions,
      bits,
      rotationSeed: seed,
      rotation,
      ...(calibration === undefined ? {} : { calibration }),
    });
    assertProfile(this.#profile);
    if (model !== '') assertId(model);
    this.#model = model;
    this.#rows = new PackedRows(this.#profile, backend);
  }

  /** Reports whether the index has a SIMD kernel. Auto can score small allowlists directly. */
  get backend() {
    return this.#rows.backend;
  }
  /** Numeric arena allocation excludes IDs, JS bookkeeping and transient query tables. */
  get storageStats() {
    return this.#rows.stats;
  }
  get profile(): Profile {
    return this.#profile;
  }
  get model(): string {
    return this.#model;
  }
  get size(): number {
    return this.#rows.size;
  }
  has(id: string): boolean {
    return this.#rows.has(id);
  }
  delete(id: string): boolean {
    this.#assertMutable();
    return this.#rows.delete(id);
  }
  ids(): IterableIterator<string> {
    return this.#rows.keys();
  }

  /** Insert or replace by ID. Only packed codes and their header are retained. */
  add(id: string, vector: Vector): this {
    this.#assertMutable();
    assertId(id);
    const p = this.#profile;
    if (vector.length !== p.dimensions) throw new RangeError('Wrong vector dimensions');
    this.#rows.set(id, turboQuantize(vector, p.bits, p.rotationSeed, p.rotation, p.calibration));
    return this;
  }

  /** Import a compatible Ambiance vector BLOB without re-embedding it. */
  addEncoded(id: string, bytes: Uint8Array): this {
    this.#assertMutable();
    assertId(id);
    const v = deserializeTurboEmbedding(bytes, this.#profile.calibration);
    assertCompatible(this.#profile, v);
    this.#rows.set(id, v);
    return this;
  }

  getEncoded(id: string): Uint8Array | undefined {
    const v = this.#rows.get(id);
    return v && serializeTurboEmbedding(v);
  }

  search(query: Vector, { limit = 10, allowedIds, rerank }: SearchOptions = {}): SearchResult[] {
    const p = this.#profile;
    if (!Number.isSafeInteger(limit) || limit < 1)
      throw new RangeError('Expected a positive limit');
    if (
      allowedIds !== undefined &&
      (!allowedIds ||
        !Number.isSafeInteger(allowedIds.size) ||
        allowedIds.size < 0 ||
        typeof allowedIds.has !== 'function' ||
        typeof allowedIds[Symbol.iterator] !== 'function')
    )
      throw new TypeError('Expected a set of allowed IDs');
    if (
      rerank !== undefined &&
      (!rerank ||
        !Number.isSafeInteger(rerank.candidates) ||
        rerank.candidates < limit ||
        typeof rerank.getVector !== 'function')
    )
      throw new RangeError('Rerank requires a vector provider and at least limit candidates');
    if (query.length !== p.dimensions) throw new RangeError('Wrong query dimensions');
    if (!this.size || allowedIds?.size === 0) {
      normOf(query, p.dimensions);
      return [];
    }
    const lut = buildDistanceLookupTable(query, p.bits, p.rotationSeed, p.rotation, p.calibration);
    const first = this.#rows.top(lut, rerank?.candidates ?? limit, allowedIds);
    if (!rerank) return first;

    const queryNorm = normOf(query, p.dimensions);
    return first
      .map(({ id }) => {
        const original = rerank.getVector(id);
        const norm = normOf(original, p.dimensions);
        let score = 0;
        if (norm && queryNorm) {
          for (let i = 0; i < p.dimensions; i++)
            score += (query[i] / queryNorm) * (original[i] / norm);
        }
        return { id, score };
      })
      .sort(compare)
      .slice(0, limit);
  }

  toBytes(options: SnapshotOptions = {}): Uint8Array {
    return encodeSnapshot(this.#profile, this.#model, this.#rows, options);
  }

  /** Write owned chunks of at most 1 MiB to a synchronous sink. */
  writeSnapshot(write: (chunk: Uint8Array) => void, options: SnapshotOptions = {}): void {
    if (typeof write !== 'function') throw new TypeError('Expected a synchronous snapshot sink');
    if (this.#writingSnapshot) throw new Error('Snapshot export is already running');
    this.#writingSnapshot = true;
    try {
      encodeSnapshot(this.#profile, this.#model, this.#rows, options, write);
    } finally {
      this.#writingSnapshot = false;
    }
  }

  static fromBytes(
    bytes: Uint8Array,
    options: { expectedModel?: string; backend?: Backend } = {},
  ): VectorIndex {
    return decodeSnapshot(bytes, options.expectedModel, (profile, model) => {
      const index = new VectorIndex({
        ...profile,
        seed: profile.rotationSeed,
        model,
        backend: options.backend,
      });
      return { value: index, rows: index.#rows };
    });
  }
}
