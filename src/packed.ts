import { cosineScore, inverseLength, readThreeBits } from './codec.js';
import { wasmBytes } from './kernel.js';
import type { Profile, TurboQuantizedEmbedding, DistanceLookupTable } from './types.js';
import { TopK } from './top-k.js';

export type Backend = 'auto' | 'js' | 'simd';
type Kernel = (src: number, dst: number, blocks: number, tableEnd: number) => void;
const PAIRED_SCAN_MIN_ROWS = 4096;
let compiled: WebAssembly.Module | undefined;

function createKernel(bits: number, backend: Backend) {
  if (backend === 'js') return;
  if (backend !== 'auto' && backend !== 'simd') throw new RangeError('Unknown search backend');
  try {
    compiled ??= new WebAssembly.Module(wasmBytes);
    const memory = new WebAssembly.Memory({ initial: 1 });
    const instance = new WebAssembly.Instance(compiled, { env: { memory } });
    return {
      memory,
      scan: instance.exports['scan' + bits] as Kernel,
      scanPairs: instance.exports.scan4 as Kernel,
    };
  } catch (cause) {
    if (backend === 'simd') throw new Error('WebAssembly SIMD unavailable', { cause });
    return;
  }
}

/** A tile is 16 rows, transposed by packed byte. Direct writes keep the SIMD
 * and scalar paths on a single copy of the codes even after individual inserts. */
export class PackedRows {
  readonly #kernel;
  readonly #automatic: boolean;
  readonly #width: number;
  readonly #tileWidth: number;
  readonly #start: number;
  readonly #p: Profile;
  #codes: Uint8Array = new Uint8Array();
  #norms: Float64Array = new Float64Array();
  #inverse: Float64Array = new Float64Array();
  #totals: Int32Array = new Int32Array();
  #quantized: Int8Array = new Int8Array();
  #ids: string[] = [];
  #slots = new Map<string, number>();
  #scans = 0;
  #pairedScans = 0;
  #pairs?: Float64Array;

  constructor(p: Profile, backend: Backend) {
    this.#p = p;
    this.#width = Math.ceil((p.dimensions * p.bits) / 8);
    // scan3 consumes eight coordinates (three byte columns) per iteration.
    this.#tileWidth = p.bits === 3 ? 3 * Math.ceil(p.dimensions / 8) : this.#width;
    this.#start = ((this.#tileWidth * 8) / p.bits) * 16;
    this.#automatic = backend === 'auto';
    this.#kernel = createKernel(p.bits, backend);
  }

  get size() {
    return this.#ids.length;
  }
  get backend(): 'js' | 'simd' {
    return this.#kernel ? 'simd' : 'js';
  }
  get stats() {
    return {
      capacity: this.#norms.length,
      packedBytes: this.size * this.#width,
      allocatedBytes:
        (this.#kernel?.memory.buffer.byteLength ?? this.#codes.byteLength) +
        this.#inverse.byteLength +
        this.#norms.byteLength +
        (this.#pairs?.byteLength ?? 0) +
        (this.#p.calibration?.byteLength ?? 0),
      simdScans: this.#scans,
      pairedSimdScans: this.#pairedScans,
    };
  }
  keys() {
    return this.#slots.keys();
  }
  has(id: string) {
    return this.#slots.has(id);
  }

  reserve(count: number) {
    if (count <= this.#norms.length) return;
    const capacity = Math.ceil(count / 16) * 16;
    const length = this.#tileWidth * capacity;
    const end = this.#start + length + capacity * 4;
    if (end > 0xffffffff) throw new RangeError('Packed index exceeds 4 GiB');
    const norms = new Float64Array(capacity),
      inverse = new Float64Array(capacity);
    norms.set(this.#norms);
    inverse.set(this.#inverse);
    if (this.#kernel) {
      const mem = this.#kernel.memory;
      const pages = Math.ceil((end - mem.buffer.byteLength) / 65536);
      if (pages > 0) mem.grow(pages);
      // memory.grow detaches the previous views. Only the code region persists.
      this.#quantized = new Int8Array(mem.buffer, 0, this.#start);
      this.#codes = new Uint8Array(mem.buffer, this.#start, length);
      this.#totals = new Int32Array(mem.buffer, this.#start + length, capacity);
    } else {
      const next = new Uint8Array(length);
      next.set(this.#codes);
      this.#codes = next;
    }
    this.#norms = norms;
    this.#inverse = inverse;
  }

  #offset(slot: number) {
    return (slot - (slot & 15)) * this.#tileWidth + (slot & 15);
  }
  set(id: string, v: TurboQuantizedEmbedding) {
    let slot = this.#slots.get(id);
    if (slot === undefined) {
      slot = this.size;
      if (slot === this.#norms.length) this.reserve(Math.max(16, slot * 1.25));
      this.#slots.set(id, slot);
      this.#ids.push(id);
    }
    const start = this.#offset(slot);
    for (let i = 0; i < this.#width; i++) this.#codes[start + 16 * i] = v.data[i];
    this.#norms[slot] = v.norm;
    this.#inverse[slot] = inverseLength(v);
  }

  delete(id: string) {
    const slot = this.#slots.get(id);
    if (slot === undefined) return false;
    const last = this.size - 1;
    this.#slots.delete(id);
    if (last !== slot) {
      const from = this.#offset(last),
        to = this.#offset(slot);
      for (let j = 0; j < this.#width * 16; j += 16) this.#codes[to + j] = this.#codes[from + j];
      this.#norms[slot] = this.#norms[last];
      this.#inverse[slot] = this.#inverse[last];
      this.#ids[slot] = this.#ids[last];
      this.#slots.set(this.#ids[slot], slot);
    }
    this.#ids.pop();
    return true;
  }

  get(id: string): TurboQuantizedEmbedding | undefined {
    const slot = this.#slots.get(id);
    if (slot === undefined) return;
    const data = new Uint8Array(this.#width);
    const norm = this.copyCodes(id, data, 0);
    return { ...this.#p, norm, data };
  }

  copyCodes(id: string, destination: Uint8Array, start: number): number {
    const slot = this.#slots.get(id)!;
    const offset = this.#offset(slot);
    for (let j = 0; j < this.#width; j++) destination[start + j] = this.#codes[offset + 16 * j];
    return this.#norms[slot];
  }

  #score(slot: number, lut: DistanceLookupTable) {
    const { table, dimensions, bits } = lut;
    const src = this.#codes;
    let pos = this.#offset(slot),
      dot = 0;
    if (bits === 3) {
      for (let i = 0; i < dimensions; i++) dot += table[i * 8 + readThreeBits(src, i, pos, 16)];
    } else if (bits === 4) {
      for (let i = 0; i < dimensions; i += 2, pos += 16) {
        const byte = src[pos];
        dot += table[i * 16 + (byte >>> 4)];
        if (i + 1 < dimensions) dot += table[i * 16 + 16 + (byte & 15)];
      }
    } else {
      for (let i = 0; i < dimensions; i += 4, pos += 16) {
        const byte = src[pos];
        for (let j = 0; j < 4 && i + j < dimensions; j++)
          dot += table[(i + j) * 4 + ((byte >>> (6 - j * 2)) & 3)];
      }
    }
    return cosineScore(dot + (lut.bias ?? 0), this.#inverse[slot]);
  }

  // The high and low nibbles of a packed byte each identify two adjacent codes.
  #pairTable(lut: DistanceLookupTable) {
    const pairs = (this.#pairs ??= new Float64Array(this.#width * 2 * 16));
    for (let i = 0; i < lut.dimensions; i += 2) {
      const next = i + 1 < lut.dimensions;
      for (let a = 0; a < 4; a++) {
        const left = lut.table[i * 4 + a];
        for (let b = 0; b < 4; b++) {
          pairs[i * 8 + a * 4 + b] = left + (next ? lut.table[(i + 1) * 4 + b] : 0);
        }
      }
    }
    return pairs;
  }

  #screen(lut: DistanceLookupTable) {
    const paired = lut.bits === 2 && this.size >= PAIRED_SCAN_MIN_ROWS;
    const table = paired ? this.#pairTable(lut) : lut.table;
    const numLevels = paired ? 16 : lut.numLevels;
    const dimensions = table.length / numLevels;
    const packed = this.#quantized;
    let max = 0;
    for (let i = 0; i < table.length; i++) max = Math.max(max, Math.abs(table[i]));
    const step = max === 0 ? 1 : max / 127;
    // Per-coordinate worst positive residual bounds the true float score for
    // EVERY code, even at a top-k tie. Padding/unused LUT lanes stay zero.
    let error = 0;
    for (let i = 0; i < dimensions; i++) {
      let worst = 0;
      for (let c = 0; c < numLevels; c++) {
        const value = table[i * numLevels + c];
        const quantized = Math.round(value / step);
        packed[i * 16 + c] = quantized;
        worst = Math.max(worst, value - quantized * step);
      }
      error += worst;
    }
    const kernel = this.#kernel!;
    const scan = paired ? kernel.scanPairs : kernel.scan;
    const tableEnd = paired ? table.length : this.#start;
    // A previous paired scan may have written into a short scalar table's padding.
    if (dimensions * 16 < tableEnd) packed.fill(0, dimensions * 16, tableEnd);
    scan(this.#start, this.#start + this.#codes.length, Math.ceil(this.size / 16), tableEnd);
    this.#scans++;
    if (paired) this.#pairedScans++;
    // Allow for pair formation, FP64 summation, and the calibrated mean offset.
    return { step, error: error + 64 * Number.EPSILON * lut.dimensions };
  }

  top(lut: DistanceLookupTable, limit: number, allowedIds?: ReadonlySet<string>) {
    const heap = new TopK(limit);
    const n = this.size;
    if (!n) return [];
    // The SIMD kernel visits all rows. With a small set, looking up and
    // scoring only eligible slots does less work.
    const useDirectLookup = this.#automatic && allowedIds && allowedIds.size <= n / 32;
    if (this.#kernel && !useDirectLookup) {
      const { step, error } = this.#screen(lut);
      const bias = lut.bias ?? 0;
      for (let i = 0; i < n; i++) {
        const upper = (this.#totals[i] * step + error + bias) * this.#inverse[i];
        if (upper >= heap.threshold) {
          const id = this.#ids[i];
          // Ineligible rows must never raise the threshold used to skip candidates.
          if (!allowedIds || allowedIds.has(id)) heap.offer(id, this.#score(i, lut));
        }
      }
    } else if (allowedIds && allowedIds.size < n) {
      for (const id of allowedIds) {
        const slot = this.#slots.get(id);
        if (slot !== undefined) heap.offer(id, this.#score(slot, lut));
      }
    } else {
      for (let i = 0; i < n; i++) {
        const id = this.#ids[i];
        if (!allowedIds || allowedIds.has(id)) heap.offer(id, this.#score(i, lut));
      }
    }
    return heap.finish();
  }
}
