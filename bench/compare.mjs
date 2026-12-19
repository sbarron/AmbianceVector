// Deterministic synthetic smoke benchmark. No model, downloads or disk-backed index.
import { TopK } from '../dist/top-k.js';
import { performance } from 'node:perf_hooks';
import { VectorIndex, clearRotationCache } from '@jackjackstudios/ambiance-vector';

const dimensions = Number(process.argv[2] ?? 512);
const count = Number(process.argv[3] ?? 2000);
const queries = Number(process.argv[4] ?? 32);
if (
  ![dimensions, count, queries].every((n) => Number.isSafeInteger(n) && n > 0) ||
  count < 20 ||
  dimensions > 2048 ||
  (dimensions & (dimensions - 1)) !== 0
)
  throw new Error('Use a power of two up to 2048, at least 20 rows and positive query count.');

let state = 1621;
function sample() {
  const v = new Float32Array(dimensions);
  let squared = 0;
  for (let i = 0; i < dimensions; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    v[i] = state / 2147483648 - 1;
    squared += v[i] * v[i];
  }
  const norm = Math.sqrt(squared);
  for (let i = 0; i < dimensions; i++) v[i] /= norm;
  return v;
}

const docs = Array.from({ length: count }, sample);
const inputs = Array.from({ length: queries }, sample);
const round = (x) => +x.toFixed(3);
const results = [];
const ids = docs.map((_, i) => String(i));
const gold = [];
// Use the same bounded selector for both uncompressed and compressed scans.
// Inputs are normalized before timing. The common query norm does not affect rank.
for (const format of ['fp32', 'int8']) {
  const start = performance.now();
  const scales = new Float32Array(count);
  const rows =
    format === 'fp32'
      ? docs
      : docs.map((v, id) => {
          let max = 0;
          for (const x of v) max = Math.max(max, Math.abs(x));
          const codes = Int8Array.from(v, (x) => Math.round((x * 127) / max));
          let squared = 0;
          for (const x of codes) squared += x * x;
          scales[id] = 1 / Math.sqrt(squared);
          return codes;
        });
  const buildMs = performance.now() - start;
  const search = (q) => {
    const heap = new TopK(10);
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      let dot = 0;
      for (let j = 0; j < dimensions; j++) dot += q[j] * row[j];
      heap.offer(ids[i], format === 'fp32' ? dot : dot * scales[i]);
    }
    return heap.finish().map((hit) => hit.id);
  };
  const cold = performance.now();
  search(inputs[0]);
  const firstQueryMs = performance.now() - cold;
  let hits = 0;
  const times = inputs
    .map((q, i) => {
      const t = performance.now();
      const top = search(q);
      const elapsed = performance.now() - t;
      if (format === 'fp32') gold.push(top);
      hits += top.filter((id) => gold[i].includes(id)).length;
      return elapsed;
    })
    .sort((a, b) => a - b);
  results.push({
    format,
    vectorBytes: format === 'fp32' ? dimensions * 4 : dimensions + 4,
    buildMs: format === 'fp32' ? null : round(buildMs),
    firstQueryMs: round(firstQueryMs),
    warmMedianMs: round(times[Math.floor(times.length / 2)]),
    recallAt10: round(hits / (10 * queries)),
  });
}
for (const rotation of ['dense', 'hadamard']) {
  for (const bits of [4, 3, 2]) {
    clearRotationCache();
    const start = performance.now();
    const index = new VectorIndex({ bits, dimensions, rotation, model: 'synthetic-v1' });
    docs.forEach((x, i) => index.add(String(i), x));
    const buildMs = performance.now() - start;
    const bytes = index.toBytes();
    clearRotationCache();
    const restored = VectorIndex.fromBytes(bytes);
    const cold = performance.now();
    restored.search(inputs[0], { limit: 10 });
    const firstQueryMs = performance.now() - cold;
    const times = [];
    let hits = 0,
      reranked = 0;
    for (let i = 0; i < queries; i++) {
      const t = performance.now();
      const top = restored.search(inputs[i], { limit: 10 });
      times.push(performance.now() - t);
      const refined = restored.search(inputs[i], {
        limit: 10,
        rerank: { candidates: 20, getVector: (id) => docs[Number(id)] },
      });
      hits += top.filter((x) => gold[i].includes(x.id)).length;
      reranked += refined.filter((x) => gold[i].includes(x.id)).length;
    }
    times.sort((a, b) => a - b);
    results.push({
      format: 'turbo',
      rotation,
      bits,
      vectorBytes: restored.getEncoded('0').length,
      snapshotBytes: bytes.length,
      buildMs: round(buildMs),
      firstQueryMs: round(firstQueryMs),
      warmMedianMs: round(times[Math.floor(times.length / 2)]),
      recallAt10: round(hits / (10 * queries)),
      rerankedRecallAt10: round(reranked / (10 * queries)),
    });
  }
}
console.log(
  JSON.stringify({ node: process.version, dimensions, count, queries, results }, null, 2),
);
