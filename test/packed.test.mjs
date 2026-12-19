import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  VectorIndex,
  buildDistanceLookupTable,
  turboCosineSimilarity,
  turboDequantize,
  turboQuantize,
  turboSearchSimilarities,
  clearRotationCache,
} from '@jackjackstudios/ambiance-vector';
import { wasmBytes } from '../dist/kernel.js';

function vector(n, seed) {
  let state = seed;
  return Float32Array.from({ length: n }, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2147483648 - 1;
  });
}
function actualCosine(q, v) {
  let dot = 0,
    nq = 0,
    nv = 0;
  for (let i = 0; i < q.length; i++) {
    dot += q[i] * v[i];
    nq += q[i] * q[i];
    nv += v[i] * v[i];
  }
  return nq && nv ? dot / Math.sqrt(nq * nv) : 0;
}

test('real SIMD module and JS fallback, including blocked Wasm compilation', async () => {
  assert.ok(WebAssembly.validate(wasmBytes));
  assert.ok(wasmBytes.includes(0xfd));
  const { execFileSync } = await import('node:child_process');
  execFileSync(process.execPath, [
    '--input-type=module',
    '-e',
    `
    import assert from 'node:assert/strict';
    globalThis.WebAssembly=undefined;
    const {VectorIndex}=await import('./dist/index.js');
    const idx=new VectorIndex({dimensions:2});
    assert.equal(idx.backend,'js');
    assert.equal(idx.add('a',[1,1]).search([1,1])[0].id,'a');
    assert.throws(()=>new VectorIndex({dimensions:2,backend:'simd'}),/SIMD unavailable/);
  `,
  ]);
  assert.throws(() => new VectorIndex({ dimensions: 8, backend: 'invalid' }));
});
for (const bits of [2, 3, 4]) {
  for (const [d, rotation] of [
    [1, 'dense'],
    [7, 'dense'],
    [19, 'dense'],
    [128, 'hadamard'],
    [257, 'dense'],
    [512, 'hadamard'],
    [2048, 'hadamard'],
  ]) {
    test('corrected cosine and exact SIMD agreement, ' + bits + ' bits d=' + d, () => {
      const options = { dimensions: d, rotation, bits, seed: 777 };
      const simd = new VectorIndex({ ...options, backend: 'simd' }),
        scalar = new VectorIndex({ ...options, backend: 'js' });
      const query = vector(d, 1221),
        lut = buildDistanceLookupTable(query, bits, 777, rotation);
      const values = [];
      for (let i = 0; i < 99; i++) {
        const id = String(i).padStart(3, '0'),
          x = i === 0 ? new Float32Array(d) : vector(d, i % 72);
        const v = turboQuantize(x, bits, 777, rotation);
        const cos = turboCosineSimilarity(lut, v);
        assert.ok(Math.abs(cos - actualCosine(query, turboDequantize(v))) < 1e-11);
        assert.ok(Math.abs(cos) <= 1);
        values.push(v);
        simd.add(id, x);
        scalar.addEncoded(id, simd.getEncoded(id));
      }
      const reference = turboSearchSimilarities(query, values, bits, 777, rotation);
      assert.deepEqual(
        simd.search(query, { limit: 101 }),
        reference.map((r) => ({ id: String(r.index).padStart(3, '0'), score: r.similarity })),
      );
      for (const k of [1, 9, 16, 31, 85, 200])
        for (const q of [query, vector(d, 2345), query.map((x) => -x), new Float32Array(d)])
          assert.deepEqual(simd.search(q, { limit: k }), scalar.search(q, { limit: k }));
      assert.equal(simd.storageStats.simdScans, 25);
      assert.equal(scalar.storageStats.simdScans, 0);
      assert.equal(simd.storageStats.packedBytes, 99 * Math.ceil((d * bits) / 8));
      assert.deepEqual(simd.toBytes(), scalar.toBytes());
    });
  }
  test(
    'incremental mutations, growth past page boundaries, compaction and snapshot ' + bits,
    () => {
      const options = { bits, dimensions: 256, rotation: 'hadamard' };
      const a = new VectorIndex({ ...options, backend: 'simd' });
      const b = new VectorIndex({ ...options, backend: 'js' });
      const live = new Map();
      for (let i = 0; i < 1350; i++) {
        const id = String(i),
          x = vector(256, i);
        a.add(id, x);
        b.add(id, x);
        live.set(id, x);
        if ([0, 14, 15, 16, 30, 31, 32, 511, 1023, 1349].includes(i))
          assert.deepEqual(a.search(x), b.search(x));
      }
      for (let i = 0; i < 1349; i += 5) {
        assert.ok(a.delete(String(i)));
        b.delete(String(i));
        live.delete(String(i));
      }
      for (let i = 0; i < 320; i++) {
        const v = vector(256, 101001 + i);
        a.add(String(i), v);
        b.add(String(i), v);
        live.set(String(i), v);
      }
      assert.deepEqual([...a.ids()], [...live.keys()]);
      const restored = VectorIndex.fromBytes(a.toBytes(), { backend: 'js' });
      assert.deepEqual(restored.toBytes(), b.toBytes());
      clearRotationCache();
      for (const [id, x] of live) {
        assert.deepEqual(a.getEncoded(id), b.getEncoded(id));
        if (Number(id) % 67 === 0) {
          const opts = { limit: 12, rerank: { candidates: 25, getVector: (id) => live.get(id) } };
          assert.deepEqual(a.search(x), restored.search(x));
          assert.deepEqual(a.search(x, opts), b.search(x, opts));
        }
      }
    },
  );
  test('largest supported dimension does not wrap signed partials ' + bits, () => {
    const n = 32768,
      opts = { bits, dimensions: n, rotation: 'hadamard' };
    const a = new VectorIndex({ ...opts, backend: 'simd' }),
      b = new VectorIndex({ ...opts, backend: 'js' });
    const v = vector(n, 420);
    for (let i = 0; i < 19; i++) {
      const x = i === 18 ? v : vector(n, i);
      a.add(String(i), x);
      b.addEncoded(String(i), a.getEncoded(String(i)));
    }
    assert.deepEqual(a.search(v), b.search(v));
    assert.equal(a.search(v, { limit: 1 })[0].id, '18');
  });
}
