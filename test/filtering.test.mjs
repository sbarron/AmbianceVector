import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  VectorIndex,
  buildDistanceLookupTable,
  deserializeTurboEmbedding,
  turboCosineSimilarity,
} from '@jackjackstudios/ambiance-vector';

function reference(index, query, allowedIds, limit) {
  const { bits, rotationSeed, rotation } = index.profile;
  const lut = buildDistanceLookupTable(query, bits, rotationSeed, rotation);
  const hits = [];
  for (const id of index.ids()) {
    if (allowedIds.has(id)) {
      const record = deserializeTurboEmbedding(index.getEncoded(id));
      hits.push({ id, score: turboCosineSimilarity(lut, record) });
    }
  }
  hits.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return hits.slice(0, limit);
}

const make = (dimensions, seed) =>
  Float32Array.from({ length: dimensions }, (_, i) => Math.sin((i + 3) * (seed + 2)));

for (const [dimensions, rotation] of [
  [5, 'dense'],
  [128, 'hadamard'],
  [1536, 'mixed'],
]) {
  for (const bits of [2, 3, 4]) {
    test(`filtered search matches exhaustive scoring at ${dimensions}d and ${bits} bits`, () => {
      const simd = new VectorIndex({ dimensions, rotation, bits, backend: 'simd' });
      for (let i = 0; i < 71; i++) simd.add('id-' + i, make(dimensions, i % 17));
      simd.add('zero', new Float32Array(dimensions));
      assert.equal(simd.delete('id-4'), true);
      simd.add('id-8', make(dimensions, 100));
      const js = VectorIndex.fromBytes(simd.toBytes(), { backend: 'js' });
      const ids = [...simd.ids()];
      const filters = [
        new Set(),
        new Set(['missing', 'id-4']),
        new Set(['id-7', 'id-4', 'zero']),
        new Set(ids.filter((_, i) => i % 3 === 2).reverse()),
        new Set(ids),
        new Set([...ids.filter((_, i) => i % 2), ...ids.map((id) => id + '-absent')]),
      ];
      const queries = [make(dimensions, 7), make(dimensions, 30), new Float32Array(dimensions)];
      for (const query of queries) {
        for (const allowedIds of filters) {
          for (const limit of [1, 10, 100]) {
            const want = reference(simd, query, allowedIds, limit);
            assert.deepEqual(simd.search(query, { allowedIds, limit }), want);
            assert.deepEqual(js.search(query, { allowedIds, limit }), want);
          }
        }
      }
      assert.ok(simd.storageStats.simdScans > 0);
      assert.equal(js.storageStats.simdScans, 0);
    });
  }
}

for (const backend of ['simd', 'js']) {
  test(`ineligible leaders cannot set the ${backend} threshold or reach reranking`, () => {
    const index = new VectorIndex({ dimensions: 4, backend });
    const front = [1, 0, 0, 0];
    const opposite = [-1, 0, 0, 0];
    for (let i = 0; i < 32; i++) index.add('leader-' + i, front);
    index.add('eligible', opposite);
    assert.match(index.search(front, { limit: 1 })[0].id, /^leader-/);
    const allowedIds = new Set(['eligible']);
    const shortlisted = index.search(front, { allowedIds, limit: 1 });
    assert.equal(shortlisted[0].id, 'eligible');
    assert.ok(shortlisted[0].score < 0);
    const visited = [];
    const hits = index.search(front, {
      allowedIds,
      limit: 1,
      rerank: {
        candidates: 10,
        getVector: (id) => {
          visited.push(id);
          return opposite;
        },
      },
    });
    assert.deepEqual(visited, ['eligible']);
    assert.deepEqual(hits, [{ id: 'eligible', score: -1 }]);
    assert.throws(() => index.search(front, { allowedIds: ['eligible'] }), /set of allowed IDs/);
    assert.throws(() => index.search([1, 0, NaN, 0], { allowedIds: new Set() }));
  });
}

test('automatic search uses direct lookups for small allowlists', () => {
  const index = new VectorIndex({ dimensions: 32, rotation: 'hadamard' });
  for (let i = 0; i < 128; i++) index.add(String(i), make(32, i));
  const query = make(32, 4);
  const sparse = new Set(['1', '42', 'missing']);
  const broad = new Set(Array.from({ length: 64 }, (_, i) => String(i)));
  assert.deepEqual(
    index.search(query, { allowedIds: sparse }),
    reference(index, query, sparse, 10),
  );
  assert.equal(index.storageStats.simdScans, 0);
  assert.deepEqual(index.search(query, { allowedIds: broad }), reference(index, query, broad, 10));
  assert.equal(index.storageStats.simdScans, 1);
});
