import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  VectorIndex,
  turboQuantize,
  serializeTurboEmbedding,
  buildDistanceLookupTable,
  turboCosineSimilarity,
  deserializeTurboEmbedding,
} from '@jackjackstudios/ambiance-vector';

function dataset(n, d) {
  let state = 71;
  return Array.from({ length: n }, () =>
    Float32Array.from({ length: d }, () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 2147483648 - 1;
    }),
  );
}

for (const rotation of ['dense', 'hadamard'])
  for (const bits of [2, 3, 4]) {
    test(
      'bounded top-k matches full sort across limits, ties and insert orders: ' + rotation + bits,
      () => {
        const options = { dimensions: 64, seed: 7, rotation, bits };
        const docs = dataset(223, 64);
        const index = new VectorIndex(options);
        for (let i = 222; i >= 0; i--) index.add(String(i), docs[i % 177]);
        for (const query of [docs[13], docs[176], new Float64Array(64)]) {
          const lut = buildDistanceLookupTable(query, bits, 7, rotation);
          const gold = Array.from(index.ids(), (id) => ({
            id,
            score: turboCosineSimilarity(lut, deserializeTurboEmbedding(index.getEncoded(id))),
          })).sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
          for (const limit of [1, 2, 3, 10, 75, 223, 500])
            assert.deepEqual(index.search(query, { limit }), gold.slice(0, limit));
        }
      },
    );

    test('portable snapshot round trip: ' + rotation + bits, () => {
      const model = 'encoder-α/rev1';
      const a = new VectorIndex({ dimensions: 8, seed: 0, bits, rotation, model });
      const [x, y] = dataset(2, 8);
      for (const id of ['é', '😀', '__proto__', '\uFEFFid', '0']) a.add(id, x);
      a.add('different', y);
      const bytes = a.toBytes();
      const padded = Buffer.concat([Buffer.of(0), bytes, Buffer.of(0)]);
      const b = VectorIndex.fromBytes(padded.subarray(1, -1), { expectedModel: model });
      padded.fill(0);
      assert.equal(b.model, model);
      assert.deepEqual(a.profile, b.profile);
      assert.deepEqual(b.toBytes(), bytes);
      assert.deepEqual(b.search(x), a.search(x));
      assert.throws(() => VectorIndex.fromBytes(bytes, { expectedModel: 'encoder-β' }));
      assert.throws(() => {
        b.profile.bits = 3;
      });
    });
  }

test('upsert, delete, encoded import, defensive copies and empty index', () => {
  const index = new VectorIndex({ dimensions: 3 });
  assert.deepEqual(VectorIndex.fromBytes(index.toBytes()).search([1, 2, 3]), []);
  const packed = serializeTurboEmbedding(turboQuantize([1, 2, 3]));
  index.addEncoded('a', packed);
  const copy = packed.slice();
  packed.fill(0);
  index.getEncoded('a').fill(1);
  assert.deepEqual(index.getEncoded('a'), copy);
  index.add('a', [-1, 2, 3]);
  assert.equal(index.size, 1);
  assert.notDeepEqual(index.getEncoded('a'), copy);
  assert.throws(() => index.addEncoded('a', serializeTurboEmbedding(turboQuantize([1, 2, 3], 2))));
  assert.equal(index.has('a'), true);
  assert.ok(index.delete('a'));
  assert.equal(index.getEncoded('a'), undefined);
  assert.equal(index.size, 0);
});

test('rerank only fetches shortlisted IDs and returns exact cosine order', () => {
  const docs = dataset(80, 32),
    query = docs[0];
  const index = new VectorIndex({ dimensions: 32, rotation: 'hadamard', bits: 2 });
  docs.forEach((v, i) => index.add(String(i), v));
  const top = index.search(query, { limit: 20 }).map((x) => x.id);
  const seen = [];
  const result = index.search(query, {
    limit: 5,
    rerank: {
      candidates: 20,
      getVector(id) {
        seen.push(id);
        return docs[Number(id)];
      },
    },
  });
  assert.deepEqual(seen, top);
  const gold = top
    .map((id) => {
      const x = docs[Number(id)];
      const dot = query.reduce((acc, value, i) => acc + value * x[i], 0);
      return { id, score: dot / Math.hypot(...x) / Math.hypot(...query) };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);
  assert.deepEqual(
    result.map((x) => x.id),
    gold.map((x) => x.id),
  );
  result.forEach((x, i) => assert.ok(Math.abs(x.score - gold[i].score) < 1e-12));
});

test('invalid IDs, options, mismatched vectors and missing originals fail closed', () => {
  const index = new VectorIndex({ dimensions: 2 });
  for (const id of ['', null, 42, '\ud800', 'x'.repeat(65536)])
    assert.throws(() => index.add(id, [1, 2]));
  assert.throws(() => index.add('a', [1]));
  assert.throws(() => index.search([1]));
  assert.throws(() => index.search([1, NaN]));
  index.add('a', [1, 2]);
  for (const limit of [-1, 0, 0.5, NaN]) assert.throws(() => index.search([1, 2], { limit }));
  for (const rerank of [
    null,
    { candidates: 1, getVector: () => [1, 2] },
    { candidates: 10, getVector: () => undefined },
    { candidates: 10, getVector: () => [1] },
  ])
    assert.throws(() => index.search([1, 2], { rerank }));
});

test('all one-byte edits, truncations and extensions of a snapshot are rejected', () => {
  const bytes = new VectorIndex({ dimensions: 2 }).add('x', [1, 2]).toBytes();
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes.slice();
    b[i] ^= 1;
    assert.throws(() => VectorIndex.fromBytes(b));
    assert.throws(() => VectorIndex.fromBytes(bytes.subarray(0, i)));
  }
  assert.throws(() => VectorIndex.fromBytes(new Uint8Array([...bytes, 0])));
});

test('AVX1 signed Hadamard fixture is stable across releases', () => {
  const hex =
    '4156583108000401070000000100000001000000610100784804080007000000ce432d9dd2902c4094cc6c345286068b';
  const index = new VectorIndex({ dimensions: 8, rotation: 'hadamard', seed: 7, model: 'a' });
  index.add('x', [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.equal(Buffer.from(index.toBytes({ format: 'avx1' })).toString('hex'), hex);
  assert.deepEqual(
    VectorIndex.fromBytes(Buffer.from(hex, 'hex')).toBytes({ format: 'avx1' }),
    index.toBytes({ format: 'avx1' }),
  );
});

test('recomputed checksums cannot hide incompatible rows, invalid UTF-8 or duplicate IDs', async () => {
  const { crc32 } = await import('node:zlib');
  const original = new VectorIndex({ dimensions: 8, rotation: 'hadamard', seed: 7, model: 'a' })
    .add('x', [1, 2, 3, 4, 5, 6, 7, 8])
    .add('y', [1, 0, 0, 0, 0, 0, 0, 0])
    .toBytes({ format: 'avx1' });
  // First ID byte at 23, then 20 bytes per vector plus a 3-byte ID field.
  for (const [offset, value] of [
    [7, 2],
    [7, 3],
    [12, 3],
    [12, 1],
    [16, 255],
    [20, 0xff],
    [23, 0xff],
    [24, 0x54],
    [28, 11],
    [46, 120],
  ]) {
    const buf = Buffer.from(original);
    buf[offset] = value;
    buf.writeUInt32LE(crc32(buf.subarray(0, -4)), buf.length - 4);
    assert.throws(
      () => VectorIndex.fromBytes(buf),
      (err) => !err.message.includes('checksum'),
    );
  }
});
