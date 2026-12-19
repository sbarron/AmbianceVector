import assert from 'node:assert/strict';
import { test } from 'node:test';
import { crc32 } from 'node:zlib';
import {
  VectorIndex,
  fitSharedScale,
  turboQuantize,
  turboDequantize,
  deserializeTurboEmbedding,
  serializeTurboEmbedding,
  getTurboStorageSize,
  buildDistanceLookupTable,
  turboCosineSimilarity,
} from '@jackjackstudios/ambiance-vector';

function vector(d, i) {
  return Float32Array.from(
    { length: d },
    (_, j) => Math.sin(0.113 * j + 0.71 * i) + Math.cos(0.1 * i * j) * 0.4 + (j % 7 === 0 ? 2 : 0),
  );
}
function cosine(a, b) {
  const denom = Math.hypot(...a) * Math.hypot(...b);
  return denom ? a.reduce((s, x, i) => s + x * b[i], 0) / denom : 0;
}

for (const bits of [2, 3, 4]) {
  test(
    'calibrated cosine, standalone rows, streamed snapshots and updates at ' + bits + ' bits',
    () => {
      const d = 384,
        seed = 53,
        rotation = 'mixed';
      const docs = Array.from({ length: 48 }, (_, i) => vector(d, i));
      const calibration = fitSharedScale(docs.slice(0, 16), { dimensions: d, rotation, seed });
      const options = { dimensions: d, bits, calibration, model: 'code-v1' };
      const index = new VectorIndex(options);
      const q = vector(d, 70);
      const lut = buildDistanceLookupTable(q, bits, seed, rotation, calibration);
      const standalone = new VectorIndex({ ...options, backend: 'js' });
      docs.push(new Float32Array(d));
      for (const [i, x] of docs.entries()) {
        const id = 'doc-' + i;
        index.add(id, x);
        const encoded = index.getEncoded(id);
        const v = deserializeTurboEmbedding(encoded, calibration);
        assert.equal(getTurboStorageSize(v), 24 + (d * bits) / 8);
        assert.deepEqual(
          encoded,
          serializeTurboEmbedding(turboQuantize(x, bits, seed, rotation, calibration)),
        );
        assert.ok(Math.abs(turboCosineSimilarity(lut, v) - cosine(q, turboDequantize(v))) < 1e-12);
        standalone.addEncoded(id, encoded);
      }
      const all = index.search(q, { limit: docs.length });
      assert.deepEqual(standalone.search(q, { limit: docs.length }), all);
      for (const hit of all) {
        const rec = deserializeTurboEmbedding(index.getEncoded(hit.id), calibration);
        assert.ok(Math.abs(hit.score - cosine(q, turboDequantize(rec))) < 1e-12);
      }
      const snapshot = index.toBytes();
      assert.equal(Buffer.from(snapshot.subarray(0, 4)).toString(), 'AVX3');
      const chunks = [];
      index.writeSnapshot((b) => chunks.push(b));
      assert.deepEqual(Buffer.concat(chunks), Buffer.from(snapshot));
      const restored = VectorIndex.fromBytes(snapshot, { expectedModel: index.model });
      snapshot.fill(0);
      assert.deepEqual(restored.toBytes(), index.toBytes());
      assert.deepEqual(restored.search(q), index.search(q));
      for (const idx of [index, restored]) {
        idx.delete('doc-5');
        idx.add('doc-0', q);
        idx.addEncoded('extra', standalone.getEncoded('doc-6'));
      }
      assert.deepEqual(restored.toBytes(), index.toBytes());
      assert.deepEqual(
        restored.search(q, { allowedIds: new Set(['extra', 'doc-0']) }),
        index.search(q, { allowedIds: new Set(['extra', 'doc-0']) }),
      );
      assert.deepEqual(
        restored.search(q, { limit: 2, rerank: { candidates: 4, getVector: () => q } }),
        index.search(q, { limit: 2, rerank: { candidates: 4, getVector: () => q } }),
      );
    },
  );
}

test('fit uses normalized nonzero documents and stores the shared profile once', () => {
  const options = { dimensions: 1, rotation: 'hadamard', seed: 7 };
  const fit = fitSharedScale([[0], [1], [-10]], options);
  assert.equal(fit.meanAt(0), 0);
  assert.equal(fit.scale, 1);
  assert.throws(() => fitSharedScale([], options));
  assert.throws(() => fitSharedScale([[0]], options));
  assert.throws(() => fitSharedScale([[1], [NaN]], options));
  assert.throws(() => fitSharedScale([[1, 2]], options));
  const flat = fitSharedScale([[2], [4]], options);
  assert.ok(flat.scale > 0 && Number.isFinite(flat.scale));
  const row = turboQuantize([1], 2, 7, 'hadamard', fit);
  const lut = buildDistanceLookupTable([1], 2, 7, 'hadamard', fit);
  assert.throws(() => turboCosineSimilarity({ ...lut, bias: undefined }, row), /lookup table/);
  assert.throws(() => turboCosineSimilarity({ ...lut, bias: Infinity }, row), /lookup table/);
  assert.throws(() => turboCosineSimilarity({ ...lut, calibration: flat }, row), /calibration/);
  const a = new VectorIndex({ ...options, calibration: fit });
  const b = new VectorIndex(options);
  for (const idx of [a, b]) for (let i = 0; i < 17; i++) idx.add(String(i), [i - 8]);
  assert.equal(a.toBytes().length - b.toBytes().length, fit.byteLength);
  assert.deepEqual(VectorIndex.fromBytes(a.toBytes()).search([-1]), a.search([-1]));
  assert.throws(() => new VectorIndex({ ...options, seed: 8, calibration: fit }));
  assert.throws(() => new VectorIndex({ ...options, dimensions: 2, calibration: fit }));
  assert.throws(() => new VectorIndex({ ...options, calibration: { ...fit } }));
  assert.throws(() => a.toBytes({ format: 'avx2' }));
  assert.throws(() => a.toBytes({ format: 'avx1' }));
  assert.throws(() => b.toBytes({ format: 'avx3' }));
  const blob = a.getEncoded('0');
  const other = new VectorIndex({ ...options, calibration: flat });
  assert.throws(() => other.addEncoded('x', blob));
  assert.throws(() => a.addEncoded('x', b.getEncoded('0')));
  assert.throws(() => b.addEncoded('x', blob));
  assert.throws(() => deserializeTurboEmbedding(blob));
  blob[16] ^= 1;
  assert.throws(() => a.addEncoded('0', blob));
  assert.equal(a.size, 17);
  for (const [pos, value] of [
    [20, NaN],
    [20, 5],
    [24, 0],
    [24, -1],
    [24, Infinity],
  ]) {
    const bad = Buffer.from(a.toBytes());
    bad.writeFloatLE(value, pos);
    bad.writeUInt32LE(crc32(bad.subarray(0, -4)), bad.length - 4);
    assert.throws(() => VectorIndex.fromBytes(bad), /calibration/);
  }
});

test('large 2-bit scans preserve exact JS rankings across padding, ties, filters and threshold crossings', () => {
  for (const d of [5, 6, 7, 8, 1024]) {
    const sample = Array.from({ length: 47 }, (_, i) => vector(d, i));
    const opts = {
      dimensions: d,
      bits: 2,
      rotation: d === 1024 ? 'hadamard' : 'dense',
      calibration: d % 2 ? fitSharedScale(sample, { dimensions: d }) : undefined,
    };
    const index = new VectorIndex(opts),
      js = new VectorIndex({ ...opts, backend: 'js' });
    const records = sample.map((x, i) => index.add(String(i), x).getEncoded(String(i)));
    const q = vector(d, 53);
    for (let i = 0; i < 4097; i++) {
      if (i >= sample.length) index.addEncoded(String(i), records[i % sample.length]);
      js.addEncoded(String(i), records[i % sample.length]);
      if (i === 4094 || i === 4095 || i === 4096) assert.deepEqual(index.search(q), js.search(q));
    }
    assert.equal(index.storageStats.pairedSimdScans, 2);
    assert.deepEqual(index.search(new Float32Array(d)), js.search(new Float32Array(d)));
    const allow = { allowedIds: new Set(['15', '128']) };
    assert.deepEqual(index.search(q, allow), js.search(q, allow));
    assert.equal(index.storageStats.pairedSimdScans, 3);
    for (const id of ['4095', '27']) {
      index.delete(id);
      js.delete(id);
    }
    assert.deepEqual(index.search(q), js.search(q));
    assert.equal(index.storageStats.pairedSimdScans, 3);
  }
});
