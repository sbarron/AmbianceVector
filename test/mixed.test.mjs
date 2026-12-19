import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  VectorIndex,
  clearRotationCache,
  turboDequantize,
  turboQuantize,
  turboCosineSimilarity,
  buildDistanceLookupTable,
} from '@jackjackstudios/ambiance-vector';
import { rotate } from '../dist/rotation.js';
import { createHash } from 'node:crypto';

const make = (d, n) =>
  Float64Array.from(
    { length: d },
    (_, i) => (((i * (31 + n) + 19 * n + ((i * i) % 127)) % 509) - 254) / 256,
  );
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const norm = (a) => Math.sqrt(dot(a, a));
const cosine = (a, b) => dot(a, b) / (norm(a) * norm(b));

for (const d of [384, 768, 1536]) {
  test('mixed orthogonality, full block mixing and inversion at ' + d, () => {
    for (const seed of [0, 42, 0xffffffff]) {
      const x = make(d, 1),
        y = make(d, 2);
      const a = rotate(x.slice(), seed, 'mixed'),
        b = rotate(y.slice(), seed, 'mixed');
      assert.ok(Math.abs(dot(a, b) - dot(x, y)) < 1e-10);
      assert.ok(Math.abs(norm(x) - norm(a)) < 1e-10);
      const unit = new Float64Array(d);
      unit[0] = 1;
      const z = rotate(unit, seed, 'mixed');
      for (let j = 0; j < 3; j++) assert.ok(norm(z.subarray((j * d) / 3, ((j + 1) * d) / 3)) > 0.1);
      clearRotationCache();
      const restored = rotate(a.slice(), seed, 'mixed', true);
      assert.ok(restored.every((x0, i) => Math.abs(x0 - x[i]) < 1e-12));
      assert.deepEqual(a, rotate(x.slice(), seed, 'mixed'));
      assert.notDeepEqual(a, rotate(x.slice(), (seed ^ 1) >>> 0, 'mixed'));
    }
  });
  for (const bits of [2, 3, 4])
    test('mixed ' + d + 'd ' + bits + ' bits, wire format, scoring and SIMD', () => {
      const index = new VectorIndex({
        dimensions: d,
        rotation: 'mixed',
        bits,
        backend: 'simd',
        model: 'v3',
      });
      const q = make(d, 7);
      for (let i = 0; i < 67; i++) index.add(String(i), make(d, i));
      index.add('zero', new Float32Array(d));
      index.delete('16');
      const encoded = index.getEncoded('7');
      assert.equal(encoded.length, 16 + (d * bits) / 8);
      assert.equal(encoded[0], 0x4d);
      index.addEncoded('7', encoded);
      const snapshot = index.toBytes();
      assert.equal(snapshot[7], 2);
      const js = VectorIndex.fromBytes(snapshot, { expectedModel: 'v3', backend: 'js' });
      assert.equal(js.profile.rotation, 'mixed');
      assert.deepEqual(js.toBytes(), snapshot);
      for (const v of [q, make(d, 1023), q.map((x) => -x), new Float32Array(d)])
        assert.deepEqual(index.search(v, { limit: 20 }), js.search(v, { limit: 20 }));
      assert.equal(index.storageStats.simdScans, 4);
      const lut = buildDistanceLookupTable(q, bits, 42, 'mixed');
      const row = turboQuantize(make(d, 2), bits, 42, 'mixed');
      assert.ok(
        Math.abs(turboCosineSimilarity(lut, row) - cosine(q, turboDequantize(row))) < 1e-11,
      );
      const dense = new VectorIndex({ dimensions: d, bits });
      assert.throws(() => dense.addEncoded('a', encoded), /Incompatible/);
      const wrong = encoded.slice();
      wrong[0] = 0x48;
      assert.throws(() => index.addEncoded('bad', wrong));
      assert.throws(() =>
        new VectorIndex({ dimensions: d, rotation: 'mixed', bits, seed: 0 }).addEncoded(
          'bad',
          encoded,
        ),
      );
    });
}
test('unsupported mixed widths fail closed', () => {
  for (const dimensions of [0, 3, 128, 256, 383, 512, 1024, 1537, 3072])
    assert.throws(() => new VectorIndex({ dimensions, rotation: 'mixed' }));
});

test('mixed snapshot tag and bytes are stable', () => {
  const a = new VectorIndex({ dimensions: 384, rotation: 'mixed' });
  a.add(
    'x',
    Float64Array.from({ length: 384 }, (_, i) => i - 192),
  );
  assert.equal(
    createHash('sha256')
      .update(a.toBytes({ format: 'avx1' }))
      .digest('hex'),
    '89095f1596b792cb84f402a0711534f5693978a49dc910699fda7381470cfe1f',
  );
});
