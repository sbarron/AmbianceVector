import assert from 'node:assert/strict';
import { test } from 'node:test';
import { crc32 } from 'node:zlib';
import { VectorIndex } from '@jackjackstudios/ambiance-vector';

test('AVX2 omits repeated profiles and canonical consecutive IDs without changing records', () => {
  const a = new VectorIndex({
    dimensions: 384,
    rotation: 'mixed',
    bits: 2,
    model: '\ufefffixture',
  });
  for (let i = 0; i < 19; i++)
    a.add(
      String(i),
      Float32Array.from({ length: 384 }, (_, j) => i && Math.sin(i * j)),
    );
  const old = a.toBytes({ format: 'avx1' });
  const packed = a.toBytes();
  assert.equal(Buffer.from(packed.subarray(0, 4)).toString(), 'AVX2');
  assert.equal(packed[7], 0x82);
  assert.equal(old.length - packed.length, 19 * 10 + 28);
  for (const format of [packed, old]) {
    const restored = VectorIndex.fromBytes(format, { backend: 'js', expectedModel: a.model });
    assert.deepEqual([...restored.ids()], [...a.ids()]);
    assert.deepEqual(restored.toBytes(), packed);
    for (const id of a.ids()) assert.deepEqual(restored.getEncoded(id), a.getEncoded(id));
    const q = Float32Array.from({ length: 384 }, (_, i) => Math.sin(i));
    assert.deepEqual(restored.search(q), a.search(q));
  }
});

test('AVX2 keeps explicit IDs and checks flags, UTF-8, padding and norms after CRC', () => {
  const a = new VectorIndex({ dimensions: 3, bits: 2 }).add('0', [1, 1, 1]).add('01', [1, 0, 0]);
  const bytes = Buffer.from(a.toBytes());
  assert.equal(bytes[7], 0);
  assert.deepEqual([...VectorIndex.fromBytes(bytes).ids()], ['0', '01']);
  for (const mutate of [
    (b) => {
      b[7] = 4;
    },
    (b) => {
      b[22] = 255;
    },
    (b) => {
      b[31] |= 1;
    },
    (b) => b.writeDoubleLE(-1, 23),
    (b) => b.writeDoubleLE(NaN, 23),
    (b) => b.writeUInt32LE(3, 12),
  ]) {
    const b = Buffer.from(bytes);
    mutate(b);
    b.writeUInt32LE(crc32(b.subarray(0, -4)), b.length - 4);
    assert.throws(() => VectorIndex.fromBytes(b));
  }
  a.delete('0');
  a.add('0', [1, 0, 0]);
  assert.deepEqual([...VectorIndex.fromBytes(a.toBytes()).ids()], ['01', '0']);
});

test('streamed output matches buffered bytes across UTF-8 rows and CRC chunks', () => {
  const a = new VectorIndex({ dimensions: 4, model: '💾' });
  for (let i = 0; i < 20; i++) a.add(String(i).padStart(3, '0') + 'é'.repeat(32766), [1, 2, 3, 4]);
  for (const format of ['avx1', 'avx2']) {
    const chunks = [];
    a.writeSnapshot(
      (chunk) => {
        assert.ok(chunk.byteLength <= 1048576);
        assert.throws(() => a.delete('0'), /mutate/);
        assert.throws(() => a.add('x', [1, 0, 0, 0]), /mutate/);
        assert.throws(() => a.writeSnapshot(() => {}), /already running/);
        chunks.push(chunk);
      },
      { format },
    );
    assert.ok(chunks.length > 1);
    assert.deepEqual(Buffer.concat(chunks), Buffer.from(a.toBytes({ format })));
  }
  assert.throws(
    () =>
      a.writeSnapshot(() => {
        throw new Error('write failed');
      }),
    /write failed/,
  );
  a.add('recovered', [1, 0, 0, 0]);
  assert.ok(a.has('recovered'));
});
