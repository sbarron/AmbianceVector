import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fuseRankings } from '@jackjackstudios/ambiance-vector';

test('reciprocal rank fusion combines ranks with deterministic ID ties', () => {
  const vector = Object.freeze(['semantic', 'shared', 'other']);
  const keyword = Object.freeze(['keyword', 'shared']);
  assert.deepEqual(fuseRankings([vector, keyword]), [
    { id: 'shared', score: 2 / 62 },
    { id: 'keyword', score: 1 / 61 },
    { id: 'semantic', score: 1 / 61 },
    { id: 'other', score: 1 / 63 },
  ]);
  assert.deepEqual(fuseRankings([vector, keyword], { rankConstant: 0, limit: 2 }), [
    { id: 'keyword', score: 1 },
    { id: 'semantic', score: 1 },
  ]);
});

test('duplicates contribute only at the first position in each list', () => {
  assert.deepEqual(fuseRankings([['a', 'a', 'b'], [], ['b']], { rankConstant: 0 }), [
    { id: 'b', score: 1 + 1 / 3 },
    { id: 'a', score: 1 },
  ]);
});

test('empty fusion inputs and invalid options', () => {
  assert.deepEqual(fuseRankings([]), []);
  assert.deepEqual(fuseRankings([[], []]), []);
  assert.throws(() => fuseRankings([], { rankConstant: -1 }));
  assert.throws(() => fuseRankings([], { rankConstant: Infinity }));
  assert.throws(() => fuseRankings([], { limit: 0 }));
  assert.throws(() => fuseRankings([], { limit: 1.5 }));
});
