// Run with Node 22.12+ and --experimental-sqlite. The package itself never imports SQLite.
import { DatabaseSync } from 'node:sqlite';
import { VectorIndex } from '@jackjackstudios/ambiance-vector';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const dir = mkdtempSync(join(tmpdir(), 'ambiance-vector-'));
const path = join(dir, 'demo.sqlite');
const options = { dimensions: 4, bits: 4, model: 'example-v1' };
const source = new VectorIndex(options).add('a', [1, 0, 0, 0]).add('b', [0, 1, 0, 0]);
let db;
try {
  db = new DatabaseSync(path);
  db.exec(
    'CREATE TABLE vectors (model TEXT, id TEXT, data BLOB NOT NULL, PRIMARY KEY (model, id))',
  );
  const insert = db.prepare('INSERT INTO vectors VALUES (?, ?, ?)');
  for (const id of source.ids()) insert.run(source.model, id, source.getEncoded(id));
  db.close();
  db = new DatabaseSync(path, { readOnly: true });
  const restored = new VectorIndex(options);
  for (const row of db.prepare('SELECT id, data FROM vectors WHERE model = ?').all(options.model))
    restored.addEncoded(row.id, row.data);
  const hits = restored.search([1, 0, 0, 0]);
  assert.equal(hits[0].id, 'a');
  assert.deepEqual(hits, source.search([1, 0, 0, 0]));
  console.log('SQLite close/reopen passed', hits);
} finally {
  db?.close();
  rmSync(dir, { recursive: true, force: true });
}
