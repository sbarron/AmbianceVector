// Test the package an external user would install, without a registry or workspace link.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import assert from 'node:assert/strict';

const root = process.cwd();
const tmp = mkdtempSync(join(tmpdir(), 'ambiance-vector-pack-'));
const run = (args, cwd) => execFileSync(process.execPath, args, { cwd, encoding: 'utf8' });
const npm = (args, cwd) => run([process.env.npm_execpath, ...args], cwd);

try {
  const [pack] = JSON.parse(
    npm(['pack', '--json', '--ignore-scripts', '--pack-destination', tmp], root),
  );
  for (const { path } of pack.files)
    assert.match(
      path,
      /^(dist\/[a-z-]+(?:\.d\.ts|\.js)|LICENSE|NOTICE\.md|README\.md|docs\/format\.md|CONTRIBUTING\.md|examples\/(?:quickstart|sqlite)\.mjs|package\.json)$/,
    );
  for (const path of [
    'dist/index.js',
    'dist/index.d.ts',
    'LICENSE',
    'NOTICE.md',
    'README.md',
    'docs/format.md',
  ])
    assert.ok(
      pack.files.some((file) => file.path === path),
      'Missing ' + path,
    );
  const packedPaths = new Set(pack.files.map((file) => file.path));
  const readme = readFileSync(join(root, 'README.md'), 'utf8');
  for (const [, link] of readme.matchAll(/\]\(([^)\s]+)\)/g)) {
    const [path] = link.split('#');
    if (path && !URL.canParse(path))
      assert.ok(packedPaths.has(path), 'README points to an unpackaged file: ' + path);
  }
  writeFileSync(join(tmp, 'package.json'), JSON.stringify({ private: true, type: 'module' }));
  npm(
    ['install', '--offline', '--ignore-scripts', '--no-audit', '--no-fund', './' + pack.filename],
    tmp,
  );
  writeFileSync(
    join(tmp, 'consumer.ts'),
    [
      "import {VectorIndex, fitSharedScale, fuseRankings, type SearchResult} from '@jackjackstudios/ambiance-vector';",
      "const index = new VectorIndex({dimensions: 4, model: 'consumer'});",
      "index.add('first', new Float32Array([1, 0, 0, 0]));",
      "const loaded = VectorIndex.fromBytes(index.toBytes(), {expectedModel: 'consumer'});",
      "const result: SearchResult[] = loaded.search([1, 0, 0, 0], {allowedIds: new Set(['first'])});",
      "if (result[0]?.id !== 'first') throw new Error('Packed consumer failed');",
      "if (fuseRankings([result.map(hit => hit.id)])[0]?.id !== 'first') throw new Error('Fusion failed');",
      'const calibration = fitSharedScale([[1, 0, 0, 0], [0, 1, 0, 0]], {dimensions: 4});',
      "const compact = new VectorIndex({dimensions: 4, bits: 3, calibration}).add('x', [1, 0, 0, 0]);",
      "if (VectorIndex.fromBytes(compact.toBytes()).search([1, 0, 0, 0])[0]?.id !== 'x') throw new Error('3-bit calibrated round trip failed');",
    ].join('\n'),
  );
  run(
    [
      resolve(root, 'node_modules/typescript/bin/tsc'),
      '--strict',
      '--module',
      'NodeNext',
      '--target',
      'ES2022',
      '--lib',
      'ES2022',
      'consumer.ts',
    ],
    tmp,
  );
  run(['consumer.js'], tmp);
  console.log('Packed consumer passed offline.', pack.files.length, 'files,', pack.size, 'bytes.');
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
