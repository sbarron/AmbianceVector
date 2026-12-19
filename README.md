# Ambiance Vector

**Ship a searchable embedding index with your app.** Ambiance Vector compresses
embeddings and runs cosine search in Node.js or a browser. Bring vectors from
your own embedding model, save the index as a file and search it offline.
The library has **zero runtime dependencies**. It accepts numeric vectors,
so your app handles embedding text and queries.

**MIT · TypeScript · Public preview**

[Quickstart](#quickstart) · [Choosing a bit depth](#choosing-a-bit-depth) · [Performance](#performance) · [Filtering and hybrid search](#filtering-and-hybrid-search) · [Storage options](#storage-options)

## Why use Ambiance Vector

- **Search locally.** Ship a prebuilt index with a desktop or browser app, load
  one from a static URL, or keep it beside documents and metadata in SQLite.
  WebAssembly SIMD searches the packed codes, with a JavaScript fallback.
- **Keep updates simple.** Add, replace, or delete entries by ID as documents
  change. Pass a set of eligible IDs for project, language, or category
  filters. Small allowlists can go straight to the matching IDs.
- **Use your existing keyword search.** Merge ranked IDs from vector and keyword
  results with the built-in reciprocal rank fusion helper.

## Quickstart

Install the package with Node.js 22.12 or later.

```sh
npm install @jackjackstudios/ambiance-vector
```

Build an index, save it, and search it after reopening.

```ts
import { VectorIndex } from '@jackjackstudios/ambiance-vector';

const index = new VectorIndex({ dimensions: 4, model: 'demo-v1' });
index.add('pear', [0.93, 0.1, 0.15, 0.05]);
index.add('peach', [0.86, 0.23, 0.21, 0.06]);
index.add('bicycle', [0.02, 0.04, 0.13, 0.98]);

const snapshot = index.toBytes();
const restored = VectorIndex.fromBytes(snapshot, { expectedModel: 'demo-v1' });
const hits = restored.search([1, 0, 0, 0], { limit: 2 });
console.log(hits.map(hit => hit.id)); // ['pear', 'peach']
```

Use the same embedding model and preprocessing for documents and queries. Put
the model revision and preprocessing recipe in the model label. Keep source
text and metadata in your application, keyed by the same IDs.

## Choosing a bit depth

Start with the **4-bit default**. At 384 dimensions, a standalone record uses
208 bytes, about **86% less** than the 1,536 bytes of float32 coordinates.
On one million Wikipedia MiniLM vectors, 4-bit search recovered **95.31%**
of the exact top ten neighbors on average.

| Bits | Bytes per 384-dimensional record | When to try it |
| ---: | ---: | --- |
| 4 | 208 | Start here when recall matters most. |
| 3 | 160 | Try this if the 4-bit index is too large. |
| 2 | 112 | Test this for the smallest records and fast broad scans. |

Sizes include the 16-byte header of an uncalibrated `getEncoded()` record.
Snapshots share header fields across rows. IDs, metadata and runtime memory
are separate costs.

**Version 0.5.0 adds** 3-bit records, faster 2-bit SIMD scans and
[optional calibration](#optional-shared-scale-calibration) at all three bit
depths. Existing snapshots still load. The 2-bit speedup requires no rebuild.

### Optional shared-scale calibration

Fit a profile on representative document embeddings before building the index.
2-bit, 3-bit and 4-bit indexes can reuse the same fit. In our trials we sampled
up to 2,048 documents. Calibration can raise or lower recall. Compare both
settings on the same held-out queries and keep those queries out of the fit.

```ts
import { fitSharedScale, VectorIndex } from '@jackjackstudios/ambiance-vector';

const calibration = fitSharedScale(sampleVectors, { dimensions: 384, rotation: 'mixed' });
const index = new VectorIndex({ dimensions: 384, bits: 2, calibration, model: 'docs-v1' });
for (const { id, embedding } of documents) index.add(id, embedding);
const restored = VectorIndex.fromBytes(index.toBytes());
const hits = restored.search(queryEmbedding);
```

The fit learns one mean per rotated coordinate and one scale for the whole
index. Each snapshot stores those values once (1,540 bytes at 384 dimensions).
Future inserts and queries use the same fit. To switch profiles, rebuild from
the original embeddings. Omitting `calibration` selects the original codec.

## Performance

### 2-bit search in 0.5.0

On a shared one-million-row Wikipedia MiniLM index, 0.5.0 reduced median
search time by **39%**. Both versions returned identical ordered IDs and scores
for every query.

| Version | Warm median | Warm p95 | Recall@10 |
| --- | ---: | ---: | ---: |
| 0.4.0 | 17.36 ms | 20.85 ms | 83.05% |
| 0.5.0 | 10.64 ms | 14.11 ms | 83.05% |

This comparison used 384 dimensions, mixed rotation, seed 42, uncalibrated
2-bit codes and WebAssembly SIMD on Windows x64 with Node 22.12.0 and a
Ryzen 7 8700F. Each version ran 24 warmups and four interleaved passes over
128 held-out queries. The new scan looks up two coordinates at a time when
the index has at least 4,096 rows.

### 4-bit search across datasets

Each row covers one million embeddings searched directly over 4-bit codes.
These earlier runs used different queries from the 2-bit comparison.

| Public dataset | Dimensions | Warm median | Warm p95 | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Wikipedia MiniLM | 384 | 19.39 ms | 25.53 ms | 95.31% |
| arXiv titles | 768 | 42.01 ms | 54.35 ms | 93.20% |
| DBpedia OpenAI | 1,536 | 85.79 ms | 94.52 ms | 96.95% |

The 4-bit runs used mixed rotation, 16 warmups and three passes over 128
queries per dataset on Windows x64 with Node 22.23.5 and a Ryzen 7 8700F.
DBpedia queries excluded their own row. Both tables measure one query at a
time, without embedding generation or reranking. Recall@10 is the share of
the exact float32 cosine top ten recovered by the compressed index.

## Filtering and hybrid search

Pass the IDs that match your application's filter. Eligible results are ranked
by their compressed cosine scores. Reranking can use original vectors for
a wider eligible shortlist.

```ts
import { fuseRankings } from '@jackjackstudios/ambiance-vector';

const allowedIds = new Set(['pear', 'peach']);
const vectorHits = restored.search([1, 0, 0, 0], { limit: 10, allowedIds });
const keywordIds = ['peach', 'pear']; // Best-first results from your keyword engine
const combined = fuseRankings([vectorHits.map(hit => hit.id), keywordIds], { limit: 5 });
```

An empty allowlist returns no results. Unknown IDs are ignored. Apply the same
eligibility rules to both sources before fusion. The fusion rank constant
defaults to 60. Equal scores sort by ID. [Reciprocal rank fusion paper](https://research.google/pubs/reciprocal-rank-fusion-outperforms-condorcet-and-individual-rank-learning-methods/)

On 100,000 GloVe vectors, automatic mode searched a 1,000-ID allowlist in
**0.613 ms median** and a 100-ID allowlist in **0.043 ms median**. The same test
measured 1.187 ms without a filter. Broad filters can add overhead.

## Storage options

| When you want to | Use |
| --- | --- |
| Save or fetch a prebuilt index | `toBytes()` and `VectorIndex.fromBytes()` |
| Export a large snapshot with bounded buffering | `writeSnapshot(write)`, with a synchronous sink and chunks of at most 1 MiB |
| Store embeddings alongside other records | `getEncoded()` and `addEncoded()`. The [SQLite example](examples/sqlite.mjs) stores BLOBs in SQLite and searches them in JavaScript. |

Uncalibrated indexes default to snapshot v2. Calibrated indexes use v3, which
also saves the fit. An individual calibrated BLOB carries an 8-byte fingerprint.
For SQLite storage, save an empty calibrated index snapshot once alongside the
BLOBs, reopen it, and call `addEncoded()` for each row.

Snapshots v2 and v3 can omit consecutive decimal IDs that start at zero in
insertion order. Earlier snapshots still load. To export an uncalibrated index
for v1 readers, use `toBytes({ format: 'avx1' })`. [Binary format](docs/format.md)

## When to use it

Ambiance fits when you want an in-memory index in the same app that uses it.
Search is a flat scan for broad queries. At higher counts, check latency and
memory on your workload. If the scan exceeds your latency budget, benchmark an
approximate nearest-neighbor index. For vector queries and metadata joins
directly in SQL, use a database extension.

The checks have passed on Windows, Linux under WSL2, and Apple Silicon macOS.
Browser search has been smoke-tested in Chrome.

<details>
<summary>Index options and scoring</summary>

| Option | Default | Choices |
| --- | --- | --- |
| `dimensions` | required | 1–2,048 for dense, powers of two up to 32,768 for Hadamard, 384 / 768 / 1,536 for mixed |
| `bits` | 4 | 2, 3 or 4 bits per coordinate. At 1,024 dimensions the codes occupy 256, 384 or 512 bytes respectively. |
| `seed` | 42 | Unsigned 32-bit integer |
| `rotation` | `'dense'` | Use `'hadamard'` for power-of-two widths or `'mixed'` for fast encoding at the three supported native widths |
| `calibration` | omitted | A profile from `fitSharedScale()`. The index inherits its rotation and seed unless explicitly specified. |
| `backend` | `'auto'` | `'simd'` requires WebAssembly SIMD, `'js'` forces the scalar path |
| `model` | empty string | Embedding identity saved in the snapshot |

Dense mode preserves the original AmbianceCLI record profile. Mixed and
Hadamard transforms cost O(d log d). Changing rotation means rebuilding from
original vectors. Call `clearRotationCache()` to release cached rotations.

Use `add(id, vector)` to insert or replace a string ID. Query and input vectors
accept arrays of numbers, Float32Array, or Float64Array. `delete(id)`, `has(id)`,
`ids()`, and `size` manage the collection. `search(query, { limit })` defaults
to ten results and sorts by cosine score, then by ID. Scores use the
reconstructed vector's norm and stay in [−1, 1]. Vectors with norms below
1e-12 score zero.

The SIMD backend uses a conservative score bound and recomputes potential
winners with floating-point scoring. Results match the JavaScript path.
For 2-bit scans of at least 4,096 rows it scores two coordinates per table lookup using the
existing packed codes. `index.storageStats.pairedSimdScans` counts these scans.
`index.backend` reports whether a SIMD kernel is available. Automatic mode can
switch to direct ID lookups for small allowlists. For large browser indexes,
run searches in a worker to keep the UI responsive.

`index.storageStats` reports live code bytes, numeric allocation including
spare capacity and scratch space, row capacity, and completed SIMD scans.
Process memory includes IDs, maps, rotation caches, and transient data.

Optional reranking uses a synchronous vector provider. Use a larger shortlist
then fetch originals separately if storage is asynchronous.

```ts
const hits = index.search(query, {
  limit: 10,
  rerank: { candidates: 20, getVector: id => originals.get(id)! },
});
```

</details>

<details>
<summary>Measured improvements</summary>

| Improvement | Measured result |
| --- | --- |
| Corrected cosine scoring | On 10,000 DBpedia vectors, 4-bit dense recall rose from 87.89% to 94.14% compared with the raw score. |
| Packed memory and SIMD | The 4-bit dense median fell from 13.18 ms to 1.10 ms on 100,000 GloVe vectors across the 0.1 and 0.2 runs. This change includes the scoring update. |
| Mixed rotation | On 10,000 DBpedia vectors at 1,536 dimensions, switching from dense to mixed rotation cut the first build from 27.12 s to 0.81 s. |
| Compact, streamed snapshots | The million-vector snapshots saved 15.9 MB with sequential IDs. On 1,536-dimensional DBpedia, streamed snapshot v2 peaked at 954 MiB, compared with 1,644 MiB for buffered snapshot v1. |

</details>

## Verify locally

Clone the repository and run the full test suite with Node.js 22.12 or later.

```sh
git clone https://github.com/sbarron/AmbianceVector.git
cd AmbianceVector
npm ci --ignore-scripts
npm run check
```

The tests include SIMD and JavaScript parity, filtered search, snapshot
compatibility, SQLite reopen, and offline package installation.

Run `npm run bench -- 512 10000 32` for a synthetic benchmark that generates
its own inputs and reports performance on your machine.

## Origins and license

Ambiance Vector grew out of the AmbianceCLI codec and draws on the TurboQuant
paper. [MIT license](LICENSE) · [Attribution and implementation origins](NOTICE.md) ·
[Contributing](CONTRIBUTING.md)
