# Contributing

Use Node 22.12 or later. Install with `npm ci`, run `npm run format:check`
and `npm run check`. Checks include a clean offline install of a locally
packed tarball, TypeScript compilation of a consumer and a temporary SQLite
round trip. The SQLite API may print an experimental warning on Node 22.

Keep the runtime dependency-free and browser-compatible. Use deterministic
fixtures that can be shared publicly. Include a regression test for bug fixes.
Preserve the legacy binary examples and introduce a new format tag when
changing the mathematical meaning of a record.

For performance changes, compare identical dimensions, seeds, inputs, top-k and
reranking settings. Report setup separately from warm queries and measure
quality alongside time. Include the Node version and hardware class.

## Search kernel

Edit `kernel/build.mjs`, then run `npm run kernel:build` to regenerate the
embedded code. The build checks it against the pinned development compiler.
Include parity tests for both bit widths, partial tiles, score ties and
mutation.

Use `npm run bench -- 512 10000 32` from a source checkout for a local
performance comparison on generated vectors.

## Next validation work

1. Evaluate held-out public embeddings against other search libraries under a
   matched memory budget. Report recall, peak memory and latency distributions.
2. Measure snapshot loading time and peak memory on larger collections. Avoid making the caller keep duplicate buffers.
3. Evaluate a 3-bit codec and residual corrections behind new format tags.
   Keep the dense, signed Hadamard and mixed references as controls.
## Release validation

Run the following from a clean checkout on Windows, Linux, and macOS.
Record the platform, architecture and Node version with the results.

```sh
node -p 'JSON.stringify({platform: process.platform, arch: process.arch, node: process.version})'
npm ci --ignore-scripts
npm run format:check
npm run check
```

The source tree includes the MIT license, attribution, tests, and synthetic
benchmark. The npm tarball includes the runtime, examples, license, and README
documentation. Publishing the source and publishing to npm are separate
steps. The development package uses `private: true`.
