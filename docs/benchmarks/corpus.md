# Benchmark corpus

The benchmark suite (`tools/bench/run_corpus.sh` and `tools/bench/diff_corpus.py`) runs every manifest-emitting benchmark in a single reproducible invocation and provides a comparison script that gates continuous integration (CI) on performance regressions.

## Reproduction

```
tools/bench/run_corpus.sh /tmp/bench-$(date +%s)
```

Each benchmark writes a pretty-printed JSON manifest (recording git SHA, build information, host information, and per-row timings with standard deviation, minimum, and maximum) together with its raw standard output. `bench_chern_mosaic_hq` also writes a CSV file and a PPM image.

By default, the suite executes 5 timing replicas for `bench_tensor_matmul_eshkol` and 3 replicas for `bench_chern_kpm` and `bench_dmrg_workspace`. To override the replica count globally, set `MOONLAB_BENCH_N`:

```
MOONLAB_BENCH_N=10 tools/bench/run_corpus.sh /tmp/bench-10x
```

## Regression comparison

```
tools/bench/diff_corpus.py REFERENCE_DIR CANDIDATE_DIR [--fail-on PCT]
```

The script walks both directories, flattens the `metrics` sub-objects, matches entries by `(bench, key)`, prints performance ratios, and exits with a non-zero status if any benchmark regresses by more than `PCT` percent.

Proposed CI invocation:

```
tools/bench/run_corpus.sh artifacts/bench-ci
tools/bench/diff_corpus.py tools/bench/canonical artifacts/bench-ci --fail-on 25
```

## Canonical reference

The canonical manifest files (`bench_chern_kpm.manifest.json`, `bench_chern_mosaic_hq.manifest.json`, `bench_dmrg_workspace.manifest.json`, and `bench_tensor_matmul_eshkol.manifest.json` under `tools/bench/canonical`) contain a reference set captured on an Apple M2 Ultra (24-core) host at commit `938b1be` (2026-04-21). CI pipelines enforcing a regression gate (`tools/bench/diff_corpus.py`) can compare candidate runs against these baselines.

These canonical manifests are hardware-specific and serve strictly as a regression reference for the same hardware SKU. Reviewers running on different hardware should capture a local baseline with `tools/bench/run_corpus.sh` and store it alongside candidate runs for comparison.

## Manifest contents

See `docs/benchmarks/reproducible-benchmarks.md` for the per-manifest schema (`src/utils/manifest.h`). Each manifest records the following fields:

- Git SHA of the build.
- `git_dirty` flag (`src/utils/manifest.h`), which marks results produced from an uncommitted working tree; release numbers must not be published with this flag set.
- Compiler, platform, host, CPU, and memory configuration.
- Run start and finish ISO timestamps and elapsed seconds.
- **Metrics:** benchmark-specific measurements, including standard deviation, minimum, and maximum per timing row for benchmarks instrumented with `src/utils/bench_stats.h`.
