# Benchmark corpus

The benchmark suite (`tools/bench/run_corpus.sh` and `tools/bench/diff_corpus.py`)
packages every manifest-emitting bench into a single reproducible run, with a
diff tool that can gate CI on regressions.

## Reproducing

```
tools/bench/run_corpus.sh /tmp/bench-$(date +%s)
```

Each bench drops a pretty-printed JSON manifest (git SHA, build
info, host info, per-row timings with stddev/min/max) plus its raw
stdout.  `bench_chern_mosaic_hq` additionally emits a CSV and a
PPM.

Default timing replicas: 5 for `bench_tensor_matmul_eshkol`, 3 for
`bench_chern_kpm` and `bench_dmrg_workspace`.  Override globally:

```
MOONLAB_BENCH_N=10 tools/bench/run_corpus.sh /tmp/bench-10x
```

## Diffing

```
tools/bench/diff_corpus.py REFERENCE_DIR CANDIDATE_DIR [--fail-on PCT]
```

Walks both directories, flattens the `metrics` sub-objects,
matches entries by `(bench, key)`, prints ratios, and can exit
non-zero if any bench regressed by more than PCT percent.

CI usage (proposed):

```
tools/bench/run_corpus.sh artifacts/bench-ci
tools/bench/diff_corpus.py tools/bench/canonical artifacts/bench-ci --fail-on 25
```

## Canonical reference

The canonical manifest files (bench_chern_kpm.manifest.json,
bench_chern_mosaic_hq.manifest.json, bench_dmrg_workspace.manifest.json, and
bench_tensor_matmul_eshkol.manifest.json under tools/bench/canonical) hold one
manifest set captured on an Apple M2 Ultra (24-core) host at commit 938b1be (2026-04-21).
Any CI that wants a "no-surprise-regression" gate (`tools/bench/diff_corpus.py`)
can diff against these numbers.

Host-specific: when gating with `tools/bench/diff_corpus.py`, a reviewer on
different hardware should NOT use these canonical manifests as absolute numbers —
they are strictly a *regression reference* for the same SKU.  Re-capture on your
own hardware with `tools/bench/run_corpus.sh` and store alongside for comparison.

## What's in a manifest

See `docs/benchmarks/reproducible-benchmarks.md` for the
per-manifest schema (`src/utils/manifest.h`).  Every entry has:

- Git SHA of the build.
- `git_dirty` flag (`src/utils/manifest.h`; loudly flags results that came from an
  uncommitted tree; never ship a release number with this set).
- Compiler + platform + host + CPU + memory.
- Run start / finish ISO timestamps, elapsed seconds.
- Metrics: the bench-specific data, including stddev / min / max
  per timing row for benches wired with `src/utils/bench_stats.h`.
