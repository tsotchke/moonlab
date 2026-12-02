# Reproducible benchmarks

Every release benchmark in Moonlab v0.2 and later writes a reproducibility manifest alongside its human-readable output. The manifest captures the git SHA, build flags, compiler, host configuration, run timestamps, and per-benchmark metrics in a single JSON file so that third parties can compare against their own runs.

The manifest implementation resides in `src/utils/manifest.c` and `src/utils/manifest.h`, using build metadata configured by `CMakeLists.txt` (via `install.cmake` from `moonlab_build_info.h.in`, which generates `moonlab_build_info.h` in the CMake binary directory at build time). Any benchmark linked against `quantumsim` can opt in by populating a `moonlab_manifest_t` (`src/utils/manifest.h`), attaching a metrics JSON fragment, and calling `moonlab_manifest_write_json_pretty` when `MOONLAB_MANIFEST_OUT` is set in the environment.

Instrumented benchmarks:

| Benchmark | Measurement scope | Env vars consumed |
|------------------------------------|------------------------------------------------------------|-------------------|
| `bench_tensor_matmul_eshkol` | CPU-forced vs Eshkol-dispatched `tensor_matmul` | `MOONLAB_MANIFEST_OUT` |
| `bench_dmrg_workspace` | Legacy `calloc`-per-apply vs persistent-workspace `H_eff` | `MOONLAB_MANIFEST_OUT` |
| `bench_chern_kpm` | Matrix-free local Chern marker scaling in `L` | `MOONLAB_MANIFEST_OUT` |
| `bench_chern_mosaic_hq` | Full bulk Chern mosaic for a modulated QWZ lattice | `MOONLAB_MANIFEST_OUT`, `MOONLAB_CHERN_OUT_CSV`, `MOONLAB_CHERN_OUT_PPM` |

## Mosaic render reproduction

```
mkdir -p /tmp/moonlab-chern
MOONLAB_CHERN_OUT_CSV=/tmp/moonlab-chern/c4.csv \
MOONLAB_CHERN_OUT_PPM=/tmp/moonlab-chern/c4.ppm \
MOONLAB_MANIFEST_OUT=/tmp/moonlab-chern/c4_manifest.json \
./build/bench_chern_mosaic_hq \
  --L 64 --n 4 --V0 0.3 --Q 0.8976 --n-cheby 200
```

The PPM output is a 56x56 raw pixmap readable by any viewer supporting netpbm (such as Preview.app, ImageMagick, or Pillow). The accompanying manifest records the full provenance:

```
{
  "run_label": "bench_chern_mosaic_hq",
  "git_sha": "3a6c4b7...",
  "git_branch": "master",
  "compiler_id": "AppleClang",
  "platform": "macOS",
  "cpu_brand": "Apple M2 Ultra",
  ...
  "metrics": { "L": 64, "n_sym": 4, "V0": 0.3, "Q": 0.8976,
               "sites": 3136, "mean": 0.9807, "wall_s": 4.06, ... }
}
```

In the deep-topological regime ($V_0 \le 0.3$ for $C_4$) in `tests/performance/bench_chern_mosaic_hq.c`, the per-site marker averages close to +1 across the bulk, while the outer rings are affected by the open boundary. Increasing $V_0$ in `tests/performance/bench_chern_mosaic_hq.c` into the transition regime produces the mosaic structure (spatial islands of +1 and 0 markers) characteristic of the Antao-Sun-Fumega-Lado quasicrystal signature (PRL 136, 156601 (2026)). The sparse-stencil backend in `tests/performance/bench_chern_mosaic_hq.c` is limited to approximately `L = 300`, whereas the MPO/QTCI milestones (P5.08, `src/algorithms/topology_realspace/mpo_kpm.h`) target the $10^6$ to $10^8$-site regime probed in the paper.

## Comparison of benchmark runs

Because every manifest (`src/utils/manifest.h`) is self-describing JSON, `jq` suffices to verify that two runs on different hosts agree within numerical tolerance:

```
jq '.metrics.mean' run-a.json run-b.json
jq '.metrics.wall_s / .metrics.sites' run-*.json
```

The manifest format (`src/utils/manifest.h` and `src/utils/manifest.c`) sets `git_dirty: 1` whenever the source tree contains uncommitted changes, providing an explicit audit trail. Headline release benchmarks must not be reported from dirty trees.
