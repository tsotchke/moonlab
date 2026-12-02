# Branch Map (2026-10-03)

Status record dated 2026-10-03. The main checkout is `master` at `cd3b234` (2026-09-11, "Merge pull request #44"), matching `origin/master` (`README.md`). All features described in `README.md` correspond to that commit; the tables below record work residing exclusively on unmerged branches so that branch-only features are not mistaken for released functionality. Ahead/behind counts were recorded via `git rev-list --count` against `master` on 2026-10-03 (`README.md`, `CHANGELOG.md`).

## Unmerged Branches (Not on `master`)

| Branch | Head | Ahead / behind | Last commit | Contents |
|---|---|---|---|---|
| `feat/control-plane-qrng-20260926` | `f8ced41` | 3 / 0 | 2026-09-25 | The control-plane **`QRNG` verb** (wire v1.2), where `QRNG <nbytes>` returns 1..4096 conditioned bytes from `moonlab_qrng_bytes` plus the live `moonlab_qrng_get_status` snapshot and fails closed with `ERR -405`. Adds `docs/QRNG_SERVICE.md` (entropy-only daemon, `--allow-verbs QRNG`, systemd unit, Helm `allowVerbs`, mTLS recipe), extends `docs/CONTROL_PLANE.md` (section 2.4) and `docs/STABLE_ABI.md`, `tests/integration/test_control_plane_qrng.c`, and fuzz corpus entries. On the main checkout the control plane speaks wire v1.1 (`CIRCUIT`, `SHOTS`, `HEALTH`, `METRICS`, `AUTH`, `CIRCUIT_AUTH`) and has no `QRNG` verb. |
| `pr-45` | `8e3f7ff` | 1 / 0 | 2026-09-11 | Annealing updates, including 2026 D-Wave extensions and a lower-cost Trotter evolution. |
| `qgtl/windows-format-20260930` | `62bac41` | 3 / 16 | 2026-09-30 | Windows DLL ABI preservation with the MinGW linker (worked from the QGTL side). |
| `astra/distributed-qaoa-20260909` | `0e9f32f` | 2 / 16 | 2026-09-09 | Reproducible native QAOA optimization study with classical baselines. |
| `astra/v123-release` | `d07f212` | 5 / 47 | 2026-09-05 | A v1.2.3 candidate line bundling `astra/pr28` (amplitude-damping passes), `pr29` (partial-trace phase), `pr30` (duplicate subsystem indices), and `pr33` (VQE entropy failures before noise). |
| `f3/mwpm-decoder` | `2570faf` | 37 / 48 | 2026-08-14 | Exact sparse MWPM decoder work (QEC lane). |
| `codex/v130-integration`, `codex/v130-ccx`, `codex/v130-rust-view` | `19374b5`, `06ce745`, `3a86974` | 9 / 36, 1 / 37, 1 / 37 | 2026-08-24..25 | v1.3.0 integration line covering arena gate cleanup and failure evidence, `CCX` on the QGTL circuit surface, and safe Rust borrowed state views with a custom VQE ansatz. |
| `codex/v121-dependency-fix`, `codex/v121-deps-packaging`, `codex/v121-evidence-bindings`, `codex/v121-portability-fix` | `12f3a82`, `c2ef89d`, `cf54580`, `5221a46` | 11 / 36, 7 / 36, 5 / 36, 4 / 36 | 2026-08-25 | v1.2.1 follow-up fixes covering Eshkol compatibility dependencies, WASM dependency build locale, release runtime traces bound to exact artifacts, and a self-contained hidden-SIMD portability test. |
| `release-evidence/v1.2.1` | `cce8b48` | 1 / 841 | 2026-09-09 | Orphan-rooted branch holding the v1.2.1 release evidence bundle. |
| `wip/main-checkout-20260911` | `1a14ad7` | 1 / 48 | 2026-09-11 | Snapshot of uncommitted main-checkout work as of 2026-09-11 (13 files). |
| `pr-18` / `pr18-verify` | `8014145` | 1 / 110 | 2026-07-24 | Anyon F/R symbol correction plus coherence verifier (the content landed on `master` through a later merge; the branch tip itself is one commit off). |
| `cb-view-rust` | `6a4f6c9` | 1 / 50 | 2026-07-31 | Rust borrowed state view and safe custom ansatz (superseded by `codex/v130-rust-view`). |

## Merged Branches (Zero Commits Ahead of `master`)

cb-view-python, fix/v1.2.0-wheel-builders, fleet-rel, followup-callback-view, moonlab-alma8-pthread, pr-17, pr-19, pr-7-matt, and release/selene-stack-20260902 (e8eab06, the checkout the Selene stack release pinned on 2026-09-02; 0 ahead, 48 behind) are fully merged and retained as markers (`CHANGELOG.md`).

## Historical and Agent Branches

add-qgt-qec-example, fix/macho-weak-import, qgtl-vendor-local-moonlab-e578884, and quantum-quake-metal-loader are 2026-05..07 lines that diverged before the v1.2 history rewrite (hundreds ahead and ~792 behind); their content either landed through other commits or is superseded, so they serve as historical archives (`CHANGELOG.md`). The 21 worktree-agent-* branches (2026-07-18..25) are single-commit agent work from the v1.2.0 campaign, where each commit subject line records its objective. repair/v1.2.0, repair/v1.2.0-npm, and codex/repair-v1.2.0-npm are the 1.2.0 npm/CI repairs. A stash WIP on verify-both (2026-07-29, touching the CMake test definitions in `CMakeLists.txt`) also exists.

## Branch Governance Rules

- Branch-only features are not documented in `README.md` as released. The QRNG network service was staged on feat/control-plane-qrng-20260926 until merged, whereas the in-process QRNG (`moonlab_qrng_bytes`, `moonlab_qrng_get_status` in `src/applications/moonlab_export.h`) is on `master` and in the stable ABI.
- Merges and pushes are owner-run. Branches with active worktrees under .worktrees/ must not be rebased or deleted without the owner.
