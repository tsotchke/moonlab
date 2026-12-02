# MoonLab documentation

**Current release:** 1.4.0 (2026-08-22)
**Stable C ABI:** 1.0.0 (`MOONLAB_ABI_VERSION_MAJOR` in `src/applications/moonlab_export.h`, matching `VERSION.txt`)
**Supported release platforms:** Linux x86-64/ARM64, macOS Apple
Silicon/Intel, and Windows x64/ARM64

This is the canonical entry point for MoonLab documentation. The root
[`README.md`](../README.md) is the product overview; this page routes to the
documents that describe the current build, API, architecture, and operations.

## Start here

| Goal | Document |
|---|---|
| Build and run a first circuit | [Getting started](getting-started.md) |
| Build or consume MoonLab on Windows | [Windows guide](WINDOWS.md) |
| Understand CI and release artifacts | [CI/CD pipelines](CI_CD.md) |
| See what changed in 1.4.0 | [v1.4.0 release notes](release/v1.4.0-release-notes.md) |
| Use the supported binary interface | [Stable ABI](STABLE_ABI.md) |
| Choose build flags | [Configuration options](reference/configuration-options.md) |
| Understand the implementation | [Architecture](../ARCHITECTURE.md) |
| Understand platform design commitments | [Platform specification](../PLATFORM.md) |

## Current v1.4 surface

MoonLab 1.4.0 retains bounded CUDA/MPI sharding beyond 32 qubits, attributable
seeded SHOTS over wire protocol 1.1, and the wire v1.2 QRNG verb (`src/control/control_plane.h`),
plus logical closed-system Ising/QUBO quantum annealing (`src/algorithms/quantum_annealing.h`).
The stable C ABI is 1.0.0 (`src/applications/moonlab_export.h` and `docs/STABLE_ABI.md`),
with matching Python, Rust, and JavaScript/WASM surfaces. States created with
`quantum_state_create_gpu()` (`src/quantum/state.h`) retain the same gate API used by CPU states,
while distributed gates (`src/distributed/distributed_gates.h`) exchange bounded chunks rather than
allocating full remote shards. For Tier-1 vs. experimental Tier-2 v1.4.0 maturity boundaries
(including K0–K6 and D1–D11), see `docs/release/v1.4.0-release-notes.md`.

The distributable CPU library remains the broad compatibility target. Official
release archives disable native-CPU tuning in `CMakeLists.txt` (`QSIM_NATIVE_ARCH`)
and install the shared library, public headers, CMake package metadata,
pkg-config metadata, license, changelog, and README. Windows archives are native
ZIP packages built with ClangCL (`docs/WINDOWS.md` and `scripts/build_windows_artifact.ps1`)
because MSVC's C frontend does not implement the C99 complex arithmetic used by
the simulator.

## Tutorials

- [Tutorial index](tutorials/README.md)
- [First circuit and Bell pair](tutorials/getting_started.md)
- [MPDO noisy-circuit simulation](tutorials/mpdo_noise.md)
- [Topological band structure](tutorials/topological_band_structure.md)
- [Adaptive-bond TDVP](tutorials/adaptive_bond_tdvp.md)
- [Cross-binding research workflow](tutorials/research_workflow.md)

## API and integration reference

- [Gate reference](reference/gate-reference.md)
- [Error codes](reference/error-codes.md)
- [QGT API](reference/qgt-api.md)
- [MPDO API](reference/mpdo-api.md)
- [TDVP API](reference/tdvp-api.md)
- [Binding parity matrix](PARITY_MATRIX.md)
- [libirrep and SbNN integration](INTEGRATION_libirrep_SbNN.md)

Language-specific guides live with their packages:

- [Python](../bindings/python/README.md)
- [Rust](../documents/api/rust/index.md)
- [JavaScript/WASM](../bindings/javascript/README.md)

## Deployment and operations

- [Control plane](CONTROL_PLANE.md)
- [Docker deployment](../deploy/docker/README.md)
- [Helm chart](../deploy/helm/moonlab/README.md)
- [WebSocket gateway](../tools/gateway/README.md)
- [Stable ABI](STABLE_ABI.md)

## Documentation lifecycle

Release notes and current guides describe shipping behavior. Older release
notes under `docs/release/README.md` and dated audit reports are historical
records; version numbers in them intentionally remain pinned to the release
they audited. `PLATFORM.md` is a prescriptive design contract and labels
historical roadmap language explicitly. `CHANGELOG.md` is the authoritative
version-by-version ledger.
