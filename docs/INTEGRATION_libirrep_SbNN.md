# libirrep and SbNN integration

Moonlab integrates with two sibling libraries for quantum hardware design and
decoding:

- [**libirrep**](https://github.com/tsotchke/libirrep): quantum error
  correction (QEC) and representation-theory library providing an 18-module QEC
  code zoo, sector exact diagonalization (ED), and Clebsch-Gordan tables for
  SO(3), SU(2), O(3), and SE(3).
- [**SbNN**](https://github.com/tsotchke/spin-based-neural-network): spin-based
  neural networks providing equivariant machine-learning and neural-network
  decoders for QEC.

Moonlab provides the simulation substrate, which these sibling libraries
consume through opt-in C bridges.

## Bridge availability and build flags

| Bridge      | Build flag                 | Default | Without flag                       |
|-------------|----------------------------|---------|------------------------------------|
| libirrep    | QSIM_ENABLE_LIBIRREP=ON    | OFF     | every call returns `MOONLAB_LIBIRREP_NOT_BUILT` (-201) |
| SBNN decoder| QSIM_ENABLE_SBNN=ON        | OFF     | `src/applications/decoder_bench.h` dispatcher returns "not built" for the SBNN slot |

Both bridges are linkable from C, Python, Rust, and JavaScript
(`src/integration/libirrep_bridge.h` and `src/applications/decoder_bench.h`)
regardless of build configuration. The opt-in flags control whether each bridge
executes or returns an explicit "not built" status without silently degrading;
callers check for `MOONLAB_LIBIRREP_NOT_BUILT` (-201) to detect a build-time
opt-out and select a fallback.

## libirrep coverage

When built with `-DQSIM_ENABLE_LIBIRREP=ON`, the following APIs in
`src/integration/libirrep_bridge.h` are live:

### Sector ED

```c
int moonlab_libirrep_kagome12_e0(double *out_energy);
int moonlab_libirrep_heisenberg_sector_e0(
        int N, const int *lattice_topology, ...);
```

The 12-site kagome reference energy `E0 = -5.44487522`, used as ground truth in
the moonlab CA-MPS validation suite, is computed at runtime. General sector ED
supports system sizes up to `N = 24`, bounded by libirrep's sparse Lanczos
solver budget.

### QEC code zoo

| Family                | Factory (`src/integration/libirrep_bridge.h`)     |
|-----------------------|---------------------------------------------------|
| Surface (rotated)     | `moonlab_libirrep_surface_code_new` (d, out)      |
| Toric (Lx × Ly)       | `moonlab_libirrep_toric_code_new` (Lx, Ly, out)   |
| 2D color (Steane)     | `moonlab_libirrep_color_steane_new` (out)         |
| 2D color (Hamming)    | `moonlab_libirrep_color_hamming_15_7_3_new` (out) |
| Bivariate bicycle     | `moonlab_libirrep_bb_72_12_6_new` (out)           |
|                       | `moonlab_libirrep_bb_144_12_12_new` (out)         |
|                       | `moonlab_libirrep_bb_288_12_18_new` (out)         |
| Hypergraph product    | `moonlab_libirrep_hgp_repetition_new` (d, out)    |

Each opaque handle in `src/integration/libirrep_bridge.h` exposes:

- `moonlab_libirrep_qec_n_qubits`: physical qubit count
- `moonlab_libirrep_qec_n_x_stabs`, `moonlab_libirrep_qec_n_z_stabs`: stabilizer counts
- `moonlab_libirrep_qec_logical_qubits`: logical qubit count k
- `moonlab_libirrep_qec_distance`: code distance d (cached after the first call)

The factories validate against published code parameters in
`tests/unit/test_libirrep_css.c` (with sector ED validated in
`tests/unit/test_libirrep_sector_ed.c`). Failure to load libirrep at runtime
returns an explicit error without falling back.

### Cross-language coverage

| Capability                         | C   | Python                                    | Rust                                   | JS                                                 |
|------------------------------------|-----|-------------------------------------------|----------------------------------------|----------------------------------------------------|
| libirrep bridge availability check | ✅  | `bindings/python/moonlab/libirrep_qec.py` | `bindings/rust/moonlab/src/libirrep_qec.rs` | `bindings/javascript/packages/core/src/libirrep-qec.ts` |
| 8 QEC code factories               | ✅  | `bindings/python/moonlab/libirrep_qec.py` | `bindings/rust/moonlab/src/libirrep_qec.rs` | `bindings/javascript/packages/core/src/libirrep-qec.ts` |
| Sector ED                          | ✅  | `bindings/python/moonlab/algorithms.py` ¹ | -                                      | -                                                  |

¹ Python wraps the `moonlab_libirrep_kagome12_e0` and Heisenberg sector ED
calls, whereas Rust and JavaScript omit them because sector ED targets offline
research workflows.

## SBNN coverage

The decoder zoo in `src/applications/decoder_bench.h` and
`src/applications/decoder_bench.c` dispatches between five decoders:

| Slot                 | C tag                      | Built by default? |
|----------------------|----------------------------|-------------------|
| GREEDY (in-tree)     | `MOONLAB_DECODER_GREEDY`   | yes               |
| MWPM (exact + 2-opt) | `MOONLAB_DECODER_MWPM_EXACT` | yes             |
| SBNN (learned)       | `MOONLAB_DECODER_SBNN`     | `-DQSIM_ENABLE_SBNN=ON` |
| LIBIRREP_SS (single-shot) | `MOONLAB_DECODER_LIBIRREP_SS` | `-DQSIM_ENABLE_LIBIRREP=ON` |
| PYMATCHING (subprocess) | `MOONLAB_DECODER_PYMATCHING` | yes (no compile-time linkage) |

When `QSIM_ENABLE_SBNN=ON` (`CMakeLists.txt`), moonlab links against SbNN's
`qec_decoder` C API (`src/applications/decoder_bench.c`), allowing the SBNN
slot to perform syndrome decoding through the standard moonlab decoder harness.
Without `QSIM_ENABLE_SBNN`, `moonlab_decoder_decode(MOONLAB_DECODER_SBNN, &in)`
(`src/applications/decoder_bench.h`) returns `MOONLAB_DECODER_NOT_BUILT` (-401),
following the same explicit-status convention as the libirrep bridge.

## Build matrix

| Configuration                | Capabilities                                          |
|------------------------------|-------------------------------------------------------|
| default (no flags)           | core simulator + control plane + 3 decoder slots      |
| +libirrep                    | + 8 QEC code factories + sector ED + LIBIRREP_SS slot |
| +SBNN                        | + SBNN learned-decoder slot                           |
| +libirrep + SBNN             | full sibling-library coverage                         |
| +MPI                         | distributed state-vector (orthogonal axis)            |
| +TLS                         | control-plane TLS + mTLS (orthogonal axis)            |

## Sample integration code

C consumer that opts in cleanly:

```c
#include <quantumsim/integration/libirrep_bridge.h>
#include <stdio.h>

int main(void) {
    int avail = moonlab_libirrep_available();
    if (avail != 1) {
        fprintf(stderr,
                "rebuild with -DQSIM_ENABLE_LIBIRREP=ON to use this demo\n");
        return 1;
    }

    moonlab_libirrep_qec_t *code = NULL;
    int rc = moonlab_libirrep_surface_code_new(7, &code);
    if (rc != 0) {
        fprintf(stderr, "factory rc=%d\n", rc);
        return 1;
    }
    printf("d=7 rotated surface code: n=%d, k=%d\n",
           moonlab_libirrep_qec_n_qubits(code),
           moonlab_libirrep_qec_logical_qubits(code));
    moonlab_libirrep_qec_free(code);
    return 0;
}
```

## Scope boundaries (historical v1.0 baseline)

The following integration boundaries applied in v1.0 (see `docs/PARITY_MATRIX.md`
and `docs/release/v1.4.0-release-notes.md` for the current v1.4.0 surface):

- **SBNN training-time bridge:** v1.0 consumes only a pre-trained SBNN model at
  inference; training is performed in SbNN before loading the resulting model
  in moonlab.
- **libirrep irrep-resolved sector ED beyond N=24:** Requires a
  scratch-disk-backed sparse solver in libirrep that remains on its v2 roadmap.
- **Hardware-aware QEC code factories:** Current factories accept pure code
  parameters (`d`, `Lx`, `Ly`); hardware-noise-tailored variants are deferred
  until QGTL provides its noise-model bridge.
- **JS topological-LGT:** `bindings/javascript/packages/core/src/topology.ts`
  does not expose the Z2 1+1D lattice gauge theory routines. Because the bridge
  resides in C, this omission reflects the offline research focus of lattice
  gauge theory rather than a technical limitation.

## See also

- `docs/PARITY_MATRIX.md`: capability coverage across bindings
- `docs/STABLE_ABI.md`: v1.0 ABI contract
- libirrep repository: <https://github.com/tsotchke/libirrep>
- SbNN repository: <https://github.com/tsotchke/spin-based-neural-network>
