# Error codes reference

Moonlab uses a layered return-code convention rather than a single
flat error registry (`src/utils/moonlab_status.h`).  This document
records the convention itself, the canonical generic codes in
`src/utils/moonlab_status.h`, and the per-module enums that subsystem
APIs return.  Every entry cross-references the source header that
defines it.

## Convention

Defined in [`src/utils/moonlab_status.h`](../../src/utils/moonlab_status.h):

- `MOONLAB_STATUS_SUCCESS` (0) always means success.
- Negative integers below `MOONLAB_STATUS_SUCCESS` always mean failure.
- The codes -1, -2, -3, and -4 are reserved across the library as
  `MOONLAB_STATUS_ERR_INVALID`, `MOONLAB_STATUS_ERR_QUBIT`,
  `MOONLAB_STATUS_ERR_OOM`, and `MOONLAB_STATUS_ERR_BACKEND`
  respectively; modules that do not use a concept simply skip that
  code in `src/utils/moonlab_status.h`.
- Module-specific extensions start at `MOONLAB_STATUS_ERR_MODULE_BASE`
  (-100) and below, leaving the (-99, 0) window clear of cross-module
  collisions in `src/utils/moonlab_status.h`.

The generic typedef moonlab_status_t (an integer alias in
`src/utils/moonlab_status.h`) is for code that composes calls across
modules and wants a single return type.  Existing per-module error
enums declared in subsystem headers alongside `src/utils/moonlab_status.h`
are not deprecated, and new code may use either.

## Generic canonical codes

Defined in `src/utils/moonlab_status.h`:

| Macro                              | Value | Meaning                       |
|------------------------------------|------:|-------------------------------|
| `MOONLAB_STATUS_SUCCESS`           |     0 | success                       |
| `MOONLAB_STATUS_ERR_INVALID`       |    -1 | invalid argument / state      |
| `MOONLAB_STATUS_ERR_QUBIT`         |    -2 | bad qubit index               |
| `MOONLAB_STATUS_ERR_OOM`           |    -3 | out of memory                 |
| `MOONLAB_STATUS_ERR_BACKEND`       |    -4 | backend operation failed      |
| `MOONLAB_STATUS_ERR_MODULE_BASE`   |  -100 | first module-extension code   |

Use `moonlab_status_ok` (an inline helper in
`src/utils/moonlab_status.h`) to test for success when the per-module
enum identity is not in scope.

## Quantum-core return codes

`src/quantum/state.h` defines the qs_error_t enum returned by the
state-vector and gate APIs in `src/quantum/state.h` and
`src/quantum/gates.h`:

| Name                          | Value |
|-------------------------------|------:|
| `QS_SUCCESS`                  |     0 |
| `QS_ERROR_INVALID_QUBIT`      |    -1 |
| `QS_ERROR_INVALID_STATE`      |    -2 |
| `QS_ERROR_NOT_NORMALIZED`     |    -3 |
| `QS_ERROR_OUT_OF_MEMORY`      |    -4 |
| `QS_ERROR_INVALID_DIMENSION`  |    -5 |
| `QS_ERROR_INVALID_PARAM`      |    -6 |
| `QS_ERROR_NOT_SUPPORTED`      |    -7 |
| `QS_ERROR_DRIVER`             |    -8 |

This qs_error_t enum is the return type of gate functions such as
`gate_hadamard` in `src/quantum/gates.h` and of state-lifecycle
helpers like `quantum_state_init`, `quantum_state_clone`,
`quantum_state_normalize`, and `quantum_state_from_amplitudes` in
`src/quantum/state.h`.

## Per-module enums

Each subsystem header carries its own error enum.  Across all
subsystems, 0 (`MOONLAB_STATUS_SUCCESS`) always means success and
negative values mean failure; ca_mps_error_t, ca_peps_error_t,
mpdo_error_t, and clifford_error_t align -1..-4 with
`MOONLAB_STATUS_ERR_INVALID`..`MOONLAB_STATUS_ERR_BACKEND` (as assumed
by `moonlab_status_to_string` in `src/utils/moonlab_status.c`),
whereas qs_error_t and several other subsystem or legacy enums define
subsystem-specific meanings for -1 and below in their respective
headers.

| Module                        | Enum                   | Header                                                  |
|-------------------------------|------------------------|---------------------------------------------------------|
| State vector + gates          | `qs_error_t`           | `src/quantum/state.h`                                   |
| MPDO noise sim                | `mpdo_error_t`         | `src/quantum/noise_mpdo.h`                              |
| Non-dense K0 state backend    | `moonlab_nd_status_t`  | `src/backends/nondense/state_backend.h`                 |
| CUDA state-vector backend     | `moonlab_cuda_status_t` | `src/backends/cuda_statevec.h`                         |
| CA-MPS                        | `ca_mps_error_t`       | `src/algorithms/tensor_network/ca_mps.h`                |
| CA-MPS variational-D          | `ca_mps_error_t`       | `src/algorithms/tensor_network/ca_mps_var_d.h`          |
| CA-PEPS                       | `ca_peps_error_t`      | `src/algorithms/tensor_network/ca_peps.h`               |
| TN state (MPS / MPO)          | `tn_state_error_t`     | `src/algorithms/tensor_network/tn_state.h`              |
| TN gate dispatch              | `tn_gate_error_t`      | `src/algorithms/tensor_network/tn_gates.h`              |
| TN measurement                | `tn_measure_error_t`   | `src/algorithms/tensor_network/tn_measurement.h`        |
| Tensor primitive              | `tensor_error_t`       | `src/algorithms/tensor_network/tensor.h`                |
| Network contraction           | `contract_error_t`     | `src/algorithms/tensor_network/contraction.h`           |
| SVD compression               | `svd_compress_error_t` | `src/algorithms/tensor_network/svd_compress.h`          |
| Quantum annealing             | `moonlab_anneal_status_t` | `src/algorithms/quantum_annealing.h`                 |
| Clifford backend              | `clifford_error_t`     | `src/backends/clifford/clifford.h`                      |
| QRNG v3 engine                | `qrng_v3_error_t`      | `src/applications/qrng.h`                               |
| Hardware entropy              | `entropy_error_t`      | `src/applications/hardware_entropy.h`                   |
| Entropy health tests          | `health_error_t`       | `src/applications/health_tests.h`                       |
| State partition (MPI)         | `partition_error_t`    | `src/distributed/state_partition.h`                     |
| Distributed gates (MPI)       | `dist_gate_error_t`    | `src/distributed/distributed_gates.h`                   |
| Distributed collectives (MPI) | `collective_error_t`   | `src/distributed/collective_ops.h`                      |
| MPI bridge                    | `mpi_bridge_error_t`   | `src/distributed/mpi_bridge.h`                          |
| GPU backend                   | `gpu_error_t`          | `src/optimization/gpu/gpu_backend.h`                    |
| Eshkol fp64-on-Metal interop  | `moonlab_eshkol_status_t` | `src/optimization/gpu/backends/gpu_eshkol.h`         |
| libirrep bridge (-2xx)        | MOONLAB_LIBIRREP_* macros (-201..-204) | `src/integration/libirrep_bridge.h`      |
| QGTL backend (-3xx)           | MOONLAB_QGTL_* macros (-301..-304) | `src/applications/moonlab_qgtl_backend.h`    |
| Control plane (-4xx)          | MOONLAB_CONTROL_* macros (-401..-409) | `src/control/control_plane.h`            |
| Decoder bench (-4xx)          | MOONLAB_DECODER_* macros (-401..-404) | `src/applications/decoder_bench.h`       |
| Distributed scheduler (-5xx)  | MOONLAB_SCHED_* macros (-501..-507) | `src/distributed/scheduler.h`              |
| Toric exact MWPM (-6xx)       | MOONLAB_MWPM_* macros (-601..-603) | `src/applications/mwpm_exact.h`              |
| Stim circuit / DEM interop    | `moonlab_stim_status_t`   | `src/qec/stim_circuit.h`                             |

Notable module-specific extensions:

- `src/algorithms/tensor_network/tn_state.h` defines tn_state_error_t
  with TRUNCATION (-5), CONTRACTION_FAILED (-6), NORMALIZATION (-7),
  INVALID_CONFIG (-8), and ENTANGLEMENT_TOO_HIGH (-9) for SVD and
  bond-cap related failures.
- `src/algorithms/tensor_network/tensor.h` defines tensor_error_t across
  -1 to -13, separating rank/dimension/index errors, SVD failure, GPU
  sync failure, and NOT_IMPLEMENTED (-9).
- `src/algorithms/tensor_network/ca_peps.h` defines ca_peps_error_t
  using CA_PEPS_ERR_NOT_IMPLEMENTED (-100) for CA-PEPS surfaces still
  on the roadmap.
- `src/distributed/mpi_bridge.h` defines mpi_bridge_error_t with
  TIMEOUT (-7) for collective ops with a deadline.
- `src/control/control_plane.h` uses status codes in the -4xx
  range:

  | Macro                            | Value | Meaning                                  |
  |----------------------------------|------:|------------------------------------------|
  | `MOONLAB_CONTROL_OK`             |     0 | success                                  |
  | `MOONLAB_CONTROL_BAD_ARG`        |  -401 | malformed request or bad argument        |
  | `MOONLAB_CONTROL_OOM`            |  -402 | out of memory                            |
  | `MOONLAB_CONTROL_IO_ERROR`       |  -403 | socket-level failure                     |
  | `MOONLAB_CONTROL_PROTOCOL`       |  -404 | malformed wire frame                     |
  | `MOONLAB_CONTROL_REJECTED`       |  -405 | server rejected the circuit or payload   |
  | `MOONLAB_CONTROL_TIMEOUT`        |  -406 | per-request socket timeout               |
  | `MOONLAB_CONTROL_TLS_ERROR`      |  -407 | TLS handshake, cert, or verify failure   |
  | `MOONLAB_CONTROL_RATE_LIMITED`   |  -408 | per-IP token bucket refused              |
  | `MOONLAB_CONTROL_SERVER_BUSY`    |  -409 | concurrent-connection cap hit (v0.9.0+)  |

  The -4xx range sits in the <= `MOONLAB_STATUS_ERR_MODULE_BASE`
  (-100) module-extension band in `src/utils/moonlab_status.h`
  (-40x is shared numerically with MOONLAB_DECODER_* macros in
  `src/applications/decoder_bench.h`, alongside -20x, -30x, -50x,
  and -60x in `src/integration/libirrep_bridge.h`,
  `src/applications/moonlab_qgtl_backend.h`,
  `src/distributed/scheduler.h`, and
  `src/applications/mwpm_exact.h`), and the control-plane wire
  protocol emits numeric codes directly on ERR lines. Separate
  JavaScript client constants live in
  `bindings/javascript/packages/core/src/control-plane.ts` rather
  than `src/control/control_plane.h`.
- Stim interop in `src/qec/stim_circuit.h` uses the -7xx range, chosen
  because -6xx is already held by `src/applications/mwpm_exact.h`
  (`MOONLAB_MWPM_OK` .. `MOONLAB_MWPM_INFEASIBLE` in -601..-603):

  | Enumerator                     | Value | Meaning                        |
  |--------------------------------|------:|--------------------------------|
  | `MOONLAB_STIM_OK`              |     0 | success                        |
  | `MOONLAB_STIM_ERR_SYNTAX`      |  -701 | malformed token or structure   |
  | `MOONLAB_STIM_ERR_UNSUPPORTED` |  -702 | well formed, not implemented   |
  | `MOONLAB_STIM_ERR_BAD_ARG`     |  -703 | bad argument from the caller   |
  | `MOONLAB_STIM_ERR_OOM`         |  -704 | allocation failure             |
  | `MOONLAB_STIM_ERR_IO`          |  -705 | file could not be read         |
  | `MOONLAB_STIM_ERR_OVERFLOW`    |  -706 | caller buffer too small        |

  In `src/qec/stim_circuit.h`, these status codes travel with a
  moonlab_stim_error_t struct carrying the 1-based source line and a
  message naming the offending token so rejected instructions can be
  located in the input file.

## Diagnostic helper

`src/utils/moonlab_status.h` declares:

```c
const char *moonlab_status_to_string(moonlab_status_module_t module,
                                     moonlab_status_t status);
```

The moonlab_status_module_t enum in `src/utils/moonlab_status.h`
identifies which per-module table `moonlab_status_to_string` inspects.
Pass MOONLAB_MODULE_GENERIC to `moonlab_status_to_string` to print the
canonical codes (success, INVALID, QUBIT, OOM, BACKEND).

Modules that maintain their own error-string helper (such as
`contract_error_string` in `src/algorithms/tensor_network/contraction.h`
and `svd_compress_error_string` in
`src/algorithms/tensor_network/svd_compress.h`) provide equivalent
single-module shortcuts to `moonlab_status_to_string`.

### Naming exception: MOONLAB_ESHKOL_OK

The Eshkol fp64-on-Metal interop enum in
`src/optimization/gpu/backends/gpu_eshkol.h` predates the
`MOONLAB_STATUS_SUCCESS` naming convention and spells its zero member
MOONLAB_ESHKOL_OK.  The semantics in
`src/optimization/gpu/backends/gpu_eshkol.h` are identical to
`src/utils/moonlab_status.h`: success is zero and errors are negative.

| Enumerator | Value | Meaning |
|------------|------:|---------|
| `MOONLAB_ESHKOL_OK` | 0 | success |
| `MOONLAB_ESHKOL_NOT_BUILT` | -1 | `QSIM_ENABLE_ESHKOL` was off at compile time |
| `MOONLAB_ESHKOL_NO_GPU` | -2 | Metal / GPU device unavailable |
| `MOONLAB_ESHKOL_INVALID_ARGS` | -3 | invalid dimensions or null pointers |
| `MOONLAB_ESHKOL_DISPATCH_FAILED` | -4 | kernel dispatch failure |
| `MOONLAB_ESHKOL_OOM` | -5 | buffer allocation failure |

A separate enum moonlab_eshkol_precision_t in
`src/optimization/gpu/backends/gpu_eshkol.h` (tiers 0 through 3) is
not a status code; it parameterises `moonlab_eshkol_set_precision` and
`moonlab_eshkol_zgemm` rather than their return values.

## Adding a new error enum

When adding a new module that needs a return code compatible with
`src/utils/moonlab_status.h`:

1. Make the zero member equal to `MOONLAB_STATUS_SUCCESS` (0) using a
   module-prefixed success enumerator.
2. Use negative integers for failure codes, reserving -1, -2, -3, and
   -4 for `MOONLAB_STATUS_ERR_INVALID`, `MOONLAB_STATUS_ERR_QUBIT`,
   `MOONLAB_STATUS_ERR_OOM`, and `MOONLAB_STATUS_ERR_BACKEND` when the
   module has those concepts.
3. Pick a short, unique module error prefix matching the convention in
   `src/utils/moonlab_status.h` so identifiers grep cleanly.
4. Append the enum to the per-module table in `docs/reference/error-codes.md`
   so contributors find it without grepping `src/utils/moonlab_status.h`.
5. Keep error codes scoped to the module header that returns them rather
   than reusing a sibling module's enum (`src/utils/moonlab_status.h`).

## Usage

### C

```c
#include "quantum/state.h"
#include "quantum/gates.h"
#include "utils/moonlab_status.h"

quantum_state_t state;
qs_error_t status = quantum_state_init(&state, 4);
if (status != QS_SUCCESS) {
    fprintf(stderr, "init failed: %s\n",
            moonlab_status_to_string(MOONLAB_MODULE_GENERIC,
                                     (moonlab_status_t)status));
    return 1;
}

status = gate_hadamard(&state, 0);
if (status != QS_SUCCESS) {
    /* handle */
}
```

### Python

The Python bindings in `bindings/python/moonlab/core.py` raise
QuantumError on non-zero return codes from the C ABI; callers see
exceptions rather than raw negative integers.

### Rust

The Rust bindings in `bindings/rust/moonlab/src/error.rs` convert C
return codes into Result values carrying QuantumError at the FFI
boundary.

## See also

- [Configuration options](configuration-options.md) -- runtime
  configuration knobs whose validators (`qsim_config_validate`)
  surface integer status codes.
- [TDVP API](tdvp-api.md) and [QGT API](qgt-api.md) for examples
  of subsystem-level error reporting in algorithm modules.
