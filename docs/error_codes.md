# Moonlab error codes

This file is preserved for backward-compatible links.  The canonical
error-codes reference now lives at
[`docs/reference/error-codes.md`](reference/error-codes.md), which
documents:

- the moonlab_status_t registry (`src/utils/moonlab_status.h`),
- the `qs_error_t` legacy enum used by the quantum core (`src/quantum/state.h`),
- every per-module error enum with the header that declares it
  (CA-MPS, CA-PEPS, TN state/gates/measure, tensor, contract,
  svd_compress, Clifford, state_partition (`src/distributed/state_partition.h`),
  dist_gate, collective, mpi_bridge, gpu, eshkol, MPDO),
- the MOONLAB_ESHKOL_OK naming exception (`src/optimization/gpu/backends/gpu_eshkol.h`)
  and the convention for adding new error enums.

See `docs/reference/error-codes.md`.
