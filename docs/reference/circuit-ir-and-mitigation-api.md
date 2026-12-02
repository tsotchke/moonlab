# Circuit IR, Error Mitigation, and Distributed Simulation API

This reference documents Moonlab's K5 circuit intermediate representation and D1 resource estimation in [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h), K1/NISQ error mitigation in [`src/mitigation/zne.h`](../../src/mitigation/zne.h) and [`src/mitigation/primitive_mitigation.h`](../../src/mitigation/primitive_mitigation.h), and MPI-distributed state-vector primitives in [`src/distributed/distributed_gates.h`](../../src/distributed/distributed_gates.h) and [`src/distributed/state_partition.h`](../../src/distributed/state_partition.h).

## Engineering Tiers and Known Limitations

| Module | Tier | Visibility and Verified Caveats (33115942) | Source |
|---|---|---|---|
| Circuit IR, compiler, QRE | Tier 2 | No `MOONLAB_API` exports; line-based `strpbrk` QASM3 parser; QIR omits declarations and control flow; 8-pass peephole ZX; formula Gridsynth; 64-qubit SABRE omits CCX; dense O(4^n) n <= 10 QCEC | [`src/ir/circuit_ir.c`](../../src/ir/circuit_ir.c) |
| ZNE and PEC core | Tier 1 | Exported with `MOONLAB_API`; production Richardson, linear, exponential ZNE and PEC aggregation | [`src/mitigation/zne.c`](../../src/mitigation/zne.c) |
| Primitive K1 mitigation | Tier 2 | No `MOONLAB_API` exports; `moonlab_tem_invert_depolarizing_spd` operates on `moonlab_pauli_sum` from [`src/core/pauli_sparse.h`](../../src/core/pauli_sparse.h) | [`src/mitigation/primitive_mitigation.c`](../../src/mitigation/primitive_mitigation.c) |
| MPI distributed simulation | Tier 1 | Exported with `MOONLAB_API` under MPI builds; P0 defects in `distributed_gates.c`: `apply_local_2q` swaps q1 > q2 without permuting the 4x4 matrix, and `apply_remote_2q_single_partition` runs a redundant second exchange | [`src/distributed/distributed_gates.c`](../../src/distributed/distributed_gates.c) |

In [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h), none of the declarations carry `MOONLAB_API`, so builds configured with hidden symbol visibility do not export the K5 IR or D1 cryptanalysis functions. In [`src/ir/circuit_ir.c`](../../src/ir/circuit_ir.c), `moonlab_ir_parse_qasm3` splits lines with standard C token scanning rather than a full OpenQASM 3 AST parser, `moonlab_ir_emit_qir` omits external LLVM function declarations and conditional classical branches, `moonlab_ir_optimize_zx` runs up to 8 local commutation and cancellation passes, `moonlab_ir_synthesize_rz_clifford_t` returns an asymptotic T-count formula for non-Clifford angles, `moonlab_ir_route_sabre` skips three-qubit CCX operations and caps physical qubits at 64, and `moonlab_ir_check_equivalence` evaluates dense state vectors up to 10 qubits.

In [`src/mitigation/zne.h`](../../src/mitigation/zne.h), `zne_extrapolate`, `zne_mitigate`, `pec_one_norm_cost`, `pec_sample_index`, and `pec_aggregate` are Tier-1 APIs exported with `MOONLAB_API`. In contrast, [`src/mitigation/primitive_mitigation.h`](../../src/mitigation/primitive_mitigation.h) omits `MOONLAB_API` and couples `moonlab_tem_invert_depolarizing_spd` directly to [`src/core/pauli_sparse.h`](../../src/core/pauli_sparse.h).

In [`src/distributed/distributed_gates.c`](../../src/distributed/distributed_gates.c), local two-qubit matrix gates where the first qubit index exceeds the second qubit index are swapped by `dist_gate_2q` without permuting the 4x4 matrix entries, which corrupts asymmetric two-qubit unitaries, and single-partition remote two-qubit gates perform an extra unused MPI exchange pass.

---

## K5 Circuit IR, Optimization, Routing, QCEC, and QRE

Guarded by `MOONLAB_CIRCUIT_IR_H` in [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) and tested by [`tests/unit/test_k5_ir_compiler_qre.c`](../../tests/unit/test_k5_ir_compiler_qre.c), this module defines a flat instruction list `moonlab_ir_circuit` of `moonlab_ir_op` operations tagged by `moonlab_ir_op_kind`.

### Macros, Operation Kinds, and Cryptanalysis Targets

| Symbol | Kind | Meaning | Header |
|---|---|---|---|
| `MOONLAB_CIRCUIT_IR_H` | Macro | Header include guard | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_H` | Enum constant | Hadamard gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_X` | Enum constant | Pauli X gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_Y` | Enum constant | Pauli Y gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_Z` | Enum constant | Pauli Z gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_S` | Enum constant | Phase S gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_SDG` | Enum constant | Inverse S gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_T` | Enum constant | T gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_TDG` | Enum constant | Inverse T gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_RX` | Enum constant | X-axis rotation in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_RY` | Enum constant | Y-axis rotation in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_RZ` | Enum constant | Z-axis rotation in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_CX` | Enum constant | CNOT gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_CZ` | Enum constant | Controlled-Z gate in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_SWAP` | Enum constant | Two-qubit SWAP in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_CCX` | Enum constant | Three-qubit Toffoli in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_MEASURE` | Enum constant | Projective measurement in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_IR_RESET` | Enum constant | Qubit reset in `moonlab_ir_op_kind` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_CRYPTO_SHOR_RSA` | Enum constant | Shor RSA factoring target in `moonlab_crypto_target` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_CRYPTO_REGEV_RSA` | Enum constant | Regev RSA factoring target in `moonlab_crypto_target` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_CRYPTO_SHOR_ECDLP` | Enum constant | Shor ECDLP target in `moonlab_crypto_target` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_CRYPTO_GROVER_AES` | Enum constant | Grover AES key-search target in `moonlab_crypto_target` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_CRYPTO_GROVER_SHA` | Enum constant | Grover SHA preimage target in `moonlab_crypto_target` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `MOONLAB_CRYPTO_BKZ_CORE_SVP` | Enum constant | Quantum BKZ Core-SVP lattice target in `moonlab_crypto_target` | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |

### IR Data Structures

The tagged types declared in [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) store circuits, compiler statistics, device topology, and resource estimates.

| Tagged Type | Typedef Alias | Purpose | Header |
|---|---|---|---|
| `moonlab_ir_op_kind` | `moonlab_ir_op_kind_t` | Gate, measure, and reset operation tag | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_ir_op` | `moonlab_ir_op_t` | Single IR instruction with qubits, angle, and classical control | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_ir_circuit` | `moonlab_ir_circuit_t` | Dynamic instruction array with qubit and cbit counts | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_opt_stats` | `moonlab_opt_stats_t` | Before/after op counts, T counts, cancellations, and merges | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_rz_synth_result` | `moonlab_rz_synth_result_t` | T count, Hadamard count, and synthesis error | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_coupling_map` | `moonlab_coupling_map_t` | Physical coupling graph edge list | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_sabre_result` | `moonlab_sabre_result_t` | Inserted SWAP count, CX depth, error overhead, 64-qubit layout | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_ftqc_resource_est` | `moonlab_ftqc_resource_est_t` | Logical counts, code distance, physical qubits, and runtimes | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_crypto_target` | `moonlab_crypto_target_t` | Cryptanalysis workload selector | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |
| `moonlab_cryptanalysis_report` | `moonlab_cryptanalysis_report_t` | Logical qubits, log2 T-gates/depth, physical qubits, effective bits | [`src/ir/circuit_ir.h`](../../src/ir/circuit_ir.h) |

### Circuit IR, Compiler, Verification, and QRE Functions

- `moonlab_ir_create`, `moonlab_ir_free`, `moonlab_ir_clone`, and `moonlab_ir_append` allocate, copy, extend, and free `moonlab_ir_circuit` containers.
- `moonlab_ir_parse_qasm3`, `moonlab_ir_emit_qasm3`, and `moonlab_ir_emit_qir` translate between `moonlab_ir_circuit` and OpenQASM 3 or QIR text strings.
- `moonlab_ir_execute_k0` executes a `moonlab_ir_circuit` directly on a K0 `moonlab_nd_state` handle from [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h), including projective mid-circuit measurement, reset, and classical conditioning.
- `moonlab_ir_optimize_zx` runs iterative diagonal-phase commutation and adjacent inverse cancellation passes, writing metrics to `moonlab_opt_stats`.
- `moonlab_ir_synthesize_rz_clifford_t` reports exact or asymptotic Clifford+T counts in `moonlab_rz_synth_result` and optionally appends gates to `moonlab_ir_circuit`.
- `moonlab_ir_route_sabre` maps two-qubit gates onto a `moonlab_coupling_map` with 4-gate lookahead and writes layout and SWAP metrics to `moonlab_sabre_result`.
- `moonlab_ir_check_equivalence` compares process fidelity between two `moonlab_ir_circuit` instances up to 10 qubits with an optional qubit permutation map.
- `moonlab_qre_estimate_circuit` estimates surface-code, cultivation, and qLDPC physical qubit and runtime requirements in `moonlab_ftqc_resource_est`.
- `moonlab_cryptanalysis_estimate` computes FTQC resource and post-quantum security estimates in `moonlab_cryptanalysis_report` for a given `moonlab_crypto_target`.

```c
moonlab_ir_circuit_t* moonlab_ir_create(size_t num_qubits, size_t num_cbits);
void moonlab_ir_free(moonlab_ir_circuit_t* c);
moonlab_ir_circuit_t* moonlab_ir_clone(const moonlab_ir_circuit_t* c);
int moonlab_ir_append(moonlab_ir_circuit_t* c, const moonlab_ir_op_t* op);

moonlab_ir_circuit_t* moonlab_ir_parse_qasm3(const char* qasm_src);
char* moonlab_ir_emit_qasm3(const moonlab_ir_circuit_t* c);
char* moonlab_ir_emit_qir(const moonlab_ir_circuit_t* c, const char* entry_name);

int moonlab_ir_execute_k0(const moonlab_ir_circuit_t* c,
                          moonlab_nd_state_t* state,
                          uint8_t* cbits_out,
                          uint64_t seed);

moonlab_ir_circuit_t* moonlab_ir_optimize_zx(const moonlab_ir_circuit_t* c,
                                             moonlab_opt_stats_t* out_stats);
int moonlab_ir_synthesize_rz_clifford_t(double theta, double eps,
                                        moonlab_ir_circuit_t* append_to,
                                        size_t target_qubit,
                                        moonlab_rz_synth_result_t* out_res);
moonlab_ir_circuit_t* moonlab_ir_route_sabre(const moonlab_ir_circuit_t* c,
                                             const moonlab_coupling_map_t* map,
                                             double two_qubit_err_rate,
                                             moonlab_sabre_result_t* out_res);
int moonlab_ir_check_equivalence(const moonlab_ir_circuit_t* c1,
                                 const moonlab_ir_circuit_t* c2,
                                 const size_t* perm_c2_to_c1,
                                 double tol,
                                 bool* out_equivalent,
                                 double* out_process_fidelity);
int moonlab_qre_estimate_circuit(const moonlab_ir_circuit_t* c,
                                 double physical_error_rate,
                                 double cycle_time_us,
                                 double target_algo_err,
                                 moonlab_ftqc_resource_est_t* out);
int moonlab_cryptanalysis_estimate(moonlab_crypto_target_t target,
                                   size_t param_bits,
                                   double maxdepth_log2,
                                   moonlab_cryptanalysis_report_t* out);
```

---

## Error Mitigation: ZNE, PEC, PEA, and TEM

Moonlab splits error mitigation across two headers: Tier-1 [`src/mitigation/zne.h`](../../src/mitigation/zne.h) (guarded by `MOONLAB_MITIGATION_ZNE_H` and tested in [`tests/unit/test_zne.c`](../../tests/unit/test_zne.c)) and Tier-2 [`src/mitigation/primitive_mitigation.h`](../../src/mitigation/primitive_mitigation.h) (guarded by `MOONLAB_PRIMITIVE_MITIGATION_H` and tested in [`tests/unit/test_k1_pauli_spd_mitigation.c`](../../tests/unit/test_k1_pauli_spd_mitigation.c)).

### Tier-1 ZNE and PEC Surface

In [`src/mitigation/zne.h`](../../src/mitigation/zne.h), `MOONLAB_API` exports the core noise-extrapolation and quasi-probability aggregation routines:

- `zne_extrapolate` extrapolates expectation values across distinct positive noise scales back to the zero-noise limit.
- `zne_mitigate` evaluates a caller-supplied callback across noise scales and calls `zne_extrapolate`.
- `pec_one_norm_cost` computes the one-norm sampling overhead factor gamma for a quasi-probability decomposition.
- `pec_sample_index` draws an operation index proportional to quasi-probability magnitude and returns its sign.
- `pec_aggregate` combines sampled signs and noisy expectation measurements into an unbiased mitigated estimator.

| Symbol | Kind | Meaning | Header |
|---|---|---|---|
| `MOONLAB_MITIGATION_ZNE_H` | Macro | Header include guard | [`src/mitigation/zne.h`](../../src/mitigation/zne.h) |
| `zne_method_t` | Typedef enum | Estimator selector (`ZNE_LINEAR`, `ZNE_RICHARDSON`, `ZNE_EXPONENTIAL`) | [`src/mitigation/zne.h`](../../src/mitigation/zne.h) |
| `zne_expectation_fn` | Typedef callback | Callback returning expectation at scale lambda | [`src/mitigation/zne.h`](../../src/mitigation/zne.h) |
| `pec_quasi_prob_t` | Typedef struct | Non-owning array of signed quasi-probability coefficients | [`src/mitigation/zne.h`](../../src/mitigation/zne.h) |

```c
MOONLAB_API double zne_extrapolate(
    const double *scales, const double *expectations,
    size_t n, zne_method_t method, double *stderr_out);
MOONLAB_API double zne_mitigate(
    zne_expectation_fn fn, void *user, const double *scales,
    size_t n, zne_method_t method, double *stderr_out);
MOONLAB_API double pec_one_norm_cost(const pec_quasi_prob_t *qp);
MOONLAB_API double pec_sample_index(const pec_quasi_prob_t *qp, double uniform, size_t *index_out);
MOONLAB_API double pec_aggregate(const double *signs, const double *measurements,
                                 size_t n, double gamma, double *stderr_out);
```

### K1 Primitive Mitigation Surface

Guarded by `MOONLAB_PRIMITIVE_MITIGATION_H` in [`src/mitigation/primitive_mitigation.h`](../../src/mitigation/primitive_mitigation.h) and implemented in [`src/mitigation/primitive_mitigation.c`](../../src/mitigation/primitive_mitigation.c), these helpers lack `MOONLAB_API` in the current tree:

- `moonlab_pec_decompose_depolarizing_1q` computes the exact 4-Pauli inverse channel decomposition in `moonlab_pec_1q_qpd` for 1Q depolarizing noise.
- `moonlab_pec_decompose_depolarizing_2q` computes the exact 16-Pauli inverse channel coefficients and gamma overhead for 2Q depolarizing noise.
- `moonlab_pec_circuit_overhead` multiplies per-gate gamma values into total circuit sampling overhead.
- `moonlab_zne_richardson` performs exact Lagrange extrapolation at zero noise and reports the variance amplification factor.
- `moonlab_zne_exponential` fits an exponential decay model via log-linear OLS, falling back to `moonlab_zne_richardson` when values cross zero.
- `moonlab_pea_amplified_rate` computes the effective depolarizing probability matching a target noise amplification factor.
- `moonlab_tem_invert_depolarizing_spd` rescales non-identity terms on a qubit inside a `moonlab_pauli_sum` Heisenberg observable from [`src/core/pauli_sparse.h`](../../src/core/pauli_sparse.h).

```c
typedef struct moonlab_pec_1q_qpd {
    double eta[4];
    double probs[4];
    int signs[4];
    double gamma;
} moonlab_pec_1q_qpd_t;

int moonlab_pec_decompose_depolarizing_1q(double p, moonlab_pec_1q_qpd_t* out);
int moonlab_pec_decompose_depolarizing_2q(double p, double out_eta[16], double* out_gamma);
double moonlab_pec_circuit_overhead(const double* gate_gammas, size_t num_gates);
int moonlab_zne_richardson(const double* lambdas, const double* values, size_t n,
                           double* out_extrapolated, double* out_var_factor);
int moonlab_zne_exponential(const double* lambdas, const double* values, size_t n,
                            double* out_extrapolated);
double moonlab_pea_amplified_rate(double base_depol_p, double lambda);
int moonlab_tem_invert_depolarizing_spd(moonlab_pauli_sum_t* sum, size_t q, double p,
                                        double* out_amplification);
```

---

## MPI-Distributed State Partitioning and Gates

Enabled when Moonlab is built with MPI support, [`src/distributed/state_partition.h`](../../src/distributed/state_partition.h) (guarded by `STATE_PARTITION_H`) and [`src/distributed/distributed_gates.h`](../../src/distributed/distributed_gates.h) (guarded by `DISTRIBUTED_GATES_H`) export `MOONLAB_API` functions on top of [`src/distributed/mpi_bridge.h`](../../src/distributed/mpi_bridge.h). Unit tests reside in [`tests/unit/test_partitioned_state.c`](../../tests/unit/test_partitioned_state.c) and [`tests/unit/test_distributed_gates.c`](../../tests/unit/test_distributed_gates.c).

### State Partitioning API

In [`src/distributed/state_partition.h`](../../src/distributed/state_partition.h) and [`src/distributed/state_partition.c`](../../src/distributed/state_partition.c), high-order partition qubits distribute the 2^n state vector across MPI ranks, with optional per-rank CUDA GPU shard backing:

- `partition_state_create`, `partition_state_wrap`, `partition_state_create_gpu`, and `partition_state_free` manage distributed state lifecycle, with `partition_sync_to_host` and `partition_sync_from_host` synchronizing CUDA shards at MPI boundaries.
- `partition_init_zero`, `partition_init_uniform`, `partition_init_basis`, and `partition_copy` initialize and duplicate distributed state vectors.
- `partition_is_local`, `partition_global_to_local`, `partition_local_to_global`, `partition_get_owner`, `partition_get_amplitude`, `partition_set_amplitude`, and `partition_is_partition_qubit` map global basis indices to owning ranks and local offsets.
- `partition_plan_1q_exchange`, `partition_plan_2q_exchange`, `partition_free_exchange_desc`, `partition_execute_exchange`, `partition_fetch_remote`, and `partition_scatter_updates` handle inter-rank amplitude transfers.
- `partition_global_norm_sq`, `partition_normalize`, `partition_inner_product`, `partition_gather_to_root`, `partition_scatter_from_root`, `partition_print_info`, `partition_get_stats`, `partition_estimate_memory`, and `partition_error_string` provide collectives and diagnostics.

### Distributed Gate API

In [`src/distributed/distributed_gates.h`](../../src/distributed/distributed_gates.h) and [`src/distributed/distributed_gates.c`](../../src/distributed/distributed_gates.c), every gate classifies target qubits as local or partition qubits:

- `dist_gate_1q`, `dist_hadamard`, `dist_hadamard_all`, `dist_pauli_x`, `dist_pauli_y`, `dist_pauli_z`, `dist_rz`, `dist_rx`, `dist_ry`, `dist_phase`, `dist_s_gate`, and `dist_t_gate` apply single-qubit operations across local and partition qubits.
- `dist_gate_2q`, `dist_cnot`, `dist_cz`, `dist_cphase`, `dist_swap`, `dist_iswap`, and `dist_sqrt_swap` apply two-qubit gates; note the P0 defect in `dist_gate_2q` when the first qubit index exceeds the second qubit index on local pairs.
- `dist_toffoli`, `dist_fredkin`, `dist_mcz`, and `dist_mcx` implement three-qubit and multi-controlled operations across ranks.
- `dist_oracle_single`, `dist_oracle_multi`, `dist_grover_diffusion`, `dist_grover_iteration`, `dist_grover_search`, `dist_grover_optimal_iterations`, `dist_qft`, and `dist_iqft` implement distributed Grover search and Quantum Fourier Transform circuits.
- `dist_build_rx_matrix`, `dist_build_ry_matrix`, `dist_build_rz_matrix`, `dist_build_phase_matrix`, `dist_build_cphase_matrix`, and `dist_gate_error_string` construct gate matrices and format error codes.

| Symbol | Kind | Role | Header |
|---|---|---|---|
| `STATE_PARTITION_H` | Macro | Header include guard | [`src/distributed/state_partition.h`](../../src/distributed/state_partition.h) |
| `DISTRIBUTED_GATES_H` | Macro | Header include guard | [`src/distributed/distributed_gates.h`](../../src/distributed/distributed_gates.h) |
| `partitioned_state_t` | Typedef struct | Distributed state handle and rank buffers | [`src/distributed/state_partition.h`](../../src/distributed/state_partition.h) |
| `partition_config_t` | Typedef struct | Alignment and communication buffer configuration | [`src/distributed/state_partition.h`](../../src/distributed/state_partition.h) |
| `partition_error_t` | Typedef enum | Partitioning return codes (`PARTITION_SUCCESS` .. `-5`) | [`src/distributed/state_partition.h`](../../src/distributed/state_partition.h) |
| `exchange_descriptor_t` | Typedef struct | Planned rank-to-rank amplitude exchange descriptor | [`src/distributed/state_partition.h`](../../src/distributed/state_partition.h) |
| `dist_gate_error_t` | Typedef enum | Distributed gate return codes (`DIST_GATE_SUCCESS` .. `-5`) | [`src/distributed/distributed_gates.h`](../../src/distributed/distributed_gates.h) |
| `gate_matrix_2x2_t` | Typedef struct | Row-major 2x2 unitary gate matrix | [`src/distributed/distributed_gates.h`](../../src/distributed/distributed_gates.h) |
| `gate_matrix_4x4_t` | Typedef struct | Row-major 4x4 unitary gate matrix | [`src/distributed/distributed_gates.h`](../../src/distributed/distributed_gates.h) |
