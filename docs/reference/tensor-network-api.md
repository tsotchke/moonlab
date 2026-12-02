# Tensor Networks, Real-Space Topology, and Topological Anyons — API Reference

Moonlab provides both production-grade 1D tensor-network, topological anyon, and real-space Chern modules alongside v1.4.0 2D frontier prototypes across [`src/algorithms/tensor_network/tensor.h`](../../src/algorithms/tensor_network/tensor.h), [`src/algorithms/tensor_network/contraction.h`](../../src/algorithms/tensor_network/contraction.h), [`src/algorithms/tensor_network/svd_compress.h`](../../src/algorithms/tensor_network/svd_compress.h), [`src/algorithms/tensor_network/dmrg.h`](../../src/algorithms/tensor_network/dmrg.h), [`src/algorithms/tensor_network/lattice_2d.h`](../../src/algorithms/tensor_network/lattice_2d.h), [`src/algorithms/tensor_network/mpo_2d.h`](../../src/algorithms/tensor_network/mpo_2d.h), [`src/algorithms/tensor_network/skyrmion_braiding.h`](../../src/algorithms/tensor_network/skyrmion_braiding.h), [`src/algorithms/tensor_network/ca_mps.h`](../../src/algorithms/tensor_network/ca_mps.h), [`src/algorithms/tensor_network/ca_mps_var_d.h`](../../src/algorithms/tensor_network/ca_mps_var_d.h), [`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`](../../src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h), [`src/algorithms/tensor_network/ca_peps.h`](../../src/algorithms/tensor_network/ca_peps.h), [`src/algorithms/tensor_network/tn_frontier.h`](../../src/algorithms/tensor_network/tn_frontier.h), [`src/algorithms/topology_realspace/chern_fhs.h`](../../src/algorithms/topology_realspace/chern_fhs.h), [`src/algorithms/topology_realspace/chern_kpm.h`](../../src/algorithms/topology_realspace/chern_kpm.h), [`src/algorithms/topology_realspace/chern_marker.h`](../../src/algorithms/topology_realspace/chern_marker.h), [`src/algorithms/topology_realspace/mpo_kpm.h`](../../src/algorithms/topology_realspace/mpo_kpm.h), and [`src/algorithms/topological/topological.h`](../../src/algorithms/topological/topological.h). See [tdvp-api.md](tdvp-api.md) for the dedicated time-dependent variational principle reference and [qgt-api.md](qgt-api.md) for momentum-space quantum geometry.

## Engineering Tiers and Verified Limitations

Moonlab separates battle-tested Tier-1 tensor-network and topological implementations from Tier-2 prototype modules in [`src/algorithms/tensor_network/tn_frontier.c`](../../src/algorithms/tensor_network/tn_frontier.c) and [`src/algorithms/tensor_network/ca_peps.c`](../../src/algorithms/tensor_network/ca_peps.c).

| Module / Source | Engineering Tier | `MOONLAB_API` Export Status | Verified `33115942` Behavior and Caveats |
|---|---|---|---|
| `src/algorithms/tensor_network/tensor.c` | Tier 1 | Core functions exported; GPU/utility helpers untagged | Row-major SIMD-aligned complex tensors; WebGPU bridge uses `struct webgpu_compute_ctx`. |
| `src/algorithms/tensor_network/svd_compress.c` | Tier 1 | Core compress/canonicalize functions exported; analysis/stats untagged | Supports fixed, cutoff, error-bounded, and adaptive SVD truncation; `-DQSIM_FORCE_SVD_FALLBACK=ON` and `-DQSIM_FORCE_QR_FALLBACK=ON` switch LAPACK to Jacobi/Householder fallbacks. |
| `src/algorithms/tensor_network/contraction.c` | Tier 1 | Only `contract_tensors` and `contract_trace` tagged `MOONLAB_API` | Pairwise, chain, tree, and MPS-MPO contraction with naive, greedy, DP, and branch-and-bound ordering. |
| `src/algorithms/tensor_network/dmrg.c` | Tier 1 | Core MPO/DMRG entry points exported | **Caveats:** `mpo_skyrmion_create` constructs a 1D chain missing vertical 2D bonds (use `mpo_2d_create` in `src/algorithms/tensor_network/mpo_2d.c` instead); `effective_hamiltonian_apply_ws` uses scalar nested loops rather than BLAS `cblas_zgemm`. |
| `src/algorithms/tensor_network/tdvp.c` | Tier 1 | Core TDVP engine exported | **Caveats:** `tdvp_evolve_with_observables` permanently mutates `engine->config.dt` on partial final steps; internal `krylov_h1_apply` executes scalar nested loops without BLAS. See [tdvp-api.md](tdvp-api.md). |
| `src/algorithms/tensor_network/ca_mps.c` | Tier 1 | All public functions tagged `MOONLAB_API` | Clifford-assisted MPS via Aaronson-Gottesman tableau plus `tn_mps_state_t`, including var-D greedy Clifford search and stabilizer-subgroup warmstarts. |
| `src/algorithms/tensor_network/mpo_2d.c` | Tier 1 | Only `mpo_to_matrix` tagged `MOONLAB_API` | Genuine finite-automaton 2D MPO builder over snake-ordered lattices from `src/algorithms/tensor_network/lattice_2d.h`. |
| `src/algorithms/topological/topological.c` | Tier 1 | All public functions tagged `MOONLAB_API` | Pentagon/hexagon coherence verified to ~1e-15; Fibonacci/Ising/SU(2)_k anyons, exact Ising Clifford compilation, Solovay-Kitaev Fibonacci compilation, dense and Clifford-backed surface codes, and toric code. |
| `src/algorithms/topology_realspace/*.c` | Tier 1 | Tagged `MOONLAB_API` (except `chern_fhs_two_band` and low-level `mpo_kpm_*` helpers) | Momentum-space FHS, dense Bianco-Resta marker, matrix-free Chebyshev KPM, and MPO-level KPM. |
| `src/algorithms/tensor_network/tn_frontier.c` | **Tier 2 Prototype** | **NONE** (`tn_frontier.h` omits `MOONLAB_API`) | **P0 stack buffer overflow** in `moonlab_ipeps_ctmrg_expect` (`size_t ord[64]` overflows when `chi * D^2 > 64`, e.g. `D = 3, chi = 8`); `moonlab_ipeps_simple_update_tfim` uses a mean-field `0.05 * tanh` approximation capped at `D <= 4, chi <= 16`; `moonlab_mpdo_truncate_positive` truncates a single dense Kraus matrix rather than a tensor-train MPDO; `moonlab_tn_plan_contraction` lacks KaHyPar hypergraph partitioning and exact treewidth search. |
| `src/algorithms/tensor_network/ca_peps.c` | **Tier 2 Prototype** | Mostly exported; 4 gates (t_gate, t_dagger, phase, pauli_rotation) untagged | Implemented as a 1D row-major snake-ordered wrapper over `ca_mps` (`q = x + Lx * y`), not a genuine 4-bond 2D PEPS tensor with CTMRG contraction; reserves `CA_PEPS_ERR_NOT_IMPLEMENTED = -100` for unimplemented true-PEPS operations. |

---

## 1. Core Tensor Operations and GPU Synchronization (`src/algorithms/tensor_network/tensor.h`)

The header [`src/algorithms/tensor_network/tensor.h`](../../src/algorithms/tensor_network/tensor.h) defines complex row-major tensors up to rank 16 with 64-byte SIMD alignment (`TENSOR_ALIGNMENT`), BLAS/LAPACK matrix operations, and optional GPU buffer synchronization via `tensor_gpu_context_create`, `tensor_sync_to_gpu`, and `tensor_sync_to_cpu`. When compiled with WebGPU support, `tensor_gpu_get_webgpu` in [`src/algorithms/tensor_network/tensor.h`](../../src/algorithms/tensor_network/tensor.h) returns a pointer to the WebGPU device context struct defined in [`src/optimization/gpu/backends/gpu_webgpu.h`](../../src/optimization/gpu/backends/gpu_webgpu.h).

```c
#define TENSOR_MAX_RANK 16
#define TENSOR_ALIGNMENT 64
#define TENSOR_DEFAULT_BOND_DIM 64
#define TENSOR_MAX_BOND_DIM 4096

MOONLAB_API tensor_t *tensor_create(uint32_t rank, const uint32_t *dims);
MOONLAB_API void tensor_free(tensor_t *tensor);
MOONLAB_API tensor_t *tensor_matmul(const tensor_t *a, const tensor_t *b);
MOONLAB_API tensor_svd_result_t *tensor_svd(const tensor_t *mat, uint32_t max_rank, double cutoff);
MOONLAB_API tensor_svd_result_t *tensor_svd_truncate(const tensor_t *mat, double max_error);
MOONLAB_API tensor_t *tensor_contract(const tensor_t *a, const tensor_t *b,
                                      const uint32_t *axes_a, const uint32_t *axes_b,
                                      uint32_t num_contract);
MOONLAB_API tensor_t *tensor_einsum(const tensor_t *a, const tensor_t *b, const char *subscripts);

#if defined(HAS_WEBGPU) && HAS_WEBGPU
struct webgpu_compute_ctx *tensor_gpu_get_webgpu(tensor_gpu_context_t *ctx);
#endif
```

| Symbol | Kind | Header / Purpose |
|---|---|---|
| `TENSOR_H` | Macro | Include guard for `src/algorithms/tensor_network/tensor.h` |
| `TENSOR_MAX_RANK`, `TENSOR_ALIGNMENT`, `TENSOR_DEFAULT_BOND_DIM`, `TENSOR_MAX_BOND_DIM` | Macro | Shape, 64-byte alignment, and bond-dimension limits in `tensor.h` |
| `tensor_error_t` (`TENSOR_SUCCESS` .. `TENSOR_ERROR_GPU_SYNC_FAILED`) | Enum / Typedef | Error codes (-1 .. -13) returned by tensor operations |
| `tensor_t`, `tensor_svd_result_t`, `tensor_qr_result_t`, `tensor_axis_pair_t`, `tensor_slice_t`, `tensor_contraction_spec_t` | Struct Typedef | Core complex tensor, SVD/QR results, and contraction specifications |
| `webgpu_compute_ctx`, `metal_compute_ctx`, `tensor_gpu_context_t` | Struct Tag / Opaque Typedef | GPU context handles returned by `tensor_gpu_get_webgpu`, `tensor_gpu_get_metal`, and `tensor_gpu_context_create` |
| `tensor_create`, `tensor_create_with_data`, `tensor_create_view`, `tensor_create_scalar`, `tensor_create_vector`, `tensor_create_matrix`, `tensor_create_identity`, `tensor_copy`, `tensor_free` | Function | Tensor lifecycle constructors and destructor (`tensor_create`, `tensor_create_matrix`, `tensor_create_identity`, `tensor_free` carry `MOONLAB_API`) |
| `tensor_get`, `tensor_set`, `tensor_get_linear`, `tensor_set_linear`, `tensor_reshape`, `tensor_transpose`, `tensor_swapaxes`, `tensor_flatten`, `tensor_expand_dims`, `tensor_squeeze` | Function | Indexing and shape manipulation routines |
| `tensor_add`, `tensor_sub`, `tensor_scale`, `tensor_hadamard`, `tensor_conj`, `tensor_scale_inplace`, `tensor_add_inplace`, `tensor_norm_frobenius`, `tensor_inner`, `tensor_matmul`, `tensor_svd`, `tensor_qr`, `tensor_lq`, `tensor_contract`, `tensor_tensordot`, `tensor_einsum` | Function | Tensor arithmetic, decompositions, and contraction primitives |
| `tensor_gpu_context_create`, `tensor_gpu_context_destroy`, `tensor_gpu_available`, `tensor_gpu_get_context`, `tensor_gpu_backend_type`, `tensor_gpu_webgpu_available`, `tensor_gpu_get_webgpu`, `tensor_gpu_alloc`, `tensor_gpu_free`, `tensor_sync_to_gpu`, `tensor_sync_to_cpu`, `tensor_ensure_cpu`, `tensor_ensure_gpu`, `tensor_invalidate_cpu`, `tensor_invalidate_gpu` | Function | Explicit CPU/GPU coherence and WebGPU/Metal bridge hooks (untagged with `MOONLAB_API`) |

---

## 2. SVD Compression and Canonical Forms (`src/algorithms/tensor_network/svd_compress.h`)

The module [`src/algorithms/tensor_network/svd_compress.h`](../../src/algorithms/tensor_network/svd_compress.h) controls MPS bond growth via truncated SVD (`svd_compress`, `svd_compress_bond`, `svd_compress_split`) and left/right/mixed canonicalization (`svd_left_canonicalize`, `svd_right_canonicalize`, `svd_mixed_canonicalize`). Include guard `SVD_COMPRESS_H` and default thresholds `SVD_DEFAULT_MAX_BOND`, `SVD_DEFAULT_CUTOFF`, `SVD_DEFAULT_MAX_ERROR`, and `SVD_MIN_BOND` are defined in [`src/algorithms/tensor_network/svd_compress.h`](../../src/algorithms/tensor_network/svd_compress.h).

```c
#define SVD_DEFAULT_MAX_BOND 256
#define SVD_DEFAULT_CUTOFF 1e-12
#define SVD_DEFAULT_MAX_ERROR 1e-10
#define SVD_MIN_BOND 1

typedef enum {
    SVD_COMPRESS_SUCCESS = 0,
    SVD_COMPRESS_ERROR_NULL_PTR = -1,
    SVD_COMPRESS_ERROR_INVALID_DIMS = -2,
    SVD_COMPRESS_ERROR_ALLOC_FAILED = -3,
    SVD_COMPRESS_ERROR_SVD_FAILED = -4,
    SVD_COMPRESS_ERROR_INVALID_CONFIG = -5,
    SVD_COMPRESS_ERROR_NUMERICAL = -6
} svd_compress_error_t;

typedef enum {
    SVD_TRUNCATE_FIXED,
    SVD_TRUNCATE_CUTOFF,
    SVD_TRUNCATE_ERROR,
    SVD_TRUNCATE_ADAPTIVE
} svd_truncation_mode_t;

MOONLAB_API svd_compress_config_t svd_compress_config_default(void);
MOONLAB_API svd_compress_config_t svd_compress_config_fixed(uint32_t max_bond);
MOONLAB_API svd_compress_result_t *svd_compress(const tensor_t *tensor, const svd_compress_config_t *config);
MOONLAB_API svd_compress_result_t *svd_compress_bond(const tensor_t *left, const tensor_t *right,
                                                     const svd_compress_config_t *config, bool left_canonical);
MOONLAB_API void svd_compress_result_free(svd_compress_result_t *result);
MOONLAB_API svd_compress_result_t *svd_left_canonicalize(const tensor_t *tensor, uint32_t bond_axis,
                                                         const svd_compress_config_t *config);
MOONLAB_API svd_compress_result_t *svd_right_canonicalize(const tensor_t *tensor, uint32_t bond_axis,
                                                          const svd_compress_config_t *config);
```

| Symbol | Kind | Exported (`MOONLAB_API`) | Notes / Build Options |
|---|---|---|---|
| `SVD_COMPRESS_H` | Macro | N/A | Header guard for `src/algorithms/tensor_network/svd_compress.h` |
| `SVD_DEFAULT_MAX_BOND`, `SVD_DEFAULT_CUTOFF`, `SVD_DEFAULT_MAX_ERROR`, `SVD_MIN_BOND` | Macro | N/A | Defaults: 256, 1e-12, 1e-10, 1 |
| `SVD_COMPRESS_SUCCESS`, `SVD_COMPRESS_ERROR_NULL_PTR`, `SVD_COMPRESS_ERROR_INVALID_DIMS`, `SVD_COMPRESS_ERROR_ALLOC_FAILED`, `SVD_COMPRESS_ERROR_SVD_FAILED`, `SVD_COMPRESS_ERROR_INVALID_CONFIG`, `SVD_COMPRESS_ERROR_NUMERICAL` | Enum Constant | N/A | Members of `svd_compress_error_t` (0 and -1 .. -6) |
| `SVD_TRUNCATE_FIXED`, `SVD_TRUNCATE_CUTOFF`, `SVD_TRUNCATE_ERROR`, `SVD_TRUNCATE_ADAPTIVE` | Enum Constant | N/A | Members of `svd_truncation_mode_t` |
| `svd_compress_config_t`, `svd_compress_result_t`, `svd_compress_stats_t` | Struct Typedef | N/A | Truncation parameters, split result, and cumulative statistics |
| `svd_compress_config_default`, `svd_compress_config_fixed`, `svd_compress`, `svd_compress_bond`, `svd_compress_result_free`, `svd_left_canonicalize`, `svd_right_canonicalize` | Function | Yes | Primary public SVD compression and canonicalization API |
| `svd_compress_config_error_bounded`, `svd_compress_config_validate`, `svd_compress_split`, `svd_mixed_canonicalize`, `svd_optimal_rank`, `svd_entanglement_entropy`, `svd_schmidt_coefficients`, `svd_bond_for_fidelity`, `svd_compress_stats_init`, `svd_compress_stats_update`, `svd_compress_stats_reset`, `svd_compress_stats_print`, `svd_compress_error_string`, `svd_absorb_singular_values`, `svd_normalize_singular_values` | Function | No | Internal/untagged helpers; `-DQSIM_FORCE_SVD_FALLBACK=ON` and `-DQSIM_FORCE_QR_FALLBACK=ON` enable scalar fallback kernels |

---

## 3. Contraction Networks and Cost Planning (`src/algorithms/tensor_network/contraction.h`)

The header [`src/algorithms/tensor_network/contraction.h`](../../src/algorithms/tensor_network/contraction.h) (guarded by `CONTRACTION_H`) implements multi-tensor contraction graphs up to `CONTRACT_MAX_TENSORS` tensors and `CONTRACT_MAX_EDGES` edges with a default `CONTRACT_DEFAULT_MEM_LIMIT` of 4 GiB. Callers configure ordering via `contract_config_default`, `contract_config_memory_limited`, and `contract_config_compressed`, build networks with `contract_network_create`, `contract_network_add_tensor`, `contract_network_add_edge`, `contract_network_set_output`, and `contract_network_validate`, plan orders with `contract_find_order`, and execute via `contract_execute` or `contract_execute_plan` in [`src/algorithms/tensor_network/contraction.h`](../../src/algorithms/tensor_network/contraction.h).

```c
#define CONTRACT_MAX_TENSORS 64
#define CONTRACT_MAX_EDGES 256
#define CONTRACT_DEFAULT_MEM_LIMIT (1ULL << 32)

typedef enum {
    CONTRACT_SUCCESS = 0,
    CONTRACT_ERROR_NULL_PTR = -1,
    CONTRACT_ERROR_INVALID_NETWORK = -2,
    CONTRACT_ERROR_DIM_MISMATCH = -3,
    CONTRACT_ERROR_ALLOC_FAILED = -4,
    CONTRACT_ERROR_ORDER_FAILED = -5,
    CONTRACT_ERROR_CONTRACTION_FAILED = -6,
    CONTRACT_ERROR_MEMORY_LIMIT = -7,
    CONTRACT_ERROR_INVALID_CONFIG = -8
} contract_error_t;

typedef enum {
    CONTRACT_ORDER_NAIVE,
    CONTRACT_ORDER_GREEDY,
    CONTRACT_ORDER_GREEDY_MEMORY,
    CONTRACT_ORDER_DYNAMIC,
    CONTRACT_ORDER_BRANCH_BOUND
} contract_order_strategy_t;

MOONLAB_API tensor_t *contract_tensors(const tensor_t *a, const tensor_t *b,
                                       const uint32_t *axes_a, const uint32_t *axes_b,
                                       uint32_t num_contract);
MOONLAB_API tensor_t *contract_trace(const tensor_t *tensor, uint32_t axis1, uint32_t axis2);
```

| Symbol | Kind | Exported (`MOONLAB_API`) | Description |
|---|---|---|---|
| `CONTRACTION_H` | Macro | N/A | Include guard for `src/algorithms/tensor_network/contraction.h` |
| `CONTRACT_MAX_TENSORS`, `CONTRACT_MAX_EDGES`, `CONTRACT_DEFAULT_MEM_LIMIT` | Macro | N/A | Graph caps (64 tensors, 256 edges) and 4 GiB memory limit |
| `CONTRACT_SUCCESS`, `CONTRACT_ERROR_NULL_PTR`, `CONTRACT_ERROR_INVALID_NETWORK`, `CONTRACT_ERROR_DIM_MISMATCH`, `CONTRACT_ERROR_ALLOC_FAILED`, `CONTRACT_ERROR_ORDER_FAILED`, `CONTRACT_ERROR_CONTRACTION_FAILED`, `CONTRACT_ERROR_MEMORY_LIMIT`, `CONTRACT_ERROR_INVALID_CONFIG` | Enum Constant | N/A | Members of `contract_error_t` (0 and -1 .. -8) |
| `CONTRACT_ORDER_NAIVE`, `CONTRACT_ORDER_GREEDY`, `CONTRACT_ORDER_GREEDY_MEMORY`, `CONTRACT_ORDER_DYNAMIC`, `CONTRACT_ORDER_BRANCH_BOUND` | Enum Constant | N/A | Members of `contract_order_strategy_t` |
| `contract_edge_t`, `contract_network_t`, `contract_step_t`, `contract_plan_t`, `contract_config_t`, `contract_stats_t` | Struct Typedef | N/A | Contraction graph, plan, configuration, and execution statistics |
| `contract_tensors`, `contract_trace` | Function | Yes | Pairwise tensor contraction and axis trace |
| `contract_config_default`, `contract_config_memory_limited`, `contract_config_compressed` | Function | No | Configuration builders |
| `contract_network_create`, `contract_network_add_tensor`, `contract_network_add_edge`, `contract_network_set_output`, `contract_network_validate`, `contract_network_free` | Function | No | Network graph construction, validation, and teardown |
| `contract_find_order`, `contract_plan_estimate_cost`, `contract_plan_free`, `contract_plan_print` | Function | No | Ordering planner and plan diagnostics |
| `contract_execute`, `contract_execute_plan`, `contract_tensors_compressed`, `contract_chain`, `contract_tree`, `contract_mps_mpo` | Function | No | Execution engines for general, compressed, chain, tree, and MPS-MPO networks |
| `contract_estimate_flops`, `contract_estimate_memory`, `contract_error_string`, `contract_stats_init`, `contract_stats_print` | Function | No | Cost estimators, error strings, and stats helpers |

---

## 4. DMRG, MPS State, 2D Lattice/MPO, and Skyrmion Braiding

### 4.1 1D MPS State and Two-Site DMRG (`src/algorithms/tensor_network/tn_state.h`, `src/algorithms/tensor_network/dmrg.h`)

The MPS representation in [`src/algorithms/tensor_network/tn_state.h`](../../src/algorithms/tensor_network/tn_state.h) uses MSB-first qubit ordering (`tn_mps_create_basis`, `tn_mps_amplitude`, `tn_mps_to_statevector`) in contrast to Moonlab's LSB-first dense state-vector and CA-MPS APIs. Two-site DMRG in [`src/algorithms/tensor_network/dmrg.h`](../../src/algorithms/tensor_network/dmrg.h) (guarded by `DMRG_H`) provides Lanczos local optimization (`effective_hamiltonian_apply`, `effective_hamiltonian_apply_ws`, `lanczos_ground_state`), TFIM/Heisenberg/Kitaev/skyrmion MPO factories (`mpo_tfim_create`, `mpo_heisenberg_create`, `mpo_kitaev_create`, `mpo_skyrmion_create`, `mpo_2d_heisenberg_dmi_create`), and full ground-state sweeps (`dmrg_ground_state`, `dmrg_tfim_ground_state`, `dmrg_compute_energy`, `dmrg_energy_variance`).

> **Tier-1 Performance and 2D-Bond Caveats (commit 33115942):** In [`src/algorithms/tensor_network/dmrg.c`](../../src/algorithms/tensor_network/dmrg.c), `mpo_skyrmion_create` constructs only a 1D chain and omits vertical 2D bonds (use `mpo_2d_create` in [`src/algorithms/tensor_network/mpo_2d.c`](../../src/algorithms/tensor_network/mpo_2d.c) for true 2D snake-ordered Hamiltonians). Additionally, `effective_hamiltonian_apply_ws` in [`src/algorithms/tensor_network/dmrg.c`](../../src/algorithms/tensor_network/dmrg.c) and the internal single-site Krylov loop in [`src/algorithms/tensor_network/tdvp.c`](../../src/algorithms/tensor_network/tdvp.c) execute scalar nested loops without BLAS, and `tdvp_evolve_with_observables` in [`src/algorithms/tensor_network/tdvp.c`](../../src/algorithms/tensor_network/tdvp.c) mutates the stored step size in the engine configuration.

| Symbol | Kind | Header | Notes |
|---|---|---|---|
| `DMRG_H` | Macro | `src/algorithms/tensor_network/dmrg.h` | Include guard |
| `DMRG_SWEEP_LEFT_TO_RIGHT`, `DMRG_SWEEP_RIGHT_TO_LEFT` | Enum Constant | `src/algorithms/tensor_network/dmrg.h` | Members of `dmrg_sweep_direction_t` |
| `dmrg_config_t`, `dmrg_result_t`, `mpo_tensor_t`, `mpo_t`, `lanczos_result_t`, `effective_hamiltonian_t`, `effective_hamiltonian_workspace_t`, `dmrg_environments_t` | Struct Typedef | `src/algorithms/tensor_network/dmrg.h` | DMRG configuration, MPO container, Lanczos workspace, and sweep environments |
| `dmrg_config_default`, `dmrg_result_free`, `mpo_tfim_create`, `mpo_heisenberg_create`, `mpo_skyrmion_create`, `mpo_2d_heisenberg_dmi_create`, `mpo_free`, `effective_hamiltonian_workspace_init`, `effective_hamiltonian_workspace_free`, `effective_hamiltonian_apply`, `effective_hamiltonian_apply_ws`, `dmrg_ground_state`, `dmrg_init_random_mps`, `dmrg_tfim_ground_state`, `dmrg_compute_energy`, `dmrg_energy_variance` | Function (`MOONLAB_API`) | `src/algorithms/tensor_network/dmrg.h` | Exported DMRG and MPO entry points (`mpo_skyrmion_create` omits vertical 2D bonds in `33115942`) |
| `mpo_kitaev_create`, `lanczos_result_free`, `lanczos_ground_state`, `dmrg_environments_create`, `dmrg_environments_free`, `dmrg_init_right_environments`, `dmrg_init_left_environments`, `dmrg_update_left_environment`, `dmrg_update_right_environment`, `dmrg_sweep`, `dmrg_optimize_two_site` | Function (untagged) | `src/algorithms/tensor_network/dmrg.h` | Internal/untagged DMRG sweep and Lanczos helpers |

### 4.2 2D Snake-Ordered Lattices, Finite-Automaton 2D MPOs, and Skyrmion Braiding

The geometry header [`src/algorithms/tensor_network/lattice_2d.h`](../../src/algorithms/tensor_network/lattice_2d.h) maps square, triangular, honeycomb, and kagome lattices to 1D MPS chains via `coord_to_snake`, `snake_to_coord`, `coord_to_grid`, `grid_to_coord`, and `lattice_coordination`. Finite-automaton 2D MPO construction in [`src/algorithms/tensor_network/mpo_2d.h`](../../src/algorithms/tensor_network/mpo_2d.h) (guarded by `MPO_2D_H`) enumerates bonds with `bond_list_create`, `bond_list_free`, and `bond_list_print`, computes Dzyaloshinskii-Moriya interactions via `compute_dmi_direction` and `dmi_to_coefficients`, and builds exact 2D Hamiltonians with `mpo_2d_create` and `mpo_from_bond_list`. Skyrmion tracking and braiding protocols live in [`src/algorithms/tensor_network/skyrmion_braiding.h`](../../src/algorithms/tensor_network/skyrmion_braiding.h) (guarded by `SKYRMION_BRAIDING_H`).

```c
MOONLAB_API lattice_2d_t *lattice_2d_create(uint32_t Lx, uint32_t Ly,
                                            lattice_type_t type,
                                            boundary_condition_t bc);
MOONLAB_API void lattice_2d_free(lattice_2d_t *lat);
MOONLAB_API tensor_t *mpo_to_matrix(const mpo_t *mpo);
MOONLAB_API braid_path_t *braid_path_circular(double center_x, double center_y,
                                              double radius, braid_type_t type,
                                              uint32_t num_segments, double velocity);
MOONLAB_API void braid_path_free(braid_path_t *path);
```

| Header | Symbols (`#define`, Enum Constants, Structs, Functions) |
|---|---|
| `src/algorithms/tensor_network/lattice_2d.h` | `LATTICE_2D_H`, `LATTICE_SQUARE`, `LATTICE_TRIANGULAR`, `LATTICE_HONEYCOMB`, `LATTICE_KAGOME`, `BC_OPEN`, `BC_PERIODIC_X`, `BC_PERIODIC_Y`, `BC_PERIODIC_XY`, `coord_2d_t`, `bond_vector_t`, `neighbor_t`, `lattice_2d_t`, `lattice_2d_create`, `lattice_2d_free`, `coord_to_snake`, `snake_to_coord`, `coord_to_grid`, `grid_to_coord`, `lattice_coordination`, `lattice_2d_get_neighbors`, `lattice_2d_neighbor_at`, `lattice_2d_are_neighbors`, `lattice_2d_bond_vector`, `lattice_2d_distance`, `lattice_2d_real_coords`, `lattice_2d_print_info`, `lattice_2d_print_snake`, `compute_plaquette_charge`, `lattice_2d_get_plaquettes`, `skyrmion_init_classical` |
| `src/algorithms/tensor_network/mpo_2d.h` | `MPO_2D_H`, `INTERACT_XX`, `INTERACT_YY`, `INTERACT_ZZ`, `INTERACT_XY`, `INTERACT_YX`, `INTERACT_XZ`, `INTERACT_ZX`, `INTERACT_YZ`, `INTERACT_ZY`, `NUM_INTERACT_TYPES`, `DMI_BULK`, `DMI_INTERFACIAL`, `DMI_NEEL`, `DMI_BLOCH`, `hamiltonian_params_t`, `hamiltonian_params_skyrmion_default`, `bond_interaction_t`, `bond_list_t`, `mpo_automaton_t`, `bond_list_create`, `bond_list_free`, `bond_list_print`, `mpo_2d_create`, `mpo_from_bond_list`, `mpo_2d_estimate_bond_dim`, `compute_dmi_direction`, `dmi_to_coefficients`, `mpo_verify`, `mpo_print_info`, `mpo_to_matrix` |
| `src/algorithms/tensor_network/skyrmion_braiding.h` | `SKYRMION_BRAIDING_H`, `skyrmion_t`, `braid_type_t` (`BRAID_CLOCKWISE`, `BRAID_COUNTERCLOCKWISE`, `BRAID_FIGURE_EIGHT`, `BRAID_HALF_EXCHANGE`), `waypoint_t`, `braid_path_t`, `braid_config_t`, `braid_config_default`, `braid_result_t`, `topo_gate_type_t` (`TOPO_GATE_IDENTITY` .. `TOPO_GATE_HADAMARD`), `topo_qubit_t`, `skyrmion_track`, `skyrmion_track_multiple`, `braid_path_circular`, `braid_path_exchange`, `braid_path_free`, `braid_result_free`, `skyrmion_braid`, `skyrmion_double_braid`, `topo_qubit_create`, `topo_qubit_free`, `topo_gate_apply`, `topo_qubit_measure_z`, `topo_qubit_fidelity`, `extract_geometric_phase`, `compute_berry_phase` |

---

## 5. Clifford-Assisted MPS and PEPS (`src/algorithms/tensor_network/ca_mps.h`, `src/algorithms/tensor_network/ca_mps_var_d.h`, `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`, `src/algorithms/tensor_network/ca_peps.h`)

The Clifford-assisted MPS engine in [`src/algorithms/tensor_network/ca_mps.h`](../../src/algorithms/tensor_network/ca_mps.h) (guarded by `MOONLAB_CA_MPS_H`) decomposes a state into a Clifford tableau times a low-entanglement MPS factor, updating Clifford gates in linear bit-vector time via `moonlab_ca_mps_h` and `moonlab_ca_mps_cnot` while pushing non-Clifford rotations into the MPS via `moonlab_ca_mps_pauli_rotation`. Variational-D optimization in [`src/algorithms/tensor_network/ca_mps_var_d.h`](../../src/algorithms/tensor_network/ca_mps_var_d.h) (guarded by `MOONLAB_CA_MPS_VAR_D_H`) alternates greedy Clifford minimization (`moonlab_ca_mps_optimize_var_d_clifford_only`) with imaginary-time updates (`moonlab_ca_mps_optimize_var_d_alternating`), and [`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`](../../src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h) (guarded by `MOONLAB_CA_MPS_VAR_D_STAB_WARMSTART_H`) projects onto commuting stabilizer subgroups via `moonlab_ca_mps_apply_stab_subgroup_warmstart`.

> **Tier-2 Prototype Notice (`src/algorithms/tensor_network/ca_peps.h`, `src/algorithms/tensor_network/ca_peps.c`):** Guarded by `MOONLAB_CA_PEPS_H`, the CA-PEPS surface (`moonlab_ca_peps_create`, `moonlab_ca_peps_var_d_run`) is currently a 1D row-major snake-ordered wrapper over `moonlab_ca_mps_create` rather than a genuine 4-bond 2D PEPS with CTMRG contraction, and four gate declarations (moonlab_ca_peps_t_gate, `moonlab_ca_peps_t_dagger`, moonlab_ca_peps_phase, `moonlab_ca_peps_pauli_rotation`) omit `MOONLAB_API` in [`src/algorithms/tensor_network/ca_peps.h`](../../src/algorithms/tensor_network/ca_peps.h).

```c
MOONLAB_API moonlab_ca_mps_t* moonlab_ca_mps_create(uint32_t num_qubits, uint32_t max_bond_dim);
MOONLAB_API ca_mps_error_t moonlab_ca_mps_expect_pauli_sum(const moonlab_ca_mps_t* s,
                                                            const uint8_t* paulis,
                                                            const double _Complex* coeffs,
                                                            uint32_t num_terms,
                                                            double _Complex* out_expval);
MOONLAB_API ca_mps_error_t moonlab_ca_mps_sample_z(const moonlab_ca_mps_t* s,
                                                   uint32_t num_samples,
                                                   const double* random_values,
                                                   uint8_t* out_bits);
MOONLAB_API ca_mps_error_t moonlab_ca_mps_optimize_var_d_alternating(
    moonlab_ca_mps_t* state, const uint8_t* paulis, const double* coeffs,
    uint32_t num_terms, const ca_mps_var_d_alt_config_t* config,
    ca_mps_var_d_alt_result_t* result);
MOONLAB_API ca_mps_error_t moonlab_ca_mps_apply_stab_subgroup_warmstart(
    moonlab_ca_mps_t* state, const uint8_t* paulis, uint32_t num_gens);
```

| Header | Symbols (`#define`, Enum Constants, Structs, Functions) |
|---|---|
| `src/algorithms/tensor_network/ca_mps.h` | `MOONLAB_CA_MPS_H`, `moonlab_ca_mps_t`, `ca_mps_error_t` (`CA_MPS_SUCCESS`, `CA_MPS_ERR_INVALID`, `CA_MPS_ERR_QUBIT`, `CA_MPS_ERR_OOM`, `CA_MPS_ERR_BACKEND`), `moonlab_ca_mps_create`, `moonlab_ca_mps_free`, `moonlab_ca_mps_clone`, `moonlab_ca_mps_num_qubits`, `moonlab_ca_mps_max_bond_dim`, `moonlab_ca_mps_current_bond_dim`, `moonlab_ca_mps_max_half_cut_entropy`, `moonlab_ca_mps_h`, `moonlab_ca_mps_s`, `moonlab_ca_mps_sdag`, `moonlab_ca_mps_x`, `moonlab_ca_mps_y`, `moonlab_ca_mps_z`, `moonlab_ca_mps_cnot`, `moonlab_ca_mps_cz`, `moonlab_ca_mps_swap`, `moonlab_ca_mps_rx`, `moonlab_ca_mps_ry`, `moonlab_ca_mps_rz`, `moonlab_ca_mps_t_gate`, `moonlab_ca_mps_t_dagger`, `moonlab_ca_mps_phase`, `moonlab_ca_mps_crz`, `moonlab_ca_mps_crx`, `moonlab_ca_mps_cry`, `moonlab_ca_mps_u3`, `moonlab_ca_mps_toffoli`, `moonlab_ca_mps_fredkin`, `moonlab_ca_mps_pauli_rotation`, `moonlab_ca_mps_imag_pauli_rotation`, `moonlab_ca_mps_normalize`, `moonlab_ca_mps_norm`, `moonlab_ca_mps_expect_pauli`, `moonlab_ca_mps_expect_pauli_sum`, `moonlab_ca_mps_conjugate_pauli`, `moonlab_ca_mps_prob_z`, `moonlab_ca_mps_sample_z` |
| `src/algorithms/tensor_network/ca_mps_var_d.h` | `MOONLAB_CA_MPS_VAR_D_H`, `ca_mps_var_d_config_t`, `ca_mps_var_d_config_default`, `ca_mps_var_d_result_t`, `moonlab_ca_mps_optimize_var_d_clifford_only`, `ca_mps_warmstart_t` (`CA_MPS_WARMSTART_IDENTITY`, `CA_MPS_WARMSTART_H_ALL`, `CA_MPS_WARMSTART_DUAL_TFIM`, `CA_MPS_WARMSTART_FERRO_TFIM`, `CA_MPS_WARMSTART_STABILIZER_SUBGROUP`), `ca_mps_var_d_alt_config_t`, `ca_mps_var_d_alt_config_default`, `ca_mps_var_d_alt_result_t`, `moonlab_ca_mps_optimize_var_d_alternating` |
| `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h` | `MOONLAB_CA_MPS_VAR_D_STAB_WARMSTART_H`, `moonlab_ca_mps_apply_stab_subgroup_warmstart` |
| `src/algorithms/tensor_network/ca_peps.h` | `MOONLAB_CA_PEPS_H`, `ca_peps_error_t` (`CA_PEPS_SUCCESS`, `CA_PEPS_ERR_INVALID`, `CA_PEPS_ERR_QUBIT`, `CA_PEPS_ERR_OOM`, `CA_PEPS_ERR_BACKEND`, `CA_PEPS_ERR_NOT_IMPLEMENTED`), `moonlab_ca_peps_t`, `moonlab_ca_peps_create`, `moonlab_ca_peps_free`, `moonlab_ca_peps_clone`, `moonlab_ca_peps_lx`, `moonlab_ca_peps_ly`, `moonlab_ca_peps_num_qubits`, `moonlab_ca_peps_max_bond_dim`, `moonlab_ca_peps_current_bond_dim`, `moonlab_ca_peps_max_half_cut_entropy`, `moonlab_ca_peps_h`, `moonlab_ca_peps_s`, `moonlab_ca_peps_sdag`, `moonlab_ca_peps_x`, `moonlab_ca_peps_y`, `moonlab_ca_peps_z`, `moonlab_ca_peps_cnot`, `moonlab_ca_peps_cz`, `moonlab_ca_peps_rx`, `moonlab_ca_peps_ry`, `moonlab_ca_peps_rz`, `moonlab_ca_peps_t_gate`, `moonlab_ca_peps_t_dagger`, `moonlab_ca_peps_phase`, `moonlab_ca_peps_pauli_rotation`, `moonlab_ca_peps_imag_pauli_rotation`, `moonlab_ca_peps_normalize`, `moonlab_ca_peps_norm`, `moonlab_ca_peps_expect_pauli`, `moonlab_ca_peps_expect_pauli_sum`, `moonlab_ca_peps_prob_z`, `moonlab_ca_peps_var_d_run` |

---

## 6. Tensor-Network Frontier Prototypes — Tier 2 (`src/algorithms/tensor_network/tn_frontier.h`)

The header [`src/algorithms/tensor_network/tn_frontier.h`](../../src/algorithms/tensor_network/tn_frontier.h) (guarded by `MOONLAB_TN_FRONTIER_H`, bounded by `MOONLAB_TN_MAX_TENSORS`, `MOONLAB_TN_MAX_INDICES`, and `MOONLAB_TN_MAX_RANK`) collects four v1.4.0 Tier-2 prototype primitives with **no `MOONLAB_API` export annotations** in [`src/algorithms/tensor_network/tn_frontier.h`](../../src/algorithms/tensor_network/tn_frontier.h).

> **CRITICAL Tier-2 Limitations in [`src/algorithms/tensor_network/tn_frontier.c`](../../src/algorithms/tensor_network/tn_frontier.c) (commit 33115942):**
> - In [`src/algorithms/tensor_network/tn_frontier.c`](../../src/algorithms/tensor_network/tn_frontier.c), `moonlab_ipeps_ctmrg_expect` allocates a fixed 64-element stack array (ord) and indexes it up to chi * D^2, causing a **stack buffer overflow** whenever chi * D^2 exceeds 64 (for example, D = 3 and chi = 8).
> - `moonlab_ipeps_simple_update_tfim` in [`src/algorithms/tensor_network/tn_frontier.c`](../../src/algorithms/tensor_network/tn_frontier.c) uses a mean-field 0.05 * tanh approximation capped at D <= 4 and chi <= 16 rather than full 2-site imaginary-time Simple Update.
> - `moonlab_mpdo_truncate_positive` in [`src/algorithms/tensor_network/tn_frontier.c`](../../src/algorithms/tensor_network/tn_frontier.c) truncates a single dense Kraus factor matrix via spectral clamping rather than a multi-site tensor-train MPDO.
> - `moonlab_tn_plan_contraction` in [`src/algorithms/tensor_network/tn_frontier.c`](../../src/algorithms/tensor_network/tn_frontier.c) uses randomized greedy contraction with index slicing and lacks KaHyPar hypergraph partitioning or exact treewidth optimization.
> - Only `moonlab_qtci_build`, `moonlab_qtci_free`, `moonlab_qtci_eval_index`, and `moonlab_qtci_integrate` in [`src/algorithms/tensor_network/tn_frontier.c`](../../src/algorithms/tensor_network/tn_frontier.c) implement a self-contained 1D PRRLU Quantics Tensor Cross Interpolation kernel.

```c
#define MOONLAB_TN_MAX_TENSORS  256u
#define MOONLAB_TN_MAX_INDICES  512u
#define MOONLAB_TN_MAX_RANK     16u

int moonlab_tn_plan_contraction(const moonlab_tn_hypergraph_t* hg,
                                size_t memory_limit_bytes,
                                uint64_t seed,
                                moonlab_tn_plan_t* out_plan);
void moonlab_tn_plan_free(moonlab_tn_plan_t* plan);

int moonlab_mpdo_truncate_positive(size_t dim, size_t kraus_rank,
                                   const double _Complex* M_in,
                                   size_t target_rank,
                                   double _Complex* rho_out,
                                   moonlab_mpdo_trunc_result_t* out_info);

moonlab_ipeps_t* moonlab_ipeps_create(size_t D, size_t chi);
void moonlab_ipeps_free(moonlab_ipeps_t* p);
void moonlab_ipeps_set_product(moonlab_ipeps_t* p, double theta);
int moonlab_ipeps_simple_update_tfim(moonlab_ipeps_t* p, double J, double h,
                                     double tau, size_t steps);
int moonlab_ipeps_ctmrg_expect(moonlab_ipeps_t* p, double J, double h,
                               size_t ctmrg_iters,
                               double* out_mag_z, double* out_mag_x,
                               double* out_energy_per_site);

moonlab_qtci_t* moonlab_qtci_build(moonlab_qtci_fn_t fn, void* ctx,
                                   double x_min, double x_max,
                                   size_t num_bits, size_t max_bond_dim,
                                   double tol);
void moonlab_qtci_free(moonlab_qtci_t* q);
double moonlab_qtci_eval_index(const moonlab_qtci_t* q, uint64_t idx);
double moonlab_qtci_integrate(const moonlab_qtci_t* q);
```

| Symbol | Kind | Exported (`MOONLAB_API`) | Notes |
|---|---|---|---|
| `MOONLAB_TN_FRONTIER_H` | Macro | N/A | Include guard for `src/algorithms/tensor_network/tn_frontier.h` |
| `MOONLAB_TN_MAX_TENSORS`, `MOONLAB_TN_MAX_INDICES`, `MOONLAB_TN_MAX_RANK` | Macro | N/A | Hypergraph limits (256 tensors, 512 indices, rank 16) |
| `moonlab_tn_hypergraph_t`, `moonlab_tn_pair_t`, `moonlab_tn_plan_t`, `moonlab_mpdo_trunc_result_t`, `moonlab_ipeps_t`, `moonlab_qtci_t`, `moonlab_qtci_fn_t` | Struct / Callback Typedef | N/A | All tagged structs (`moonlab_tn_hypergraph`, `moonlab_tn_pair`, `moonlab_tn_plan`, `moonlab_mpdo_trunc_result`, `moonlab_ipeps`, `moonlab_qtci`) |
| `moonlab_tn_plan_contraction`, `moonlab_tn_plan_free` | Function | No | Greedy planner + index slicing (no KaHyPar/treewidth) |
| `moonlab_mpdo_truncate_positive` | Function | No | Single dense Kraus-factor PSD truncation |
| `moonlab_ipeps_create`, `moonlab_ipeps_free`, `moonlab_ipeps_set_product`, `moonlab_ipeps_simple_update_tfim`, `moonlab_ipeps_ctmrg_expect` | Function | No | **Tier-2 P0 defect:** `ord[64]` stack overflow when `chi * D^2 > 64`; `0.05 * tanh` Simple Update (`D <= 4, chi <= 16`) |
| `moonlab_qtci_build`, `moonlab_qtci_free`, `moonlab_qtci_eval_index`, `moonlab_qtci_integrate` | Function | No | 1D PRRLU adaptive Quantics Tensor Cross Interpolation and O(N chi^2) quadrature |

---

## 7. Real-Space Topology and MPO-KPM (src/algorithms/topology_realspace/)

Real-space topological invariants complement the momentum-space QGT module in [qgt-api.md](qgt-api.md) across four Tier-1 headers: [`src/algorithms/topology_realspace/chern_fhs.h`](../../src/algorithms/topology_realspace/chern_fhs.h) (`MOONLAB_CHERN_FHS_H`), [`src/algorithms/topology_realspace/chern_marker.h`](../../src/algorithms/topology_realspace/chern_marker.h) (`MOONLAB_CHERN_MARKER_H`), [`src/algorithms/topology_realspace/chern_kpm.h`](../../src/algorithms/topology_realspace/chern_kpm.h) (`MOONLAB_CHERN_KPM_H`), and [`src/algorithms/topology_realspace/mpo_kpm.h`](../../src/algorithms/topology_realspace/mpo_kpm.h) (`MOONLAB_MPO_KPM_H`).

```c
MOONLAB_API int chern_fhs_qwz(size_t N, double m, int* out_chern, double* out_chern_real);
MOONLAB_API chern_system_t* chern_qwz_create(size_t L, double m);
MOONLAB_API int chern_build_projector(chern_system_t* sys);
MOONLAB_API double chern_local_marker(const chern_system_t* sys, size_t rx, size_t ry);
MOONLAB_API chern_kpm_system_t* chern_kpm_create(size_t L, double m, size_t n_cheby);
MOONLAB_API double chern_kpm_local_marker(const chern_kpm_system_t* sys, size_t rx, size_t ry);
MOONLAB_API tn_mpo_t* mpo_kpm_sign_mpo(const tn_mpo_t* H, const mpo_kpm_params_t* params);
MOONLAB_API tn_mpo_t* mpo_kpm_projector_mpo(const tn_mpo_t* H, const mpo_kpm_params_t* params);
```

| Header | Guard Macro | Exported (`MOONLAB_API`) Symbols | Untagged Symbols |
|---|---|---|---|
| `src/algorithms/topology_realspace/chern_fhs.h` | `MOONLAB_CHERN_FHS_H` | `chern_fhs_qwz` | `chern_fhs_two_band`, `chern_fhs_bloch_t`, `chern_fhs_complex_t` |
| `src/algorithms/topology_realspace/chern_marker.h` | `MOONLAB_CHERN_MARKER_H` | `chern_qwz_create`, `chern_system_free`, `chern_build_projector`, `chern_local_marker`, `chern_bulk_sum` | `chern_system_t`, `cm_complex_t` |
| `src/algorithms/topology_realspace/chern_kpm.h` | `MOONLAB_CHERN_KPM_H` | `chern_kpm_create`, `chern_kpm_free`, `chern_kpm_local_marker`, `chern_kpm_bulk_sum`, `chern_kpm_bulk_map`, `chern_kpm_set_modulation`, `chern_kpm_cn_modulation` | `chern_kpm_system_t` |
| `src/algorithms/topology_realspace/mpo_kpm.h` | `MOONLAB_MPO_KPM_H` | `mpo_kpm_params_default`, `mpo_kpm_jackson_weights`, `mpo_kpm_sign_coefficients`, `mpo_kpm_mpo_to_tn_mpo`, `mpo_kpm_mps_combine`, `mpo_kpm_chebyshev_moments`, `mpo_kpm_sign_matrix_element`, `mpo_kpm_projector_matrix_element`, `mpo_kpm_apply_sign`, `mpo_kpm_apply_projector`, `mpo_kpm_diagonal_sum_mpo`, `mpo_kpm_apply_mpo`, `mpo_kpm_sign_mpo`, `mpo_kpm_projector_mpo`, `mpo_kpm_mpo_from_dense` | `mpo_kpm_params_t`, `mpo_kpm_identity_mpo`, `mpo_kpm_mpo_multiply`, `mpo_kpm_mpo_combine` |

---

## 8. Topological Anyons, Fusion Trees, and Stabilizer Codes (`src/algorithms/topological/topological.h`)

The Tier-1 topological module [`src/algorithms/topological/topological.h`](../../src/algorithms/topological/topological.h) (guarded by `TOPOLOGICAL_H`) implements Fibonacci, Ising, and SU(2)_k braided fusion categories verified to ~1e-15 coherence residual via `anyon_verify_coherence`. Fusion trees use the left-linear comb basis identified by `FUSION_TREE_STANDARD_BASIS`, exact single- and two-qubit Ising Clifford compilation via `ising_compile_clifford`, `ising_compile_clifford2`, and `ising_braid_group_order`, Solovay-Kitaev compilation for Fibonacci anyons via `fibonacci_compile_su2`, and both dense and Clifford-tableau surface codes (`surface_code_create`, `surface_code_clifford_create`, `toric_code_create`) in [`src/algorithms/topological/topological.h`](../../src/algorithms/topological/topological.h). Note that `surface_code_clifford_create` populates a surface-code wrapper referencing `clifford_tableau_t` defined in [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h).

```c
#define FUSION_TREE_STANDARD_BASIS 0xFFFFFFFFu
#define ANYONIC_GATE_DEFAULT_EPSILON 1e-6

MOONLAB_API anyon_system_t *anyon_system_fibonacci(void);
MOONLAB_API anyon_system_t *anyon_system_ising(void);
MOONLAB_API anyon_system_t *anyon_system_su2k(uint32_t k);
MOONLAB_API double anyon_verify_coherence(const anyon_system_t *sys);
MOONLAB_API qs_error_t braid_anyons(fusion_tree_t *tree, uint32_t position, bool clockwise);
MOONLAB_API qs_error_t apply_F_move(fusion_tree_t *tree, uint32_t vertex);
MOONLAB_API uint32_t ising_braid_group_order(anyon_system_t *sys, uint32_t num_anyons);
MOONLAB_API braid_word_t *ising_compile_clifford(anyon_system_t *sys, const double complex target[4], double *achieved_error);
MOONLAB_API braid_word_t *fibonacci_compile_su2(anyon_system_t *sys, const double complex target[4], double epsilon, double *achieved_error);
MOONLAB_API surface_code_clifford_t* surface_code_clifford_create(uint32_t distance, uint64_t rng_seed);
```

| Category | Symbols in `src/algorithms/topological/topological.h` |
|---|---|
| Macros & Constants | `TOPOLOGICAL_H`, `FUSION_TREE_STANDARD_BASIS`, `ANYONIC_GATE_DEFAULT_EPSILON`, `FIB_VACUUM`, `FIB_TAU`, `ISING_VACUUM`, `ISING_SIGMA`, `ISING_PSI`, `ANYON_MODEL_FIBONACCI`, `ANYON_MODEL_ISING`, `ANYON_MODEL_SU2_K` |
| Types & Structs | `anyon_model_t`, `anyon_charge_t`, `anyon_system_t`, `fusion_node_t`, `fusion_tree_t`, `braid_gen_t`, `braid_word_t`, `anyonic_register_t`, `surface_code_t`, `struct clifford_tableau_t`, `surface_code_clifford_t`, `toric_code_t` |
| Anyon Models & Fusion | `anyon_system_fibonacci`, `anyon_system_ising`, `anyon_system_su2k`, `anyon_system_free`, `anyon_quantum_dimension`, `anyon_total_dimension`, `fusion_tree_create`, `fusion_tree_free`, `fusion_count_paths`, `fusion_tree_path_labels`, `fusion_tree_find_path`, `fusion_tree_set_basis_state` |
| Braiding, Measurement & Coherence | `braid_anyons`, `apply_F_move`, `anyon_measure_pair_charge`, `anyon_pair_charge_distribution`, `anyon_forced_measurement_braid`, `get_F_symbol`, `get_R_symbol`, `anyon_verify_coherence` |
| Braid Words & Compilation | `braid_word_create`, `braid_word_free`, `braid_word_append`, `braid_word_append_word`, `braid_word_append_inverse`, `braid_word_clone`, `braid_word_length`, `braid_word_reduce`, `braid_word_apply`, `braid_word_matrix`, `su2_projective_distance`, `ising_compile_clifford`, `ising_compile_clifford2`, `ising_braid_group_order`, `fibonacci_compile_su2`, `fibonacci_exact_phase_gate`, `fibonacci_braid_net_size` |
| Anyonic Gates | `anyonic_register_create`, `anyonic_register_free`, `anyonic_not`, `anyonic_hadamard`, `anyonic_T_gate`, `anyonic_apply_unitary`, `anyonic_entangle`, `anyonic_register_logical_state` |
| Surface & Toric Codes | `surface_code_create`, `surface_code_free`, `surface_code_init_logical_zero`, `surface_code_init_logical_plus`, `surface_code_logical_X`, `surface_code_logical_Z`, `surface_code_measure_X_stabilizers`, `surface_code_measure_Z_stabilizers`, `surface_code_apply_error`, `surface_code_decode_correct`, `surface_code_clifford_create`, `surface_code_clifford_free`, `surface_code_clifford_data_index`, `surface_code_clifford_apply_error`, `surface_code_clifford_measure_z_syndromes`, `surface_code_clifford_measure_x_syndromes`, `surface_code_clifford_syndrome_weight`, `toric_code_create`, `toric_code_free`, `toric_code_init_ground_state`, `toric_code_create_anyon_pair`, `toric_code_move_anyon`, `toric_code_braid` |
| Topological Entropy & Modular Matrices | `topological_entanglement_entropy`, `kitaev_preskill_entropy`, `compute_modular_S_matrix`, `compute_modular_T_matrix`, `topological_spin` |
