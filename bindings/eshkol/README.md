# Moonlab Eshkol Bindings & Agentic Quantum Intelligence (`bindings/eshkol/`)

First-class [Eshkol](https://github.com/tsotchke/eshkol) bindings for **Moonlab v1.4.0 (ABI 1.0.0)**, built on a layered architecture:

1. **C11 Flat Shim (`libmoonlab_eshkol`)** — `include/moonlab_eshkol.h` + `src/moonlab_eshkol_shim.c`:
   - Fixed-arity primitive ABI (`void`, `int32_t`, `int64_t`, `double`, pointers) safe on arm64 AAPCS64 and x86_64 SysV.
   - Deterministic **OALR lexical region lifecycle** (`ml_esk_arena_scope_begin` / `ml_esk_arena_scope_end` / `ml_esk_arena_register_*` / `ml_esk_arena_detach` / `ml_esk_live_handle_count`) freeing handles in LIFO order with zero GC pauses and zero leaks.
   - **Zero-copy tensor/buffer views** (`ml_esk_state_view_f64`, `ml_esk_dm_view_f64`, `ml_esk_mps_core_view`) for `eshkol_tensor_t` / StableHLO / GPU interop.
   - **Exact reverse-mode VJP** (`ml_esk_vjp_circuit`, `ml_esk_vjp_vqe`, `ml_esk_vjp_qnn`, `ml_esk_vjp_vqe_ad_callback`, Fubini-Study QNG) matching Eshkol's `AD_NODE_CUSTOM` (`eshkol_custom_vjp_t`) contract — zero silent finite differences.
   - Full K0–K6 kernel and D2–D11 frontier-domain surface.

2. **Bedrock Eshkol Core (`lib/moonlab/`)**:
   - [`ffi.esk`](lib/moonlab/ffi.esk) — Complete `(extern ... :real ml_esk_*)` declarations, error helpers, ABI introspection, and staging helpers.
   - [`linear_quantum.esk`](lib/moonlab/linear_quantum.esk) — **HoTT Linear Quantum Type System** (`Linear (QState N)`, `Linear (QReg N)`) enforcing **no-cloning** and **no-deleting** statically (HoTT linear annotations) and dynamically (single-use linear state tokens + collapsed-qubit mask), paired with **OALR `with-quantum-region`** / `call-with-quantum-region`.
   - [`kernels.esk`](lib/moonlab/kernels.esk) — High-level Eshkol APIs for Dense/GPU + **K0–K6** (Non-Dense/LIMDD/Sector/Compressed-OOC, Wide Symplectic SPD, MPS/CA-MPS/DMRG/TDVP/iPEPS/QTCI/Hypergraph Planner, Lindblad/HEOM/TEMPO/GRAPE/QFI/NV, Clifford/qLDPC BP-OSD/BP-LSD/Relay-BP/Erasure/MWPM/Cultivation, OpenQASM 3/QIR/ZX/Gridsynth/SABRE/QCEC/QRE, NIST PQC Suite + Bell-Certified QRNG/EAT).
   - [`domains.esk`](lib/moonlab/domains.esk) — High-level Eshkol APIs for **D2–D11** (Chip/Fab TCAD, Rydberg/Trapped-Ion/GKP, DMFT/Flat-Band/Topology/LGT, Chemistry VQE/Z2 Tapering/SQD/SKQD/ADAPT/Vibronic, QSP/PDE/IQAE/Shadows/GST, Repeaters/QKD/HEP/Bio, Annealing v2, ML Trainability/TT-LoRA/Born/QBM).
   - [`autodiff.esk`](lib/moonlab/autodiff.esk) — First-class `AD_NODE_CUSTOM` reverse-mode VJP combinators, exact chain-rule composition (`quantum-chain-vjp`), and OALR-scoped Adam & Quantum Natural Gradient optimizers.
   - [`oracle.esk`](lib/moonlab/oracle.esk) — Exact-rational matrix unitarity ($U^\dagger U = I$ with zero floating-point rounding), exact rational probability conservation, exact GF(2) CSS commutation ($H_X H_Z^T \equiv 0 \pmod 2$), Rayleigh-Ritz variational bounds, and QCEC formal circuit equivalence.

3. **Cleanly Layered Agentic Intelligence (`lib/moonlab/planner.esk`, `lib/moonlab/agentic.esk`)**:
   - Built strictly *on top of* the OALR + HoTT linear bedrock and Eshkol's native Consciousness Engine (`make-factor-graph`, `fg-infer!`, `expected-free-energy`, `free-energy`, `make-kb`, `kb-assert!`, `kb-query`, `make-workspace`, `ws-register!`, `ws-step!`) + `core.json`:
   - **Adaptive Simulation Strategist** (`planner.esk`, `strategist-plan-and-run`): active-inference EFE backend selection across Statevector, GPU, Clifford/Stabilizer, CA-MPS, LIMDD, Pauli-Sparse SPD, and Compressed-OOC with verifiable error budgets.
   - **Autonomous Circuit Discovery & Synthesis Agent** (`circuit-discovery-agent`): Global Workspace–coordinated *propose → exact VJP differentiate → ZX/Gridsynth/SABRE compile → QCEC verify* closed loop.
   - **Autonomous Experiment Agents** (`experiment-agent-vqe`, `experiment-agent-qldpc`, `experiment-agent-materials-tcad`): closed-loop scientific agents producing verifiable oracle-checked receipts.
   - **Multi-Agent Tool & Protocol Bridge** (`moonlab-agent-tool-schema`, `moonlab-agent-dispatch`, `moonlab-agent-dispatch-json`): JSON & S-expression interface for external orchestrators (Tsotchke-chan, ICC, Codex, Claude, Antigravity).

---

## Building & Testing

### In-Tree (via Moonlab top-level `CMakeLists.txt`)
Add an option in Moonlab's root `CMakeLists.txt`:
```cmake
option(BUILD_ESHKOL_BINDINGS "Build Eshkol C shim and agentic quantum modules" OFF)
if(BUILD_ESHKOL_BINDINGS)
    add_subdirectory(bindings/eshkol)
endif()
```
Then configure & build:
```bash
cmake -B build -DBUILD_ESHKOL_BINDINGS=ON
cmake --build build --target moonlab_eshkol test_moonlab_eshkol_shim
ctest --test-dir build -R moonlab_eshkol --output-on-failure
```

### Standalone (against an already-built Moonlab directory)
```bash
cmake -S bindings/eshkol -B bindings/eshkol/build \
  -DMOONLAB_BUILD_DIR=/path/to/moonlab/build \
  -DMOONLAB_ESHKOL_BUILD_TESTS=ON
cmake --build bindings/eshkol/build
ctest --test-dir bindings/eshkol/build --output-on-failure
```

### Running Eshkol `.esk` Tests & Examples
Ensure `ESHKOL_PATH` includes `bindings/eshkol/lib` and `libmoonlab_eshkol` is linked or on the library search path:
```bash
export ESHKOL_PATH="$(pwd)/bindings/eshkol/lib:${ESHKOL_PATH}"
eshkol-run bindings/eshkol/tests/test_linear_quantum.esk
eshkol-run bindings/eshkol/tests/test_kernels_domains.esk
eshkol-run bindings/eshkol/tests/test_autodiff.esk
eshkol-run bindings/eshkol/tests/test_agentic_intelligence.esk

# Examples
eshkol-run bindings/eshkol/examples/vqe_z2_chemistry_agent.esk
eshkol-run bindings/eshkol/examples/qldpc_threshold_explorer.esk
eshkol-run bindings/eshkol/examples/differentiable_qsp_qnn_agent.esk
```

---

## Quick Example: HoTT Linear Quantum + OALR Region

```scheme
(require moonlab)

(with-quantum-region
  (let* ((s0 (qstate-alloc 2))
         (s1 (apply-h s0 0))           ; s0 is linearly consumed — reusing s0 raises no-cloning error!
         (s2 (apply-cnot s1 0 1))      ; s1 is linearly consumed
         (corr (borrow-corr-zz s2 0 1)) ; borrowed non-consuming observation (<ZZ> = +1.0)
         (m0 (measure! s2 0))          ; consumes (Linear (QState 2)) -> (Pair Bit (Linear (QState 1)))
         (b0 (car m0))
         (s3 (cdr m0))
         (m1 (measure! s3 1))
         (b1 (car m1)))
    (qstate-drop! (cdr m1))
    (list (cons 'zz corr) (cons 'bits (list b0 b1)))))
;; On exit from with-quantum-region, ml_esk_arena_scope_end guarantees 0 leaked handles.
```
