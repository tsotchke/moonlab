# Adversarial Pre-Release Audit, 2026-04-19

This audit adopts an adversarial review perspective and orders findings by launch-blocking severity.

## Bell-Test Input Overwrite in the QRNG Path

Pre-patch `src/algorithms/bell_tests.c` (lines 256-257) contained the following reset sequence:

```c
// Reset to |00⟩ and create Bell state
quantum_state_reset(&test_state);
create_bell_state_phi_plus(&test_state, qubit_a, qubit_b);
```

Every invocation of `bell_test_chsh` (`src/algorithms/bell_tests.c`) cloned the caller's state, then immediately discarded it and reconstructed a hard-coded `|Phi+>` state. Consequently, the `state` parameter had no effect, and the function measured CHSH on `|Phi+>` and returned ~2.828 regardless of the supplied input.

The clone and reset appeared on two consecutive lines of code without review, and the file was included in the release supporting the "Bell-verified" claim.

Audited consequences:

1. **`moonlab_qrng_bytes` `BELL_VERIFIED` mode.**
   `src/applications/qrng.c` passes the QRNG's evolving quantum state (`ctx->quantum_state`, mutated by Hadamards, RZs, CNOTs, and measurements across every entropy epoch) directly to `bell_test_chsh`. Because `bell_test_chsh` silently overwrote that state with `|Phi+>`, the health check always passed regardless of whether the QRNG performed any quantum operations, rendering the "Bell-verified QRNG" claim structurally vacuous throughout the 0.1.x series.

2. **README and badge CHSH claims.**
   Because `tests/bell_test_demo.c` prepares `|Phi+>` explicitly before calling `bell_test_chsh`, the overwrite was redundant but harmless along that path. Every other caller, including Python's `BellTest.chsh_test` in `bindings/python/moonlab/algorithms.py`, received results computed on the hard-coded state instead of its own input.

3. **Coverage gap in `test_chsh_product_state_classical`.**
   The `xfail` added to `test_chsh_product_state_classical` in the preceding commit was the first test case in Moonlab's history to exercise `bell_test_chsh` on a non-Bell input. Although the preceding audit pass documented the failure, no fix was attempted until this audit.

### Applied Remediation

- `src/algorithms/bell_tests.c`: removed the two clobber lines so that `bell_test_chsh` respects its input; `measure_correlation` already clones the state per measurement setting, preserving the caller's state.
- `qrng_v3_verify_quantum` (`src/applications/qrng.c`): now constructs a temporary `|Phi+>` state explicitly, runs the CHSH test on that state, and frees it. This preserves the pre-audit health-check behavior (always ~2.828, or 2*sqrt(2)) while aligning the semantics with the implementation, because the function (`src/applications/qrng.c`, `src/algorithms/bell_tests.c`) now verifies that the quantum-simulation plumbing produces CHSH = 2sqrt(2) on a freshly prepared Bell state rather than asserting that the evolved QRNG state remains a Bell state.
- `bindings/python/tests/test_algorithms.py`: removed the Python `xfail`, and `test_chsh_product_state_classical` now passes.

The "Bell-verified" wording in the README also requires revision, as recorded in the release gate below.

---

## Additional Audit Findings

The remaining findings are ordered by severity and represent defects readily visible during external review.

### 1. Limited Unit-Test Coverage of Foundational Tensor Primitives

The MPO-KPM implementation (P5.08) builds on `tensor_contract`, `tensor_transpose`, `tensor_reshape`, `tensor_svd`, and the SVD-bond compressor, whose direct unit tests cover only rank-2, real-valued, power-of-2, square tensors. Although indirect coverage through `test_mpo_kpm` exercises complex-valued rank-4 tensors and catches some defects, no direct unit test compares `tensor_contract` against a hand-computed numeric reference on an arbitrary shape.

If any of these primitives contains an off-by-one permutation defect on a rank-5 or complex rank-3 tensor, prior MPO-KPM results would have succeeded only by coincidence. The `tn_apply_mpo` axis defect fixed during this sprint demonstrates that failure mode.

**Observed test coverage:** Although 56 ctest targets pass, searching `tests/` for `tensor_contract` returns only a single test on a `[2,3]@[3,2]` shape, which is disproportionate to how much of the library depends on that primitive.

### 2. Scope Overstatement in the Chern-Mosaic Pipeline

`docs/benchmarks/chern-mosaic-pipeline.md` describes six pipeline steps. This sprint implemented steps 1-4 (`src/algorithms/topology_realspace/mpo_kpm.h`, covering MPS/MPO Chebyshev expansion, position operators, and the projector as an MPO) together with a generic dense-to-MPO adapter that closes step 5 at O(2^L) storage. That dense adapter does not meet the requirements of the target paper, which requires QTCI-compressed position operators and a direct finite-automaton QWZ MPO to reach 10^6 sites.

Although the commit message and `docs/benchmarks/chern-mosaic-pipeline.md` state this limitation, the cross-document phrasing is loose enough that a reviewer reading only the audit summary could infer that the 10^6-site capability is included in v0.2.0.

**Recommendation:** Reword `docs/benchmarks/chern-mosaic-pipeline.md` so that the distinction between the working end-to-end scalar Bianco-Resta pipeline on small generic Hamiltonians and the paper-scale lattice Chern mosaic (blocked on QTCI) is explicit.

### 3. Untested Axis-Order Fix in `tn_apply_mpo`

The axis-order defect in `tn_apply_mpo` (`src/algorithms/tensor_network/tn_gates.c`) was fixed during this sprint, but no ctest target exercises the repaired path. Code-level verification is inductive, relying on the transpose pattern matching `mpo_kpm_apply_mpo` and its internal helper in `src/algorithms/topology_realspace/mpo_kpm.c` (specifically, no symbol named `mpo_kpm_site_apply_mpo` exists; the tested static helper is `site_apply_mpo`).

Future edits to `tn_apply_mpo` have no regression protection. A direct unit test should construct a small MPO (for example, `sigma_z` on site 0), apply it to `|+...+>` via `tn_apply_mpo`, and compare the result against the analytic reference.

### 4. Unverified Out-of-Memory Allocation Paths

The six memory-safety patches in `src/algorithms/chemistry/chemistry.c` and `src/quantum/measurement.c` return early on `malloc` or `realloc` failure, but no test injects an allocator failure to verify those branches.

At minimum, `src/algorithms/chemistry/chemistry.c` and `src/quantum/measurement.c` should note that these error paths are untested, and a follow-up should hook a failing allocator (for example, via `malloc_zone` or `LD_PRELOAD`) into a CI tier.

### 5. Single-Run and Single-Host Performance Measurements

The Eshkol benchmark reports 2.15x at 4096^2 on an M2 Ultra from a single run on one host, with no standard deviation and no Linux reproduction. The per-tier crossover thresholds in `tensor_matmul` (such as 2^27 for the FAST tier) were calibrated against that same run.

A reviewer running on an M3 Pro or an Intel workstation will observe different crossover behavior and will lack variance data to distinguish hardware differences from regressions. The reproducibility manifest records the git SHA and host metadata, yet it omits a distribution of repeated runs.

### 6. Unenforced Benchmark Manifests

Although the manifest infrastructure is wired into four benchmarks, no documentation explains how to diff two manifests, no canonical expected manifest is checked in, and no CI job checks for regressions against one. The machinery to detect performance slowdowns exists, but none of it is enforced.

### 7. Unverified Optional Backends (MPI, OpenCL, Vulkan, and cuQuantum)

Each of the MPI, OpenCL, Vulkan, and cuQuantum backends contains more than 1000 LOC of implementation, yet none runs in the default ctest suite and none has been built against its real SDK in CI. The README lists them as "optional backends" without stating that they are unexercised.

### 8. Exclusion of WebGPU from the Default CTest Suite

`webgpu_unified_smoke` (`CMakeLists.txt`) is gated on the existence of `dist/index.mjs`, which a fresh-clone build does not produce. Consequently, running ctest on a clean checkout provides zero WebGPU coverage, even though the README presents the "WebGPU/JS front-end" as a primary capability without noting this caveat.

### 9. Struct-Layout Mismatches in the Python Bindings

Six struct-layout defects in the Python bindings were resolved in the audit commit earlier on the same day. Before that fix, every Python caller of `QAOA.solve_maxcut`, `Grover.search`, `BellTest.chsh_test`, or `VQE.solve_h2` in `bindings/python/moonlab/algorithms.py` since 0.1.x read misaligned `ctypes` offsets, and most calls produced segmentation faults. The narrative in the README describing the Python bindings as complete had never been validated by a downstream consumer.

Consequently, other unexercised portions of the bindings surface likely retain undetected defects.

### 10. Unverified Shor-ECDLP Resource Estimates

The Shor-ECDLP resource estimator in `src/algorithms/shor_ecdlp/shor_ecdlp.h` has its own unit test (`tests/unit/test_shor_ecdlp.c`), but none of the test assertions cross-check against Gidney-Drake-Boneh's published figures in `arXiv:2603.28846` (`src/algorithms/shor_ecdlp/shor_ecdlp.h`). A constant-factor discrepancy would therefore remain undetected until an external check against the paper.

---

## Recommended Release Gate for v0.2.0

The "two remaining items" framing in `docs/audits/v0.2.0-readiness.md` was optimistic. The following hard gates should precede a release tag:

1. ~~**`bell_test_chsh` (`src/algorithms/bell_tests.c`) correctly honors its input**~~ **(fixed in this audit)**
2. Revise the README to stop claiming "Bell-verified QRNG" as a proof of quantum advantage in emitted bytes (fixed so that the verification is described as a plumbing health check).
3. Add a direct unit test for `tn_apply_mpo` (`src/algorithms/tensor_network/tn_gates.c`) against a hand-computable reference.
4. Reword `docs/benchmarks/chern-mosaic-pipeline.md` so that the 10^6-site capability is clearly marked as future work rather than implemented functionality.
5. Add a limitations section to the README documenting what the release does not support, namely MPI scaling, non-Metal GPU backends, paper-scale Chern mosaic calculations, and QTCI.

Items 1 and 2 are complete in this commit, whereas items 3 through 5 remain follow-up work.

## Audit Methodology Implications

The preceding audit missed the `bell_test_chsh` defect entirely. Because the "Bell-verified" claim remained unenforced for three years, single-pass audits are insufficient; every external-facing capability claim requires a negative test that fails when the capability is absent, whereas most of Moonlab's current test suite exercises only success paths.
