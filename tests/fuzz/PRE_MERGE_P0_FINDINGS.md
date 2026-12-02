# Lane 1 Pre-Merge Fuzzing P0 Findings (`master` @ `33115942` vs. `wave1/ml-wave1-integrated` @ `7dada3cb`)

The coverage-guided fuzz campaign exercises all **14 ASan+UBSan libFuzzer surfaces** defined in `tests/fuzz/CMakeLists.txt` and orchestrated by `scripts/run_fuzz.sh`.

Because Lane 1 (`tests/fuzz/**`, `scripts/run_fuzz.sh`) does not own `src/`, the P0 sanitizer crashes discovered on `master` (`33115942`) are documented here and audited against the concurrent `wave1/ml-wave1-integrated` (`7dada3cb`) integration branch prior to M5 merge and full `14/14` re-soak.

---

## 1. Target Inventory & `old-donkey` Soak Summary (`2026-11-27T04:36–04:41Z`)

**Remote execution host:** `old-donkey` (`/data/moonlab-lane1-fuzz`, Clang 21, `-DQSIM_ENABLE_FUZZING=ON -DQSIM_BUILD_STATIC=ON -DQSIM_BUILD_SHARED=OFF -DQSIM_BUILD_TESTS=OFF -DQSIM_ENABLE_LTO=OFF`, `QSIM_FUZZ_SOAK_JOBS=14`, `-max_total_time=300`).
**Replay gate (`04:35Z`):** `14/14` surfaces replayed clean (`0` sanitizer aborts on checked-in seed corpora).
**Soak campaign (`04:36–04:41Z`):** `10/14` targets completed cleanly (`rc=0`, `301–302s`), and `4/14` aborted (`rc=134`) after surfacing `src/` ASan/UBSan defects (`fuzz_corpus_clean=FAIL` in `scripts/icc_traces/moonlab_fuzz.jsonl`).

| # | Target | Harness Source | Surface Covered | Duration | Executions | Exit Code | Status |
|---|---|---|---|---:|---:|---:|---|
| 1 | `control_plane_protocol_fuzz` | `fuzz_target_control_plane_protocol.c` | Loopback wire protocol (`AUTH`/`CIRCUIT`/`SHOTS`/`HEALTH`/`METRICS`/`QRNG`) + embedded-NUL rejection | 302s | 11,525 | 0 | PASS |
| 2 | `circuit_deserialize_fuzz` | `fuzz_target_circuit_deserialize.c` | `moonlab_qgtl_circuit_deserialize` + NUL / `>255` line rejection | 301s | 5,160,178 | 0 | PASS |
| 3 | `config_parse_fuzz` | `fuzz_target_config_parse.c` | `qsim_config_from_json` + enum decoders + validate/emit round-trip | 301s | 31,209,993 | 0 | PASS |
| 4 | `mlkem_decode_fuzz` | `fuzz_target_mlkem_decode.c` | ML-KEM 512/768/1024 decaps/encaps/keygen + `ctr_drbg_*` | 301s | 224,711 | 0 | PASS |
| 5 | `entropy_input_fuzz` | `fuzz_target_entropy_input.c` | `entropy_util_*`, SP 800-90B health tests, DI-QRNG Toeplitz, EAT certifier | <1s (unit `#28`) | N/A | 134 | **FAIL (P0 ASan)** |
| 6 | `abi_boundary_fuzz` | `fuzz_target_abi_boundary.c` | QRNG, CA-MPS, VQE, Anneal v1/v2, Clifford (`n>=64`), Pauli frame (`p>=1.0`), `tn_frontier` iPEPS/MPDO/QTCI | <1s (unit `#174`) | N/A | 134 | **FAIL (P0 UBSan)** |
| 7 | `qasm3_qir_fuzz` | `fuzz_target_qasm3_qir.c` | OpenQASM 3 parse/emit, QIR LLVM IR emit, K0 execute, QRE, cryptanalysis estimate | 301s | 1,870,694 | 0 | PASS |
| 8 | `zx_gridsynth_fuzz` | `fuzz_target_zx_gridsynth.c` | `moonlab_ir_synthesize_rz_clifford_t`, ZX optimizer, SABRE router, QCEC equivalence, QRE | <1s (unit `#436`) | N/A | 134 | **FAIL (P0 UBSan)** |
| 9 | `pqc_suite_fuzz` | `fuzz_target_pqc_suite.c` | K6 ML-DSA (44/65/87), SLH-DSA (128s/128f/256s), FN-DSA (512/1024), HQC (128/192/256) | ~240s (unit `#1176`) | N/A | 134 | **FAIL (P0 ASan)** |
| 10 | `qldpc_decode_fuzz` | `fuzz_target_qldpc_decode.c` | Steane/BB-72/dense parity matrices, 7 qLDPC decoders (BP-OSD/BP-LSD/Relay-BP/QGT), erasure, MSC | 301s | 925,141 | 0 | PASS |
| 11 | `limdd_state_fuzz` | `fuzz_target_limdd_state.c` | `MOONLAB_STATE_REP_LIMDD` (up to 32q Clifford, 10q non-Clifford shared DAG, `mcx`, `givens`) | 301s | 310,771 | 0 | PASS |
| 12 | `pauli_sparse_spd_fuzz` | `fuzz_target_pauli_sparse_spd.c` | 1–128q `moonlab_pauli_sum_*` (add/cancel churn), `moonlab_spd_*`, 2D TFIM quench | 301s | 985,870 | 0 | PASS |
| 13 | `compressed_ooc_fuzz` | `fuzz_target_compressed_ooc.c` | `COMPRESSED`, `ADAPTIVE`, symmetry sector, multi-word `bv.words[1]` & zero-state `sample()` probes | 301s | 1,377,551 | 0 | PASS |
| 14 | `dem_sparse_blossom_fuzz` | `fuzz_target_dem_sparse_blossom.c` | DEM parse/emit, UF decoder, MWPM dense/sparse/correlated, Sparse Blossom `moonlab_sb_*` | 301s | 37,496 | 0 | PASS |

---

## 2. P0 Sanitizer Crashes Caught on `master` (`33115942`)

### P0-1 (`abi_boundary_fuzz`): UBSan Stack Out-of-Bounds in `tn_frontier.c`
- **Sanitizer error:** `UBSan: index 64 out of bounds for type 'size_t[64]'` at `src/algorithms/tensor_network/tn_frontier.c:650:46` (`moonlab_ipeps_ctmrg_expect` <- `moonlab_ipeps_simple_update_tfim` <- `fuzz_tn_frontier`).
- **Root cause (`33115942`):** `size_t ord[64];` (`tn_frontier.c:649`) is a fixed 64-element stack array, but `dim_big = chi * D^2` reaches up to `256` (e.g., `D=3, chi=8` -> `dim_big=72 > 64`), causing out-of-bounds indexing at `ord[i] = i`.
- **Crash artifact:** `/data/moonlab-lane1-fuzz/tests/fuzz/corpora/abi_boundary_fuzz/crashes-pending/crash-a278880a40d7b1fda87b3ad3bc4f027ed6580f8b` (`13` bytes, Base64 `B+YKCgH///////8DCg==`), surfaced at `04:36Z` (coverage unit `#174`).
- **Secondary effect:** Because `abi_boundary_fuzz` aborted early at unit `#174`, its `clifford_tableau` (`n >= 64`) and `pauli_frame` (`p >= 1.0`) probes have not yet completed a full 300s soak.

### P0-2 (`entropy_input_fuzz`): ASan Stack-Buffer-Overflow in `entropy.c` (`STILL UNFIXED IN wave1`)
- **Sanitizer error:** `ASan: stack-buffer-overflow` (`READ of size 56`) at `src/utils/entropy.c:213:17` (`entropy_util_hardware_bytes` <- `entropy_util_reseed` <- `entropy_util_create_with_source` <- `fuzz_target_entropy_input.c:139`).
- **Root cause (`33115942`):** In `src/utils/entropy.c:202-218`, the bulk `while (pos + 8 <= size)` loop executes `if (!x86_rdseed64(&val)) break;`. When hardware `RDSEED` transiently fails (returns `0`) while `size - pos >= 8` (for example `pos=0` or `pos=8` on a 64-byte request leaving `size - pos = 56`), control falls through to `if (pos < size)` (`:210`). If the single retry `x86_rdseed64(&val)` at `:212` succeeds, `:213` calls `memcpy(buffer + pos, &val, size - pos);`, reading `size - pos` (`56`) bytes out of an 8-byte stack `uint64_t val`.
- **Same latent bug on other hardware paths:** Identical `break` + `memcpy(buffer + pos, &val, size - pos)` logic exists for `x86_rdrand64` at `src/utils/entropy.c:222-235` (overflow at `:231`) and `arm64_rndr` at `src/utils/entropy.c:243-256` (overflow at `:252`).
- **Crash artifact:** `/data/moonlab-lane1-fuzz/tests/fuzz/corpora/entropy_input_fuzz/crashes-pending/crash-4d604426cb4ad53a26f6706da8aab745415b92a6` (`87` bytes), surfaced at `04:36Z` (coverage unit `#28`).

### P0-3 (`pqc_suite_fuzz`): ASan Heap-Buffer-Overflow via `moonlab_slhdsa_verify`
- **Sanitizer error:** `ASan: heap-buffer-overflow` (`READ of size 1`) at `src/crypto/sha3/sha3.c:119:47` (`sha3_update` <- `moonlab_slhdsa_verify` at `src/crypto/pqc_suite.c:499:5` <- `fuzz_slhdsa`).
- **Root cause (`33115942`):** `moonlab_slhdsa_verify` (`src/crypto/pqc_suite.c:495-499`) reads `size_t n = pk->n_bytes;` directly from a caller-supplied/deserialized `moonlab_slhdsa_pk_t` without bounds-checking `n` against `{16, 32}` (`MOONLAB_SLHDSA_MAX_N`), and immediately passes `n` to `sha3_update(&ctx, sig->opt_rand, n)` (over-reading heap `sig->opt_rand[MOONLAB_SLHDSA_MAX_N]`).
- **Crash artifact:** `/data/moonlab-lane1-fuzz/tests/fuzz/corpora/pqc_suite_fuzz/crashes-pending/crash-3ea7aaf6ac8aab48421a9ccf6e45dabbcae1b42e` (`75` bytes), surfaced at `04:40Z` (coverage unit `#1176`).

### P0-4 (`zx_gridsynth_fuzz`): UBSan `+inf` Float-to-Unsigned Conversion in `circuit_ir.c`
- **Sanitizer error:** `UBSan: inf is outside the range of representable values of type 'unsigned long'` at `src/ir/circuit_ir.c:602:20` (`moonlab_ir_synthesize_rz_clifford_t`).
- **Root cause (`33115942`):** `moonlab_ir_synthesize_rz_clifford_t` computes `(size_t)ceil(3.0 * log2(1.0 / eps)) + 2u` (`circuit_ir.c:602`) without clamping subnormal `eps` (probed at `eps = 1e-320` in `fuzz_target_zx_gridsynth.c:73`), overflowing `1.0 / eps` to `+inf` before casting to `size_t`.
- **Crash artifact:** `/data/moonlab-lane1-fuzz/tests/fuzz/corpora/zx_gridsynth_fuzz/crashes-pending/crash-ee181466eb145d0cab75880d87e57a785970d4cc` (`33` bytes), surfaced at `04:36Z` (coverage unit `#436`).

---

## 3. Audit Against `wave1/ml-wave1-integrated` (`7dada3cb`)

Direct inspection of `wave1/ml-wave1-integrated` (`7dada3cb`) shows **3 of 4** `master` P0 crashes are fixed, while **1 (`entropy.c`) remains UNFIXED**:

| # | Fuzzer Surface | `33115942` Crash Site | `wave1` (`7dada3cb`) Status | Evidence in `wave1/ml-wave1-integrated` |
|---|---|---|---|---|
| 1 | `abi_boundary_fuzz` | `src/algorithms/tensor_network/tn_frontier.c:650` | **FIXED** | `tn_frontier.c:594` replaces `size_t ord[64]` with heap-allocated `size_t* ord = (size_t*)malloc(dim_big * sizeof(size_t));` (NULL-checked and freed) and removes the dead `env_1site[65536]` stack array. |
| 2 | `entropy_input_fuzz` | `src/utils/entropy.c:213` (`+ :231, :252`) | **UNFIXED** | `git diff 33115942..7dada3cb -- src/utils/entropy.c` is empty (0 lines). `entropy_util_hardware_bytes` still breaks out of `while (pos + 8 <= size)` leaving `size - pos >= 8` and `memcpy`s `size - pos` bytes from 8-byte stack `uint64_t val` on `RDSEED` (`:213`), `RDRAND` (`:231`), and `RNDR` (`:252`). |
| 3 | `pqc_suite_fuzz` | `src/crypto/pqc_suite.c:499` / `sha3.c:119` | **FIXED** | `pqc_suite.c:70` delegates to `pqc_slhdsa_struct_verify` (`src/crypto/pqc/slhdsa_fips205.c:847-848`), which enforces `size_t n = pk->n_bytes; if (n != 16u && n != 32u) return false;` before `slh_h_msg` / `sha3_update`. |
| 4 | `zx_gridsynth_fuzz` | `src/ir/circuit_ir.c:602` | **FIXED** | `circuit_ir.c:89` delegates to `ir_gridsynth_rz_impl` (`src/ir/ir_internal/ir_gridsynth.c:1079-1086`), which clamps `eps_eff = eps * 0.99; if (eps_eff < 1e-11) eps_eff = 1e-11;` and `k_max <= 60`, eliminating `1.0 / 1e-320 -> +inf` UB. |

---

## 4. Harness Fix Applied & M5 Closure Plan

1. **Harness bug fixed (`tests/fuzz/fuzz_target_pqc_suite.c:36, 79, 121, 163`):**
   - Fixed all 4 occurrences of `if (p < end)` (comparing `const uint8_t **` against `const uint8_t *`) to `if (*p < end)`.
   - Eliminates all 4 `-Wcompare-distinct-pointer-types` compiler warnings and ensures tampered-signature/ciphertext negative verification executes properly in `(mode & 1u) == 0u`.
2. **Required M5 integration actions (queued for M5 after `wave1` merge):**
   - Fix `src/utils/entropy.c:213` (and `:231`, `:252`) in the integrated branch so `entropy_util_hardware_bytes` caps partial-tail `memcpy` to `<= 8` bytes (or loops `while (pos < size)` using `size_t chunk = (size - pos < 8u) ? (size - pos) : 8u;`) instead of reading `size - pos >= 8` from `uint64_t val`.
   - Sync the updated `tests/fuzz/` (including `*p < end` in `fuzz_target_pqc_suite.c` and this document) to `old-donkey:/data/moonlab-lane1-fuzz`.
   - Re-run `replay` (`14/14` PASS) and full `300s` `soak` (`14/14` PASS, `0` quarantined artifacts) on `old-donkey` so `abi_boundary_fuzz` (`clifford_tableau` `n>=64`, `pauli_frame` `p>=1.0`), `pqc_suite_fuzz` (with `*p < end`), `zx_gridsynth_fuzz`, and `entropy_input_fuzz` all complete full 300s ASan+UBSan soaks.
