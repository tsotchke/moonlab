# Moonlab v1.0 head-to-head benchmark report

Moonlab v1.0 defines three head-to-head comparison benchmarks implemented in `benchmarks/v1_comparison/ca_mps_kagome_bench.c`, `benchmarks/v1_comparison/surface_threshold_bench.c`, and `benchmarks/v1_comparison/sv_random_bench.c`. Each benchmark specifies the experimental protocol, the Moonlab invocation, and the corresponding competitor invocation to be executed on the user's hardware.

Moonlab measurements are produced by these three harnesses and committed only after execution on the target hardware. The runtime output directory `benchmarks/v1_comparison/results/` is created when the harnesses run; no committed results exist in tree yet, so all competitor and Moonlab entries below remain TBD until measured.

---

## Methodology

- **Platform under test:** production hardware operated by the user. Each table records the exact machine and compiler used; entries must not be populated without filling those metadata fields.
- **Compiler and build flags:** configure via `CMakeLists.txt` with `cmake -B build -DCMAKE_BUILD_TYPE=Release` using the host-default C compiler (Apple clang on macOS; gcc or clang on Linux). Override with `-DCMAKE_C_COMPILER=...` when a specific compiler is required.
- **Repetitions:** per `CMakeLists.txt` and the three harnesses (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`, `benchmarks/v1_comparison/surface_threshold_bench.c`, and `benchmarks/v1_comparison/sv_random_bench.c`), run each comparison **3 times** on each side and report the **median**. Report the spread (`max - min`) as a consistency check.
- **Reset between runs:** a warm-up run is permitted and excluded from timing. All measured runs execute in fresh processes to avoid JIT-cache bias.
- **Logging:** every harness emits a JSON file whose schema is listed per comparison below. Place each median run's JSON into the runtime-created `benchmarks/v1_comparison/results/` directory (uncommitted until populated).
- **Reporting integrity:** if the competitor is faster or more accurate than Moonlab, the table records that result verbatim. Unmeasured superiority claims are excluded from the v1.0 report (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`, `benchmarks/v1_comparison/surface_threshold_bench.c`, and `benchmarks/v1_comparison/sv_random_bench.c`).

Shared build commands:

```
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ca_mps_kagome_bench
cmake --build build --target surface_threshold_bench
cmake --build build --target sv_random_bench
```

Built from `CMakeLists.txt`, all three binaries are written to the CMake build directory (for example `build/ca_mps_kagome_bench`, `build/surface_threshold_bench`, and `build/sv_random_bench`) and accept a positional output-path argument along with per-harness flags (passing an unknown flag prints usage information).

---

## D1: CA-MPS vs ITensor (kagome-12 frustrated AFM)

### Setup

- **Lattice:** 6 x 2 kagome torus with periodic boundary conditions in both directions (12 sites, 24 unique bonds).
- **Hamiltonian** (Pauli convention):
  ```
  H = 0.25 * sum_<i,j>  (X_i X_j + Y_i Y_j + Z_i Z_j)
  ```
  representing the spin-1/2 Heisenberg antiferromagnet (AFM) with `J_spin = 1`.
- **Reference energy:** `E_0 = -5.444875216`, from Lauchli-Sudan-Sorensen PRB 83, 212401 (2011) Table I cluster "12", cross-checked by `libirrep` exact diagonalization on the `(S^z = 0, k = 0, A1)` sector.
- **Protocol per chi** (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`):
  1. Construct the Clifford-augmented matrix product state (CA-MPS) initial product state (alternating Neel pattern on the three kagome sublattices followed by a global Hadamard layer).
  2. Apply imaginary-time time-evolving block decimation (TEBD) on bond Pauli rotations using warm `tau = 0.1` for 80 sweeps, followed by `tau = 0.03` for 120 sweeps (configurable via `--steps` in `benchmarks/v1_comparison/ca_mps_kagome_bench.c`).
  3. Renormalize after each full Trotter sweep (`moonlab_ca_mps_normalize`).
  4. Measure `<H>` via `moonlab_ca_mps_expect_pauli_sum`.
- **Chi sweep:** 64, 128, 256 (the default in `benchmarks/v1_comparison/ca_mps_kagome_bench.c` since v1.0.2; `chi = 16` and `32` are smoke-only values that do not converge at this lattice size).
- **Metrics:** ground-state energy error `|E - E_0|`, wall-clock time per `chi`, and peak resident set size (RSS) for the `chi = 128` run.

### Moonlab invocation

```
./build/ca_mps_kagome_bench \
    benchmarks/v1_comparison/results/ca_mps_kagome.json \
    --chi 64,128,256 \
    --steps 200
```

The output JSON schema (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`) is `"moonlab/v1_comparison/ca_mps_kagome"`, and each record in `runs[]` contains `{chi, energy, error_vs_prb, wall_clock_s, peak_rss_bytes, bond_dim_final}`.

### Convergence regime

The 12-site kagome lattice is a frustrated 2D system in which entanglement grows rapidly. In `benchmarks/v1_comparison/ca_mps_kagome_bench.c`, approximate residuals relative to `E_PRB = -5.44488` (reference `E_0 = -5.444875216`) at this lattice size are:

| chi  | typical residual `|E - E_PRB|` |
|------|--------------------------------|
| 16   | ~1.4 J (plumbing smoke only)   |
| 64   | ~0.5 J                         |
| 128  | ~0.2 J                         |
| 256  | ~1e-2 J                        |
| 512+ | <1e-3 J (benchmark regime)     |

The v1.0 default bond-dimension list `{64, 128, 256}` in `benchmarks/v1_comparison/ca_mps_kagome_bench.c` defines the regime in which head-to-head comparison against ITensor is interpretable; although neither library has fully converged at these values, the wall-clock ratio at matched `chi` is the primary comparison metric.

### ITensor invocation (competitor)

This competitor baseline runs ITensor.jl density matrix renormalization group (DMRG) on the same lattice and Hamiltonian. Create an external ITensor.jl script outside the repository (uncommitted in tree, invoked below as `itensor_kagome.jl`) and run:

```
julia --project=. bench/itensor_kagome.jl \
    --chi 64,128,256 \
    --sweeps 30 \
    --out itensor_kagome.json
```

To match `benchmarks/v1_comparison/ca_mps_kagome_bench.c`, the external script must: (1) construct the same 6 x 2 kagome bond list with periodic boundary conditions in both directions (24 bonds); (2) define `H = 0.25 * sum_<i,j> (X_i X_j + Y_i Y_j + Z_i Z_j)` with `OpSum` over those 24 bonds; (3) run two-site DMRG at each `chi` in `{64, 128, 256}` using the sweep schedule and cutoff recommended by ITensor.jl for kagome lattices (the exact ITensor configuration is left to the practitioner so the competitor is measured as configured externally); and (4) emit `{chi, energy, error_vs_prb, wall_clock_s, peak_rss_bytes}` in the same `runs[]` schema for direct JSON comparison.

### Results

Populate this table from the median of three runs on each side.

| chi  | Moonlab E      | err vs E_0 | Moonlab wall (s) | ITensor E | ITensor wall (s) |
| ---- | -------------- | ---------- | ---------------- | --------- | ---------------- |
| 64   | TBD            | TBD        | TBD              | TBD       | TBD              |
| 128  | TBD            | TBD        | TBD              | TBD       | TBD              |
| 256  | TBD            | TBD        | TBD              | TBD       | TBD              |

Peak RSS at `chi = 128`: Moonlab TBD MB, ITensor TBD MB.

---

## D2: Surface code threshold sweep vs Stim

### Setup

- **Code:** `d x d` toric code with `2 * d * d` data qubits on edges and weight-4 Z-star checks at vertices. Each torus encodes two logical qubits, and the harness reports a failure when either logical qubit fails.
- **Noise:** code-capacity X-only bit-flip noise, i.i.d. at rate `p` on every data qubit, with perfect measurements.
- **Decoder:** minimum-weight perfect matching (MWPM). For `<= 10` defects, matching uses exact brute-force enumeration (`(n-1)!!` pairings); for larger defect counts, a greedy plus 2-opt heuristic is used. Geodesic correction strings are applied on the torus.
- **Logical failure:** parity of the residual X pattern on either of the two logical-Z chains (row-0 horizontal edges and column-0 vertical edges).
- **Sweep:** `d` in `{3, 5, 7}`, `p` in `{0.001, 0.003, 0.01, 0.03, 0.1}`, `n_shots = 10000`.
- **Metrics:** logical failure rate `p_log(d, p)`, standard error `sqrt(p_log * (1 - p_log) / n)`, and wall-clock time per `(d, p)` cell.
- **Literature anchor:** the threshold for this code-capacity model is `p_th ~= 0.103` (Dennis-Kitaev-Landahl-Preskill, arXiv:quant-ph/0110143). The Moonlab curves should cross near `p_th`, with `p_log` decreasing with `d` below threshold and increasing with `d` above threshold.

### Moonlab invocation

```
./build/surface_threshold_bench \
    benchmarks/v1_comparison/results/surface_threshold.json \
    --shots 10000
```

The output JSON schema (`benchmarks/v1_comparison/surface_threshold_bench.c`) is `"moonlab/v1_comparison/surface_threshold"`, and each record in `runs[]` contains `{d, p, shots, fails, p_logical, std_error, wall_clock_s, peak_rss_bytes}`.

### Stim invocation (competitor)

This competitor baseline runs Stim with PyMatching on the same code-capacity model. Create an external Stim + PyMatching script outside the repository (uncommitted in tree, invoked below as `stim_threshold.py`) and run:

```
python bench/stim_threshold.py \
    --distances 3,5,7 \
    --p 0.001,0.003,0.01,0.03,0.1 \
    --shots 10000 \
    --out stim_threshold.json
```

To match `benchmarks/v1_comparison/surface_threshold_bench.c`, the external script must: (1) for each `d`, construct a Stim circuit for the toric code with X-only `DEPOLARIZE1(p)`-equivalent bit-flip noise on every data qubit and one round of perfect Z-stabilizer measurements, decoded with `pymatching.Matching` over the detector error model; (2) use the exact `(d, p)` grid and `--shots 10000` from `benchmarks/v1_comparison/surface_threshold_bench.c`; and (3) emit `{d, p, shots, fails, p_logical, std_error, wall_clock_s, peak_rss_bytes}` in `runs[]`.

**Note:** Stim is the published reference for this benchmark, and Moonlab is expected to trail on wall-clock time per shot because Stim is a vectorized Pauli-frame simulator whereas `benchmarks/v1_comparison/surface_threshold_bench.c` uses a single-shot loop. The primary accuracy check is whether the Moonlab `p_logical(d, p)` curves agree with Stim to within ~1 sigma, while the wall-clock column quantifies the throughput ratio.

### Results

Populate these tables from the median of three runs on each side.

#### Logical error rates

| d | p     | Moonlab p_log | Stim p_log | abs diff |
| - | ----- | ------------- | ---------- | -------- |
| 3 | 0.001 | TBD           | TBD        | TBD      |
| 3 | 0.003 | TBD           | TBD        | TBD      |
| 3 | 0.01  | TBD           | TBD        | TBD      |
| 3 | 0.03  | TBD           | TBD        | TBD      |
| 3 | 0.1   | TBD           | TBD        | TBD      |
| 5 | 0.001 | TBD           | TBD        | TBD      |
| 5 | 0.003 | TBD           | TBD        | TBD      |
| 5 | 0.01  | TBD           | TBD        | TBD      |
| 5 | 0.03  | TBD           | TBD        | TBD      |
| 5 | 0.1   | TBD           | TBD        | TBD      |
| 7 | 0.001 | TBD           | TBD        | TBD      |
| 7 | 0.003 | TBD           | TBD        | TBD      |
| 7 | 0.01  | TBD           | TBD        | TBD      |
| 7 | 0.03  | TBD           | TBD        | TBD      |
| 7 | 0.1   | TBD           | TBD        | TBD      |

#### Throughput

| d | Moonlab wall total (s) | Stim wall total (s) |
| - | ---------------------- | ------------------- |
| 3 | TBD                    | TBD                 |
| 5 | TBD                    | TBD                 |
| 7 | TBD                    | TBD                 |

---

## D3: State-vector vs Qiskit-Aer

### Setup

- **Circuit family** (`benchmarks/v1_comparison/sv_random_bench.c`): brick-wall random circuit with `depth = 50` layers. In each layer, `benchmarks/v1_comparison/sv_random_bench.c` draws a random permutation of `{0, ..., N-1}` via Fisher-Yates, pairs adjacent entries `(perm[0], perm[1]), (perm[2], perm[3]), ...` (leaving the last qubit idle if `N` is odd, although this sweep uses even `N`), and applies a Haar-random `U(4)` gate to each pair generated via the Mezzadri 2007 construction (QR decomposition of an i.i.d. complex-Gaussian 4 x 4 matrix with phase correction).
- **N sweep:** 20, 22, 24, 26, 28, 30.
- **Shots:** 1024 Born-rule computational-basis samples per circuit without collapse, using `measurement_sample` from `src/quantum/measurement.h`.
- **Metrics:** wall-clock time (circuit execution and sampling reported separately) and peak RSS.
- **Memory budget:** 16 B per amplitude, so `N = 30` requires ~16 GiB for the state vector alone. The harness (`benchmarks/v1_comparison/sv_random_bench.c`) rejects `N > MOONLAB_MAX_QUBITS` (32 on a 64-bit native host, 30 on `wasm32`), and the operator must ensure sufficient host RAM.

### Moonlab invocation

```
./build/sv_random_bench \
    benchmarks/v1_comparison/results/sv_random.json \
    --qubits 20,22,24,26,28,30 \
    --depth 50 \
    --shots 1024
```

The output JSON schema (`benchmarks/v1_comparison/sv_random_bench.c`) is `"moonlab/v1_comparison/sv_random"`, and each record in `runs[]` contains `{N, depth, shots, wall_clock_s, circuit_s, sampling_s, peak_rss_bytes, state_dim_bytes_expected}`.

### Qiskit-Aer invocation (competitor)

This competitor baseline runs Qiskit-Aer's statevector backend on the same circuit family. Create an external Qiskit-Aer script outside the repository (uncommitted in tree, invoked below as `qiskit_aer_random.py`) and run:

```
python bench/qiskit_aer_random.py \
    --qubits 20,22,24,26,28,30 \
    --depth 50 \
    --shots 1024 \
    --out qiskit_aer_random.json
```

To match `benchmarks/v1_comparison/sv_random_bench.c`, the external script must: (1) match the Moonlab RNG seed and the Mezzadri 2007 Haar construction to keep circuits identical (or draw fresh Haar `U(4)` gates using `scipy.stats.unitary_group`, which preserves the distribution and the median wall-clock comparison metric over three runs); (2) run with `AerSimulator(method="statevector")` and `transpile(opt=0)` so Aer does not perform circuit optimizations absent from `benchmarks/v1_comparison/sv_random_bench.c`; and (3) emit `{N, depth, shots, wall_clock_s, circuit_s, sampling_s, peak_rss_bytes}` in `runs[]`.

### Results

Populate this table from the median of three runs on each side.

| N  | Moonlab wall (s) | Qiskit-Aer wall (s) | Moonlab peak RSS (GiB) | Aer peak RSS (GiB) |
| -- | ---------------- | ------------------- | ---------------------- | ------------------ |
| 20 | TBD              | TBD                 | TBD                    | TBD                |
| 22 | TBD              | TBD                 | TBD                    | TBD                |
| 24 | TBD              | TBD                 | TBD                    | TBD                |
| 26 | TBD              | TBD                 | TBD                    | TBD                |
| 28 | TBD              | TBD                 | TBD                    | TBD                |
| 30 | TBD              | TBD                 | TBD                    | TBD                |

---

## Reproduction procedure

From a clean checkout:

```
# 1. Configure + build all three v1 comparison harnesses.
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ca_mps_kagome_bench
cmake --build build --target surface_threshold_bench
cmake --build build --target sv_random_bench

# 2. Run the Moonlab side of each comparison three times; keep the
#    median by wall-clock.
mkdir -p benchmarks/v1_comparison/results
for i in 1 2 3; do
    ./build/ca_mps_kagome_bench       benchmarks/v1_comparison/results/ca_mps_kagome.run$i.json       --chi 64,128,256 --steps 200
    ./build/surface_threshold_bench   benchmarks/v1_comparison/results/surface_threshold.run$i.json   --shots 10000
    ./build/sv_random_bench           benchmarks/v1_comparison/results/sv_random.run$i.json           --qubits 20,22,24,26,28,30 --depth 50 --shots 1024
done

# 3. Run the competitor side per the per-comparison invocations
#    above.  Place results in benchmarks/v1_comparison/results/ next
#    to the Moonlab JSONs.

# 4. Pick the median of three runs per cell, populate the tables in
#    this document, and commit.
```

Once the tables are populated, replace the TBD entries and add a results provenance footer listing the machine, OS, compiler version, and run date. Any unmeasured entry remains TBD, because the v1.0 head-to-head report is complete only once every cell is backed by a measurement from the three harnesses (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`, `benchmarks/v1_comparison/surface_threshold_bench.c`, and `benchmarks/v1_comparison/sv_random_bench.c`).
