# Moonlab v1.0 head-to-head benchmark report

This document defines the three head-to-head benchmarks that Moonlab v1.0
claims for its public release.  It states the exact protocol per
comparison, lists the moonlab-side invocation for the three harnesses in this
repository (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`,
`benchmarks/v1_comparison/surface_threshold_bench.c`, and
`benchmarks/v1_comparison/sv_random_bench.c`), and lists the exact
competitor-side invocation that the user must run on their own hardware to
fill in the missing column.

The moonlab numbers are produced by `benchmarks/v1_comparison/ca_mps_kagome_bench.c`,
`benchmarks/v1_comparison/surface_threshold_bench.c`, and
`benchmarks/v1_comparison/sv_random_bench.c`, and committed only when produced
by a real run on the target hardware.  The runtime output directory
benchmarks/v1_comparison/results/ is created at runtime when running the
harnesses; no committed results exist in tree yet, and all competitor and
Moonlab entries below remain TBD until measured.

---

## Methodology

- **Platform under test**: production hardware operated by the user.
  Each table reports the actual machine + compiler used; do not copy a
  number into a table without filling those columns.
- **Compiler / build flags**: configure via `CMakeLists.txt` with
  `cmake -B build -DCMAKE_BUILD_TYPE=Release` using the host-default cc
  (Apple clang on macOS; gcc / clang on Linux).  Override with
  `-DCMAKE_C_COMPILER=...` if a specific compiler is required for the report.
- **Repetitions**: per `CMakeLists.txt` and the three harnesses
  (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`,
  `benchmarks/v1_comparison/surface_threshold_bench.c`, and
  `benchmarks/v1_comparison/sv_random_bench.c`), each comparison is run
  **3 times** on each side; report the **median** of the three runs.  Spread
  (max - min) of the three should be reported as a sanity column.
- **Reset between runs**: a warm-up run is allowed but is not counted.
  All other runs go on a freshly booted process to avoid jitted-cache
  bias.
- **What gets logged**: every harness emits a JSON file (schema is
  listed per-comparison below).  Place each median run's JSON into the
  runtime-created benchmarks/v1_comparison/results/ directory (not committed
  until populated).
- **Honesty rule**: if the competitor side is faster or more accurate
  than Moonlab, the table records that fact.  A v1.0 release that
  claims "most powerful" without measurement is not what this document
  is for (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`,
  `benchmarks/v1_comparison/surface_threshold_bench.c`,
  `benchmarks/v1_comparison/sv_random_bench.c`).

The shared build command:

```
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ca_mps_kagome_bench
cmake --build build --target surface_threshold_bench
cmake --build build --target sv_random_bench
```

Built from `CMakeLists.txt`, all three binaries land under the CMake build
directory (for example build/ca_mps_kagome_bench, build/surface_threshold_bench,
and build/sv_random_bench) and accept a positional output-path argument plus a
small set of flags documented per harness (`-h`-equivalent: pass an unknown
flag and the harness prints usage).

---

## D1: CA-MPS vs ITensor (kagome-12 frustrated AFM)

### Setup

- **Lattice**: 6 x 2 kagome torus with full periodic boundary conditions
  in both directions; 12 sites, 24 unique bonds.
- **Hamiltonian** (Pauli convention):
  ```
  H = 0.25 * sum_<i,j>  (X_i X_j + Y_i Y_j + Z_i Z_j)
  ```
  which is the spin-1/2 Heisenberg AFM with J_spin = 1.
- **Reference energy**: E_0 = -5.444875216, from Lauchli-Sudan-Sorensen
  PRB 83, 212401 (2011) Table I cluster "12", cross-checked by libirrep
  exact diagonalisation on the (S^z = 0, k = 0, A1) sector.
- **Protocol per chi** (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`):
  1. Build the CA-MPS initial product state (alternating Neel pattern on
     the three kagome sublattices, then a global Hadamard layer).
  2. Imaginary-time TEBD on bond Pauli rotations: warm tau = 0.1 for 80
     sweeps, then tau = 0.03 for 120 sweeps (configurable via
     `--steps` in `benchmarks/v1_comparison/ca_mps_kagome_bench.c`).
  3. Renormalise after each full Trotter sweep
     (`moonlab_ca_mps_normalize`).
  4. Measure <H> via `moonlab_ca_mps_expect_pauli_sum`.
- **Chi sweep**: 64, 128, 256 (the default in
  `benchmarks/v1_comparison/ca_mps_kagome_bench.c` since v1.0.2; chi = 16 and 32
  are smoke-only values that do not converge at this lattice size).
- **Metric**: ground-state energy error |E - E_0|, wall-clock per chi,
  and peak resident-set-size for the chi = 128 run.

### Run Moonlab

```
./build/ca_mps_kagome_bench \
    benchmarks/v1_comparison/results/ca_mps_kagome.json \
    --chi 64,128,256 \
    --steps 200
```

Output JSON schema (`benchmarks/v1_comparison/ca_mps_kagome_bench.c`):
"moonlab/v1_comparison/ca_mps_kagome".  Each record in runs[] carries
{chi, energy, error_vs_prb, wall_clock_s, peak_rss_bytes, bond_dim_final}.

### Convergence regime

Kagome 12 is frustrated 2D; entanglement grows fast.  In
`benchmarks/v1_comparison/ca_mps_kagome_bench.c`, approximate residuals vs.
E_PRB = -5.44488 (reference E_0 = -5.444875216) at this lattice size are:

| chi  | typical residual `|E - E_PRB|` |
|------|--------------------------------|
| 16   | ~1.4 J (plumbing smoke only)   |
| 64   | ~0.5 J                         |
| 128  | ~0.2 J                         |
| 256  | ~1e-2 J                        |
| 512+ | <1e-3 J (benchmark regime)     |

The v1.0 default chi list {64, 128, 256} in
`benchmarks/v1_comparison/ca_mps_kagome_bench.c` is the regime where the
head-to-head vs ITensor is interpretable; neither library has fully converged
but the wall-clock ratio at the same chi is the metric we care about.

### Run ITensor (competitor)

ITensor.jl DMRG on the same lattice and Hamiltonian.  Create an external
ITensor.jl script outside the repository (not committed in tree; invoked
below as itensor_kagome.jl), then run:

```
julia --project=. bench/itensor_kagome.jl \
    --chi 64,128,256 \
    --sweeps 30 \
    --out itensor_kagome.json
```

To match `benchmarks/v1_comparison/ca_mps_kagome_bench.c`, the external script
must: (1) build the same 6 x 2 kagome bond list with full periodic boundary
conditions in both directions (24 bonds); (2) construct
H = 0.25 * sum_<i,j> (X_i X_j + Y_i Y_j + Z_i Z_j) with OpSum over those 24
bonds; (3) run two-site DMRG at each chi in {64, 128, 256} with the sweep
schedule and cutoff that ITensor.jl recommends for kagome (the exact ITensor
incantation is the user's responsibility -- the competitor side is the one
being measured, not engineered by Moonlab); and (4) emit
{chi, energy, error_vs_prb, wall_clock_s, peak_rss_bytes} in the same
runs[] shape so the two JSONs can be diffed directly.

### Results

Fill this table from the median of three runs each.

| chi  | Moonlab E      | err vs E_0 | Moonlab wall (s) | ITensor E | ITensor wall (s) |
| ---- | -------------- | ---------- | ---------------- | --------- | ---------------- |
| 64   | TBD            | TBD        | TBD              | TBD       | TBD              |
| 128  | TBD            | TBD        | TBD              | TBD       | TBD              |
| 256  | TBD            | TBD        | TBD              | TBD       | TBD              |

Peak RSS at chi = 128: Moonlab TBD MB, ITensor TBD MB.

---

## D2: Surface code threshold sweep vs Stim

### Setup

- **Code**: toric code, d x d torus.  Data qubits live on edges
  (2 * d * d total).  Z-star checks at vertices have weight 4.  Two
  logical qubits per torus; the harness reports a failure when either
  of them fails.
- **Noise**: code-capacity X-only bit-flip noise, i.i.d. at rate p on
  every data qubit; no measurement errors.
- **Decoder**: minimum-weight perfect matching.  For <= 10 defects the
  matching is computed by exact brute-force enumeration ((n-1)!!
  pairings); for larger defect populations a greedy + 2-opt heuristic
  is used.  Geodesic correction strings are applied on the torus.
- **Logical failure**: parity of the residual X pattern on either of
  the two logical-Z chains (row-0 horizontal edges, column-0 vertical
  edges).
- **Sweep**: d in {3, 5, 7}, p in {0.001, 0.003, 0.01, 0.03, 0.1},
  n_shots = 10000.
- **Metric**: logical failure rate p_log(d, p) + standard error
  sqrt(p_log * (1 - p_log) / n) + wall-clock per (d, p) cell.
- **Literature anchor**: threshold for this code-capacity model is
  p_th ~= 0.103 (Dennis-Kitaev-Landahl-Preskill, arXiv:quant-ph/0110143).
  The Moonlab curves should cross near p_th; below it, p_log shrinks
  with d; above it, p_log grows with d.

### Run Moonlab

```
./build/surface_threshold_bench \
    benchmarks/v1_comparison/results/surface_threshold.json \
    --shots 10000
```

Output JSON schema (`benchmarks/v1_comparison/surface_threshold_bench.c`):
"moonlab/v1_comparison/surface_threshold".  Each record in runs[] carries
{d, p, shots, fails, p_logical, std_error, wall_clock_s, peak_rss_bytes}.

### Run Stim (competitor)

Stim + PyMatching on the same code-capacity model.  Create an external
Stim + PyMatching script outside the repository (not committed in tree;
invoked below as stim_threshold.py) and run:

```
python bench/stim_threshold.py \
    --distances 3,5,7 \
    --p 0.001,0.003,0.01,0.03,0.1 \
    --shots 10000 \
    --out stim_threshold.json
```

To match `benchmarks/v1_comparison/surface_threshold_bench.c`, the external
script must: (1) for each d, build a Stim circuit for the toric code with
X-only DEPOLARIZE1(p)-equivalent bit-flip noise on every data qubit and one
round of perfect Z-stabiliser measurements, decoding with pymatching.Matching
over the detector-error-model; (2) use the exact (d, p) grid and `--shots 10000`
from `benchmarks/v1_comparison/surface_threshold_bench.c`; and (3) emit
{d, p, shots, fails, p_logical, std_error, wall_clock_s, peak_rss_bytes} in
runs[].

Note: Stim is the published reference for this benchmark; Moonlab will
generally lose on wall-clock per shot because Stim is a vectorised
Pauli-frame simulator while `benchmarks/v1_comparison/surface_threshold_bench.c`
is a straightforward single-shot loop.  Stim's strength is throughput; the
apples-to-apples question is whether the Moonlab p_logical(d, p) curves from
`benchmarks/v1_comparison/surface_threshold_bench.c` agree to within ~1 sigma
-- the wall-clock column shows the throughput ratio.

### Results

Fill this table from the median of three runs each.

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

- **Circuit family** (`benchmarks/v1_comparison/sv_random_bench.c`):
  brick-wall random circuit with `depth = 50` layers.  In each layer,
  `benchmarks/v1_comparison/sv_random_bench.c` draws a random permutation
  of {0, ..., N-1} via Fisher-Yates, pairs adjacent entries
  `(perm[0], perm[1]), (perm[2], perm[3]), ...` (the last qubit is idle if N is
  odd, though we sweep even N), and applies a Haar-random U(4) to each pair
  generated via the Mezzadri 2007 construction (QR of an i.i.d. complex-Gaussian
  4 x 4 matrix with phase correction).
- **N sweep**: 20, 22, 24, 26, 28, 30.
- **Shots**: 1024 Born-rule computational-basis samples per circuit
  (no collapse; uses `measurement_sample` from `src/quantum/measurement.h`).
- **Metric**: wall-clock (circuit + sampling, both reported separately),
  peak resident-set-size.
- **Memory budget**: 16 B per amplitude, so N = 30 requires ~16 GiB just
  for the state vector.  The harness (`benchmarks/v1_comparison/sv_random_bench.c`)
  will refuse N > MOONLAB_MAX_QUBITS (32 on a 64-bit native host, 30 on wasm32);
  the user is responsible for ensuring the host has enough RAM.

### Run Moonlab

```
./build/sv_random_bench \
    benchmarks/v1_comparison/results/sv_random.json \
    --qubits 20,22,24,26,28,30 \
    --depth 50 \
    --shots 1024
```

Output JSON schema (`benchmarks/v1_comparison/sv_random_bench.c`):
"moonlab/v1_comparison/sv_random".  Each record in runs[] carries
{N, depth, shots, wall_clock_s, circuit_s, sampling_s, peak_rss_bytes,
state_dim_bytes_expected}.

### Run Qiskit-Aer (competitor)

Qiskit-Aer's statevector backend with the same circuit family.  Create an
external Qiskit-Aer script outside the repository (not committed in tree;
invoked below as qiskit_aer_random.py) and run:

```
python bench/qiskit_aer_random.py \
    --qubits 20,22,24,26,28,30 \
    --depth 50 \
    --shots 1024 \
    --out qiskit_aer_random.json
```

To match `benchmarks/v1_comparison/sv_random_bench.c`, the external script
must: (1) match the Moonlab RNG seed and the Mezzadri 2007 Haar construction
to keep the circuits identical (or draw fresh Haar U(4)s using
scipy.stats.unitary_group -- the result is still the same distribution and
the median walltime over three runs is the comparison metric); (2) run with
AerSimulator(method="statevector") and transpile(opt=0) to avoid Aer doing free
work that `benchmarks/v1_comparison/sv_random_bench.c` is not doing; and (3)
emit {N, depth, shots, wall_clock_s, circuit_s, sampling_s, peak_rss_bytes}
in runs[].

### Results

Fill this table from the median of three runs each.

| N  | Moonlab wall (s) | Qiskit-Aer wall (s) | Moonlab peak RSS (GiB) | Aer peak RSS (GiB) |
| -- | ---------------- | ------------------- | ---------------------- | ------------------ |
| 20 | TBD              | TBD                 | TBD                    | TBD                |
| 22 | TBD              | TBD                 | TBD                    | TBD                |
| 24 | TBD              | TBD                 | TBD                    | TBD                |
| 26 | TBD              | TBD                 | TBD                    | TBD                |
| 28 | TBD              | TBD                 | TBD                    | TBD                |
| 30 | TBD              | TBD                 | TBD                    | TBD                |

---

## How to reproduce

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

When the tables are populated, drop the TBD entries and add a
"results provenance" footer listing the machine, OS, compiler version,
and date of the run.  Anything that has not been measured stays TBD --
a v1.0 claim that this document is the head-to-head report only holds
once every cell has a number behind it from the three harnesses
(`benchmarks/v1_comparison/ca_mps_kagome_bench.c`,
`benchmarks/v1_comparison/surface_threshold_bench.c`, and
`benchmarks/v1_comparison/sv_random_bench.c`).
