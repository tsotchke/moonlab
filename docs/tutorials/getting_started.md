# Getting started with MoonLab

Building MoonLab 1.4.0 from a fresh checkout and running an initial
quantum simulation uses the same CMake build contract in `CMakeLists.txt`
exercised across Linux, macOS, Windows x64, and Windows ARM64 in GitHub
Actions CI (`docs/CI_CD.md`).

## 1. Library build

Moonlab uses CMake, and an out-of-tree build keeps the source tree clean:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This configuration builds the `quantumsim` shared library (`CMakeLists.txt`)
along with all example, test, and benchmark targets by default. Common
configuration flags:

| Flag | Default | Controlled target |
|---|---|---|
| -DQSIM_BUILD_TESTS=ON | ON | CTest unit and integration targets (`CMakeLists.txt`) |
| -DQSIM_BUILD_EXAMPLES=ON | ON | Example executable targets under examples/ (`CMakeLists.txt`) |
| -DQSIM_BUILD_BENCHMARKS=ON | ON | Benchmark targets (`CMakeLists.txt`) |
| -DQSIM_WERROR=ON | ON | Treat warnings as errors in `CMakeLists.txt` |
| -DQSIM_ENABLE_SANITIZERS=ON | OFF | ASan + UBSan in Debug builds (`CMakeLists.txt`) |
| -DQSIM_ENABLE_MPI=ON | OFF | Distributed state-vector path (`CMakeLists.txt`) |

After the build finishes you can run the unit tests with:

```sh
ctest --test-dir build --output-on-failure -j
```

CTest labels (`CMakeLists.txt`) let you select a subsystem (core,
tn, algorithms, topology, crypto, distributed, abi, or bindings). For
example:

```sh
ctest --test-dir build -L "core|abi" --output-on-failure -j 4
```

### Windows

Windows builds require ClangCL rather than the MSVC C frontend. The supported
driver builds, tests, packages, and verifies an external consumer:

```powershell
.\scripts\build_windows_artifact.ps1 `
  -Arch x64 `
  -BuildDir build-windows-x64 `
  -Output .\dist\moonlab-local-windows-x64.zip
```

Pass -Arch arm64 to `scripts/build_windows_artifact.ps1` for native Windows ARM64; see
[`../WINDOWS.md`](../WINDOWS.md) for the raw CMake command and release ZIP
layout.

## 2. Single-qubit superposition program

The canonical introductory program in quantum computing prepares a
single-qubit superposition with the Hadamard gate `gate_hadamard`
(`src/quantum/gates.h`) and verifies the resulting probability
distribution with `quantum_state_get_probability` (`src/quantum/state.h`):

```c
#include <quantumsim/quantum/state.h>
#include <quantumsim/quantum/gates.h>
#include <quantumsim/quantum/measurement.h>
#include <stdio.h>

int main(void) {
    quantum_state_t state;
    quantum_state_init(&state, /*num_qubits=*/1);

    /* H|0> = (|0> + |1>) / sqrt(2). */
    gate_hadamard(&state, /*qubit=*/0);

    double p0 = quantum_state_get_probability(&state, 0);
    double p1 = quantum_state_get_probability(&state, 1);
    printf("After H|0>: P(0) = %.4f, P(1) = %.4f\n", p0, p1);
    /* prints 0.5000 / 0.5000 to roundoff. */

    quantum_state_free(&state);
    return 0;
}
```

The snippet above is a minimal, self-contained illustration using
`quantum_state_init` (`src/quantum/state.h`) and `gate_hadamard`
(`src/quantum/gates.h`); compile it against an installed build
(`CMakeLists.txt`, installed via `cmake --install`) with:

```sh
cc your_file.c -lquantumsim -o your_file
```

For a pre-built example that exercises multi-run statistics in addition to
single-amplitude readout, see `examples/applications/bell_chsh_aggregate.c`,
built as `example_bell_chsh_aggregate` (`CMakeLists.txt`).

## 3. Bell pair preparation and verification

The two-qubit entangled Bell state $|\Phi^+\rangle = (|00\rangle + |11\rangle) / \sqrt{2}$
is prepared by `gate_hadamard` followed by `gate_cnot` (`src/quantum/gates.h`):

```c
quantum_state_t state;
quantum_state_init(&state, /*num_qubits=*/2);

gate_hadamard(&state, 0);
gate_cnot(&state, /*control=*/0, /*target=*/1);

for (size_t i = 0; i < 4; ++i) {
    complex_t a = quantum_state_get_amplitude(&state, i);
    printf("|%zu>: %+.4f %+.4fi\n", i, creal(a), cimag(a));
}
quantum_state_free(&state);
```

The example program `example_bell_chsh_aggregate`
(`examples/applications/bell_chsh_aggregate.c`) extends this
preparation with a full CHSH-inequality verification run N >= 5 times and
reported as median, IQR, min/max, and violation rate. The measured
correlator S violates the classical bound |S| <= 2 and approaches
the Tsirelson bound 2 * sqrt(2) ~= 2.828. In Moonlab this verifies that
the simulated state and measurement path reproduce the quantum prediction;
it is not physical-device or device-independent entanglement certification.
`examples/applications/bell_variants_aggregate.c` runs the same style of
harness over Mermin-3, Mermin-Klyshko-4, and Mermin-Klyshko-5 on GHZ states.

## 4. Additional examples and tutorials

- **Grover search:** `examples/quantum/grover_hash_collision.c`,
  `examples/quantum/grover_password_crack.c`,
  `examples/quantum/grover_large_scale_demo.c`, and
  `examples/quantum/grover_parallel_benchmark.c`.
- **Applications:** VQE on H2 (`examples/applications/vqe_h2_molecule.c`),
  QAOA MaxCut (`examples/applications/qaoa_maxcut.c`), portfolio and TSP
  optimization (`examples/applications/portfolio_optimization.c`,
  `examples/applications/tsp_logistics.c`), Bell-test QRNG and FIPS 203
  post-quantum KEM (`examples/applications/pqc_qrng_demo.c`), CHSH/Mermin
  multi-run aggregators (`examples/applications/bell_chsh_aggregate.c`,
  `examples/applications/bell_variants_aggregate.c`), and
  `examples/applications/qgt_qec_node.c` (quantum geometric tensor and
  topological QEC).
- **Tensor networks:** CA-MPS / CA-PEPS Clifford-assisted ground-state search,
  DMRG spin chains, and variational-D benchmarks
  (`examples/tensor_network/ca_mps_var_d_heisenberg.c`,
  `examples/tensor_network/ca_mps_var_d_kagome12.c`,
  `examples/tensor_network/ca_peps_2d_tfim.c`,
  `examples/tensor_network/quantum_spin_chain.c`).
- **Topological band structure:** QGT models (Kane-Mele, BHZ, Hofstadter,
  Kitaev p-wave chain) in `examples/topological/qgt_kane_mele.c`,
  `examples/topological/qgt_bhz.c`,
  `examples/topological/qgt_hofstadter.c`, and
  `examples/topological/qgt_kitaev_z2.c`, covered in
  [topological_band_structure.md](topological_band_structure.md).
- **Distributed MPI:** MPI-sharded state vector, including a sharded QFT
  (`examples/distributed/large_state_qft.c`) and GHZ
  (`examples/distributed/large_state_ghz.c`).
- **Lattice gauge theory:** 1+1D Z2 lattice gauge theory via the gauge-aware
  variational-D warmstart (`examples/hep/z2_gauge_var_d.c`).
- **CUDA:** native CUDA state-vector demos (`examples/cuda/state_gpu_bell.c`
  and the Jetson CUDA example), built with -DQSIM_ENABLE_CUDA=ON
  (`CMakeLists.txt`):

  ```text
  examples/cuda/bell_jetson.cu
  ```

- **[mpdo_noise.md](mpdo_noise.md):** simulate noisy circuits without
  Monte Carlo trajectory sampling.

If you prefer Python, `examples/algorithms/vqe_h2_autograd.py` and
`examples/applications/mpdo_noise_demo.py` use the bindings in
`bindings/python/moonlab/core.py`.

## Troubleshooting

- **Link error on the quantumsim library**: confirm your build directory
  contains the compiled shared library (libquantumsim.dylib on macOS,
  libquantumsim.so on Linux, or Release/quantumsim.dll on Windows
  multi-config builds from `CMakeLists.txt`). Installing via
  `cmake --install build --prefix /usr/local` puts it on the dynamic loader path system-wide.
- **MPI build fails**: requires Homebrew OpenMPI or Linux MPICH for
  QSIM_ENABLE_MPI in `CMakeLists.txt`; verify with mpicc --version in a
  shell.
- **Windows complex-arithmetic compile errors**: delete the build directory
  and reconfigure with the Visual Studio generator plus the ClangCL toolset
  (see [`../WINDOWS.md`](../WINDOWS.md)).
- **WebGPU demo fails to load**: rebuild the WASM artifacts from the
  `@tsotchkecorp/moonlab` JavaScript workspace (`bindings/javascript/README.md`),
  then serve over HTTP rather than local file URLs (Chrome and Safari refuse
  WebGPU on local files):

  ```text
  bindings/javascript/package.json
  bindings/javascript/packages/core/package.json
  ```

  ```sh
  pnpm --filter @tsotchkecorp/moonlab build:wasm
  ```

- **CTest timeouts on `unit_qgt`, `unit_qgt_integrators`,
  `unit_qgt_kane_mele`, `unit_qgt_bhz`, and `unit_qgt_hofstadter`
  (`src/algorithms/quantum_geometry/qgt.h`)**: expected at lattice sizes L >= 12; the
  benchmark targets use smaller grids. Re-run CTest
  targets sequentially with -j 1 if parallel CTest contention is the
  suspected cause.
