# Getting Started with Moonlab

This onboarding guide for MoonLab v1.4 (`VERSION.txt`) covers cloning and
building the repository, executing a Bell circuit through each of the four
language bindings (`src/quantum/state.h` for C,
`bindings/python/moonlab/core.py` for Python, `bindings/rust/moonlab/src/lib.rs`
for Rust, and `bindings/javascript/packages/core/src/quantum-state.ts` for
JavaScript), and submitting the same circuit through the TCP control plane
(`src/control/control_plane.h`).

## 1. Platform Overview

Moonlab is a distributed quantum simulation platform built around a C99
state-vector engine (`src/quantum/state.h`) with language bindings for C,
Python, Rust, and JavaScript/Node. It includes a TCP control-plane line
protocol for submitting circuits to remote workers
(`src/control/control_plane.h`), a Docker Compose configuration for the full
stack (`deploy/docker/docker-compose.yml`), and optional bridges to the sibling
libraries libirrep (`src/integration/libirrep_bridge.h`) and SbNN
(`src/applications/decoder_bench.h`). All bindings target the same simulation
kernel and wire format.

## 2. Prerequisites

- CMake 3.20 or newer
- A C11 compiler (Clang on macOS, GCC 9+ on Linux, ClangCL on Windows)
- OpenBLAS / LAPACK on Linux; Accelerate is auto-detected on macOS and
  Windows packages use the in-tree QR/SVD fallbacks
- Optional: Python 3.10+, Rust 1.86+, Node 18+ for the corresponding bindings
- Optional: OpenSSL 3 for TLS-wrapped control-plane transport
- Release targets: macOS (ARM64, x86-64), Linux (ARM64, x86-64), and Windows
  (ARM64, x64). See [WINDOWS.md](WINDOWS.md) for the native toolchain contract.

## 3. Source Build

On Linux, the Eshkol-style universal driver detects the distribution family,
installs the native dependency names, and performs a portable release build:

```sh
git clone https://github.com/tsotchke/moonlab
cd moonlab
scripts/build-linux.sh --ctest --verify-package
```

It supports Debian-family distributions (Debian, Ubuntu, Linux Mint, and
derivatives), Fedora/RHEL-family distributions (Fedora, RHEL, Rocky, Alma and
CentOS Stream), Arch-family distributions, openSUSE/SLES, Alpine/musl, and
NixOS through an ephemeral nix-shell in `scripts/build-linux.sh`.
Use the --no-install-deps flag when the required development packages are
already managed by the host (`scripts/build-linux.sh`). The release gate
verifies clean current/floor images from all mainstream families. Its canonical
Debian 12/13 and Ubuntu 22.04/24.04/26.04 matrix runs on both hosted x86-64
and ARM64, requires every focused test (including the entropy health test in
`tests/unit/test_entropy_pool.c`) to execute without skips, and publishes
source/image/artifact-bound evidence (`docs/CI_CD.md`). Physical mesh hosts add
NixOS and Jetson validation.

The platform-neutral manual path remains:

```sh
git clone https://github.com/tsotchke/moonlab
cd moonlab
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -LE "long|memory_heavy" -j 4
```

Common optional flags in `CMakeLists.txt`:

- `-DQSIM_ENABLE_MPI=ON`: distributed state vector across MPI ranks
- `-DQSIM_ENABLE_LIBIRREP=ON`: link the sibling QEC and symmetry library
  (`src/integration/libirrep_bridge.h`; requires LIBIRREP_ROOT to point at a
  built libirrep tree)
- `-DQSIM_ENABLE_METAL=ON`: Metal GPU backend (macOS, on by default)
- `-DQSIM_ENABLE_CUDA=ON`: native CUDA state-vector backend (since MoonLab 1.1)
- `-DQSIM_ENABLE_OPENMP=ON`: OpenMP parallel gate kernels (on by default)

The CMake build (`CMakeLists.txt`) produces the shared library
libquantumsim.dylib on macOS, libquantumsim.so on Linux, or Release/quantumsim.dll
with a multi-config Windows generator. To install system-wide:

```sh
sudo cmake --install build           # headers -> /usr/local/include/quantumsim/
```

On Windows, use the end-to-end package driver instead of the Unix command:

```powershell
.\scripts\build_windows_artifact.ps1 `
  -Arch x64 `
  -BuildDir build-windows-x64 `
  -Output .\dist\moonlab-local-windows-x64.zip
```

## 4. Bell Circuit in C

Save this as bell.c (using `src/quantum/state.h` and `src/quantum/gates.h`):

```c
#include <quantumsim/quantum/state.h>
#include <quantumsim/quantum/gates.h>
#include <stdio.h>

int main(void) {
    quantum_state_t *s = quantum_state_create(2);
    if (!s) { fprintf(stderr, "alloc failed\n"); return 1; }

    gate_hadamard(s, 0);    /* H on qubit 0 */
    gate_cnot(s, 0, 1);     /* CNOT(control=0, target=1) */

    for (uint64_t i = 0; i < 4; i++) {
        printf("P(|%llu>) = %.4f\n",
               (unsigned long long)i,
               quantum_state_get_probability(s, i));
    }

    quantum_state_destroy(s);
    return 0;
}
```

Build and run:

```sh
cc bell.c -lquantumsim -o bell
./bell
```

Expected output:

```
P(|0>) = 0.5000
P(|1>) = 0.0000
P(|2>) = 0.0000
P(|3>) = 0.5000
```

That is the Bell state $(|00\rangle + |11\rangle) / \sqrt{2}$, verified with
`quantum_state_get_probability` (`src/quantum/state.h`; see also
`examples/applications/bell_chsh_aggregate.c`).

## 5. Bell Circuit in Python

```sh
pip install -e bindings/python    # editable install against the local build
```

```python
from moonlab import QuantumState

state = QuantumState(2)
state.h(0).cnot(0, 1)
print(state.probabilities())   # [0.5, 0.0, 0.0, 0.5]
```

The Python `QuantumState` (`bindings/python/moonlab/core.py`) mirrors the C API
one-to-one; every gate method (`h`, `x`, `y`, `z`, `s`, `t`, `cnot`, `cz`,
`swap`, `toffoli`, ...) returns the instance for fluent chaining and raises
`QuantumError` (`bindings/python/moonlab/core.py`) on a non-zero status from the
underlying C call.

## 6. Bell Circuit in Rust

In your consumer Cargo.toml (see `bindings/rust/moonlab/Cargo.toml`):

```toml
[dependencies]
moonlab = "1.4"
```

In your consumer crate's main.rs (using `bindings/rust/moonlab/src/lib.rs`):

```rust
use moonlab::QuantumState;

fn main() {
    let mut s = QuantumState::new(2).expect("alloc");
    s.h(0).cnot(0, 1);
    println!("{:?}", s.probabilities());
    // [0.5, 0.0, 0.0, 0.5]
}
```

The Rust gate methods (`h`, `cnot`, `cx`, `rz`, ...) take `&mut self`
and return `&mut Self` for chaining (`bindings/rust/moonlab/src/lib.rs`).
Argument validation occurs internally, and out-of-range qubit indices are
treated as no-ops without panicking, whereas constructors and queries (`new`,
`prob_zero`, `entanglement_entropy`, ...) return `Result`.

The crate discovers a Homebrew/native SDK through pkg-config quantumsim
(`bindings/rust/moonlab-sys/build.rs`). For a custom SDK, set both
MOONLAB_LIB_DIR and MOONLAB_INCLUDE_DIR (`bindings/rust/moonlab-sys/build.rs`);
when working in this source tree those can point to build and src under the
repository root, respectively.

## 7. Bell Circuit in JavaScript (Node)

```sh
cd bindings/javascript/packages/core
pnpm install
pnpm build
```

```typescript
import { QuantumState } from '@tsotchkecorp/moonlab';

const s = await QuantumState.create({ numQubits: 2 });
s.h(0).cnot(0, 1);
console.log(s.getProbabilities());   // Float64Array [0.5, 0, 0, 0.5]
s.dispose();
```

The JS binding runs the same C kernel compiled to WebAssembly via Emscripten
(`bindings/javascript/packages/core/src/quantum-state.ts`).
The async create factory instantiates the WASM module on
first use; subsequent creates are synchronous against the cached module.
Always call `dispose` to free WASM-side memory.

## 8. Control-Plane Deployment

The control plane (`tools/moonlab-control-server.c`, built as
`moonlab-control-server` in `CMakeLists.txt`) accepts serialized circuits over
TCP (`src/control/control_plane.h`), dispatches them to worker simulators, and
exports metrics to Prometheus. It is enabled by `-DQSIM_ENABLE_CONTROL_PLANE=ON`
(`CMakeLists.txt`), which is the default for from-source and Homebrew builds on
non-Windows platforms. Because published Python wheels are compiled with
`QSIM_ENABLE_CONTROL_PLANE=OFF` (see `bindings/python/pyproject.toml`) to remain
dependency-free, the control-plane workflow below requires a repository build or
a Homebrew installation. The complete stack is defined in
`deploy/docker/docker-compose.yml`:

```sh
docker compose -f deploy/docker/docker-compose.yml up --build
```

This brings up (`deploy/docker/docker-compose.yml`):

- `moonlab-control`: circuit dispatcher on 127.0.0.1:7070 (`tools/moonlab-control-server.c`)
- `moonlab-exporter`: Prometheus exporter on 127.0.0.1:9090 (`tools/exporter/moonlab_control_exporter.py`)
- `prometheus`: scraper and UI on http://127.0.0.1:9091 (`deploy/docker/docker-compose.yml`)

Submit the same Bell circuit from Python:

```python
from moonlab.control_plane import submit_circuit
from moonlab.qgtl import QgtlCircuit, GateType

c = (QgtlCircuit(num_qubits=2)
     .add_gate(GateType.H,    target=0)
     .add_gate(GateType.CNOT, target=1, control=0))

probs = submit_circuit("127.0.0.1", 7070, c.serialize())
print(probs)   # [0.5, 0.0, 0.0, 0.5]
```

The Rust and JS bindings expose the same wire protocol via
`bindings/rust/moonlab/src/control_plane.rs` (`submit_circuit`) and
`bindings/javascript/packages/core/src/control-plane.ts` (`submitCircuit`),
respectively. The serialized form is the moonlab-circuit v1 text format,
identical across all bindings (`src/applications/moonlab_qgtl_backend.h`).

Open http://127.0.0.1:9091 in a browser to watch shot rate, gate latency, and
worker queue depth update in real time as you submit more jobs.

## 9. Additional Resources

- `docs/CONTROL_PLANE.md`: deployment guide for the control plane, including
  TLS, HMAC auth, and multi-worker scheduling
- `docs/PARITY_MATRIX.md`: which subsystems are exposed in which binding
- `docs/STABLE_ABI.md`: the v1.0 stability contract for the C ABI
- `docs/INTEGRATION_libirrep_SbNN.md`: bridges to the sibling libraries
- 55 runnable demos across all bindings under examples (start with
  `examples/applications/bell_chsh_aggregate.c` for an extended Bell-state demo
  with entropy and CHSH analysis)
- `bindings/python/README.md`, `bindings/rust/moonlab/README.md`,
  `bindings/javascript/README.md`: language-specific reference guides
