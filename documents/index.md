# Moonlab Quantum Simulator

Moonlab is a quantum computing simulation library designed for researchers, developers, and educators in quantum information science. It provides dense state-vector simulation up to ~32 qubits on a single node with hardware-accelerated execution on Apple Silicon, distributed CUDA/MPI state-vector sharding beyond the single-node ceiling, algorithm implementations, and bindings for Python, Rust, and JavaScript.

## Key Features

- **High-Fidelity Simulation**: Full state-vector simulation with double-precision complex amplitudes
- **Single-Node and Sharded Capacity**: Dense single-node simulation up to $2^{32}$ basis states, with distributed CUDA/MPI sharding (`P` ranks add $\log_2 P$ qubits) scaling beyond 32 qubits
- **Bell Inequality Verification**: CHSH parameter $S = 2\sqrt{2} \approx 2.828$ for maximally entangled states
- **Hardware Acceleration**: Metal GPU acceleration for Apple Silicon (M1-M4) and SIMD optimizations (AVX-512, NEON)
- **Quantum Algorithms**: Grover's search, VQE, QAOA, QPE, DMRG, and tensor network methods
- **Multi-Language Support**: C core with Python, Rust, and JavaScript/WebAssembly bindings
- **Distributed Computing**: MPI-based distributed simulation for multi-node workloads

## Quick Navigation

| Section | Description |
|---------|-------------|
| [Quick Start](quickstart.md) | Get running in 5 minutes |
| [Installation](installation.md) | Platform-specific installation instructions |
| [Getting Started](getting-started/index.md) | Comprehensive beginner's guide |
| [Concepts](concepts/index.md) | Theoretical foundations |
| [Tutorials](tutorials/index.md) | Step-by-step learning path |
| [API Reference](api/index.md) | Complete API documentation |
| [Algorithms](algorithms/index.md) | Algorithm implementations and theory |
| [Examples](examples/index.md) | Code examples and applications |

## Documentation by Language

<div class="grid-container">

### C Library
The C library implements the core simulation engine for performance-critical applications and embedded systems.
- [C API Reference](api/c/index.md)
- [Building from Source](guides/building-from-source.md)

### Python
The Python package provides a high-level interface with NumPy integration and PyTorch quantum layers.
- [Python API Reference](api/python/index.md)
- [Quantum ML Module](api/python/ml.md)

### Rust
The Rust crate provides memory-safe bindings with standard ownership semantics.
- [Rust API Reference](api/rust/index.md)
- [Terminal UI Application](api/rust/moonlab-tui.md)

### JavaScript
The JavaScript packages provide a WebAssembly-compiled core alongside React and Vue components.
- [JavaScript API Reference](api/javascript/index.md)
- [Visualization Library](api/javascript/viz.md)

</div>

## Algorithm Implementations

| Algorithm | Description | Complexity |
|-----------|-------------|------------|
| [Grover's Search](algorithms/grovers-algorithm.md) | Unstructured database search | $O(\sqrt{N})$ |
| [VQE](algorithms/vqe-algorithm.md) | Variational Quantum Eigensolver for molecular ground states | Variational |
| [QAOA](algorithms/qaoa-algorithm.md) | Quantum Approximate Optimization Algorithm | Variational |
| [QPE](algorithms/qpe-algorithm.md) | Quantum Phase Estimation | $O(1/\epsilon)$ |
| [DMRG](algorithms/dmrg-algorithm.md) | Density Matrix Renormalization Group | $O(\chi^3)$ |

## Performance Highlights

- **State-Vector Operations**: Up to 40× speedup with Metal GPU acceleration relative to CPU execution (actual speedup depends on qubit count and hardware)
- **Grover's Algorithm**: Batch execution of 76 parallel searches on Apple M2 Ultra
- **Tensor Networks**: DMRG sweeps with bond dimension $\chi = 256$
- **Memory Alignment**: 64-byte aligned allocations for SIMD and AMX execution

## Mathematical Foundations

Moonlab implements quantum mechanics on finite-dimensional Hilbert spaces. For an $n$-qubit system, the state space is $\mathcal{H} = (\mathbb{C}^2)^{\otimes n}$ with dimension $2^n$. A pure state is represented as:

$$|\psi\rangle = \sum_{i=0}^{2^n-1} \alpha_i |i\rangle, \quad \sum_{i=0}^{2^n-1} |\alpha_i|^2 = 1$$

where $\alpha_i \in \mathbb{C}$ are probability amplitudes and $|i\rangle$ denotes the computational basis state corresponding to the binary representation of $i$.

## Getting Help

- [FAQ](faq.md) - Frequently asked questions
- [Troubleshooting](troubleshooting.md) - Common issues and solutions
- [Contributing](contributing/index.md) - How to contribute
- [GitHub Issues](https://github.com/tsotchke/moonlab/issues) - Report bugs and request features

## License

Moonlab Quantum Simulator is open-source software. See the LICENSE file for details.

---

**Version**: 1.4.0 (ABI 0.8.0)
**Last Updated**: August 2026
