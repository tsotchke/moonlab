# Gate reference

Quick reference for Moonlab's state-vector gate API.  Every entry
pins the C symbol to the declaration in
[`src/quantum/gates.h`](../../src/quantum/gates.h); every signature
takes a quantum_state_t pointer and returns a qs_error_t status code
(see [error-codes.md](error-codes.md) for the return-code convention).
Mathematical conventions match
[Quantum gates (concepts)](../../documents/concepts/quantum-gates.md).

## Single-qubit gates

### Pauli gates

| Gate | Matrix | Action | C API |
|------|--------|--------|-------|
| **X** | $\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$ | Bit flip | `gate_pauli_x(state, qubit)` |
| **Y** | $\begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}$ | Bit + phase flip | `gate_pauli_y(state, qubit)` |
| **Z** | $\begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$ | Phase flip | `gate_pauli_z(state, qubit)` |

### Hadamard

| Gate | Matrix | Action | C API |
|------|--------|--------|-------|
| **H** | $\frac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ | Creates superposition | `gate_hadamard(state, qubit)` |

$$H\lvert0\rangle = \lvert+\rangle, \qquad H\lvert1\rangle = \lvert-\rangle.$$

### Phase gates

| Gate | Matrix | Action | C API |
|------|--------|--------|-------|
| **S**       | $\begin{pmatrix} 1 & 0 \\ 0 & i \end{pmatrix}$       | $\lvert1\rangle \to i\lvert1\rangle$       | `gate_s(state, qubit)`        |
| **S<sup>†</sup>** | $\begin{pmatrix} 1 & 0 \\ 0 & -i \end{pmatrix}$ | $\lvert1\rangle \to -i\lvert1\rangle$     | `gate_s_dagger(state, qubit)` |
| **T**       | $\begin{pmatrix} 1 & 0 \\ 0 & e^{i\pi/4} \end{pmatrix}$  | $\lvert1\rangle \to e^{i\pi/4}\lvert1\rangle$  | `gate_t(state, qubit)`        |
| **T<sup>†</sup>** | $\begin{pmatrix} 1 & 0 \\ 0 & e^{-i\pi/4} \end{pmatrix}$ | $\lvert1\rangle \to e^{-i\pi/4}\lvert1\rangle$ | `gate_t_dagger(state, qubit)` |

In `src/quantum/gates.h`, `gate_s` squares `gate_t` and `gate_pauli_z`
equals applying `gate_s` twice or `gate_t` four times ($S = T^2$, $Z = S^2 = T^4$).

### Rotation gates

| Gate | Matrix | C API |
|------|--------|-------|
| **R<sub>x</sub>(θ)** | $\begin{pmatrix} \cos\tfrac{\theta}{2} & -i\sin\tfrac{\theta}{2} \\ -i\sin\tfrac{\theta}{2} & \cos\tfrac{\theta}{2} \end{pmatrix}$ | `gate_rx(state, qubit, theta)` |
| **R<sub>y</sub>(θ)** | $\begin{pmatrix} \cos\tfrac{\theta}{2} & -\sin\tfrac{\theta}{2} \\ \sin\tfrac{\theta}{2} & \cos\tfrac{\theta}{2} \end{pmatrix}$ | `gate_ry(state, qubit, theta)` |
| **R<sub>z</sub>(θ)** | $\begin{pmatrix} e^{-i\theta/2} & 0 \\ 0 & e^{i\theta/2} \end{pmatrix}$ | `gate_rz(state, qubit, theta)` |

### General phase

| Gate | Matrix | C API |
|------|--------|-------|
| **P(φ)** | $\begin{pmatrix} 1 & 0 \\ 0 & e^{i\phi} \end{pmatrix}$ | `gate_phase(state, qubit, phi)` |

In `src/quantum/gates.h`, `gate_phase` matches `gate_rz` up to global
phase ($P(\phi) = e^{i\phi/2} R_z(\phi)$).

### Universal gate

| Gate | Matrix | C API |
|------|--------|-------|
| **U3(θ,φ,λ)** | $\begin{pmatrix} \cos\tfrac{\theta}{2} & -e^{i\lambda}\sin\tfrac{\theta}{2} \\ e^{i\phi}\sin\tfrac{\theta}{2} & e^{i(\phi+\lambda)}\cos\tfrac{\theta}{2} \end{pmatrix}$ | `gate_u3(state, qubit, theta, phi, lambda)` |

Any single-qubit gate in `src/quantum/gates.h` decomposes via `gate_u3`
up to a global phase.

## Two-qubit gates

### Controlled-NOT (CNOT)

$$\text{CNOT} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \end{pmatrix}$$

```c
gate_cnot(state, control, target);
```

### Controlled-Y (CY)

$$\text{CY} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & -i \\ 0 & 0 & i & 0 \end{pmatrix}$$

```c
gate_cy(state, control, target);
```

### Controlled-Z (CZ)

$$\text{CZ} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & -1 \end{pmatrix}$$

`gate_cz` in `src/quantum/gates.h` is symmetric between its two qubit
arguments: $\mathrm{CZ}(a, b) = \mathrm{CZ}(b, a)$.

```c
gate_cz(state, control, target);
```

### SWAP

$$\text{SWAP} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$

```c
gate_swap(state, qubit1, qubit2);
```

`gate_swap` in `src/quantum/gates.h` decomposes into three alternating
`gate_cnot` applications: $\text{SWAP} = \text{CNOT}(a,b) \cdot \text{CNOT}(b,a) \cdot \text{CNOT}(a,b)$.

### Controlled rotations

| Gate | Definition | C API |
|------|------------|-------|
| **CR<sub>x</sub>(θ)** | $\mathrm{diag}(I, R_x(\theta))$ | `gate_crx(state, control, target, theta)` |
| **CR<sub>y</sub>(θ)** | $\mathrm{diag}(I, R_y(\theta))$ | `gate_cry(state, control, target, theta)` |
| **CR<sub>z</sub>(θ)** | $\mathrm{diag}(I, R_z(\theta))$ | `gate_crz(state, control, target, theta)` |
| **CP(φ)** | $\mathrm{diag}(1, 1, 1, e^{i\phi})$ | `gate_cphase(state, control, target, phi)` |

## Three-qubit gates

### Toffoli (CCNOT)

`gate_toffoli` in `src/quantum/gates.h` flips the target qubit if both
controls are in state $\lvert1\rangle$:

```c
gate_toffoli(state, control1, control2, target);
```

### Fredkin (CSWAP)

`gate_fredkin` in `src/quantum/gates.h` swaps two target qubits if the
control is in state $\lvert1\rangle$:

```c
gate_fredkin(state, control, target1, target2);
```

## Multi-controlled gates

`gate_mcx` and `gate_mcz` in `src/quantum/gates.h` provide
variadic-control X and Z operations with the control list passed as an
array:

```c
int controls[] = {0, 1, 2, 3};
gate_mcx(state, controls, 4 /* num_controls */, 5 /* target */);
gate_mcz(state, controls, 4, 5);
```

Declared in `src/quantum/gates.h` as `gate_mcx` and `gate_mcz`.

## Quantum Fourier transform

`gate_qft` and `gate_iqft` in `src/quantum/gates.h` operate on a
contiguous or arbitrary subset of qubits supplied as an index array:

$$\text{QFT}\lvert j\rangle = \frac{1}{\sqrt{N}} \sum_{k=0}^{N-1} e^{2\pi ijk/N} \lvert k\rangle$$

```c
int qubits[] = {0, 1, 2, 3};
gate_qft(state, qubits, 4);
gate_iqft(state, qubits, 4);
```

## Gate identities

### Conjugation

$$HXH = Z, \quad HYH = -Y, \quad HZH = X.$$
$$S X S^\dagger = Y, \quad S Y S^\dagger = -X.$$

### Commutation

$$[X, Y] = 2iZ, \quad [Y, Z] = 2iX, \quad [Z, X] = 2iY.$$

### CNOT relations

$$\text{CNOT} = (I \otimes H) \cdot \text{CZ} \cdot (I \otimes H), \qquad \text{CNOT}^2 = I.$$

## Bloch-sphere action

For $\lvert\psi\rangle = \cos\tfrac{\theta}{2}\lvert0\rangle + e^{i\phi}\sin\tfrac{\theta}{2}\lvert1\rangle$:

| Gate | Bloch-sphere action |
|------|----------------------|
| X    | 180° rotation about X-axis  |
| Y    | 180° rotation about Y-axis  |
| Z    | 180° rotation about Z-axis  |
| H    | 180° rotation about (X+Z)/√2 |
| S    | 90° rotation about Z-axis   |
| T    | 45° rotation about Z-axis   |
| R<sub>x</sub>(θ) | θ rotation about X-axis   |
| R<sub>y</sub>(θ) | θ rotation about Y-axis   |
| R<sub>z</sub>(θ) | θ rotation about Z-axis   |

## Language bindings

The Python bindings in `bindings/python/moonlab/core.py` expose the gate
set as methods on the QuantumState class wrapping `src/quantum/gates.h`:

```python
state.h(q)
state.x(q)
state.y(q)
state.z(q)
state.s(q)
state.sdg(q)
state.t(q)
state.tdg(q)
state.rx(q, theta)
state.ry(q, theta)
state.rz(q, theta)
state.cnot(c, t)
```

Method names in `bindings/python/moonlab/core.py` are short forms of the
C symbols in `src/quantum/gates.h`, and the underlying ABI call is
identical.

The Rust bindings live in `bindings/rust/moonlab/src/state.rs` and
mirror the C signatures in `src/quantum/gates.h` one-to-one on
QuantumState.

## See also

- [Quantum gates (concepts)](../../documents/concepts/quantum-gates.md) -- full
  mathematical treatment.
- [C API: gates header](../../src/quantum/gates.h) -- canonical
  signatures.
- [Python API: core](../../documents/api/python/core.md) -- Python wrapper
  surface.
- [Error codes](error-codes.md) -- meaning of the error values defined
  in `src/quantum/state.h`.
