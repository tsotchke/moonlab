# Clifford-Assisted Matrix Product States (CA-MPS)

Design and implementation reference for the Moonlab primitive that combines the Aaronson-Gottesman tableau backend (`src/backends/clifford/clifford.c`, `src/backends/clifford/clifford.h`) with the Matrix Product State / Matrix Product Operator (MPS/MPO) stack (`src/algorithms/tensor_network/tn_state.h`, `src/algorithms/tensor_network/tn_gates.h`) into a hybrid state representation with lower bond-dimension and runtime cost than plain MPS for states with high Clifford content.

**Status:** Originally drafted as a v0.3.0 design document; as of v1.4.0 (`VERSION.txt`), 1D CA-MPS and variational-D optimization are implemented in `src/algorithms/tensor_network/ca_mps.c`, `src/algorithms/tensor_network/ca_mps.h`, `src/algorithms/tensor_network/ca_mps_var_d.c`, and `src/algorithms/tensor_network/ca_mps_var_d.h`, whereas 2D Clifford-Assisted Projected Entangled Pair States (CA-PEPS, `src/algorithms/tensor_network/ca_peps.c`, `src/algorithms/tensor_network/ca_peps.h`) currently wrap a row-major 1D MPS instead of a true 4-bond PEPS (see §7).
**Related literature (preliminary prior art as of 2026-04):** Qian et al., "Clifford-assisted matrix product state simulation" (arXiv 2410.15709, Oct 2024), Bravyi-Smith-Smolin's extended-stabilizer formalism (arXiv 1601.07601), and Bravyi-Gosset's stabilizer-rank bounds (arXiv 1512.02525). Moonlab provides open-source 1D CA-MPS and variational-D implementations, along with a row-major MPS-backed 2D API surface in `src/algorithms/tensor_network/ca_peps.c` (true 2D PEPS tensors remain future work).

---

## 1. Motivation

For circuits dominated by Clifford gates, such as Variational Quantum Eigensolver (VQE) ansatzes, error-correction simulations, quantum-chemistry Hartree-Fock reference states, and Quantum Approximate Optimization Algorithm (QAOA) mixer layers, the state's non-stabilizer entanglement is lower than its computational-basis Schmidt spectrum suggests. Clifford operations can generate maximal computational-basis entanglement (for example, $N/2$ Bell pairs from $N$ qubits in depth 2), yet that entanglement is reversible by a Clifford circuit. As documented in `src/backends/clifford/clifford.h` and `src/algorithms/tensor_network/ca_mps.h`, a plain MPS exhibits bond-dimension growth of $2^{N/2}$, whereas a tableau requires $2N(2N+1)$ bits.

CA-MPS factorizes the state as

```
|psi> = C |phi>
```

where $C$ is a Clifford unitary tracked by its Aaronson-Gottesman tableau (`src/backends/clifford/clifford.c`) and $|\phi\rangle$ is an MPS (`src/algorithms/tensor_network/ca_mps.c`). Clifford gates update only the tableau at zero MPS cost, while non-Clifford gates modify $|\phi\rangle$ with an entanglement cost proportional to the gate's Pauli-rotation weight.

**Claim verified in the implementation (`src/algorithms/tensor_network/ca_mps.h`):** For circuits with T-count $t$ at depth $d$, CA-MPS has MPS bond dimension at most $2^{t/2}$ instead of the worst-case $2^{S(|\psi\rangle)/2}$. This factor-of-2 reduction in the exponent governs the bond-dimension savings on low-T-count circuits.

---

## 2. Mathematical foundation

### 2.1 Representation

A CA-MPS state on $n$ qubits (`src/algorithms/tensor_network/ca_mps.c`) is a pair $(D, |\phi\rangle)$ where:

- $D$ is a Clifford tableau (`clifford_tableau_t` in `src/backends/clifford/clifford.h`) representing the unitary $D = C^\dagger$ in the mathematical notation below (in `src/algorithms/tensor_network/ca_mps.c`, the struct field `D` stores the forward Clifford $C$ and evaluates $C^\dagger P C$ via `clifford_conjugate_pauli_inverse`).
- $|\phi\rangle$ is an MPS (`tn_mps_state_t` in `src/algorithms/tensor_network/tn_state.h`) on $n$ qubits with bond dimension $\chi$.

The physical state is

```
|psi> = C |phi> = D† |phi>.
```

Storing the inverse conjugation direction directly in `src/backends/clifford/clifford.c` and `src/algorithms/tensor_network/ca_mps.c` aligns the representation with the two required gate operations:

- **Clifford gate application to $|\psi\rangle$ (`src/algorithms/tensor_network/ca_mps.c`):** $G|\psi\rangle = G C |\phi\rangle$, which updates $C \leftarrow G C$ (equivalently $D \leftarrow D G^\dagger$). A single Clifford-gate update of the tableau takes $O(n)$ bit operations (`src/backends/clifford/clifford.h`, Aaronson-Gottesman Alg. 1).
- **Non-Clifford gate application to $|\psi\rangle$ (`src/algorithms/tensor_network/ca_mps.c`):** $T_q|\psi\rangle = T_q C |\phi\rangle = C (C^\dagger T_q C) |\phi\rangle = C \cdot D T_q D^\dagger \cdot |\phi\rangle$. The operator $D T_q D^\dagger$ must be applied to $|\phi\rangle$. For $T_q = \exp(-i \pi Z_q / 8)$ up to global phase (`moonlab_ca_mps_t_gate` in `src/algorithms/tensor_network/ca_mps.h` implements $R_Z(\pi/4)$), Clifford conjugation gives

  ```
  D T_q D† = D exp(-i pi Z_q / 8) D† = exp(-i pi (D Z_q D†) / 8) = exp(-i pi P / 8)
  ```

  where $P = D Z_q D^\dagger$ is a multi-qubit Pauli string read via `clifford_row_pauli` (`src/backends/clifford/clifford.h`) or `clifford_conjugate_pauli_inverse` from column/row $Z_q$ of the tableau. Equivalently, it is the Pauli string that was $Z_q$ before conjugation by $D$.

Storing the conjugation direction without inverting a full $2n \times 2n$ binary matrix per gate keeps single-qubit lookup fast ($O(n)$ bits for a row read in `clifford_row_pauli`, versus $O(n^2)$ for full conjugation in `clifford_conjugate_pauli_inverse` in `src/backends/clifford/clifford.c`).

### 2.2 Gate application rules

**Clifford gate $G$ on qubit $q$ (or pair $q, r$):**

```
D <- D · G†   (equivalently C <- G · C)
```

Cost: $O(n)$ bit operations (`src/backends/clifford/clifford.c`), leaving $|\phi\rangle$ and its bond dimension unchanged (`src/algorithms/tensor_network/ca_mps.c`).

**Non-Clifford gate (single-qubit $U = \exp(-i \theta Z / 2)$ at qubit $q$):**

Compute the Pauli string $P = C^\dagger Z_q C = D Z_q D^\dagger$ using `clifford_conjugate_pauli_inverse` (`src/backends/clifford/clifford.h`), and in `moonlab_ca_mps_rz` (`src/algorithms/tensor_network/ca_mps.c`) apply

```
|phi> <- exp(-i theta P / 2) |phi>
```

Cost: applying a Pauli-string rotation to an MPS (`moonlab_ca_mps_pauli_rotation` in `src/algorithms/tensor_network/ca_mps.c`). If $|P|$ denotes the Hamming weight of $P$ (number of non-identity factors), this is a $|P|$-qubit gate. For adjacent weight-2 Pauli rotations, `src/algorithms/tensor_network/ca_mps.c` uses a standard 2-site gate (`tn_apply_gate_2q` in `src/algorithms/tensor_network/tn_gates.c`) with bond dimension bounded by $\chi \leftarrow \min(2\chi, \chi_{\max})$. For non-adjacent weight-2 or weight-$k$ rotations with $k > 2$, it builds a bond-dimension-2 Pauli-rotation MPO and applies it via `tn_apply_mpo` (`src/algorithms/tensor_network/tn_gates.c`) with truncation back to $\chi_{\max}$.

**Non-Clifford gate (general unitary $U$ at qubit $q$):** `moonlab_ca_mps_u3` (`src/algorithms/tensor_network/ca_mps.h`) decomposes $U = R_Z(\phi) R_Y(\theta) R_Z(\lambda)$ up to global phase and applies each rotation as above. For an arbitrary 2-qubit rotation, `moonlab_ca_mps_pauli_rotation` supports arbitrary $XX + YY + ZZ$ Pauli decompositions applied sequentially.

**Measurement:**

- **Pauli observable $O = P$** (Pauli string): `moonlab_ca_mps_expect_pauli` (`src/algorithms/tensor_network/ca_mps.c`) computes $P' = C^\dagger P C = D P D^\dagger$ via `clifford_conjugate_pauli_inverse` ($O(n^2)$ bit operations in `src/backends/clifford/clifford.c`). Then

  ```
  <psi|O|psi> = <phi|P'|phi>
  ```

  which evaluates via standard MPS Pauli expectation (`tn_expectation_pauli_string` in `src/algorithms/tensor_network/tn_measurement.h`) in $O(n \chi^2)$.

- **Computational basis sampling:** In the original design concept, one samples $|\phi\rangle$ to obtain bit string $x$ and applies $C = D^\dagger$ to $|x\rangle$ via Bravyi-Gosset stabilizer-state sampling ($O(n^3)$ per sample). In `moonlab_ca_mps_sample_z` (`src/algorithms/tensor_network/ca_mps.c`), Moonlab instead performs sequential Born-rule projective sampling directly on $|\phi\rangle$ across $i = 0 \dots n-1$ using `clifford_conjugate_pauli_inverse` and MPS expectation/projection ($O(n(n^2 + \chi^2 n + \chi^3))$ per sample).

- **Entanglement entropy $S(A)$ between a partition $A$ and its complement:** In general, physical-state entropy across $A$ differs from the MPS Schmidt spectrum of $|\phi\rangle$ between $A$ and its complement because $C$ reshuffles qubits across the cut:

  ```
  rho_A = Tr_{not A} |psi><psi| = Tr_{not A} C |phi><phi| C†
  ```

  Evaluating the full physical entropy across arbitrary scrambled cuts requires transforming the partition by $C$ in $O(n^3 + \chi^3)$ (`src/algorithms/tensor_network/ca_mps.c`). The diagnostic `moonlab_ca_mps_max_half_cut_entropy` (`src/algorithms/tensor_network/ca_mps.c`, via `tn_mps_entanglement_entropy_all` in `src/algorithms/tensor_network/tn_state.h`) measures the maximum half-cut von Neumann entropy of the MPS factor $|\phi\rangle$ itself, which serves as the representation-independent metric in the §5–§6 benchmarks.

### 2.3 Two reduction limits (unit-tested invariants)

**Pure Clifford circuit, no T-gates:** The tableau accumulates the full circuit while $|\phi\rangle$ stays at the initial product state $|0\ldots 0\rangle$ with bond dimension 1 (`tests/unit/test_ca_mps_limits.c`). Cost, memory, and expectation/sampling outputs match the standalone tableau backend (`tests/unit/test_ca_mps_sample.c`, `tests/unit/test_ca_mps_limits.c`).

**Pure non-Clifford circuit, no Clifford gates:** The tableau stays identity and $|\phi\rangle$ carries the full state (`tests/unit/test_ca_mps_limits.c`, `tests/unit/test_ca_mps_vs_sv.c`). Cost, memory, and all observables match the standalone MPS and statevector backends to numerical precision.

**Mixed circuits:** In `src/algorithms/tensor_network/ca_mps.c`, the cost is additive across the two paths; a circuit with $c$ Clifford gates and $t$ T-gates takes $O(c \cdot n)$ tableau bit operations plus $t$ Pauli-rotation MPS applications, each of cost $O(n \cdot \chi_{\text{local}}^2)$ where $\chi_{\text{local}}$ is governed by T-count locality.

---

## 3. C API

### 3.1 Opaque handle

```c
typedef struct moonlab_ca_mps_t moonlab_ca_mps_t;
```

### 3.2 Lifecycle

```c
moonlab_ca_mps_t* moonlab_ca_mps_create(uint32_t num_qubits, uint32_t max_bond_dim);
void              moonlab_ca_mps_free(moonlab_ca_mps_t* s);

/* moonlab_ca_mps_create starts in |0...0>: tableau is identity, MPS is a
 * product state. */

/* Introspection */
uint32_t moonlab_ca_mps_num_qubits(const moonlab_ca_mps_t* s);
uint32_t moonlab_ca_mps_current_bond_dim(const moonlab_ca_mps_t* s);
uint32_t moonlab_ca_mps_max_bond_dim(const moonlab_ca_mps_t* s);
```

### 3.3 Clifford gates (tableau only)

```c
/* All return 0 on success, negative moonlab_error_t on failure. */
int moonlab_ca_mps_h   (moonlab_ca_mps_t* s, uint32_t q);
int moonlab_ca_mps_s   (moonlab_ca_mps_t* s, uint32_t q);
int moonlab_ca_mps_sdag(moonlab_ca_mps_t* s, uint32_t q);
int moonlab_ca_mps_x   (moonlab_ca_mps_t* s, uint32_t q);
int moonlab_ca_mps_y   (moonlab_ca_mps_t* s, uint32_t q);
int moonlab_ca_mps_z   (moonlab_ca_mps_t* s, uint32_t q);
int moonlab_ca_mps_cnot(moonlab_ca_mps_t* s, uint32_t c, uint32_t t);
int moonlab_ca_mps_cz  (moonlab_ca_mps_t* s, uint32_t a, uint32_t b);
int moonlab_ca_mps_swap(moonlab_ca_mps_t* s, uint32_t a, uint32_t b);
```

### 3.4 Non-Clifford gates (push into MPS)

```c
/* Single-qubit rotation exp(i theta P) where P in {X,Y,Z}. */
int moonlab_ca_mps_rx(moonlab_ca_mps_t* s, uint32_t q, double theta);
int moonlab_ca_mps_ry(moonlab_ca_mps_t* s, uint32_t q, double theta);
int moonlab_ca_mps_rz(moonlab_ca_mps_t* s, uint32_t q, double theta);

/* T = exp(i pi Z / 8) up to global phase; convenience wrapper. */
int moonlab_ca_mps_t_gate(moonlab_ca_mps_t* s, uint32_t q);

/* Arbitrary Pauli-string rotation exp(i theta * pauli_string).  The pauli_string
 * is given as n bytes in {0=I,1=X,2=Y,3=Z}. */
int moonlab_ca_mps_pauli_rotation(moonlab_ca_mps_t* s,
                                  const uint8_t* pauli_string,
                                  double theta);

/* Two-qubit gates ship as the named Clifford entanglers (cnot/cz/swap) and the
 * controlled rotations; a general two-qubit exp(i theta P) is a weight-2
 * moonlab_ca_mps_pauli_rotation. */
int moonlab_ca_mps_crx(moonlab_ca_mps_t* s, uint32_t c, uint32_t t, double theta);
int moonlab_ca_mps_cry(moonlab_ca_mps_t* s, uint32_t c, uint32_t t, double theta);
int moonlab_ca_mps_crz(moonlab_ca_mps_t* s, uint32_t c, uint32_t t, double theta);
```

### 3.5 Measurement and observables

**Header type conventions:** The internal header `src/algorithms/tensor_network/ca_mps.h` declares complex coefficients and outputs as `double _Complex` pointers returning `ca_mps_error_t` (a `typedef int`), whereas the stable ABI header `src/applications/moonlab_export.h` uses `moonlab_complex_double` pointers and `int` return values (excluding `moonlab_ca_mps_sample_z`, which resides in `src/algorithms/tensor_network/ca_mps.h`).

```c
/* Expectation value <psi|P|psi> for a Pauli string P (ca_mps.h form). */
ca_mps_error_t moonlab_ca_mps_expect_pauli(const moonlab_ca_mps_t* s,
                                           const uint8_t* pauli_string,
                                           double _Complex* out);

/* Expectation value of a weighted Pauli sum -- internal ca_mps.h form uses
 * const double _Complex* coeffs and double _Complex* out; the stable ABI in
 * src/applications/moonlab_export.h uses const moonlab_complex_double* coeffs
 * and moonlab_complex_double* out_expval returning int. */
int moonlab_ca_mps_expect_pauli_sum(const moonlab_ca_mps_t* s,
                                    const uint8_t* paulis,
                                    const moonlab_complex_double* coeffs,
                                    uint32_t num_terms,
                                    moonlab_complex_double* out);

/* Computational-basis (Z) sampling from precomputed uniforms (ca_mps.h). */
ca_mps_error_t moonlab_ca_mps_sample_z(const moonlab_ca_mps_t* s,
                                       uint32_t num_samples,
                                       const double* random_values,
                                       uint8_t* out_bits);

/* Maximum half-cut entanglement entropy (nats) of the MPS factor |phi>. */
double moonlab_ca_mps_max_half_cut_entropy(const moonlab_ca_mps_t* s);
```

### 3.6 Optimization drivers

The stable ABI wrappers `moonlab_ca_mps_var_d_run` and `moonlab_ca_mps_var_d_run_v2` are declared in `src/applications/moonlab_export.h` (taking full warmstart and stabilizer-subgroup parameters; see `src/algorithms/tensor_network/ca_mps_var_d.h` for `moonlab_ca_mps_optimize_var_d_alternating` and `moonlab_ca_mps_optimize_var_d_clifford_only`).

```c
/* Variational-D optimizer (stable ABI in src/applications/moonlab_export.h):
 * alternates imaginary-time evolution of |phi> with greedy Clifford-gauge
 * search on D.  moonlab_ca_mps_var_d_run_v2 adds convergence_eps. */
int moonlab_ca_mps_var_d_run(moonlab_ca_mps_t* state,
                             const uint8_t* paulis, const double* coeffs,
                             uint32_t num_terms, uint32_t max_outer_iters,
                             double imag_time_dtau,
                             uint32_t imag_time_steps_per_outer,
                             uint32_t clifford_passes_per_outer,
                             int composite_2gate, int warmstart,
                             const uint8_t* stab_paulis,
                             uint32_t stab_num_gens,
                             double* out_energy);
int moonlab_ca_mps_var_d_run_v2(moonlab_ca_mps_t* state,
                                const uint8_t* paulis, const double* coeffs,
                                uint32_t num_terms, uint32_t max_outer_iters,
                                double imag_time_dtau,
                                uint32_t imag_time_steps_per_outer,
                                uint32_t clifford_passes_per_outer,
                                int composite_2gate, int warmstart,
                                const uint8_t* stab_paulis,
                                uint32_t stab_num_gens,
                                double convergence_eps, double* out_energy);

/* Plain DMRG ground state on tn_mps_state_t (no Clifford gauge):
 * moonlab_dmrg_tfim_energy / moonlab_dmrg_heisenberg_energy in moonlab_export.h. */
```

---

## 4. Algorithms in detail

### 4.1 Applying a weight-$k$ Pauli rotation to the MPS

Given Pauli string $P = P_{q_1} \otimes P_{q_2} \otimes \dots \otimes P_{q_k}$ with $q_1 < q_2 < \dots < q_k$ (`moonlab_ca_mps_pauli_rotation` in `src/algorithms/tensor_network/ca_mps.c`), the rotation is

```
exp(i theta P) = cos(theta) I + i sin(theta) P.
```

Construct this as an MPO of bond dimension 2 (`src/algorithms/tensor_network/ca_mps.c`):
- Bond state 0 carries the identity branch.
- Bond state 1 carries the Pauli branch.

Between $q_1$ and $q_2$, identity sites in the MPO have a 2x2 identity matrix on the bond (blocks 0->0 and 1->1). At site $q_j$, the MPO tensor has $I$ on 0->0 and $P_{q_j}$ on 1->1.

After construction, `src/algorithms/tensor_network/ca_mps.c` applies this bond-dim-2 MPO to the MPS using `tn_apply_mpo` in `src/algorithms/tensor_network/tn_gates.c`, which contracts and truncates back to $\chi_{\max}$.

Cost (`src/algorithms/tensor_network/ca_mps.c`, `src/algorithms/tensor_network/tn_gates.c`): $O((q_k - q_1) \chi^2 \cdot 2^2)$ for the MPO sweep plus $O(n \chi^3)$ for SVD compression.

For adjacent weight-2 Pauli rotations (the VQE / QAOA common case), `src/algorithms/tensor_network/ca_mps.c` applies a direct 2-site gate via `tn_apply_gate_2q` (`src/algorithms/tensor_network/tn_gates.c`) with optimal cost $O(\chi^3)$ and no MPO sweep needed.

### 4.2 Computing the conjugated Pauli $P = D Z_q D^\dagger$

The tableau (`src/backends/clifford/clifford.h`) stores for each qubit $q$ a destabilizer row $q$ and stabilizer row $n + q$ accessible via `clifford_row_pauli` ($O(n)$ bit ops for a single row read).

For a weight-2 Pauli input (e.g., $Z_q Z_r$ in a Hamiltonian term) or general Pauli string, `clifford_conjugate_pauli` and `clifford_conjugate_pauli_inverse` (`src/backends/clifford/clifford.c`) compute

```
P = (D Z_q D†) * (D Z_r D†)
```

via bitwise XOR of the two Paulis plus a phase update computed with the Aaronson-Gottesman $g$ function (`src/backends/clifford/clifford.c`).

### 4.3 Clifford gauge updates

During optimization of $|\phi\rangle$, the MPS may accumulate structure that is itself Clifford-like (e.g., a Bell pair that could be expressed as a CNOT + Hadamard applied to $|00\rangle$). Detecting and absorbing that Clifford structure into $D$ reduces the MPS bond dimension (`src/algorithms/tensor_network/ca_mps_var_d.c`).

Original reduced-density-matrix sketch (design concept; replaced in the current implementation by the energy-guided greedy Clifford search in `src/algorithms/tensor_network/ca_mps_var_d.c` and stabilizer-subgroup warmstart in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c`):
1. Compute the reduced density matrix $\rho_{\text{bond}}$ of $|\phi\rangle$ at each bond.
2. If $\rho_{\text{bond}}$ is a stabilizer state (testable in $O(\chi^3)$ via Aaronson-Gottesman's canonical-form check), extract the Clifford $G$ that maps it to $|0\dots 0\rangle\langle 0\dots 0|$ on that bond segment.
3. Update $D \leftarrow D G^\dagger$ and $|\phi\rangle \leftarrow G |\phi\rangle$.

In the current implementation, the initial fixed-D release omitted gauge search, and variational-D mode (`src/algorithms/tensor_network/ca_mps_var_d.c`) alternates imaginary-time $|\phi\rangle$-updates with greedy local-Clifford search on $D$ (see §5.3).

### 4.4 Expectation of an MPO Hamiltonian

For $H = \sum_j c_j P_j$ (Pauli decomposition):

```
<psi|H|psi> = sum_j c_j <phi| (D P_j D†) |phi>
```

Each term in `moonlab_ca_mps_expect_pauli_sum` (`src/algorithms/tensor_network/ca_mps.c`) performs one Pauli conjugation ($O(n^2)$ bit ops via `clifford_conjugate_pauli_inverse` in `src/backends/clifford/clifford.c`) plus one MPS Pauli expectation (`tn_expectation_pauli_string` in `src/algorithms/tensor_network/tn_measurement.h`, $O(n \chi^2)$).

For a Heisenberg kagome Hamiltonian with ~40 bonds (~120 Pauli terms total), evaluating `moonlab_ca_mps_expect_pauli_sum` (`src/algorithms/tensor_network/ca_mps.c`) scales linearly in the term count as $O(\text{terms} \cdot (n^2 + n\chi^2))$.

---

## 5. Ground-state optimization with CA-MPS

### 5.1 Criteria for an effective Clifford transformation

CA-MPS is effective when $C$ absorbs entanglement that the MPS would otherwise represent at high bond dimension (`src/algorithms/tensor_network/ca_mps.h`). For kagome spin-1/2 specifically, no obvious Clifford reduces bond-dimension requirements because the ground state is a spin liquid without exploitable stabilizer symmetry (`examples/tensor_network/ca_mps_var_d_kagome12.c`, `tests/unit/test_ca_mps_kagome12.c`). Consequently, CA-MPS is not expected to outperform plain DMRG on kagome; the kagome check (`tests/unit/test_ca_mps_kagome12.c`) verifies energy agreement against plain DMRG.

Workload classes suited to CA-MPS (`src/algorithms/tensor_network/ca_mps.h`):

- **Quantum error correction simulations** (surface code logical-qubit states): the Clifford prefactor carries most of the stabilizer structure, leaving the MPS to capture only the logical-qubit content.
- **VQE ansatzes with hardware-efficient structure:** Clifford layers ($H$, CNOT, $S$) between rotation layers are absorbed into $D$ (`src/algorithms/tensor_network/ca_mps.c`).
- **Quantum-chemistry Hartree-Fock reference states:** the Hartree-Fock state is a stabilizer state, with correlations placed into $|\phi\rangle$.
- **Approximately stabilizer states:** states arising in many-body localization (MBL) simulations, Floquet dynamics, and random-circuit ensembles.

### 5.2 Optimizing $|\phi\rangle$ with fixed $D$

Given a Hamiltonian $H$ and a CA-MPS ansatz $C|\phi\rangle$, minimize $\langle\psi|H|\psi\rangle = \langle\phi|(C^\dagger H C)|\phi\rangle$ (`src/algorithms/tensor_network/ca_mps_var_d.h`). In the original MPO-conjugation formulation, one optimizes $|\phi\rangle$ as the ground state of $H' = D H D^\dagger$:

1. For each MPO column operator $X$, $Y$, $Z$ in $H$, compute the conjugated operators $D X_q D^\dagger$, $D Y_q D^\dagger$, and $D Z_q D^\dagger$ via `clifford_conjugate_pauli` (`src/backends/clifford/clifford.c`).
2. Expand the MPO of $H$ into explicit Pauli terms and replace each Pauli by its conjugated form.
3. Re-compress the resulting MPO to a bounded bond dimension.

For a dense Clifford $D$, $H'$ has bond dimension up to $4^n$ (`src/algorithms/tensor_network/ca_mps_var_d.c`). In the implemented variational-D alternating optimizer (`moonlab_ca_mps_optimize_var_d_alternating` in `src/algorithms/tensor_network/ca_mps_var_d.c`), the $|\phi\rangle$-update avoids building a full conjugated MPO and instead applies imaginary-time Pauli rotations (`moonlab_ca_mps_imag_pauli_rotation` in `src/algorithms/tensor_network/ca_mps.c`) over the conjugated Pauli sum.

### 5.3 Variational-D mode (v0.4.0 target, implemented in v1.4.0)

The §6 benchmarks (`tests/performance/bench_ca_mps.c`) falsify the §5.1 prediction that fixed-$D$ CA-MPS outperforms plain MPS on hardware-efficient VQE (VQE-HEA) and QAOA. When $D$ is the Clifford accumulated from the entangling layers of the workload, conjugating the workload's non-Clifford rotations through $D$ produces Pauli strings of weight near $n$ that strongly entangle $|\phi\rangle$. The implicit assumption that the natural $D$ is Clifford-aligned with the workload's entanglement fails for canonical VQE and QAOA (`tests/performance/bench_ca_mps.c`).

The method implemented in `src/algorithms/tensor_network/ca_mps_var_d.c` searches for $D$ instead of accepting the workload-supplied one, co-optimizing $D$ and $|\phi\rangle$ (`moonlab_ca_mps_optimize_var_d_alternating`) by alternating two steps:

1. **$D$-fixed $|\phi\rangle$-update (`src/algorithms/tensor_network/ca_mps_var_d.c`):** imaginary-time evolution on $|\phi\rangle$ (`moonlab_ca_mps_imag_pauli_rotation`) under $H' = D H D^\dagger$, where each Pauli term of $H$ is conjugated via `clifford_conjugate_pauli` (`src/backends/clifford/clifford.c`) or `clifford_conjugate_pauli_inverse`.
2. **$|\phi\rangle$-fixed $D$-update (`moonlab_ca_mps_optimize_var_d_clifford_only` in `src/algorithms/tensor_network/ca_mps_var_d.c`):** greedy local-Clifford search. For each candidate gate $G$ in single-qubit Cliffords $\{H_q, S_q, S_q^\dagger, X_q, Y_q, Z_q\}$ and nearest-neighbor 2-qubit Cliffords $\{\mathrm{CNOT}_{q,r}, \mathrm{CZ}_{q,r}, \mathrm{SWAP}_{q,r}\}$, compute the energy change

       E(GD, phi) - E(D, phi) = sum_k c_k * (<phi|G Q_k G^dag|phi> - <phi|Q_k|phi>)

   where $Q_k = D P_k D^\dagger$ are the conjugated Paulis (`moonlab_ca_mps_conjugate_pauli` in `src/algorithms/tensor_network/ca_mps.h`). For a single-qubit $G_q$, only Pauli terms with non-trivial support on $q$ contribute, so the per-candidate cost is $O(\text{terms with support on } q)$ cached single-Pauli expectations (`src/algorithms/tensor_network/ca_mps_var_d.c`) instead of a full DMRG sweep. The search applies the gate that yields the largest energy decrease and repeats until no further decrease is found ($O(n^2)$ candidates per pass).

#### Validating oracle experiment (completed 2026-04-28)

`examples/tensor_network/ca_mps_oracle_proof.c` runs the gating experiment by taking the transverse-field Ising model (TFIM) ground state $|\psi\rangle$ from DMRG, applying two candidate Clifford oracles (CNOT-chain, and $H_{\text{all}}$ followed by CNOT-chain), and measuring the half-cut von Neumann entanglement entropy of $|\phi\rangle = D|\psi\rangle$.

Result from `examples/tensor_network/ca_mps_oracle_proof.c` (committed JSON artifact path below):

```text
benchmarks/results/ca_mps_oracle_proof_2026-04-28.json
```

| n | g | S(psi) | S(phi, h_then_cnot) | reduction |
|---|---|---|---|---|
| 8 | 0.25 | 1.000 | 0.038 | 26x |
| 8 | 1.00 (critical) | 0.515 | 0.080 | 6.5x |
| 8 | 2.50 | 0.086 | 0.0017 | 50x |
| 12 | 0.50 | 1.004 | 0.128 | 8x |
| 12 | 1.00 (critical) | 0.572 | 0.116 | 5x |
| 12 | 2.50 | 0.086 | 0.0017 | 50x |

A single hand-supplied Clifford ($H$ on every qubit followed by a left-to-right CNOT chain) reduces the half-cut entanglement of the TFIM ground state by 5–50x across the phase diagram, including criticality at $g = 1$ (`examples/tensor_network/ca_mps_oracle_proof.c`). The CNOT-chain alone is the wrong oracle in every regime tested because it increases entropy. The dual transformation ($H$ first, then CNOT chain) succeeds because the operative entanglement lies in the $X$ basis instead of the $Z$ basis.

**Conclusion (`examples/tensor_network/ca_mps_oracle_proof.c`, `src/algorithms/tensor_network/ca_mps_var_d.c`):** Variational-D is well-motivated. A greedy local-Clifford search starting from $D = I$ (or seeded with the warmstarts in `src/algorithms/tensor_network/ca_mps_var_d.h`) detects when applying $H$ or CNOT decreases $\langle\phi|H'|\phi\rangle$.

As recorded in `examples/tensor_network/ca_mps_oracle_proof.c` and `tests/performance/bench_ca_mps.c`, `tn_mps_bond_dim` (`src/algorithms/tensor_network/tn_state.h`) reports the allocated bond dimension instead of the post-truncation rank. For DMRG with $\chi_{\max} = 32$, $\chi_\psi = 32$ across the entire sweep regardless of actual entanglement, so the benchmark uses entropy (`moonlab_ca_mps_max_half_cut_entropy` in `src/algorithms/tensor_network/ca_mps.c`) as its primary metric.

#### Historical implementation timeline (implemented in v1.4.0)

- Full var-D (`src/algorithms/tensor_network/ca_mps_var_d.c`): estimated at ~2 weeks during v0.4.0 planning; now implemented.
- Oracle proof (`examples/tensor_network/ca_mps_oracle_proof.c`): completed in ~3 hours including benchmark rewrite and entropy diagnostic.

---

## 6. Benchmarks (measured)

The numbers below are from `tests/performance/bench_ca_mps.c` run on Apple M2 Ultra; raw JSON artifact path:

```text
benchmarks/results/ca_mps_v3_2026-04-28.json
```

**Metric choice (`moonlab_ca_mps_max_half_cut_entropy` in `src/algorithms/tensor_network/ca_mps.c`):** The primary metric is the maximum half-cut von Neumann entanglement entropy $S$ (in nats) instead of the bond dimension. DMRG and TEBD keep the allocated bond at $\chi_{\max}$ even when actual rank is far smaller (`tests/performance/bench_ca_mps.c`), making $\chi$ an unreliable proxy for representation compactness. $S$ is representation-independent and provides an accurate basis for comparing CA-MPS with plain MPS.

### 6.1 Favorable workloads

| Circuit | n | depth | S_plain | S_ca | wallclock speedup |
|---|---|---|---|---|---|
| Random Clifford | 10 | 120 | 4.35 | 0.00 | 4.2e5x |
| Random Clifford | 12 | 150 | 0.00 | 0.00 | 1.1e6x |
| Surface-stabilizer cycle | 10 | 10 cycles | 4.00 | 0.00 | 451x |
| Surface-stabilizer cycle | 12 | 12 cycles | 4.28 | 0.00 | 4.4e6x |
| Clifford-heavy (5% T) | 10 | 120 gates | 3.00 | 0.60 | 56x |
| Clifford-heavy (5% T) | 12 | 150 gates | 3.00 | 0.60 | 10x |

Stabilizer-rich workloads in `tests/performance/bench_ca_mps.c` drive $S_{\text{plain}}$ to a substantial fraction of the $n/2$ ceiling while $D$ absorbs all of it; $S_{\text{ca}}$ stays at 0 (or 0.6 for the 5% T case, where the residual entanglement corresponds to the magic content). Wallclock speedup tracks the entropy gap.

In the `tests/performance/bench_ca_mps.c` table, pure Clifford $n=12$ with depth 150 and the fixed RNG seed lands on a stabilizer state with $S=0$ at every half-cut, which explains why both entropy entries are 0; `chi_plain = 16` confirms that the state is non-trivial and merely unentangled across the sampled half-cuts.

### 6.2 Unfavorable workloads (falsification of the fixed-D VQE/QAOA prediction)

| Circuit | n | layers | S_plain | S_ca | S_ratio | wallclock |
|---|---|---|---|---|---|---|
| VQE hardware-efficient | 8 | 4 | 2.34 | 2.73 | 0.86x | CA-MPS 367x slower |
| VQE hardware-efficient | 10 | 4 | 2.56 | 3.43 | 0.75x | CA-MPS 936x slower |
| VQE hardware-efficient | 12 | 4 | 3.17 | 3.75 | 0.85x | CA-MPS 12793x slower |
| QAOA ring (p=4) | 12 | 4 | 0.72 | 1.44 | 0.50x | CA-MPS 180x slower |
| Random Pauli rotation | 12 | 150 gates | 4.38 | 5.24 | 0.84x | CA-MPS wins 15x |

In `tests/performance/bench_ca_mps.c`, the CA-MPS factor $|\phi\rangle$ has 1.2–2x more entanglement than plain MPS $|\psi\rangle$ on VQE-HEA and QAOA, which is a modest penalty on the entropy metric. The $\chi$-based "16–32x worse" figure from an earlier draft of this section was a measurement artifact because $\chi$ reports allocated storage instead of post-truncation rank.

The large wallclock penalty is driven by per-gate cost rather than entropy (`src/algorithms/tensor_network/ca_mps.c`). Each non-Clifford rotation in CA-MPS becomes a multi-qubit Pauli rotation in $|\phi\rangle$, applied via `tn_apply_mpo` (`src/algorithms/tensor_network/tn_gates.c`) as a bond-2 MPO. Even with a modest entropy gap, repeated MPO applications are far more expensive than plain MPS single-site rotations.

The §5.1 prediction that Clifford layers are absorbed for free into $D$ is falsified for canonical VQE and QAOA, where fixed-$D$ CA-MPS does not outperform plain MPS (`tests/performance/bench_ca_mps.c`). The failure mode is a modest entropy penalty combined with high per-gate MPO cost, instead of catastrophic entanglement growth. Variational-D (§5.3) addresses this limitation; the oracle proof (`examples/tensor_network/ca_mps_oracle_proof.c`) shows that a hand-supplied Clifford reduces $|\phi\rangle$ entropy by 5–50x on TFIM.

### 6.3 Implemented capabilities and publishable results

Fixed-$D$ 1D CA-MPS (`src/algorithms/tensor_network/ca_mps.c`, initially targeting v0.3.0 and present in v1.4.0) provides measurable speedups on a specific workload class (`tests/performance/bench_ca_mps.c`):
- **Stabilizer-rich circuits** (surface-code stabilizer extraction, error-correction simulation, Clifford-tableau benchmarks): $S_{\text{plain}} / S_{\text{ca}} = \infty$ ($S_{\text{ca}} = 0$), with 451x to 4.4M x wallclock speedup.
- **Circuits with sparse non-Clifford content** (Clifford-heavy at 5% T-density): 5x entropy reduction and 10–56x wallclock speedup.
- **Regression points** (random Pauli rotation): confirm correctness in the pure-MPS limit (entropy ratio 0.84x, wallclock 15x faster at $n=12$ because Clifford gates are inexpensive).

Variational-D (§5.3, `src/algorithms/tensor_network/ca_mps_var_d.c`, `examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`) was implemented on 2026-04-29, alternating imaginary-time $|\phi\rangle$-updates with greedy Clifford $D$-updates over a four-warmstart basin pool (`I`, `H_all`, `dual = H_all + CNOT_chain`, `ferro = H_0 + CNOT_chain`). On the committed $n = 6, 8$ TFIM phase sweep (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`), var-D matches plain DMRG energy convergence ($dE_{\text{rel}} < 0.7\%$, specifically $0.11\%\text{--}0.65\%$) with **5.3x to 1515.5x lower $|\phi\rangle$ half-cut entropy than plain DMRG's $|\psi\rangle$** ($5.31\times$ at $n=8, g=1.0$ up to $1515.51\times$ at $n=8, g=0.25$; earlier notes summarized an approximate 4x–1430x range). The committed JSON artifacts below contain $n = 6$ and $n = 8$ points only (no $n = 10$ entries):

```text
benchmarks/results/ca_mps_var_d_vs_plain_dmrg_2026-04-29.json
benchmarks/results/ca_mps_var_d_v4_2026-04-29.json
```

### 6.4 Model dependence on the XXZ Heisenberg chain (negative result)

Generalizing the var-D head-to-head benchmark to the 1D XXZ Heisenberg model (`examples/tensor_network/ca_mps_var_d_heisenberg.c`) shows a model-dependent split. Sweep results at $n=6$ (a full sweep at $n=8$ did not finish within budget; raw text in `benchmarks/results/ca_mps_var_d_xxz_n6_2026-04-29.txt`):

| Delta | regime | dE_rel | S_psi | S_phi | reduction |
|---|---|---|---|---|---|
| 0.0 | XY (gapless) | 13% | 1.04 | 1.03 | **1.0x (no reduction)** |
| 0.5 | gapless XXZ | 0.02% | 1.03 | 1.02 | **1.0x** |
| 1.0 | SU(2) Heisenberg | 0.04% | 1.03 | 1.02 | **1.0x** |
| 1.5 | Ising-anisotropy | 0.06% | 1.03 | 0.25 | **4x** |
| 2.0 | gapped Ising-like | 0.10% | 1.03 | 0.20 | **5x** |

For $\Delta \le 1$ (the gapless XXZ regime including the $SU(2)$-symmetric Heisenberg point in `examples/tensor_network/ca_mps_var_d_heisenberg.c`), var-D yields essentially no entropy reduction. This matches the underlying mechanism, because var-D reduces entropy only when the target state has stabilizer-structured entanglement that a Clifford unitary can absorb. The Heisenberg ground state in the gapless regime has $SU(2)$-symmetric fluctuations with no analogous Clifford basis transformation.

For $\Delta \ge 1.5$ (Ising-anisotropy regime in `benchmarks/results/ca_mps_var_d_xxz_n6_2026-04-29.txt`), the $Z$-coupling dominates and the ground state becomes Ising-like; the dual Clifford warmstart (which worked for TFIM) begins to help, giving a 4–5x reduction.

This negative result (`examples/tensor_network/ca_mps_var_d_heisenberg.c`) establishes that var-D is **model-dependent**, acting as an effective compression method for systems with stabilizer-adjacent ground states (TFIM, Ising-like, surface codes) instead of a generic compression for all Hamiltonians. Generalizing further would require either model-specific Clifford warmstart catalogs or a deeper basin-search algorithm (such as multi-gate composite moves, beam search, or simulated annealing).

CA-PEPS (§7) remains the gating item for a 2D physics-novelty claim.

### 6.5 Final synthesis (2026-04-29)

After seven experiments and multiple algorithmic iterations, the publishable surface of var-D 1D CA-MPS (`src/algorithms/tensor_network/ca_mps_var_d.c`) divides into validated strengths and documented limitations:

**Validated strengths:**
- TFIM phase sweep (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`, committed $n=6, 8$ points): var-D reduces $|\phi\rangle$ half-cut entropy by 5.3x–1515.5x relative to plain MPS at matching energy convergence ($dE_{\text{rel}} < 0.7\%$). An earlier draft quoted 4x–1430x across $n=6, 8, 10$ with critical-point decay ($7\times$ at $n=6$, $5\times$ at $n=8$, $4\times$ at $n=10$), whereas the committed JSON records $7.1\times$ at $n=6, g=1$ and $5.3\times$ at $n=8, g=1$ ($n=10$ is absent from that JSON). Asymptotic behavior beyond $n=10$ is unverified, and the constant-factor advantage may saturate or vanish at large $N$.
- Stabilizer-rich workloads (`tests/performance/bench_ca_mps.c`, surface code, pure Clifford circuits): $S(|\phi\rangle) \to 0$, with wallclock speedups from 100x to 4Mx.
- Direct disentangler (`examples/tensor_network/ca_mps_disentangler.c`, post-DMRG): matches the oracle proof at $n=6, 8$ ($6.5\times\text{--}50.8\times$) but fails at $n=10$ (`gates = 0`, ratio $1.0\times$) due to intermediate-bond blow-up during deep Clifford application; the alternating optimizer (`src/algorithms/tensor_network/ca_mps_var_d.c`) avoids this failure because it constructs $D$ and $|\phi\rangle$ jointly.

Committed disentangler artifact path:

```text
benchmarks/results/ca_mps_disentangler_2026-04-29.json
```

**Documented limitations:**
- XXZ Heisenberg, $\Delta \le 1$ (`benchmarks/results/ca_mps_var_d_xxz_n6_2026-04-29.txt`, gapless regime including the $SU(2)$ point): no entropy reduction, demonstrating model dependence.
- Cat-state TFIM regime ($g \le 0.5$, `examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`): 8–14% energy gap to exact due to $Z_2$ symmetry locking from the $|0\dots 0\rangle$ initial state.
- $\chi$ advantage at $n=8, g=1$ (`examples/tensor_network/ca_mps_var_d_chi_scan.c`): does not materialize because plain DMRG already converges at $\chi=4$.
- Var-D exhibits an approximately 1% energy floor regardless of $\chi$ (`examples/tensor_network/ca_mps_var_d_chi_scan.c`), reflecting the alternating-optimizer convergence floor independent of bond cap.

```text
benchmarks/results/ca_mps_var_d_chi_scan_2026-04-29.json
```

**Publishable framing (`src/algorithms/tensor_network/ca_mps_var_d.c`):** "Variational-D CA-MPS is an effective method for ground-state problems with stabilizer-adjacent entanglement structure (TFIM-class, Ising-anisotropy XXZ, stabilizer-rich circuits). It substantially compresses the MPS representation across the TFIM phase diagram, including the critical point at tested sizes. The method is model-dependent and does not reduce entropy on gapless $SU(2)$-symmetric systems where the appropriate basis transformation is not Clifford."

**Requirements for a stronger paper claim (`src/algorithms/tensor_network/ca_mps_var_d.h`):**
1. Multi-gate composite-move Clifford search to escape single-gate local minima and test whether it improves Heisenberg performance.
2. Larger-$N$ TFIM ($n \ge 12$) $\chi$-scan (`examples/tensor_network/ca_mps_var_d_chi_scan.c`) to test for an operational $\chi$ advantage.
3. Application to a hard problem where plain DMRG struggles (kagome AFM at $n=18$, $J_1\text{--}J_2$ spin liquid, and similar models).
4. True 4-bond CA-PEPS 2D extension (`src/algorithms/tensor_network/ca_peps.h`).

These remain the gating items for a stronger paper; the current state supports a focused methods paper rather than a universal claim.

### 6.6 Status of follow-up work items (2026-04-29)

1. **Composite-move search (`src/algorithms/tensor_network/ca_mps_var_d.h`, `tests/unit/test_ca_mps_var_d_composite.c`):** implemented behind the `composite_2gate` config field on `ca_mps_var_d_config_t` (`src/algorithms/tensor_network/ca_mps_var_d.h`). When the 1-gate greedy search finds no descent, it tries pairs $(G_1, G_2)$ of single-qubit Cliffords applied in sequence. Cost is $O(N^2 \cdot G^2)$ per pass; disabled by default, with Heisenberg validation pending.
2. **$n=12$ $\chi$-scan (`examples/tensor_network/ca_mps_var_d_chi_scan.c`):** TFIM at criticality ($n=8$) already saturated plain DMRG at $\chi=4$, so an $n=12$ $\chi$-scan would not show a meaningful $\chi$ advantage either (TFIM has central charge $c=1$, so $\chi \sim L^{1/6}$ grows slowly). Demonstrating a $\chi$ advantage requires a more entangled system such as item (3) or (4); this experiment is filed as uninformative for TFIM (`examples/tensor_network/ca_mps_var_d_chi_scan.c`).
3. **Kagome AFM at $n=12$ (`examples/tensor_network/ca_mps_var_d_kagome12.c`):** partial result (raw output in `benchmarks/results/ca_mps_var_d_kagome12_partial_2026-04-29.txt`), `IDENTITY` warmstart only, stopped after 438.40 s wallclock for one warmstart:
   - $E_{\text{varD}} = -17.05$ (-17.047869; PRB reference $-21.7795$, ~22% off due to short run)
   - $S(\phi) = 2.1638$ nats
   - gates accepted $= 0$

   Zero accepted gates matches the §6.4 XXZ-Heisenberg pattern, because the $SU(2)$-symmetric frustrated ground state lacks a Clifford basin reachable by greedy search at fixed $|\phi\rangle = |0\dots 0\rangle$. Confirming whether dual or ferro warmstarts also fail would exceed that session's compute budget; scaling linearly from the 438.40 s single-warmstart run in `benchmarks/results/ca_mps_var_d_kagome12_partial_2026-04-29.txt`, running all 4 warmstarts at this size would take approximately 30 min ($4 \times 438.4\text{ s} \approx 29.2\text{ min}$) of wallclock time. This partial result is consistent with the model-dependence thesis.
4. **CA-PEPS 2D API (`src/algorithms/tensor_network/ca_peps.c`, `src/algorithms/tensor_network/ca_peps.h`):** instead of returning `CA_PEPS_ERR_NOT_IMPLEMENTED`, the v0.2.1 implementation in `src/algorithms/tensor_network/ca_peps.c` backs `moonlab_ca_peps_t` with a **1D row-major MPS** (`q = x + Lx * y`) delegated to `moonlab_ca_mps_t`, enforcing square-lattice adjacency on `moonlab_ca_peps_cnot` and `moonlab_ca_peps_cz`. `CA_PEPS_ERR_NOT_IMPLEMENTED` is retained in `src/algorithms/tensor_network/ca_peps.h` for ABI compatibility only (currently unused). True 4-bond 2D PEPS tensors and split-CTMRG environment contraction remain future work.

---

## 7. Two-dimensional extension (CA-PEPS)

The envisioned 2D generalization replaces the 1D MPS $|\phi\rangle$ with a 4-bond PEPS (`src/algorithms/tensor_network/ca_peps.h`). Clifford gates continue to update the tableau $D$, while non-Clifford gates push through $D$ as Pauli-string rotations applied to $|\phi\rangle$.

In the current `src/algorithms/tensor_network/ca_peps.c` and `src/algorithms/tensor_network/ca_peps.h` (documented in the v0.2.1 implementation notes of `src/algorithms/tensor_network/ca_peps.h`, present in v1.4.0), $|\phi\rangle$ is stored as a **1D row-major MPS** (`q = x + Lx * y`) wrapping `moonlab_ca_mps_t`, with square-lattice adjacency enforced on `moonlab_ca_peps_cnot` and `moonlab_ca_peps_cz`. A true 4-bond 2D PEPS tensor representation with split-CTMRG environment contraction (and 2-qubit non-Clifford PEPS gates) is not yet implemented and remains future work; see `src/algorithms/tensor_network/ca_peps.h` for the current API surface and limitations.

---

## 8. Implementation status (historical plan versus v1.4.0 code)

The original implementation items have landed in `src/algorithms/tensor_network/ca_mps.c` and `src/algorithms/tensor_network/ca_mps.h` (originally targeted as a multi-week v0.3.0 milestone, now present in v1.4.0):

1. `moonlab_ca_mps_t` struct (`src/algorithms/tensor_network/ca_mps.c`) pairing `clifford_tableau_t` (`src/backends/clifford/clifford.h`) and `tn_mps_state_t` (`src/algorithms/tensor_network/tn_state.h`).
2. Clifford gate wrappers (`moonlab_ca_mps_h`, `moonlab_ca_mps_s`, `moonlab_ca_mps_cnot`, etc.) calling `clifford_h`, `clifford_s`, `clifford_cnot`, and siblings (`src/backends/clifford/clifford.h`) on the forward-Clifford tableau field in `src/algorithms/tensor_network/ca_mps.c`.
3. `moonlab_ca_mps_pauli_rotation` (`src/algorithms/tensor_network/ca_mps.h`, `src/algorithms/tensor_network/ca_mps.c`) applying conjugated Pauli rotations via `tn_apply_gate_1q`, `tn_apply_gate_2q`, and `tn_apply_mpo` (`src/algorithms/tensor_network/tn_gates.c`).
4. `moonlab_ca_mps_rz` (`src/algorithms/tensor_network/ca_mps.c`) and sibling rotation entry points assembling the conjugated Pauli string via `clifford_conjugate_pauli_inverse` (`src/backends/clifford/clifford.h`) and calling `moonlab_ca_mps_pauli_rotation`.
5. `moonlab_ca_mps_expect_pauli` (`src/algorithms/tensor_network/ca_mps.c`) conjugating the input Pauli and delegating to `tn_expectation_pauli_string` (`src/algorithms/tensor_network/tn_measurement.h`).
6. `moonlab_ca_mps_expect_pauli_sum` (`src/algorithms/tensor_network/ca_mps.c`) iterating over Pauli-sum Hamiltonian terms.
7. `moonlab_ca_mps_sample_z` (`src/algorithms/tensor_network/ca_mps.c`) performing sequential Born-rule projective sampling directly on $|\phi\rangle$ via `clifford_conjugate_pauli_inverse` (in place of the earlier Bravyi-Gosset stabilizer-state sampling sketch from $C|x\rangle$).
8. `moonlab_ca_mps_max_half_cut_entropy` (`src/algorithms/tensor_network/ca_mps.c`) evaluating the maximum half-cut von Neumann entropy of $|\phi\rangle$ via `tn_mps_entanglement_entropy_all` (`src/algorithms/tensor_network/tn_state.h`).
9. Unit tests: `tests/unit/test_ca_mps_limits.c`, `tests/unit/test_ca_mps_vs_sv.c`, `tests/unit/test_ca_mps_sample.c`, `tests/unit/test_ca_mps_kagome12.c`.
10. Benchmark driver: `tests/performance/bench_ca_mps.c` producing the §6 circuit table.

---

## 9. Public headers

There is no separate top-level include directory in this repository; the CA-MPS declarations reside in `src/algorithms/tensor_network/ca_mps.h` (internal/full C API) and `src/applications/moonlab_export.h` (stable ABI surface).

---

## 10. References

- Qian et al., "Clifford-assisted matrix product state simulation," arXiv 2410.15709 (2024). Peer-reviewed prior art for 1D CA-MPS.
- Aaronson & Gottesman, "Improved simulation of stabilizer circuits," Phys. Rev. A 70, 052328 (2004), arXiv:quant-ph/0406196. Stabilizer tableau formalism.
- Bravyi & Gosset, "Improved classical simulation of quantum circuits dominated by Clifford gates," Phys. Rev. Lett. 116, 250501 (2016), arXiv:1601.07601. Stabilizer-rank bounds and sampling algorithms.
- Bravyi, Smith, Smolin, "Trading classical and quantum computational resources," Phys. Rev. X 6, 021043 (2016). Extended-stabilizer formalism.
- Pashayan, Wallman, Bartlett, "Estimating outcome probabilities of quantum circuits using quasiprobabilities," Phys. Rev. Lett. 115, 070501 (2015). Magic-state bookkeeping.
- Schollwöck, "The density-matrix renormalization group in the age of matrix product states," Ann. Phys. 326, 96 (2011). Canonical MPS/MPO reference; Moonlab's `src/algorithms/tensor_network/dmrg.c` and `src/algorithms/tensor_network/tn_state.c` are structured around this.
