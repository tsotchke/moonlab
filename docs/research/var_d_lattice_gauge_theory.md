# Variational-D CA-MPS for 1+1D Z₂ lattice gauge theory

Applying variational-$D$ Clifford-Assisted Matrix Product States (CA-MPS) to 1+1D $Z_2$ lattice gauge theory (LGT) determines the conditions under which the Clifford prefactor $D$ absorbs the Gauss-law constraints, leaving the MPS factor $|\phi\rangle$ to represent only the dynamical, gauge-invariant entanglement.

## Setup

The 1+1D $Z_2$ lattice gauge theory with staggered fermions is written as a qubit Hamiltonian on an interleaved chain (matter at even indices, link gauge fields at odd indices) in `src/applications/hep/lattice_z2_1d.h`:

$$
H = -t \sum_{x=0}^{N-2} \bigl[X_{2x} X_{2x+1} X_{2x+2} + Y_{2x} X_{2x+1} Y_{2x+2}\bigr]
    - h \sum_{x=0}^{N-2} Z_{2x+1}
    + \tfrac{m}{2} \sum_{x=0}^{N-1} (-1)^x Z_{2x}
    + \lambda \sum_{x=1}^{N-2} (I - G_x)
$$

with the Gauss-law operator at interior matter site $x$ defined as

$$
G_x \;=\; X_{2x-1}\, X_{2x+1}\, Z_{2x}.
$$

Physical (gauge-law-respecting) states satisfy $G_x|\psi\rangle = |\psi\rangle$ for all $x$ (`z2_lgt_1d_gauss_law_pauli` in `src/applications/hep/lattice_z2_1d.h`). The penalty term $\lambda \sum (I - G_x)$ enforces this constraint energetically as $\lambda \to \infty$ (see the exact gauge-invariant kinetic rewrite implemented in `src/applications/hep/lattice_z2_1d.c`, described below).

## Theoretical basis for variational-D compression

The interior Gauss-law operators $\{G_x\}$ (`z2_lgt_1d_gauss_law_pauli` in `src/applications/hep/lattice_z2_1d.h`) are mutually commuting weight-3 Pauli operators that generate a stabilizer subgroup of the $n$-qubit Pauli group ($n = 2N - 1$). By standard Aaronson-Gottesman tableau theory, there exists a Clifford unitary $D$ such that

$$
D^\dagger G_x D \;=\; Z_{q(x)}
$$

for a set of stabilizer-representative qubits $q(x)$, constructed explicitly by `moonlab_ca_mps_apply_stab_subgroup_warmstart` in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`. Under that $D$, the gauge-invariant subspace coincides with the subspace where $Z_{q(x)} = +1$, pinning those qubits to $|0\rangle$ so that the gauge-invariant degrees of freedom reside on the remaining $n - (N-2) = N + 1$ qubits.

When variational-$D$ finds such a $D$ (or starts from `moonlab_ca_mps_apply_stab_subgroup_warmstart` in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`), $|\phi\rangle = D^\dagger|\psi\rangle$ has support only on the dynamical qubits. Its entanglement entropy therefore satisfies $S(|\phi\rangle) \le \log(2^{(N+1)/2}) = \frac{N+1}{2} \log 2$, which is strictly smaller than the $\frac{2N-1}{2} \log 2$ bound on the plain $|\psi\rangle$ entropy.

## Theorem (provisional)

**Claim.** For the gauge-invariant ground state $|\psi_{\text{phys}}\rangle$ of the $Z_2$ LGT Hamiltonian (`src/applications/hep/lattice_z2_1d.h`), there exists a Clifford $D \in \mathcal{C}_n$ (constructed via `moonlab_ca_mps_apply_stab_subgroup_warmstart` in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`) such that

$$
S\bigl(D^\dagger |\psi_{\text{phys}}\rangle\bigr) \;\leq\; \log_2 \dim(\text{gauge-invariant subspace}) / 2
\;=\; \tfrac{1}{2}(N+1)
$$

whereas the plain Schmidt entropy of $|\psi_{\text{phys}}\rangle$ itself can saturate $(2N-1)/2$.

**Proof sketch.** The $(N - 2)$ Gauss-law generators are independent commuting Paulis (`z2_lgt_1d_gauss_law_pauli` in `src/applications/hep/lattice_z2_1d.h`). By the Aaronson-Gottesman normal-form theorem, there exists a Clifford $D$ mapping them to $N - 2$ single-qubit $Z$ operators. Under that mapping, gauge-invariant states factorize as $|0\ldots 0\rangle_{q_1\ldots q_{N-2}} \otimes |\widetilde{\phi}\rangle$ on the remaining $N + 1$ qubits. The half-cut entropy of a tensor product equals the entropy of its non-trivial factor, which is bounded by the smaller half's dimension, $\lfloor(N+1)/2\rfloor \cdot \log 2$. ∎

## Empirical results without gauge-aware warmstarts (2026-04-30)

The Hamiltonian builder resides in `src/applications/hep/lattice_z2_1d.c` and `src/applications/hep/lattice_z2_1d.h`, with the benchmark driver in `examples/hep/z2_gauge_var_d.c`. An initial run (`benchmarks/results/z2_lgt_var_d_partial_2026-04-30.txt`) at $N = 4$ matter sites (7 qubits total), $t = 1$, $m = 0.5$, and $\lambda = 5$, using the standard four-warmstart var-D pool designed for TFIM, produced the following results:

| h | E_varD | S(|φ⟩) | S(|ψ⟩) plain | ratio | Gauss violation |
|---|---|---|---|---|---|
| 0.25 | -10.87 | 1.92 | 1.00 | 1.93 | 2.5e-02 |
| 0.50 | -11.58 | 1.11 | 1.00 | 1.12 | 4.0e-02 |

Raw output is recorded in `benchmarks/results/z2_lgt_var_d_partial_2026-04-30.txt`. The full $h$ sweep did not complete within the session's compute budget because $n=7$ with composite-2-gate moves requires approximately 5 minutes of wallclock time per point.

**The empirical ratio exceeds 1**, meaning that $|\phi\rangle$ has higher entropy than plain $|\psi\rangle$ in `benchmarks/results/z2_lgt_var_d_partial_2026-04-30.txt`. This reflects the same model-dependence pattern observed in the gapless XXZ Heisenberg regime; the existing four warmstarts (`I`, `H_all`, `dual = H_all + CNOT-chain`, `ferro = H_0 + CNOT-chain`) in `src/algorithms/tensor_network/ca_mps_var_d.h` are tailored to TFIM, and none corresponds to the gauge-fixing Clifford for $Z_2$ LGT. Greedy local search (`src/algorithms/tensor_network/ca_mps_var_d.h`) starting from those warmstarts cannot reach the Aaronson-Gottesman normal-form Clifford because doing so requires $O(N)$ consecutive moves whose initial steps increase energy.

The 2–4% Gauss-law violation in `benchmarks/results/z2_lgt_var_d_partial_2026-04-30.txt` indicates that $\lambda = 5$ does not sharply enforce the constraint. Increasing $\lambda$ would tighten energetic enforcement without resolving the entropy barrier, which motivated `moonlab_ca_mps_apply_stab_subgroup_warmstart` in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`.

## Gauge-aware warmstarts

Because $D_{\text{gauge}}$ exists analytically while greedy local search cannot discover it from TFIM warmstarts (`benchmarks/results/z2_lgt_var_d_partial_2026-04-30.txt`), the direct solution is to construct $D_{\text{gauge}}$ analytically (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`).

For 1D $Z_2$ LGT, the Aaronson-Gottesman normal-form Clifford that diagonalizes $\{G_x\}$ is constructed as follows (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c`):

1. Represent $\{G_x\}$ as rows of a binary symplectic matrix.
2. Apply Gaussian elimination over $\mathbb{F}_2$ using elementary Clifford column operations (Hadamard on a column, CNOT on column pairs, and phase swaps).
3. Collect the accumulated Clifford circuit as $D_{\text{gauge}}$.

Classical construction requires $O(k \cdot n^2)$ tableau operations and $O(n^2)$ gates in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c` (bounded by $O(n^3)$ for general stabilizer subgroups). An automated builder accepts the $\{G_x\}$ Pauli strings and emits the gate sequence. This became a fifth warmstart in the `ca_mps_warmstart_t` enum (`src/algorithms/tensor_network/ca_mps_var_d.h`), originally proposed under the design-note name `CA_MPS_WARMSTART_GAUGE_FIX` and implemented as `CA_MPS_WARMSTART_STABILIZER_SUBGROUP` (`moonlab_ca_mps_apply_stab_subgroup_warmstart` in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`), parameterized by an arbitrary commuting stabilizer subgroup.

With $D_{\text{gauge}}$ supplied (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`), the predicted behavior is $S(|\phi\rangle) \to \text{constant} + O(\sqrt{h^2 + m^2})$ without growth in $N$, rendering $Z_2$ LGT tractable for classical MPS in the gauge-invariant subspace.

## Strategic alignment

This construction connects to the program's existing theory work:

- ***paper_T1_bps_qgt_dictionary***: the gauge-fixing Clifford corresponds to a Bogomol'nyi-Prasad-Sommerfield (BPS) reduction map on moduli space, as both reduce the configuration space to the constrained physical subspace via either a discrete (Clifford) or continuous (BPS) projection.
- ***paper_T2_homotopy_unification***: the $\{G_x\}$ stabilizer subgroup at fixed boundary parities is the discrete remnant of the Gauss-law constraint algebra, and its $H^1$ cohomology classifies inequivalent gauge sectors, connecting directly to $\pi_1$ of the configuration space.
- **Track A SaaS demonstration vignette**: Moonlab provides the mathematical formulation, the Pauli-sum builder (`src/applications/hep/lattice_z2_1d.c`), the demonstration driver (`examples/hep/z2_gauge_var_d.c`), and the stabilizer-subgroup warmstart (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c`).

## Status

| Component | Status |
|---|---|
| Pauli-sum builder (`src/applications/hep/lattice_z2_1d.c`) | ✅ implemented, unit-tested |
| Gauss-law operator accessor | ✅ implemented, unit-tested |
| Wilson-line operator accessor | ✅ implemented, unit-tested |
| Demo driver (var-D vs plain MPS) | ✅ implemented, partial results |
| Math write-up | ✅ this document |
| Gauge-aware warmstart $D_{\text{gauge}}$ | ✅ implemented, unit-tested (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c`, `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`, `tests/unit/test_gauge_warmstart.c`) |
| Exactly gauge-invariant kinetic terms | ✅ implemented; `src/applications/hep/lattice_z2_1d.c` uses $K_x = (-t/2) X_{2x} Y_{2x+1} Y_{2x+2} + (+t/2) Y_{2x} Y_{2x+1} X_{2x+2}$ with term-by-term $[K_x, G_y] = 0$ pinned by `tests/unit/test_z2_lgt_pauli_sum.c`. |
| Theorem proof (full) | ⏳ open theory item |
| Cross-check vs exact diagonalization | ⏳ pending |
| Larger N (N=6, N=8) | ⏳ tractable now that the warmstart is implemented |

## Gauge-aware warmstart $D_{\text{gauge}}$

The construction $D_{\text{gauge}}$ is implemented in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c` and `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h` as `moonlab_ca_mps_apply_stab_subgroup_warmstart` and exposed through the var-D alternating-loop configuration (`src/algorithms/tensor_network/ca_mps_var_d.h`) as the enum value `CA_MPS_WARMSTART_STABILIZER_SUBGROUP`.

**Algorithm (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c`):** Symplectic Gauss-Jordan elimination on the Pauli tableau (Aaronson-Gottesman 2004). The $k$ commuting generators are encoded as a $(k, 2n+1)$ $\mathbb{F}_2$ matrix $[X \mid Z \mid r]$. Column operations apply Clifford gates ($H$, $S$, CNOT) to the tableau and accumulate in a gate log, while row operations multiply generators at no gate cost. After elimination, the tableau reduces to $\{ Z_{q_0}, \ldots, Z_{q_{k-1}} \}$ with phase bits $r_p$. The computational-basis state $|b\rangle$ with $b_{q_p} = r_p$ lies in the $+1$ eigenspace of every transformed generator. The preparation circuit is the inverse-and-reversed gate log applied to $|b\rangle$, which is reached from $|0^n\rangle$ by $X$ gates on the negative-phase pivots. Total cost (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c`) is $O(n^2)$ gates applied to `state->D` (the CA-MPS Clifford prefactor), absorbing them into the Clifford layer without MPS cost.

The unit test `tests/unit/test_gauge_warmstart.c` verifies five properties:

1. Bell stabilizers $\{XX, ZZ\}$ yield $\langle XX\rangle = \langle ZZ\rangle = +1$.
2. GHZ-3 stabilizers $\{XXX, ZZI, IZZ\}$ yield all three expectations equal to $+1$.
3. The four interior Gauss-law operators of an $N=4$ 1+1D $Z_2$ LGT (7 qubits) yield all four expectations equal to $+1$.
4. Anti-commuting input $\{X_0, Z_0\}$ is rejected with `CA_MPS_ERR_INVALID`.
5. The full var-D entry path with `CA_MPS_WARMSTART_STABILIZER_SUBGROUP` produces a state in the gauge sector immediately after the warmstart phase.

## Exact Hamiltonian gauge invariance

The empirical driver (`examples/hep/z2_gauge_var_d.c`) reports four Gauss-law-violation columns per $h$:

- `Gviol_plain`: plain-MPS final state.
- `Gviol_id`: var-D with `IDENTITY` warmstart, final state.
- `Gviol_gw_init`: var-D with `STABILIZER_SUBGROUP` warmstart, immediately after warmstart and before any imaginary-time evolution.
- `Gviol_gw_fin`: same run, after the full alternating loop.

`Gviol_gw_init` (`examples/hep/z2_gauge_var_d.c`) is at machine zero by construction because the warmstart projects directly into the gauge sector. Earlier prereleases of this example showed `Gviol_gw_fin` drifting to $O(10^{-2})$ under imaginary-time evolution because the kinetic terms in the LGT Hamiltonian ($X_{2x} X_{2x+1} X_{2x+2}$ and $Y_{2x} X_{2x+1} Y_{2x+2}$) anti-commuted with $G_x = X_{2x-1} Z_{2x} X_{2x+1}$ term-by-term; $X_{2x}$ and $Z_{2x}$ anti-commuted as the sole non-trivial overlap, producing odd anti-commutation parity. Consequently, the penalty $\lambda (I - G_x)$ enforced gauge invariance only energetically instead of as an exact symmetry of the Hamiltonian.

The implementation in `src/applications/hep/lattice_z2_1d.c` replaces those kinetic Pauli strings with the gauge-invariant pair obtained by inserting the $Z_2$ link operator $U_{2x+1} = X_{2x+1}$ into the Jordan-Wigner (JW) expansion. Combining the link operator with the JW string $Z_{2x+1}$ yields $XZ = -iY$ on the link qubit, and Hermitian symmetrization of the resulting hop gives

```
K_x = -(t/2) X_{2x} Y_{2x+1} Y_{2x+2} + (t/2) Y_{2x} Y_{2x+1} X_{2x+2}
```

For each piece, the anti-commutation count with $G_x = X Z X$ (qubits $2x-1, 2x, 2x+1$) in `src/applications/hep/lattice_z2_1d.c` is even:

- $XYY$ vs $G_x$: qubit $2x$ has $X$ vs $Z$ (anti-commutes) and qubit $2x+1$ has $Y$ vs $X$ (anti-commutes), giving count 2 (commutes).
- $YYX$ vs $G_x$: qubit $2x$ has $Y$ vs $Z$ (anti-commutes) and qubit $2x+1$ has $Y$ vs $X$ (anti-commutes), giving count 2 (commutes).

The same parity holds with $G_{x+1} = X Z X$ on qubits $2x+1, 2x+2, 2x+3$, so both pieces commute term-by-term (`src/applications/hep/lattice_z2_1d.c`). The full Hamiltonian therefore preserves the gauge sector exactly, rendering the $\lambda$ penalty redundant for physics in the $+1$ sector and keeping `Gviol_gw_fin` at machine zero throughout the alternating loop.

`tests/unit/test_z2_lgt_pauli_sum.c` verifies term-by-term commutativity directly in the Pauli-byte representation, along with the absence of $XXX$ and $YXY$ terms and the presence of $XYY$ and $YYX$ terms with half-amplitude coefficients.

For Hamiltonians whose kinetic terms cannot be rewritten in this gauge-invariant form, a future gauge-aware var-D inner loop could restrict the greedy Clifford search to gates $g$ for which $g D g^\dagger$ preserves commutation with every generator. This remains an open research item and is not required for $Z_2$ LGT.

## Generalization beyond Z₂

The warmstart algorithm (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`) is model-independent; it accepts any list of commuting Pauli generators on $n$ qubits and emits an $O(n^2)$ Clifford circuit. Candidate extensions (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`) include:

- **Surface and toric code stabilizers:** plaquette and star operators are 4-qubit Pauli strings that commute by construction.
- **Repetition and color codes:** standard Calderbank-Shor-Steane (CSS) codes.
- **$Z_N$ gauge theories with $N > 2$:** single-qudit Cliffords (clock and shift gates) replace qubit Cliffords while retaining the symplectic-elimination structure.
- **Continuous-symmetry sectors via stabilizer projection:** selecting an abelian commuting subgroup of the symmetry algebra allows the warmstart to project into a fixed irreducible representation.

## Appendix: formal derivation of the entropy bound

The Hilbert space of $n = 2N - 1$ qubits has dimension $2^n$ (`src/applications/hep/lattice_z2_1d.h`). The Gauss-law projector

$$
P_{\text{phys}} = \prod_{x=1}^{N-2} \frac{I + G_x}{2}
$$

projects onto the gauge-invariant subspace. Because the $G_x$ are independent commuting stabilizers, $P_{\text{phys}}$ has rank $2^{n - (N-2)} = 2^{N+1}$.

A Clifford unitary $D$ is an isomorphism of the Pauli group up to phases and preserves its symplectic structure. By the Aaronson-Gottesman theorem, any commuting subgroup of the Pauli group can be mapped by Clifford conjugation to a subgroup of single-qubit $Z$ operators, so that

$$
\exists D : D^\dagger G_x D = Z_{q(x)}, \quad x = 1, \ldots, N-2,
$$

with $q(1), \ldots, q(N-2)$ distinct qubit indices. Consequently,

$$
P_{\text{phys}} = D \prod_x \frac{I + Z_{q(x)}}{2} D^\dagger = D |0\rangle\langle 0|_{q(\cdot)} \otimes I_{\text{rest}} D^\dagger.
$$

Any gauge-invariant state (`src/applications/hep/lattice_z2_1d.h`) therefore factorizes as

$$
|\psi_{\text{phys}}\rangle = D \bigl(|0\rangle^{\otimes (N-2)}_{q(\cdot)} \otimes |\widetilde\phi\rangle_{\text{rest}}\bigr)
$$

so $D^\dagger|\psi_{\text{phys}}\rangle$ has support only on the $N + 1$ dynamical qubits. The half-cut entropy of $D^\dagger|\psi_{\text{phys}}\rangle$ is bounded by $\log_2 2^{\lfloor (N+1)/2 \rfloor} = \lfloor (N+1)/2 \rfloor \cdot \log 2$ nats, compared with the plain $|\psi_{\text{phys}}\rangle$ half-cut entropy, which can saturate $\log_2 2^{\lfloor n/2 \rfloor} = \lfloor (2N-1)/2 \rfloor \cdot \log 2$ nats (nearly twice as large for small $N$ and growing twice as fast with $N$).

**Implementation note:** The original design note concluded by listing $D_{\text{gauge}}$ as an open task; that construction has since been implemented as `moonlab_ca_mps_apply_stab_subgroup_warmstart` in `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.c` and `src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`, exposed via `CA_MPS_WARMSTART_STABILIZER_SUBGROUP` in `src/algorithms/tensor_network/ca_mps_var_d.h`, and verified by `tests/unit/test_gauge_warmstart.c`.
