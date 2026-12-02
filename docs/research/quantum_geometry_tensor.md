# Quantum Geometric Tensor (QGT) module design notes

`src/algorithms/quantum_geometry/qgt.c` and `src/algorithms/quantum_geometry/qgt.h` implement Moonlab's momentum-space topology calculator. The public API (`src/algorithms/quantum_geometry/qgt.h`) includes the three Berry-grid integrators introduced in v0.3.0, the Rashba-capable Pfaffian $Z_2$ invariant added in v0.10.0, and the pointwise continuum geometry path added in v1.2.1 (all present in the v1.4.0 codebase, `VERSION.txt`).

## Scope

The module (`src/algorithms/quantum_geometry/qgt.h`) computes the following quantities:

- Berry curvature $\Omega_{xy}(\mathbf{k}) = -2 \operatorname{Im} Q_{xy}(\mathbf{k})$ and Fubini-Study metric $g_{\mu\nu}(\mathbf{k}) = \operatorname{Re} Q_{\mu\nu}(\mathbf{k})$ of any user-supplied 1D or 2D Bloch Hamiltonian.
- Pointwise continuum $\Omega_{xy}(\mathbf{k})$ and $g_{\mu\nu}(\mathbf{k})$ of a two-band system as a curvature density instead of a plaquette sum, either in closed form from an analytic $\mathbf{d}(\mathbf{k})$ and its momentum gradients (`qgt_dsigma_metric_curvature`, machine-precision with no finite differences) or from any Bloch callback via the projector trace with a central difference of $H$ (`qgt_curvature_at`, accurate to $O(dk^2)$). See the pointwise band geometry section below.
- Integer Chern numbers via the Fukui-Hatsugai-Suzuki (FHS) [3] discrete link-variable construction, generalized to non-Abelian $U(M)$ occupied subspaces in the $n$-band path (`qgt_berry_grid_nband`).
- $Z_2$ invariants for 4-band time-reversal-symmetric (TR-symmetric) systems via both the Fukui-Hatsugai half-Brillouin-zone (half-BZ) and time-reversal-invariant-momentum (TRIM) link-variable path (`qgt_z2_invariant`, covering Kane-Mele [5] and Bernevig-Hughes-Zhang (BHZ) [6]) and the Fu-Kane TRIM-product Pfaffian formula (`qgt_z2_invariant_pfaffian`, introduced in v0.10.0 for arbitrary 4-band TR-symmetric models including non-zero Rashba coupling $\lambda_R$), plus 1D particle-hole-symmetric Bogoliubov-de Gennes (BdG) systems via `qgt_z2_invariant_1d_bdg` (Kitaev [7]).
- Discrete winding number for 1D chiral systems (Su-Schrieffer-Heeger, SSH [4]) via the Zak phase [10] (`qgt_winding_1d`).
- Phase diagrams obtained by sweeping a model's parameter space over one or two dimensions (`qgt_phase_diagram_chern`, `qgt_phase_diagram_chern_2d`).

Explicit scope exclusions and revision notes:

- **Continuum curvature density for more than two bands:** the pointwise path (`qgt_dsigma_metric_curvature`, `qgt_curvature_at`) supports two-band systems only because it relies on the $H(\mathbf{k}) = \mathbf{d}(\mathbf{k})\cdot\boldsymbol\sigma$ decomposition and the rank-1 lower-band projector. The $n$-band path (`qgt_berry_grid_nband` in `src/algorithms/quantum_geometry/qgt.h`) remains discrete (FHS link variables over a $U(M)$ occupied subspace), where the plaquette sum is exactly integer at any finite grid size $N$ once the gap is open [3] and the topological invariant requires no continuum limit.
- **Correction (v0.10.0+):** earlier revisions of this note stated that the full Pfaffian $Z_2$ path for systems breaking $S_z$ symmetry (Kane-Mele with Rashba coupling $\lambda_r \neq 0$) was scheduled for a future release. That path was introduced in v0.10.0 as `qgt_z2_invariant_pfaffian` (`src/algorithms/quantum_geometry/qgt.h`), and `qgt_model_kane_mele` (`src/algorithms/quantum_geometry/qgt.c`) accepts non-zero $\lambda_r$, verified by `tests/unit/test_qgt_kane_mele_rashba.c`.

An earlier revision of this section stated that the module computed no continuum curvature density on the grounds that topological invariants do not require one. Although the Chern number itself does not require a continuum density, callers performing quantum-geometry analysis outside topology (such as metric anisotropy, trace and determinant bounds relating $g$ to $\Omega$, and quantum-metric contributions to transport) need pointwise densities, which the two-band pointwise path (`qgt_dsigma_metric_curvature`, `qgt_curvature_at`) now provides.

## Integrators

Moonlab provides three independent Berry-grid integrators in `src/algorithms/quantum_geometry/qgt.h`, each handling the gauge choice differently while returning the same integer Chern number on a gapped Hamiltonian. A fourth path, added in v1.2.1 (present in v1.4.0, `VERSION.txt`), evaluates the curvature and metric directly at a single momentum point and is described in the next section.

### 1. `qgt_berry_grid` (eigenvector FHS, legacy)

`qgt_berry_grid` computes the lower-band eigenvector in `src/algorithms/quantum_geometry/qgt.c` via a closed-form 2x2 Bloch-sphere parameterization, selecting the larger-norm branch of two complementary formulas to avoid the south-pole singularity.

This closed-form implementation in `src/algorithms/quantum_geometry/qgt.c` switches formulas along the equator $h_z = 0$, which introduces a relative phase between the two branches that can affect plaquettes straddling the boundary. In practice, it produces exact integer Chern numbers for Qi-Wu-Zhang (QWZ), post-fix Haldane, Kane-Mele, BHZ, Kitaev, and Hofstadter models because the half-step grid offset keeps grid points off the zero locus.

### 2. `qgt_berry_grid_pt` (parallel-transport gauge)

`qgt_berry_grid_pt` phase-fixes each eigenvector $u(\mathbf{k})$ in `src/algorithms/quantum_geometry/qgt.c` so that $\langle u(\mathbf{k}_{\text{prev}}) \mid u(\mathbf{k}) \rangle > 0$ (real positive) along a $k_x$-major spanning tree of the Brillouin zone (BZ). This removes the LAPACK eigenvector gauge randomness that would otherwise break FHS plaquette continuity for $n$-band paths using `hermitian_eigen_decomposition`.

The plaquette product along the $k_x = N - 1$ column captures the BZ-wrap holonomy, yielding the integer Chern number.

### 3. `qgt_berry_grid_proj` (projector trace, gauge-free)

`qgt_berry_grid_proj` uses the rank-1 projector $P_-(\mathbf{k}) = (\mathbb{1} - \hat{\mathbf{h}}\cdot\boldsymbol\sigma)/2$ in `src/algorithms/quantum_geometry/qgt.c` as its gauge-invariant primitive. The plaquette holonomy

```
F_xy(k) = -arg Tr[P_-(k) P_-(k+x) P_-(k+x+y) P_-(k+y)]
```

is gauge-free without phase-fixing scaffolding. This canonical Wilson-loop-style construction is recommended for any 2-band Bloch model where gauge sensitivity is a concern.

## Pointwise band geometry (two-band)

Whereas the three grid integrators compute the global Chern number, the pointwise path evaluates the local curvature and metric at a single momentum point for quantum-geometry analysis outside topology. Two entry points (`qgt_dsigma_metric_curvature` and `qgt_curvature_at`) are provided, differing in the representation supplied by the caller.

### `qgt_dsigma_metric_curvature` (closed form from analytic $\mathbf{d}(\mathbf{k})$)

For $H(\mathbf{k}) = \mathbf{d}(\mathbf{k})\cdot\boldsymbol\sigma$, the lower-band QGT (`qgt_dsigma_metric_curvature` in `src/algorithms/quantum_geometry/qgt.c`) is given in closed form by

```
Q_munu = (1/4) [ d_mu dhat . d_nu dhat
                 - i dhat . (d_mu dhat x d_nu dhat) ],   dhat = d/|d|
```

so that

```
g_munu   = (1/4) d_mu dhat . d_nu dhat
Omega_xy = -2 Im Q_xy = (1/2) dhat . (d_x dhat x d_y dhat)
```

which is the skyrmion density of the $\hat{\mathbf{d}}$ texture. Both quantities are $U(1)$-gauge invariant and depend only on $\mathbf{d}$ and $\nabla\mathbf{d}$. Because no eigenvector is formed and no finite difference is taken, the gauge ambiguity handled by the grid integrators does not arise and the result is accurate to machine precision.

The caller supplies $\mathbf{d}$, $\partial_x\mathbf{d}$, and $\partial_y\mathbf{d}$ directly. The two built-in $\mathbf{d}\cdot\boldsymbol\sigma$ models (`qgt_model_qwz` and `qgt_model_haldane`) populate an analytic $\mathbf{d}$-vector at construction so that `qgt_exact_curvature_at` invokes the closed form from a model handle without caller re-derivation, while `qgt_dsigma_at` exposes the vector itself. A system constructed through `qgt_create` can attach its own analytic callback via `qgt_set_dsigma` or leave it unset and use the finite-difference path below; when left unset, `qgt_exact_curvature_at` returns `-3`.

The Haldane model (`qgt_model_haldane` in `src/algorithms/quantum_geometry/qgt.c`) includes an identity component ($2 t_2 \cos(\phi) c_1$) in addition to its $\mathbf{d}\cdot\boldsymbol\sigma$ term. Its $\mathbf{d}$-vector reports only the traceless part because an identity term shifts both bands equally, drops out of the band projectors, and does not enter the band geometry.

### `qgt_curvature_at` (projector trace from any Bloch callback)

For a system specified only through its `qgt_bloch_fn` callback (`src/algorithms/quantum_geometry/qgt.h`), `qgt_curvature_at` (`src/algorithms/quantum_geometry/qgt.c`) evaluates the QGT via the projector trace

```
Q_munu(k) = Tr[ P_- d_mu H P_+ d_nu H ] / (DeltaE)^2,   DeltaE = 2|h(k)|
```

where $P_\pm$ are the exact 2x2 band projectors. Because this routine differentiates the Hamiltonian matrix entries inside `qgt_curvature_at` without differentiating eigenvectors, it remains gauge-free and requires no phase-fixing. However, $\partial_\mu H$ is computed via a central difference in $\mathbf{k}$, so the result is accurate to $O(dk^2)$ instead of machine precision. Callers should use `qgt_dsigma_metric_curvature` when an analytic $\mathbf{d}(\mathbf{k})$ is available and `qgt_curvature_at` otherwise.

### Band touchings

Both `qgt_curvature_at` and `qgt_dsigma_metric_curvature` (`src/algorithms/quantum_geometry/qgt.c`) return `-2` at a band touching, where the geometry is undefined. Both test for gap closure relative to the scale of their inputs instead of comparing against exact zero, using $10^{-12}$ times the Hamiltonian's trace scale for `qgt_curvature_at` (matching `lower_eigvec_2x2`) and $10^{-12}$ times the $L_1$ scale of $\mathbf{d}$ and its gradients for the closed form. Because $g$ and $\Omega$ diverge as the gap closes through the $1/(\Delta E)^2$ factor in $Q$, an absolute-zero check would allow a near-gapless $\mathbf{k}$ point to return a spurious large finite number indistinguishable from a valid measurement.

### Cross-checks

`tests/unit/test_qgt_exact_curvature.c` validates the pointwise path against three independent references: the projector-form QGT constructed from an explicit 2x2 diagonalization (agreement ~1e-16 on QWZ and Haldane), the FHS Chern number obtained by integrating the pointwise $\Omega_{xy}$ over the BZ ($|\text{diff}| < 5\times 10^{-15}$ across QWZ $C = 0, \pm 1$ and the Haldane transition at $\phi = -\pi/2$), and the finite-difference path against the closed form (~1e-9).

## n-band non-Abelian path

`qgt_berry_grid_nband` (`src/algorithms/quantum_geometry/qgt.c`) generalizes FHS to a multi-band occupied subspace by replacing the Abelian $U(1)$ link variable

```
U_mu(k) = <u(k) | u(k + dk_mu)>
```

with the determinant $SU(M)$ link variable

```
U_mu(k) = det <u_occ(k) | u_occ(k + dk_mu)>
```

where $u_{\text{occ}}$ is the $M \times n_{\text{bands}}$ stack of the lowest $M$ occupied eigenvectors. Applying the FHS plaquette holonomy to these determinant link variables yields the total Chern number of the occupied subspace.

For TR-symmetric systems, this total Chern number vanishes by symmetry; callers should use `qgt_z2_invariant` or `qgt_z2_invariant_pfaffian` to compute the $Z_2$ invariant.

## $Z_2$ invariants (spin-Chern, Fukui-Hatsugai, and Pfaffian)

`qgt_z2_invariant` (`src/algorithms/quantum_geometry/qgt.h` and `src/algorithms/quantum_geometry/qgt.c`) requires `n_bands = 4` and `n_occupied = 2`. In v0.3, it used an $S_z$-conserving spin-Chern shortcut that extracted the upper-left 2x2 block of the 4x4 Bloch Hamiltonian; in the current implementation, it computes the Fukui-Hatsugai [11] half-Brillouin-zone $n$-field invariant with TRIM line integrals using determinant link variables.

For canonical Kane-Mele ($\lambda_r = 0$) [5] and BHZ [6], the grid path and the Pfaffian path agree (`tests/unit/test_qgt_kane_mele_rashba.c`). When Rashba coupling is non-zero ($\lambda_r \neq 0$, breaking $S_z$ conservation), `qgt_z2_invariant_pfaffian` (`src/algorithms/quantum_geometry/qgt.h`, introduced in v0.10.0) evaluates the Fu-Kane TRIM-product Pfaffian formula directly on the full 4-band Bloch Hamiltonian without a grid, and `qgt_model_kane_mele` (`src/algorithms/quantum_geometry/qgt.c`) accepts non-zero $\lambda_r$. Both regimes are verified in `tests/unit/test_qgt_kane_mele_rashba.c`.

## $Z_2$ invariant for 1D BdG

`qgt_z2_invariant_1d_bdg` (`src/algorithms/quantum_geometry/qgt.h`) applies to any 2x2 BdG system with vanishing off-diagonal pairing at the TR-invariant momenta $k = 0, \pi$. At those points, the Pfaffian of the 2x2 BdG matrix reduces to the diagonal coefficient, so the Kitaev formula

```
nu = (1 - sgn(M(0)) sgn(M(pi))) / 2
```

is evaluated directly. For the Kitaev p-wave chain (`qgt_model_kitaev_chain` in `src/algorithms/quantum_geometry/qgt.c`), $M(k) = -2t\cos(k) - \mu$ at the TRIM points, giving $\nu = 1$ for $|\mu| < 2|t|$.

## Hamiltonian convention

All built-in models in `src/algorithms/quantum_geometry/qgt.c` use a **primitive-reciprocal-coordinate** parameterization in which $(k_x, k_y) \in [-\pi, \pi]^2$ are components of $\mathbf{k}$ along primitive reciprocal vectors instead of physical Cartesian momenta. Integration over $[-\pi, \pi]^2$ therefore covers exactly one Brillouin zone for the primitive unit cell.

For honeycomb lattices (`qgt_model_haldane`, `qgt_model_kane_mele` in `src/algorithms/quantum_geometry/qgt.c`), the Dirac points in this convention lie at $(0, \pm 2\pi/3)$, distinct from the textbook $(\pm 2\pi/3, 0)$ coordinates that arise in a Cartesian convention. The antisymmetric next-nearest-neighbor (NNN) sum

```
c2(k) = sin(ky) * (1 + 2 cos(kx)) = sin(ky) + sin(ky+kx) + sin(ky-kx)
```

evaluates to $\pm 3\sqrt{3}/2$ at these primitive Dirac points and reproduces the canonical Haldane phase boundary $|M| < 3\sqrt{3}|t_2\sin(\phi)|$.

In v0.2.x, the original $c_2 = \sin(k_x - k_y) - \sin(k_x) + \sin(k_y)$ expression vanished at the primitive Dirac points, preventing the Haldane spin-orbit coupling (SOC) mass term from gapping them (`qgt_model_haldane` in `src/algorithms/quantum_geometry/qgt.c`). This bug was diagnosed in v0.3.0 when two independent gauge-free Chern integrators (`qgt_berry_grid_pt` and `qgt_berry_grid_proj`) agreed on the same incorrect result, isolating the defect upstream in the Hamiltonian definition.

## Cross-check infrastructure

- `tests/unit/test_qgt_integrators.c` runs all three Berry-grid integrators on QWZ and Haldane phase diagrams and verifies mutual agreement.
- `tests/unit/test_qgt_vs_chern_marker.c` cross-checks the momentum-space `qgt_berry_grid_proj` against the real-space Bianco-Resta local Chern marker (`src/algorithms/topology_realspace/chern_marker.h`) on QWZ, confirming that both independent topology calculations produce the same integer at every test point.
- `tests/unit/test_qgt_kane_mele_rashba.c` verifies `qgt_z2_invariant` and `qgt_z2_invariant_pfaffian` across Kane-Mele ($\lambda_r = 0$ and $\lambda_r \neq 0$).
- `tests/performance/bench_topology_phase_diagrams.c` emits a 136-record JSON archive sweeping every QGT model's phase parameter for downstream consumption (paper figures and QGTL submodule pinning).

## References

[1] J. P. Provost and G. Vallee, "Riemannian structure on manifolds of quantum states", *Commun. Math. Phys.* **76**, 289 (1980). Origin of the quantum geometric tensor.

[2] M. V. Berry, "Quantal phase factors accompanying adiabatic changes", *Proc. R. Soc. Lond. A* **392**, 45 (1984). Berry connection and the geometric phase.

[3] T. Fukui, Y. Hatsugai, and H. Suzuki, "Chern numbers in discretized Brillouin zone: Efficient method of computing (spin) Hall conductances", *J. Phys. Soc. Jpn.* **74**, 1674 (2005); arXiv:cond-mat/0503172. Link-variable quantization used in `qgt_berry_grid` and `qgt_berry_grid_nband`.

[4] W. P. Su, J. R. Schrieffer, and A. J. Heeger, "Solitons in polyacetylene", *Phys. Rev. Lett.* **42**, 1698 (1979). SSH chain.

[5] C. L. Kane and E. J. Mele, "Z_2 topological order and the quantum spin Hall effect", *Phys. Rev. Lett.* **95**, 146802 (2005). Kane-Mele model and Z_2 invariant.

[6] B. A. Bernevig, T. L. Hughes, and S.-C. Zhang, "Quantum spin Hall effect and topological phase transition in HgTe quantum wells", *Science* **314**, 1757 (2006). BHZ model.

[7] A. Y. Kitaev, "Unpaired Majorana fermions in quantum wires", *Physics-Uspekhi* **44**, 131 (2001). 1D BdG Z_2 from the Pfaffian-sign product at TR-invariant momenta.

[8] D. R. Hofstadter, "Energy levels and wave functions of Bloch electrons in rational and irrational magnetic fields", *Phys. Rev. B* **14**, 2239 (1976). Hofstadter butterfly.

[9] D. J. Thouless, M. Kohmoto, M. P. Nightingale, and M. den Nijs, "Quantized Hall conductance in a two-dimensional periodic potential", *Phys. Rev. Lett.* **49**, 405 (1982). TKNN Diophantine equation for magnetic sub-band Cherns.

[10] J. Zak, "Berry's phase for energy bands in solids", *Phys. Rev. Lett.* **62**, 2747 (1989). Discrete Zak phase used in `qgt_winding_1d`.

[11] T. Fukui and Y. Hatsugai, "Quantum spin Hall effect in three-dimensional materials: Lattice computation of Z_2 topological invariants", *J. Phys. Soc. Jpn.* **76**, 053702 (2007). Pfaffian Z_2 construction for Rashba-coupled Hamiltonians.

[12] R. Bianco and R. Resta, "Mapping topological order in coordinate space", *Phys. Rev. B* **84**, 241106(R) (2011). Real-space local Chern marker used by the cross-check against `qgt_berry_grid_proj`.

[13] B. A. Bernevig and T. L. Hughes, *Topological Insulators and Topological Superconductors*, Princeton University Press, 2013. Standard textbook reference for the built-in models.
