# QGT module — design notes

`src/algorithms/quantum_geometry/qgt.c` and
`src/algorithms/quantum_geometry/qgt.h` implement moonlab's
momentum-space topology calculator.  This document captures the design
choices behind the public API (`src/algorithms/quantum_geometry/qgt.h`),
including the three Berry-grid integrators introduced in v0.3.0, the
Rashba-capable Pfaffian $Z_2$ invariant added in v0.10.0, and the
pointwise continuum geometry path added in v1.2.1 (all shipped in the
current v1.4.0 codebase, `VERSION.txt`).

## Scope

What the module computes (`src/algorithms/quantum_geometry/qgt.h`):

- Berry curvature $\Omega_{xy}(\mathbf{k}) = -2 \operatorname{Im} Q_{xy}(\mathbf{k})$
  and Fubini-Study metric $g_{\mu\nu}(\mathbf{k}) = \operatorname{Re} Q_{\mu\nu}(\mathbf{k})$
  of any user-supplied 1D or 2D Bloch Hamiltonian.
- The *pointwise continuum* $\Omega_{xy}(\mathbf{k})$ and
  $g_{\mu\nu}(\mathbf{k})$ of a two-band system, as a curvature density
  rather than a plaquette sum: in closed form from an analytic
  $\mathbf{d}(\mathbf{k})$ and its momentum gradients
  (`qgt_dsigma_metric_curvature`, machine-precision, no finite difference
  anywhere), or from any Bloch callback via the projector trace with a
  central difference of $H$ itself (`qgt_curvature_at`, accurate to
  $O(dk^2)$).  See the fourth section below.
- Integer Chern numbers via the Fukui-Hatsugai-Suzuki [3] discrete
  link-variable construction, generalised to non-Abelian U(M)
  occupied subspaces in the n-band path (`qgt_berry_grid_nband`).
- $Z_2$ invariants for 4-band time-reversal-symmetric systems via both
  the Fukui-Hatsugai half-BZ / TRIM link-variable path
  (`qgt_z2_invariant`, covering Kane and Mele [5] and BHZ [6]) and the
  Fu-Kane TRIM-product Pfaffian formula (`qgt_z2_invariant_pfaffian`,
  shipped in v0.10.0 for arbitrary 4-band TR-symmetric models including
  non-zero Rashba $\lambda_R$), plus 1D particle-hole-symmetric BdG
  systems via `qgt_z2_invariant_1d_bdg` (Kitaev [7]).
- Discrete winding number for 1D chiral systems (SSH [4]) via the
  Zak phase [10] (`qgt_winding_1d`).
- Phase diagrams obtained by sweeping a model's parameter space over
  one or two dimensions (`qgt_phase_diagram_chern`,
  `qgt_phase_diagram_chern_2d`).

What the module does *not* compute, and why:

- A continuum curvature density for systems with more than two bands.
  The pointwise path above (`qgt_dsigma_metric_curvature`,
  `qgt_curvature_at`) is two-band only: it rests on the
  $H(\mathbf{k}) = \mathbf{d}(\mathbf{k})\cdot\boldsymbol\sigma$
  decomposition and the rank-1 lower-band projector.
  The n-band path (`qgt_berry_grid_nband` in
  `src/algorithms/quantum_geometry/qgt.h`) stays discrete (FHS link
  variables over a U(M) occupied subspace), where the plaquette sum is
  exactly integer at any finite $N$ once the gap is open [3] and the
  topological answer needs no continuum limit.
- *Correction (v0.10.0+):* earlier revisions of this note stated that
  the full Pfaffian $Z_2$ path for systems breaking $S_z$ symmetry
  (Kane-Mele with Rashba coupling $\lambda_r \neq 0$) was scheduled for
  a future release.  That path shipped in v0.10.0 as
  `qgt_z2_invariant_pfaffian` (`src/algorithms/quantum_geometry/qgt.h`),
  and `qgt_model_kane_mele` (`src/algorithms/quantum_geometry/qgt.c`)
  accepts non-zero $\lambda_r$, verified by
  `tests/unit/test_qgt_kane_mele_rashba.c`.

An earlier revision of this section stated that the module computes
no continuum curvature density at all, on the grounds that the
invariant does not need one.  That is right about the *invariant* and
wrong about the module: the density is what a caller wants for
quantum-geometry work that is not a Chern number -- metric
anisotropy, the trace/determinant bounds relating $g$ to $\Omega$,
quantum-metric contributions to transport -- and the two-band
pointwise path (`qgt_dsigma_metric_curvature`, `qgt_curvature_at`) now
supplies it.

## Integrators

We ship three independent Berry-grid integrators in
`src/algorithms/quantum_geometry/qgt.h`, each handling the gauge
problem differently.  All return the same integer Chern on a gapped
Hamiltonian.  A fourth path, added in v1.2.1 (present in v1.4.0,
`VERSION.txt`), is not a grid integrator at all: it evaluates the
curvature and metric *at a point*, and is described in the section after
them.

### 1. `qgt_berry_grid` — eigvec FHS (legacy)

Computes the lower-band eigenvector in
`src/algorithms/quantum_geometry/qgt.c` via a closed-form 2x2
Bloch-sphere parametrisation; picks the larger-norm of two complementary
formulae to avoid the formula's south-pole singularity.  Fast and
mature.

The closed-form in `src/algorithms/quantum_geometry/qgt.c` has a known
issue: the formula switching boundary is the equator $h_z = 0$, and
switching introduces a relative phase between the two formulas that can
affect plaquettes straddling the boundary.  In practice this works
correctly for QWZ, post-fix Haldane, Kane-Mele, BHZ, Kitaev, and
Hofstadter — the half-step grid offset keeps grid points off the
formula's exact zero locus.

### 2. `qgt_berry_grid_pt` — parallel-transport gauge

Phase-fixes each eigenvector $u(\mathbf{k})$ in
`src/algorithms/quantum_geometry/qgt.c` so that
$\langle u(\mathbf{k}_{\text{prev}}) \mid u(\mathbf{k}) \rangle > 0$
(real positive) along a $k_x$-major spanning tree of the BZ.  Removes
the LAPACK-eigvec-gauge randomness that would otherwise break the FHS
plaquette continuity for n-band paths going through
`hermitian_eigen_decomposition`.

The plaquette product on the $k_x = N - 1$ column captures the BZ-wrap
holonomy; this is the integer Chern.

### 3. `qgt_berry_grid_proj` — projector trace (gauge-free)

Uses the rank-1 projector
$P_-(\mathbf{k}) = (\mathbb{1} - \hat{\mathbf{h}}\cdot\boldsymbol\sigma)/2$
in `src/algorithms/quantum_geometry/qgt.c` as the gauge-invariant
primitive.  The plaquette holonomy

```
F_xy(k) = -arg Tr[P_-(k) P_-(k+x) P_-(k+x+y) P_-(k+y)]
```

is gauge-free without any phase-fix scaffolding.  This is the
canonical Wilson-loop-style construction.  Recommended for any 2-band
Bloch model where gauge sensitivity is suspect.

## Pointwise band geometry (two-band)

The three integrators above answer "what is the Chern number".  The
pointwise path answers "what is the curvature and the metric *here*",
which is what quantum-geometry work outside topology needs.  Two
entry points (`qgt_dsigma_metric_curvature` and `qgt_curvature_at`),
differing in what the caller can supply.

### `qgt_dsigma_metric_curvature` — closed form from analytic $\mathbf{d}(\mathbf{k})$

For $H(\mathbf{k}) = \mathbf{d}(\mathbf{k})\cdot\boldsymbol\sigma$,
the lower-band QGT (`qgt_dsigma_metric_curvature` in
`src/algorithms/quantum_geometry/qgt.c`) is exactly

```
Q_munu = (1/4) [ d_mu dhat . d_nu dhat
                 - i dhat . (d_mu dhat x d_nu dhat) ],   dhat = d/|d|
```

so

```
g_munu   = (1/4) d_mu dhat . d_nu dhat
Omega_xy = -2 Im Q_xy = (1/2) dhat . (d_x dhat x d_y dhat)
```

the skyrmion density of the $\hat{\mathbf{d}}$ texture.  Both are
$U(1)$-gauge invariant and depend only on $\mathbf{d}$ and
$\nabla\mathbf{d}$: no eigenvector is ever formed, so the gauge problem
the three integrators each work around does not arise, and there is no
finite difference of any kind.  The result is machine-precision.

The caller supplies $\mathbf{d}$, $\partial_x\mathbf{d}$ and
$\partial_y\mathbf{d}$ directly.  The two built-in
$\mathbf{d}\cdot\boldsymbol\sigma$ models carry theirs:
`qgt_model_qwz` and `qgt_model_haldane` populate an analytic d-vector at
construction, so `qgt_exact_curvature_at` reaches the closed form from a
model handle without the caller re-deriving anything, and
`qgt_dsigma_at` exposes the vector itself.  A system built through
`qgt_create` attaches its own with `qgt_set_dsigma`, or leaves it unset
and uses the finite-difference path below; the unset case returns -3
rather than guessing.

Haldane (`qgt_model_haldane` in `src/algorithms/quantum_geometry/qgt.c`)
carries an identity component ($2 t_2 \cos(\phi) c_1$) on top of its
$\mathbf{d}\cdot\boldsymbol\sigma$ part.  The d-vector reports only
the traceless part: an identity term shifts both bands equally, drops out
of the band projectors, and therefore does not enter the geometry at all.

### `qgt_curvature_at` — projector trace from any Bloch callback

For a system known only through its qgt_bloch_fn callback
(`src/algorithms/quantum_geometry/qgt.h`), the same tensor comes from
the projector form (`qgt_curvature_at` in
`src/algorithms/quantum_geometry/qgt.c`):

```
Q_munu(k) = Tr[ P_- d_mu H P_+ d_nu H ] / (DeltaE)^2,   DeltaE = 2|h(k)|
```

with $P_\pm$ the exact 2x2 band projectors.  This differentiates the
*Hamiltonian matrix entries* inside `qgt_curvature_at`, never the
eigenvector, so it is still gauge-free and needs no phase-fixing —
but $\partial_\mu H$ comes from a central difference in $\mathbf{k}$,
so the result is $O(dk^2)$-accurate rather than machine-exact.  Use it
when there is no analytic $\mathbf{d}(\mathbf{k})$; use
`qgt_dsigma_metric_curvature` when there is.

### Band touchings

Both entry points (`qgt_curvature_at` and `qgt_dsigma_metric_curvature`
in `src/algorithms/quantum_geometry/qgt.c`) return -2 at a band
touching, where the geometry is genuinely undefined, and both test for
it *relative to the scale of their inputs* rather than against an exact
zero — $10^{-12}$ times the Hamiltonian's trace scale for
`qgt_curvature_at`, matching `lower_eigvec_2x2`, and $10^{-12}$ times
the L1 scale of $\mathbf{d}$ and its gradients for the closed form.
$g$ and $\Omega$ both diverge as the gap closes ($Q$ carries a
$1/(\Delta E)^2$ factor), so an absolute-zero test would let a
near-gapless $\mathbf{k}$ return an enormous finite number that a
caller cannot tell from a measurement.

### Cross-checks

`tests/unit/test_qgt_exact_curvature.c` pins the pointwise path
against three independent references: the projector-form QGT built
from an explicit 2x2 diagonalisation (agreement ~1e-16 on QWZ and
Haldane); the FHS Chern number, by integrating the pointwise
$\Omega_{xy}$ over the BZ ($|\text{diff}| < 5\times 10^{-15}$ across
QWZ $C = 0, \pm 1$ and the Haldane transition at $\phi = -\pi/2$); and
the finite-difference path against the closed form (~1e-9).

## n-band non-Abelian path

`qgt_berry_grid_nband` (`src/algorithms/quantum_geometry/qgt.c`)
generalises FHS to a multi-band occupied subspace by replacing the
Abelian U(1) link variable

```
U_mu(k) = <u(k) | u(k + dk_mu)>
```

with the determinant SU(M) link

```
U_mu(k) = det <u_occ(k) | u_occ(k + dk_mu)>
```

where $u_{\text{occ}}$ is the $M \times n_{\text{bands}}$ stack of the
lowest $M$ occupied eigenvectors.  The plaquette holonomy is the same
FHS formula on these det-link variables; it gives the total Chern of the
occupied subspace.

For TR-symmetric systems this total Chern is zero by construction; in
that case use `qgt_z2_invariant` or `qgt_z2_invariant_pfaffian` for the
$Z_2$ invariant.

## $Z_2$ invariants (spin-Chern / Fukui-Hatsugai / Pfaffian)

`qgt_z2_invariant` (`src/algorithms/quantum_geometry/qgt.h` and
`src/algorithms/quantum_geometry/qgt.c`) requires n_bands = 4 and
n_occupied = 2.  In v0.3 it used an $S_z$-conserving spin-Chern
shortcut extracting the upper-left 2x2 block of the 4x4 Bloch
Hamiltonian; in the current implementation it computes the Fukui and
Hatsugai [11] half-Brillouin-zone $n$-field invariant with TRIM line
integrals using determinant link variables.

For canonical Kane-Mele ($\lambda_r = 0$) [5] and BHZ [6], both the
grid path and the Pfaffian path agree (`tests/unit/test_qgt_kane_mele_rashba.c`).
When Rashba coupling is non-zero ($\lambda_r \neq 0$, breaking $S_z$
conservation), `qgt_z2_invariant_pfaffian`
(`src/algorithms/quantum_geometry/qgt.h`, shipped in v0.10.0) evaluates
the Fu-Kane TRIM-product Pfaffian formula directly on the full 4-band
Bloch Hamiltonian without a grid, and `qgt_model_kane_mele`
(`src/algorithms/quantum_geometry/qgt.c`) accepts non-zero $\lambda_r$;
both regimes are pinned in `tests/unit/test_qgt_kane_mele_rashba.c`.

## $Z_2$ invariant for 1D BdG

`qgt_z2_invariant_1d_bdg` (`src/algorithms/quantum_geometry/qgt.h`)
works on any 2x2 BdG system with vanishing off-diagonal pairing at the
TR-invariant momenta $k = 0, \pi$.  At those points the Pfaffian of the
2x2 BdG matrix reduces to the diagonal coefficient, so the Kitaev
formula

```
nu = (1 - sgn(M(0)) sgn(M(pi))) / 2
```

is implemented directly.  For Kitaev p-wave (`qgt_model_kitaev_chain` in
`src/algorithms/quantum_geometry/qgt.c`): $M(k) = -2t\cos(k) - \mu$ at
the TRIM points, giving $\nu = 1$ for $|\mu| < 2|t|$.

## Hamiltonian convention

All built-in models in `src/algorithms/quantum_geometry/qgt.c` use a
**primitive-reciprocal-coordinate** parametrisation: $(k_x, k_y) \in
[-\pi, \pi]^2$ are components of $\mathbf{k}$ along primitive reciprocal
vectors, NOT physical Cartesian momenta.  Integration over $[-\pi, \pi]^2$
covers exactly one Brillouin zone for the primitive unit cell.

For honeycomb lattices (`qgt_model_haldane`, `qgt_model_kane_mele` in
`src/algorithms/quantum_geometry/qgt.c`) the actual Dirac points in this
convention are at $(0, \pm 2\pi/3)$ — NOT the textbook $(\pm 2\pi/3, 0)$
points that arise from a different (Cartesian) convention.  The
antisymmetric NNN sum

```
c2(k) = sin(ky) * (1 + 2 cos(kx)) = sin(ky) + sin(ky+kx) + sin(ky-kx)
```

evaluates to $\pm 3\sqrt{3}/2$ at these primitive Dirac points and gives
the canonical Haldane phase boundary $|M| < 3\sqrt{3}|t_2\sin(\phi)|$.

This was a real bug in v0.2.x: the original
$c_2 = \sin(k_x - k_y) - \sin(k_x) + \sin(k_y)$ form vanished at the
actual Dirac points, leaving the Haldane SOC mass term unable to gap
them (`qgt_model_haldane` in `src/algorithms/quantum_geometry/qgt.c`).
The bug was diagnosed in v0.3.0 by building two independent gauge-free
Chern integrators (`qgt_berry_grid_pt`, `qgt_berry_grid_proj`) that all
agreed on the same "wrong" answer — pointing upstream of the integrator
at the Hamiltonian itself.

## Cross-check infrastructure

- `tests/unit/test_qgt_integrators.c` runs all three Berry-grid
  integrators on QWZ + Haldane phase diagrams; they must all agree.
- `tests/unit/test_qgt_vs_chern_marker.c` cross-checks the
  momentum-space `qgt_berry_grid_proj` against the real-space
  Bianco-Resta local Chern marker (`src/algorithms/topology_realspace/chern_marker.h`) on QWZ; two
  completely independent topology calculations land on the same
  integer at every test point.
- `tests/unit/test_qgt_kane_mele_rashba.c` pins `qgt_z2_invariant` and
  `qgt_z2_invariant_pfaffian` across Kane-Mele ($\lambda_r = 0$ and
  $\lambda_r \neq 0$).
- `tests/performance/bench_topology_phase_diagrams.c` emits a
  136-record JSON archive sweeping every QGT model's phase parameter
  for downstream consumption (paper figures, QGTL submodule pinning).

## References

[1] J. P. Provost and G. Vallee, "Riemannian structure on manifolds
    of quantum states", *Commun. Math. Phys.* **76**, 289 (1980).
    Origin of the quantum geometric tensor.

[2] M. V. Berry, "Quantal phase factors accompanying adiabatic
    changes", *Proc. R. Soc. Lond. A* **392**, 45 (1984).  Berry
    connection and the geometric phase.

[3] T. Fukui, Y. Hatsugai, and H. Suzuki, "Chern numbers in
    discretized Brillouin zone: Efficient method of computing
    (spin) Hall conductances", *J. Phys. Soc. Jpn.* **74**, 1674
    (2005); arXiv:cond-mat/0503172.  Link-variable quantisation
    used in `qgt_berry_grid` and `qgt_berry_grid_nband`.

[4] W. P. Su, J. R. Schrieffer, and A. J. Heeger, "Solitons in
    polyacetylene", *Phys. Rev. Lett.* **42**, 1698 (1979).  SSH
    chain.

[5] C. L. Kane and E. J. Mele, "Z_2 topological order and the
    quantum spin Hall effect", *Phys. Rev. Lett.* **95**, 146802
    (2005).  Kane-Mele model and Z_2 invariant.

[6] B. A. Bernevig, T. L. Hughes, and S.-C. Zhang, "Quantum spin
    Hall effect and topological phase transition in HgTe quantum
    wells", *Science* **314**, 1757 (2006).  BHZ model.

[7] A. Y. Kitaev, "Unpaired Majorana fermions in quantum wires",
    *Physics-Uspekhi* **44**, 131 (2001).  1D BdG Z_2 from the
    Pfaffian-sign product at TR-invariant momenta.

[8] D. R. Hofstadter, "Energy levels and wave functions of Bloch
    electrons in rational and irrational magnetic fields",
    *Phys. Rev. B* **14**, 2239 (1976).  Hofstadter butterfly.

[9] D. J. Thouless, M. Kohmoto, M. P. Nightingale, and M. den Nijs,
    "Quantized Hall conductance in a two-dimensional periodic
    potential", *Phys. Rev. Lett.* **49**, 405 (1982).  TKNN
    Diophantine equation for magnetic sub-band Cherns.

[10] J. Zak, "Berry's phase for energy bands in solids",
    *Phys. Rev. Lett.* **62**, 2747 (1989).  Discrete Zak phase
    used in `qgt_winding_1d`.

[11] T. Fukui and Y. Hatsugai, "Quantum spin Hall effect in
    three-dimensional materials: Lattice computation of Z_2
    topological invariants", *J. Phys. Soc. Jpn.* **76**, 053702
    (2007).  Pfaffian Z_2 construction for Rashba-coupled
    Hamiltonians.

[12] R. Bianco and R. Resta, "Mapping topological order in
    coordinate space", *Phys. Rev. B* **84**, 241106(R) (2011).
    Real-space local Chern marker used by the cross-check against
    `qgt_berry_grid_proj`.

[13] B. A. Bernevig and T. L. Hughes, *Topological Insulators and
    Topological Superconductors*, Princeton University Press, 2013.
    Standard textbook reference for the built-in models.
