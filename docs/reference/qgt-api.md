# Quantum Geometric Tensor (QGT) API Reference

`src/algorithms/quantum_geometry/qgt.h` (include guard `MOONLAB_QGT_H`)
and `src/algorithms/quantum_geometry/qgt.c` implement a momentum-space
topology calculator for parameterized band Hamiltonians. Functions in
`src/algorithms/quantum_geometry/qgt.h` compute Berry curvature [1],
Chern numbers [2,3], Z_2 invariants [4,5], and the Fubini-Study metric
[1] on user-supplied 1D and 2D Bloch Hamiltonians.

In `src/algorithms/quantum_geometry/qgt.h`, the module is at stable-core
status and provides the 2-band core, an n-band path (`qgt_create_nband`,
`qgt_berry_grid_nband`), 4-band topological-insulator models
(`qgt_model_kane_mele`, `qgt_model_bhz`, `qgt_model_hofstadter`), three
gauge-aware 2-band Chern integrators (`qgt_berry_grid`,
`qgt_berry_grid_pt`, `qgt_berry_grid_proj`), and analytic d-vector
curvature helpers (`qgt_dsigma_metric_curvature`,
`qgt_exact_curvature_at`).

For the full bibliography (Provost-Vallee 1980, Berry 1984,
Fukui-Hatsugai-Suzuki 2005, Kane-Mele 2005, Bernevig-Hughes-Zhang
2006, Kitaev 2001, Hofstadter 1976, TKNN 1982, Zak 1989,
Fukui-Hatsugai 2007, Bianco-Resta 2011, Bernevig-Hughes 2013) and
the derivations behind the three integrators see
[`docs/research/quantum_geometry_tensor.md`](../research/quantum_geometry_tensor.md).
For a hands-on walkthrough across six canonical models see
[`docs/tutorials/topological_band_structure.md`](../tutorials/topological_band_structure.md).

## Concepts

For a parameterized pure state $|u(k)\rangle$, the Provost-Vallee
quantum geometric tensor evaluated by `qgt_metric_at` and
`qgt_curvature_at` in `src/algorithms/quantum_geometry/qgt.h` is

```
Q_{mu nu}(k) = <d_mu u | (1 - |u><u|) | d_nu u>
```

whose real symmetric part is the Fubini-Study metric $g_{\mu\nu}$ and
whose imaginary antisymmetric part is $-1/2$ the Berry curvature
$\Omega_{\mu\nu} = -2\,\mathrm{Im}\,Q_{\mu\nu}$ (`qgt_curvature_at`
in `src/algorithms/quantum_geometry/qgt.h`). In 2D, `qgt_berry_grid`
computes the Chern number:

```
C = (1/2 pi) integral_BZ Omega_{xy} d^2 k
```

`src/algorithms/quantum_geometry/qgt.h` implements the
Fukui-Hatsugai-Suzuki (FHS, 2005) discretized plaquette construction
(`qgt_berry_grid`), the parallel-transport gauge variant
(`qgt_berry_grid_pt`), and the gauge-free projector-trace formulation
(`qgt_berry_grid_proj`).

## 2-band 2D systems

```c
typedef void (*qgt_bloch_fn)(const double k[2], void* user,
                             qgt_complex_t h[4]);

qgt_system_t* qgt_create(qgt_bloch_fn f, void* user);
void          qgt_free(qgt_system_t* sys);
```

`qgt_create` wraps a custom Bloch Hamiltonian callback producing a
row-major 2x2 output matrix h (`src/algorithms/quantum_geometry/qgt.h`).
Built-in models in `src/algorithms/quantum_geometry/qgt.h`:

```c
qgt_system_t* qgt_model_qwz(double m);
qgt_system_t* qgt_model_haldane(double t1, double t2,
                                 double phi, double M_stagger);
```

`qgt_model_qwz` yields $C = +1$ for $-2 < m < 0$, $C = -1$ for
$0 < m < 2$, and $C = 0$ otherwise (`src/algorithms/quantum_geometry/qgt.h`).
`qgt_model_haldane` is topological for
$|M| < 3\sqrt{3}\,|t_2 \sin(\phi)|$
(`src/algorithms/quantum_geometry/qgt.h`).

### Berry-grid integrators

Three integrators in `src/algorithms/quantum_geometry/qgt.h` return the
same integer Chern number on a gapped Hamiltonian and differ in
gauge-stability behavior:

```c
typedef struct {
    size_t  N;
    double* berry;     /* row-major N*N plaquette flux array */
    double  chern;     /* (1/2pi) sum F_xy over BZ -- exact integer */
} qgt_berry_grid_t;

int  qgt_berry_grid     (const qgt_system_t* sys, size_t N,
                         qgt_berry_grid_t* out);
int  qgt_berry_grid_pt  (const qgt_system_t* sys, size_t N,
                         qgt_berry_grid_t* out);
int  qgt_berry_grid_proj(const qgt_system_t* sys, size_t N,
                         qgt_berry_grid_t* out);
void qgt_berry_grid_free(qgt_berry_grid_t* g);
```

- `qgt_berry_grid`: original eigenvector FHS path; fast, mature,
  picks the larger-norm branch of two closed-form formulae for the
  lower-band eigenvector (`src/algorithms/quantum_geometry/qgt.h`).
- `qgt_berry_grid_pt`: phase-fixes each eigenvector against its
  predecessor along a kx-major spanning tree; removes LAPACK-gauge
  randomness (`src/algorithms/quantum_geometry/qgt.h`).
- `qgt_berry_grid_proj`: uses the rank-1 projector
  $P = (1 - \hat{h}\cdot\sigma)/2$, gauge-free by construction, and is
  best for problems where gauge sensitivity is suspect
  (`src/algorithms/quantum_geometry/qgt.h`).

Recommended grid size N for `qgt_berry_grid` is 32 for Qi-Wu-Zhang
(QWZ) models and 48-64 for narrower-gap Haldane or Kane-Mele parameters
(`src/algorithms/quantum_geometry/qgt.h`).

### Other 2-band tools

```c
int qgt_metric_at(const qgt_system_t* sys, const double k[2],
                  double dk, double g[4]);
int qgt_wilson_loop(const qgt_system_t* sys,
                    const double* path_k, size_t num_points,
                    double* out_phase);
```

Phase-diagram sweeps over one or two tunable parameters in
`src/algorithms/quantum_geometry/qgt.h`:

```c
typedef qgt_system_t* (*qgt_param_system_fn)(void* user, double param);
typedef qgt_system_t* (*qgt_param_system_2d_fn)(void* user,
                                                  double param_x,
                                                  double param_y);

int qgt_phase_diagram_chern(qgt_param_system_fn factory, void* user,
                             double param_min, double param_max,
                             size_t K, size_t N, int* chern_out);
int qgt_phase_diagram_chern_2d(qgt_param_system_2d_fn factory,
                                void* user,
                                double x_min, double x_max,
                                double y_min, double y_max,
                                size_t Kx, size_t Ky, size_t N,
                                int* chern_out);
```

## 1D 2-band systems

```c
typedef void (*qgt_bloch_1d_fn)(double k, void* user, qgt_complex_t h[4]);

qgt_system_1d_t* qgt_create_1d(qgt_bloch_1d_fn f, void* user);
void             qgt_free_1d(qgt_system_1d_t* sys);

qgt_system_1d_t* qgt_model_ssh(double t1, double t2);
qgt_system_1d_t* qgt_model_kitaev_chain(double t, double mu, double delta);

int qgt_winding_1d(const qgt_system_1d_t* sys, size_t N, double* out_raw);
int qgt_z2_invariant_1d_bdg(const qgt_system_1d_t* sys, int* z2);
```

`qgt_model_ssh` evaluated with `qgt_winding_1d` gives winding $W = +1$
in the topological phase $|t_2| > |t_1|$
(`src/algorithms/quantum_geometry/qgt.h`).  `qgt_model_kitaev_chain`
evaluated with `qgt_z2_invariant_1d_bdg` gives Z_2 = 1 (Majorana edge
modes) for $|\mu| < 2|t|$ (`src/algorithms/quantum_geometry/qgt.h`).

## n-band 2D systems

```c
typedef void (*qgt_bloch_n_fn)(const double k[2], void* user,
                               qgt_complex_t* h);

qgt_system_n_t* qgt_create_nband(qgt_bloch_n_fn f, void* user,
                                  size_t n_bands, size_t n_occupied);
void            qgt_free_nband(qgt_system_n_t* sys);

int qgt_berry_grid_nband(const qgt_system_n_t* sys, size_t N,
                          qgt_berry_grid_t* out);

int qgt_z2_invariant(const qgt_system_n_t* sys, size_t N, int* z2);
int qgt_z2_invariant_pfaffian(const qgt_system_n_t* sys, int* z2);
```

`qgt_berry_grid_nband` uses non-Abelian $U(M)$ link variables
($M = n_{\text{occupied}}$), $U_\mu(k) = \det \langle u_{\text{occ}}(k) | u_{\text{occ}}(k + \delta k_\mu)\rangle$,
and returns the total Chern number of the occupied subspace
(`src/algorithms/quantum_geometry/qgt.h`).  For time-reversal-symmetric
systems the total Chern number is zero, so use `qgt_z2_invariant` or
`qgt_z2_invariant_pfaffian` instead
(`src/algorithms/quantum_geometry/qgt.h`).

`qgt_z2_invariant` requires 4 bands and 2 occupied bands with $S_z$
conservation (Rashba spin-orbit coupling (SOC) = 0), extracting the
upper-left 2x2 spin-up block and returning $|C_{\uparrow}| \bmod 2$
(`src/algorithms/quantum_geometry/qgt.h`). For models with non-zero
Rashba spin-orbit coupling, `qgt_z2_invariant_pfaffian` in
`src/algorithms/quantum_geometry/qgt.h` evaluates the Fu-Kane
time-reversal-invariant momentum (TRIM) product Pfaffian formula
directly without requiring $S_z$ conservation.

### 4-band TI models

```c
qgt_system_n_t* qgt_model_kane_mele(double t, double lambda_so,
                                     double lambda_r, double lambda_v);
qgt_system_n_t* qgt_model_bhz(double A, double B, double M);
qgt_system_n_t* qgt_model_hofstadter(double t,
                                      size_t p, size_t q,
                                      size_t n_occupied);
```

`qgt_model_kane_mele` constructs the 4-band honeycomb model in basis
(A_up, B_up, A_down, B_down) (`src/algorithms/quantum_geometry/qgt.h`).
Its quantum spin Hall (QSH) phase occurs for
$|\lambda_v| < 3\sqrt{3}\,|\lambda_{\text{so}}|$ when Rashba coupling
lambda_r is 0; `qgt_model_kane_mele` currently returns NULL if lambda_r
is non-zero (`src/algorithms/quantum_geometry/qgt.h`).

`qgt_model_bhz` constructs the 4-band square-lattice BHZ model in basis
(s+, p+, s-, p-) with lattice regularization
$M - 2B(2 - \cos k_x - \cos k_y)$
(`src/algorithms/quantum_geometry/qgt.h`). In this regularization,
`qgt_model_bhz` is in the QSH phase for $0 < M/B < 8$ because the
X-corner closings cancel and the M-corner closing at $8B$ re-trivializes
the system (`src/algorithms/quantum_geometry/qgt.h`).

`qgt_model_hofstadter` builds a q-band magnetic Bloch system with flux
$\phi = p/q$ (`src/algorithms/quantum_geometry/qgt.h`).  Passing
n_occupied = 1 selects the lowest band, which carries TKNN Chern number
+1 for the $\phi = 1/q$ model (`src/algorithms/quantum_geometry/qgt.h`).

## Cross-checks

`tests/unit/test_qgt_integrators.c` exercises `qgt_model_qwz` and
`qgt_model_haldane` on all three 2-band integrators.
`tests/unit/test_qgt_vs_chern_marker.c` cross-checks
`qgt_berry_grid_proj` (momentum-space) against
`src/algorithms/topology_realspace/chern_marker.h` (real-space
Bianco-Resta) on QWZ, verifying that both return the same integer for
any gapped Hamiltonian.

`tests/performance/bench_topology_phase_diagrams.c` sweeps each model's
phase parameter in `src/algorithms/quantum_geometry/qgt.h` and emits a
136-record JSON archive for regression-pinned reference data.

## Related modules

- `src/algorithms/topology_realspace/chern_marker.h` and
  `src/algorithms/topology_realspace/chern_marker.c`: Bianco-Resta
  local Chern marker on dense real-space lattices (currently
  QWZ-specific).
- `src/algorithms/topology_realspace/chern_kpm.h` and
  `src/algorithms/topology_realspace/chern_kpm.c`: Chebyshev kernel
  polynomial method (KPM) local Chern marker via tensor networks
  (Antão-Sun-Fumega-Lado 2026).
- `src/algorithms/topology_realspace/chern_fhs.h` and
  `src/algorithms/topology_realspace/chern_fhs.c`: momentum-space FHS
  for direct two-band lattice models (alternative entry point).

## Language bindings

- **Python** (`bindings/python/moonlab/topology.py`): exposes
  chern_qwz_proj, chern_qwz_parallel_transport, kane_mele_z2, bhz_z2,
  kitaev_chain_z2, hofstadter_chern, qwz_chern, berry_grid_qwz,
  berry_grid_haldane, and ssh_winding wrapping
  `src/algorithms/quantum_geometry/qgt.h`.  Curvature-grid variants
  berry_grid_qwz_proj and berry_grid_qwz_pt in
  `bindings/python/moonlab/topology.py` return NumPy float64 arrays for
  plotting and integration cross-checks, validated by
  `bindings/python/tests/test_topology.py`.
- **Rust** (`bindings/rust/moonlab/src/topology.rs`): exposes
  qwz_chern, ssh_winding, ChernKpm, chern_qwz_proj,
  chern_qwz_parallel_transport, kane_mele_z2, bhz_z2, kitaev_chain_z2,
  and hofstadter_chern over `src/algorithms/quantum_geometry/qgt.h`.
  See `bindings/rust/moonlab/examples/topology_demo.rs`.

## See also

- [`docs/research/quantum_geometry_tensor.md`](../research/quantum_geometry_tensor.md):
  module theory, derivations of the three integrators, and the full
  reference bibliography.
- [`docs/tutorials/topological_band_structure.md`](../tutorials/topological_band_structure.md):
  full hands-on walkthrough across SSH, QWZ, Haldane, Kane-Mele,
  BHZ, and Hofstadter with primary-source citations.
- Unit tests in `tests/unit/test_qgt_integrators.c`,
  `tests/unit/test_qgt_vs_chern_marker.c`,
  `tests/unit/test_qgt_exact_curvature.c`, `tests/unit/test_qgt_bhz.c`,
  `tests/unit/test_qgt_kane_mele.c`,
  `tests/unit/test_qgt_kane_mele_rashba.c`,
  `tests/unit/test_qgt_hofstadter.c`,
  `tests/unit/test_qgt_kitaev_chain.c`,
  `tests/unit/test_qgt_phase_diagram.c`, and
  `tests/unit/test_qgt_phase_diagram_2d.c`.
- `examples/topological/qgt_phase_diagrams.py` and
  `bindings/rust/moonlab/examples/topology_demo.rs`: Python and Rust
  worked examples reproducing the phase boundaries.

## References

The bracketed numbers in the body correspond to:

[1] J. P. Provost and G. Vallee, "Riemannian structure on manifolds
    of quantum states", *Commun. Math. Phys.* **76**, 289 (1980).
    Berry-curvature and Fubini-Study metric definitions used in
    `src/algorithms/quantum_geometry/qgt.h`.

[2] T. Fukui, Y. Hatsugai, and H. Suzuki, "Chern numbers in
    discretized Brillouin zone", *J. Phys. Soc. Jpn.* **74**, 1674
    (2005); arXiv:cond-mat/0503172.  Link-variable plaquette
    construction used by `qgt_berry_grid` and `qgt_berry_grid_nband`.

[3] D. J. Thouless, M. Kohmoto, M. P. Nightingale, and M. den Nijs,
    "Quantized Hall conductance in a two-dimensional periodic
    potential", *Phys. Rev. Lett.* **49**, 405 (1982).  TKNN
    Diophantine equation for `qgt_model_hofstadter`.

[4] C. L. Kane and E. J. Mele, "Z_2 topological order and the
    quantum spin Hall effect", *Phys. Rev. Lett.* **95**, 146802
    (2005).  Model used by `qgt_model_kane_mele` and `qgt_z2_invariant`.

[5] A. Y. Kitaev, "Unpaired Majorana fermions in quantum wires",
    *Physics-Uspekhi* **44**, 131 (2001).
    Pfaffian construction used by `qgt_z2_invariant_1d_bdg`.

Additional sources used throughout the module documentation are
listed in [`docs/research/quantum_geometry_tensor.md`](../research/quantum_geometry_tensor.md).
