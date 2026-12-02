# Chern mosaic pipeline status

The Chern-mosaic pipeline reproduces the Antao-Sun-Fumega-Lado (PRL 136, 156601 (2026)) calculation end to end. The Bianco-Resta local marker for site alpha,

    C(alpha) = 2 pi i <alpha| (Q X Y P - P X Y Q) |alpha>,

decomposes into a sequence of matrix product state (MPS) and matrix product operator (MPO) primitives using the kernel polynomial method (KPM).

## Primitives

| Primitive | Status |
|--------------------------------------------------------|----------------------------------|
| MPS linear combination alpha A + beta B | implemented (`mpo_kpm_mps_combine`) |
| MPS x MPO application | implemented (`mpo_kpm_apply_mpo`) |
| Chebyshev moments `<phi\|T_n(H)\|psi>` | implemented (`mpo_kpm_chebyshev_moments`) |
| Scalar `<phi\|sign(H)\|psi>` | implemented (`mpo_kpm_sign_matrix_element`) |
| MPS-level `sign(H)\|ket>` and `P\|ket>` | implemented (`mpo_kpm_apply_sign`, `mpo_kpm_apply_projector`) |
| Diagonal single-site-sum MPO `sum_i f_i O_i` | implemented (`mpo_kpm_diagonal_sum_mpo`) |
| Identity MPO | implemented (`mpo_kpm_identity_mpo`) |
| MPO x MPO multiplication | implemented (`mpo_kpm_mpo_multiply`) |
| MPO linear combination | implemented (`mpo_kpm_mpo_combine`) |
| MPO-level `sign(H_tilde)` | implemented (`mpo_kpm_sign_mpo`) |
| Filled-band projector as MPO | implemented (`mpo_kpm_projector_mpo`) |
| Dense to MPO via successive SVD | implemented (`mpo_kpm_mpo_from_dense`) |
| Qi-Wu-Zhang (QWZ) or 2D tight-binding H as an MPO (finite-automaton) | planned (direct builder at scale) |
| Binary-quantics / QTCI compression for X, Y operators | planned (P5.08 scaling) |
| Full lattice Chern-marker loop | blocked on the two planned items above |

## Implemented primitives and validation

Fourteen commits on `master` extended the pipeline from MPS-only operations to full MPS and MPO primitives, completing bidirectional validation against dense linear algebra on a generic Hermitian Hamiltonian `H`:

- `mpo_kpm_apply_sign` and `mpo_kpm_apply_projector` (`src/algorithms/topology_realspace/mpo_kpm.h`, validated in `tests/unit/test_mpo_kpm.c`) evaluate `P|ket>` at the MPS level to a Jackson-KPM error of ~3e-6 against dense LAPACK at `N_c = 1000`.
- `mpo_kpm_diagonal_sum_mpo` constructs `X-hat`, `Y-hat`, and the number operator as bond-dimension-2 MPOs.
- `mpo_kpm_sign_mpo` and `mpo_kpm_projector_mpo` construct `sign(H)` and `P` as MPOs via the MPO-by-MPO Chebyshev recurrence, achieving a Frobenius-norm error of 2.1e-4 at `N_c = 300` and `chi_max = 32` on an `L = 3` transverse-field Ising model (TFIM).
- **Cross-route consistency:** `mpo_kpm_apply_projector(H, ket)` and `mpo_kpm_apply_mpo(mpo_kpm_projector_mpo(H), ket)` agree on `<ket|P|ket>` to 4e-7.
- `<alpha|Q X P|alpha>` composed from three primitives matches the dense reference to 3.7e-7.
- `mpo_kpm_mpo_from_dense` converts any `2^L x 2^L` Hermitian matrix to an MPO with a roundtrip Frobenius error of 1.2e-15 at `L = 3`.
- **End-to-end self-consistency:** a generic random Hermitian matrix `H` (constructed as `U diag(lam) U^H` with `lam = [-3, -2, -1, -0.5, 0.5, 1, 2, 3]`) passes through dense-to-MPO conversion, MPO Chebyshev projection, and MPO-to-dense reconstruction, matching the LAPACK eigendecomposition-based dense projector to 7.7e-6 with `tr(P) = 4.0000` (four filled states).

## Remaining implementation steps

### QWZ Hamiltonian as an MPO

For the 1D and 2D Qi-Wu-Zhang (QWZ) models, the bond dimension of the Hamiltonian MPO scales with the linear lattice size under snake-ordering because y-direction hops become long-range when flattened to 1D. Moonlab provides a finite-automaton builder for Heisenberg + DMI (`mpo_2d_create`) and a TFIM builder, neither of which accommodates QWZ hop matrices `T_x = (sigma_z + i sigma_x) / 2`. Two implementation paths are available:

- **Planned API (roadmap):** implement a new `mpo_qwz_create` finite-automaton MPO following the pattern of `mpo_tfim_create` (`src/algorithms/tensor_network/dmrg.h`), with on-site $m \sigma_z$ terms, forward and adjoint hops between adjacent MPS sites, and long-range y-hops spanning one row of the snake ordering.
- **Bond-list extension:** cast QWZ into the existing bond-list interface (`mpo_from_bond_list` in `src/algorithms/tensor_network/mpo_2d.h`) after extending it to accept general 2x2 hop matrices in addition to Pauli-pair interactions.

Following the dense-comparison verification pattern in `tests/unit/test_mpo_kpm.c` and `src/algorithms/topology_realspace/mpo_kpm.h`, a verification test for either Planned API (roadmap) builder diagonalizes the resulting MPO in dense form and compares it against a direct QWZ construction on a 2x2 or 3x3 lattice.

### Quantics tensor cross interpolation for position operators and lattice loop

Once the Planned API (roadmap) QWZ builder is implemented on top of `src/algorithms/topology_realspace/mpo_kpm.h`, the complete pipeline takes the following form:

```text
    H_mpo  = mpo_qwz_create(L, m, params);
    X_mpo  = mpo_kpm_diagonal_sum_mpo(N_sites, Z, x_per_site);
    Y_mpo  = mpo_kpm_diagonal_sum_mpo(N_sites, Z, y_per_site);
    P_mpo  = mpo_kpm_projector_mpo(H_mpo, params);
    Q_mpo  = mpo_kpm_mpo_combine(I_mpo, 1.0, P_mpo, -1.0, chi);
    for each alpha in lattice:
        |alpha>    = computational-basis MPS
        |Q X Y P|a = apply_mpo(Q, apply_mpo(X, apply_mpo(Y, apply_mpo(P, alpha))))
        |P X Y Q|a = apply_mpo(P, apply_mpo(X, apply_mpo(Y, apply_mpo(Q, alpha))))
        C(alpha)   = 2 pi i (<alpha|Q X Y P|alpha> - <alpha|P X Y Q|alpha>)
```

Without quantics tensor cross interpolation (QTCI), the MPS chain length equals the full site count, which is tractable for 16 to 64 sites and prohibitive beyond that scale. QTCI compresses the chain to `log_2(N_sites)` qubits with bond dimension governed by the function structure (rank-linear for separable `f(x, y)` and rank-O(1) for smooth modulations), enabling the `10^6`-to-`10^8`-site regime reported in the paper.

`src/algorithms/topology_realspace/mpo_kpm.h` and `src/algorithms/topology_realspace/mpo_kpm.c` are structured so that QTCI position operators serve as drop-in replacements for `mpo_kpm_diagonal_sum_mpo`, preserving the call site while reducing chain length and increasing bond dimension per tensor.

## Reproduction of the sparse-stencil benchmark

Every benchmark in this module writes a provenance manifest (see `docs/benchmarks/reproducible-benchmarks.md`). The sparse-stencil Chern mosaic in `tests/performance/bench_chern_mosaic_hq.c` is reproducible with the following invocation:

```
MOONLAB_CHERN_OUT_PPM=/tmp/chern.ppm \
MOONLAB_MANIFEST_OUT=/tmp/chern_manifest.json \
./build/bench_chern_mosaic_hq \
  --L 64 --n 4 --V0 0.3 --Q 0.8976 --n-cheby 200
```

This command writes a 56 x 56 PPM image, per-site CSV values, and a JSON manifest recording the git SHA and host configuration.
