/**
 * @file quantum_ml_substrate.c
 * @brief D11 Quantum AI & General ML Native Substrate.
 */

#include "quantum_ml_substrate.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t ml_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double ml_uniform(uint64_t* s) {
    return (double)(ml_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* =========================================================================
 * Fast Dense Gate Primitives for Exact Reverse-Mode Adjoint Differentiation
 * ========================================================================= */

static void apply_ry_vec(size_t dim, double _Complex* v, size_t q, double theta) {
    double c = cos(0.5 * theta), s = sin(0.5 * theta);
    size_t step = (size_t)1u << q;
    for (size_t base = 0; base < dim; base += 2u * step) {
        for (size_t i = 0; i < step; ++i) {
            double _Complex a = v[base + i], b = v[base + i + step];
            v[base + i]        = c * a - s * b;
            v[base + i + step] = s * a + c * b;
        }
    }
}

static void apply_rz_vec(size_t dim, double _Complex* v, size_t q, double theta) {
    double _Complex em = cexp(-0.5 * I * theta);
    double _Complex ep = conj(em);
    size_t step = (size_t)1u << q;
    for (size_t base = 0; base < dim; base += 2u * step) {
        for (size_t i = 0; i < step; ++i) {
            v[base + i]        *= em;
            v[base + i + step] *= ep;
        }
    }
}

static void apply_cnot_vec(size_t dim, double _Complex* v, size_t ctrl, size_t targ) {
    size_t cm = (size_t)1u << ctrl;
    size_t tm = (size_t)1u << targ;
    for (size_t idx = 0; idx < dim; ++idx) {
        if ((idx & cm) && !(idx & tm)) {
            size_t partner = idx | tm;
            double _Complex t = v[idx];
            v[idx] = v[partner];
            v[partner] = t;
        }
    }
}

/* Compute exact adjoint gradient 2 * Re(<lam | (-i/2 * P_q) | phi>) for RY (P=Y) or RZ (P=Z)!
 * Notice: d/dtheta RY(theta) = (-i/2 * Y) * RY(theta), where (-i/2 * Y) |0> = +0.5|1>, (-i/2 * Y) |1> = -0.5|0>!
 *         d/dtheta RZ(theta) = (-i/2 * Z) * RZ(theta), where (-i/2 * Z) |0> = -0.5i|0>, (-i/2 * Z) |1> = +0.5i|1>! */
static double adjoint_grad_ry(size_t dim, const double _Complex* lam, const double _Complex* phi, size_t q) {
    size_t step = (size_t)1u << q;
    double acc = 0.0;
    for (size_t base = 0; base < dim; base += 2u * step) {
        for (size_t i = 0; i < step; ++i) {
            double _Complex p0 = phi[base + i], p1 = phi[base + i + step];
            double _Complex l0 = lam[base + i], l1 = lam[base + i + step];
            /* (-i/2 Y) [p0; p1] = [-0.5*p1; +0.5*p0] */
            double _Complex ip = conj(l0) * (-0.5 * p1) + conj(l1) * (0.5 * p0);
            acc += 2.0 * creal(ip);
        }
    }
    return acc;
}

static double adjoint_grad_rz(size_t dim, const double _Complex* lam, const double _Complex* phi, size_t q) {
    size_t step = (size_t)1u << q;
    double acc = 0.0;
    for (size_t base = 0; base < dim; base += 2u * step) {
        for (size_t i = 0; i < step; ++i) {
            double _Complex p0 = phi[base + i], p1 = phi[base + i + step];
            double _Complex l0 = lam[base + i], l1 = lam[base + i + step];
            /* (-i/2 Z) [p0; p1] = [-0.5i*p0; +0.5i*p1] */
            double _Complex ip = conj(l0) * (-0.5 * I * p0) + conj(l1) * (0.5 * I * p1);
            acc += 2.0 * creal(ip);
        }
    }
    return acc;
}

/* Add scale*G*src to dst, for G=(-i/2)P.  These helpers are used by the
 * exact forward-over-reverse HVP below. */
static void add_ry_generator(size_t dim, const double _Complex* src, double _Complex* dst, size_t q, double scale) {
    size_t step = (size_t)1u << q;
    for (size_t base = 0; base < dim; base += 2u * step) {
        for (size_t i = 0; i < step; ++i) {
            double _Complex a = src[base + i], b = src[base + i + step];
            dst[base + i]        += scale * (-0.5 * b);
            dst[base + i + step] += scale * ( 0.5 * a);
        }
    }
}

static void add_rz_generator(size_t dim, const double _Complex* src, double _Complex* dst, size_t q, double scale) {
    size_t step = (size_t)1u << q;
    for (size_t base = 0; base < dim; base += 2u * step) {
        for (size_t i = 0; i < step; ++i) {
            double _Complex a = src[base + i], b = src[base + i + step];
            dst[base + i]        += scale * (-0.5 * I * a);
            dst[base + i + step] += scale * ( 0.5 * I * b);
        }
    }
}

/* =========================================================================
 * 1. Batched vmap + Exact Reverse-Mode Adjoint vjp & HVP
 * ========================================================================= */

int moonlab_ml_qnn_forward_backward_batch(
    size_t batch_size,
    size_t num_qubits,
    size_t depth,
    const double* inputs,
    const double* params,
    const double* grad_out,
    double* out_expectations,
    double* out_grad_inputs,
    double* out_grad_params) {
    if (batch_size == 0u || num_qubits == 0u || num_qubits > 14u || depth == 0u ||
        !inputs || !params || !out_expectations) return -1;

    size_t dim = (size_t)1u << num_qubits;
    size_t nparams = depth * num_qubits * 2u;
    for (size_t i = 0; i < batch_size * num_qubits; ++i) {
        if (!isfinite(inputs[i]) || (grad_out && !isfinite(grad_out[i]))) return -1;
    }
    for (size_t i = 0; i < nparams; ++i) {
        if (!isfinite(params[i])) return -1;
    }
    if (out_grad_params) memset(out_grad_params, 0, nparams * sizeof(double));
    if (out_grad_inputs) memset(out_grad_inputs, 0, batch_size * num_qubits * sizeof(double));

    double _Complex* phi = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double _Complex* lam = grad_out ? (double _Complex*)malloc(dim * sizeof(double _Complex)) : NULL;
    if (!phi || (grad_out && !lam)) { free(phi); free(lam); return -1; }

    for (size_t b = 0; b < batch_size; ++b) {
        const double* xb = &inputs[b * num_qubits];
        memset(phi, 0, dim * sizeof(double _Complex));
        phi[0] = 1.0;

        /* Forward pass: depth layers of [RY(x_q) -> RY(th0) -> RZ(th1) -> ring CNOT] */
        for (size_t l = 0; l < depth; ++l) {
            for (size_t q = 0; q < num_qubits; ++q) {
                apply_ry_vec(dim, phi, q, xb[q]);
                apply_ry_vec(dim, phi, q, params[(l * num_qubits + q) * 2u + 0u]);
                apply_rz_vec(dim, phi, q, params[(l * num_qubits + q) * 2u + 1u]);
            }
            if (num_qubits > 1u) {
                for (size_t q = 0; q < num_qubits; ++q) {
                    apply_cnot_vec(dim, phi, q, (q + 1u) % num_qubits);
                }
            }
        }

        /* Exact Pauli-Z expectations y[b, q] = <phi | Z_q | phi> */
        for (size_t q = 0; q < num_qubits; ++q) {
            double ez = 0.0;
            size_t mask = (size_t)1u << q;
            for (size_t idx = 0; idx < dim; ++idx) {
                double p = creal(phi[idx]) * creal(phi[idx]) + cimag(phi[idx]) * cimag(phi[idx]);
                ez += (idx & mask) ? -p : p;
            }
            out_expectations[b * num_qubits + q] = ez;
        }

        if (!grad_out) continue;

        /* Reverse-mode Adjoint pass: |lam> = (sum_q grad_out[b, q] * Z_q) |phi> */
        const double* gb = &grad_out[b * num_qubits];
        for (size_t idx = 0; idx < dim; ++idx) {
            double diag_o = 0.0;
            for (size_t q = 0; q < num_qubits; ++q) {
                diag_o += ((idx >> q) & 1u) ? -gb[q] : gb[q];
            }
            lam[idx] = diag_o * phi[idx];
        }

        /* Uncompute gates in exact reverse order, accumulating dL/dtheta AND dL/dx simultaneously! */
        for (size_t l = depth; l-- > 0;) {
            if (num_qubits > 1u) {
                for (size_t q = num_qubits; q-- > 0;) {
                    apply_cnot_vec(dim, phi, q, (q + 1u) % num_qubits);
                    apply_cnot_vec(dim, lam, q, (q + 1u) % num_qubits);
                }
            }
            for (size_t q = num_qubits; q-- > 0;) {
                size_t p_idx = (l * num_qubits + q) * 2u;
                double th_z = params[p_idx + 1u];
                double th_y = params[p_idx + 0u];
                /* 1) RZ(th_z): d/dth_z acts on state AFTER RZ (since [Z, RZ]=0!) */
                if (out_grad_params) out_grad_params[p_idx + 1u] += adjoint_grad_rz(dim, lam, phi, q);
                apply_rz_vec(dim, phi, q, -th_z);
                apply_rz_vec(dim, lam, q, -th_z);
                /* 2) RY(th_y): d/dth_y */
                if (out_grad_params) out_grad_params[p_idx + 0u] += adjoint_grad_ry(dim, lam, phi, q);
                apply_ry_vec(dim, phi, q, -th_y);
                apply_ry_vec(dim, lam, q, -th_y);
                /* 3) Input encoding RY(x_q): exact analytic dL/dx[b, q] (NO finite differences!) */
                if (out_grad_inputs) out_grad_inputs[b * num_qubits + q] += adjoint_grad_ry(dim, lam, phi, q);
                apply_ry_vec(dim, phi, q, -xb[q]);
                apply_ry_vec(dim, lam, q, -xb[q]);
            }
        }
    }

    free(phi);
    free(lam);
    return 0;
}

int moonlab_ml_qnn_hvp(
    size_t num_qubits,
    size_t depth,
    const double* input,
    const double* params,
    const double* vec_v,
    double* out_hvp) {
    if (num_qubits == 0u || num_qubits > 14u || depth == 0u ||
        !input || !params || !vec_v || !out_hvp) return -1;
    if (depth > SIZE_MAX / (num_qubits * 2u)) return -1;
    size_t np = depth * num_qubits * 2u;
    if (np > SIZE_MAX / sizeof(double)) return -1;
    for (size_t i = 0; i < num_qubits; ++i) {
        if (!isfinite(input[i])) return -1;
    }
    for (size_t i = 0; i < np; ++i) {
        if (!isfinite(params[i]) || !isfinite(vec_v[i])) return -1;
    }
    size_t dim = (size_t)1u << num_qubits;
    /* Keep the result separate until every input read is complete: callers
     * may intentionally alias out_hvp with params, vec_v, or overlap them. */
    double *result = malloc(np * sizeof(*result));
    if (!result) return -1;
    double _Complex *phi = malloc(dim * sizeof(*phi));
    double _Complex *dphi = malloc(dim * sizeof(*dphi));
    double _Complex *lam = malloc(dim * sizeof(*lam));
    double _Complex *dlam = malloc(dim * sizeof(*dlam));
    if (!phi || !dphi || !lam || !dlam) {
        free(result);
        free(phi);
        free(dphi);
        free(lam);
        free(dlam);
        return -1;
    }
    memset(phi, 0, dim * sizeof(*phi));
    memset(dphi, 0, dim * sizeof(*dphi));
    phi[0] = 1.0;
    for (size_t l = 0; l < depth; ++l) {
        for (size_t q = 0; q < num_qubits; ++q) {
            size_t pidx = (l * num_qubits + q) * 2u;
            /* Forward tangent rule: d(U phi)=U dphi + v (G U phi),
             * with G=(-i/2)P for each parameterized rotation. */
            apply_ry_vec(dim, phi, q, input[q]);
            apply_ry_vec(dim, dphi, q, input[q]);
            apply_ry_vec(dim, phi, q, params[pidx]);
            apply_ry_vec(dim, dphi, q, params[pidx]);
            add_ry_generator(dim, phi, dphi, q, vec_v[pidx]);
            apply_rz_vec(dim, phi, q, params[pidx + 1u]);
            apply_rz_vec(dim, dphi, q, params[pidx + 1u]);
            add_rz_generator(dim, phi, dphi, q, vec_v[pidx + 1u]);
        }
        if (num_qubits > 1u) {
            for (size_t q = 0; q < num_qubits; ++q) {
                apply_cnot_vec(dim, phi, q, (q + 1u) % num_qubits);
                apply_cnot_vec(dim, dphi, q, (q + 1u) % num_qubits);
            }
        }
    }
    for (size_t idx = 0; idx < dim; ++idx) {
        double z = 0.0;
        for (size_t q = 0; q < num_qubits; ++q) z += (idx & ((size_t)1u << q)) ? -1.0 : 1.0;
        lam[idx] = z * phi[idx];
        dlam[idx] = z * dphi[idx];
    }
    for (size_t l = depth; l-- > 0;) {
        if (num_qubits > 1u) {
            for (size_t q = num_qubits; q-- > 0;) {
                apply_cnot_vec(dim, phi, q, (q + 1u) % num_qubits);
                apply_cnot_vec(dim, dphi, q, (q + 1u) % num_qubits);
                apply_cnot_vec(dim, lam, q, (q + 1u) % num_qubits);
                apply_cnot_vec(dim, dlam, q, (q + 1u) % num_qubits);
            }
        }
        for (size_t q = num_qubits; q-- > 0;) {
            size_t pidx = (l * num_qubits + q) * 2u;
            double vz = vec_v[pidx + 1u], vy = vec_v[pidx];
            /* Reverse tangent rule: d(U^* lam)=U^* dlam-v G(U^* lam).
             * Together with the product rule on 2 Re(<lam|G phi>), this
             * yields the exact directional derivative of each gradient. */
            result[pidx + 1u] = adjoint_grad_rz(dim, dlam, phi, q)
                              + adjoint_grad_rz(dim, lam, dphi, q);
            add_rz_generator(dim, phi, dphi, q, -vz);
            apply_rz_vec(dim, phi, q, -params[pidx + 1u]);
            apply_rz_vec(dim, dphi, q, -params[pidx + 1u]);
            apply_rz_vec(dim, lam, q, -params[pidx + 1u]);
            apply_rz_vec(dim, dlam, q, -params[pidx + 1u]);
            add_rz_generator(dim, lam, dlam, q, -vz);
            result[pidx] = adjoint_grad_ry(dim, dlam, phi, q)
                         + adjoint_grad_ry(dim, lam, dphi, q);
            add_ry_generator(dim, phi, dphi, q, -vy);
            apply_ry_vec(dim, phi, q, -params[pidx]);
            apply_ry_vec(dim, dphi, q, -params[pidx]);
            apply_ry_vec(dim, lam, q, -params[pidx]);
            apply_ry_vec(dim, dlam, q, -params[pidx]);
            add_ry_generator(dim, lam, dlam, q, -vy);
            apply_ry_vec(dim, phi, q, -input[q]);
            apply_ry_vec(dim, dphi, q, -input[q]);
            apply_ry_vec(dim, lam, q, -input[q]);
            apply_ry_vec(dim, dlam, q, -input[q]);
        }
    }
    memcpy(out_hvp, result, np * sizeof(*result));
    free(result);
    free(phi);
    free(dphi);
    free(lam);
    free(dlam);
    return 0;
}

/* =========================================================================
 * 2. General-ML MPOLinear / TT-LoRA Forward, Backward & Exact SVD Compress
 * ========================================================================= */

static void sym_jacobi_ml(size_t n, double* A, double* ev, double* V) {
    memset(V, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) V[i * n + i] = 1.0;
    for (size_t sw = 0; sw < 80u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p)
            for (size_t q = p + 1u; q < n; ++q) {
                double apq = A[p * n + q];
                off += apq * apq;
                if (fabs(apq) < 1e-14) continue;
                double app = A[p * n + p], aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * n + p] = app - t * apq; A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (size_t r = 0; r < n; ++r) {
                    double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        if (off < 1e-24) break;
    }
    for (size_t i = 0; i < n; ++i) ev[i] = A[i * n + i];
}

int moonlab_ml_tt_lora_compress(
    size_t d_out, size_t d_in, size_t rank,
    const double* W_dense,
    double* out_A,
    double* out_B,
    double* out_rel_frob_err) {
    if (d_out == 0u || d_in == 0u || rank == 0u || !W_dense || !out_A || !out_B) return -1;
    size_t rmax = d_out < d_in ? d_out : d_in;
    if (rank > rmax) rank = rmax;

    /* Exact SVD via Gram matrix W^T W (d_in x d_in) */
    double* G = (double*)calloc(d_in * d_in, sizeof(double));
    double* ev = (double*)calloc(d_in, sizeof(double));
    double* V = (double*)calloc(d_in * d_in, sizeof(double));
    for (size_t i = 0; i < d_in; ++i)
        for (size_t j = i; j < d_in; ++j) {
            double s = 0.0;
            for (size_t r = 0; r < d_out; ++r) s += W_dense[r * d_in + i] * W_dense[r * d_in + j];
            G[i * d_in + j] = G[j * d_in + i] = s;
        }
    sym_jacobi_ml(d_in, G, ev, V);

    size_t* ord = (size_t*)malloc(d_in * sizeof(size_t));
    for (size_t i = 0; i < d_in; ++i) ord[i] = i;
    for (size_t i = 0; i < d_in; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < d_in; ++j) if (ev[ord[j]] > ev[ord[best]]) best = j;
        size_t t = ord[i]; ord[i] = ord[best]; ord[best] = t;
    }

    /* Set B[k, j] = sqrt(sigma_k) * V[j, ord[k]], A[i, k] = (W * v_k)_i / sqrt(sigma_k) -> A * B = W_rank! */
    memset(out_A, 0, d_out * rank * sizeof(double));
    memset(out_B, 0, rank * d_in * sizeof(double));
    for (size_t k = 0; k < rank; ++k) {
        double lam = ev[ord[k]];
        if (lam <= 1e-18) continue;
        double sigma = sqrt(lam);
        double sq_s = sqrt(sigma);
        for (size_t j = 0; j < d_in; ++j) out_B[k * d_in + j] = sq_s * V[j * d_in + ord[k]];
        for (size_t i = 0; i < d_out; ++i) {
            double wv = 0.0;
            for (size_t j = 0; j < d_in; ++j) wv += W_dense[i * d_in + j] * V[j * d_in + ord[k]];
            out_A[i * rank + k] = wv / sq_s;
        }
    }

    if (out_rel_frob_err) {
        double tot = 0.0, err = 0.0;
        for (size_t i = 0; i < d_out; ++i) {
            for (size_t j = 0; j < d_in; ++j) {
                double rec = 0.0;
                for (size_t k = 0; k < rank; ++k) rec += out_A[i * rank + k] * out_B[k * d_in + j];
                double ref = W_dense[i * d_in + j];
                tot += ref * ref;
                err += (ref - rec) * (ref - rec);
            }
        }
        *out_rel_frob_err = (tot > 1e-18) ? sqrt(err / tot) : 0.0;
    }
    free(ord); free(G); free(ev); free(V);
    return 0;
}

int moonlab_ml_tt_lora_forward_backward(
    size_t batch_size, size_t d_out, size_t d_in, size_t rank,
    const double* x, const double* A, const double* B,
    const double* grad_y,
    double* out_y, double* out_grad_x, double* out_grad_A, double* out_grad_B) {
    if (batch_size == 0u || !x || !A || !B || !out_y) return -1;
    /* Forward: h = x @ B^T [B, rank], y = h @ A^T [B, d_out] */
    double* h = (double*)calloc(batch_size * rank, sizeof(double));
    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t r = 0; r < rank; ++r) {
            double s = 0.0;
            for (size_t j = 0; j < d_in; ++j) s += x[b * d_in + j] * B[r * d_in + j];
            h[b * rank + r] = s;
        }
        for (size_t i = 0; i < d_out; ++i) {
            double s = 0.0;
            for (size_t r = 0; r < rank; ++r) s += h[b * rank + r] * A[i * rank + r];
            out_y[b * d_out + i] = s;
        }
    }
    if (grad_y) {
        if (out_grad_A) memset(out_grad_A, 0, d_out * rank * sizeof(double));
        if (out_grad_B) memset(out_grad_B, 0, rank * d_in * sizeof(double));
        if (out_grad_x) memset(out_grad_x, 0, batch_size * d_in * sizeof(double));
        double* grad_h = (double*)calloc(batch_size * rank, sizeof(double));
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t i = 0; i < d_out; ++i) {
                double gy = grad_y[b * d_out + i];
                for (size_t r = 0; r < rank; ++r) {
                    if (out_grad_A) out_grad_A[i * rank + r] += gy * h[b * rank + r];
                    grad_h[b * rank + r] += gy * A[i * rank + r];
                }
            }
            for (size_t r = 0; r < rank; ++r) {
                double gh = grad_h[b * rank + r];
                for (size_t j = 0; j < d_in; ++j) {
                    if (out_grad_B) out_grad_B[r * d_in + j] += gh * x[b * d_in + j];
                    if (out_grad_x) out_grad_x[b * d_in + j] += gh * B[r * d_in + j];
                }
            }
        }
        free(grad_h);
    }
    free(h);
    return 0;
}

/* =========================================================================
 * 3. MPS Born Machine (Exact Normalized Log-Likelihood & O(N) Sampling)
 * ========================================================================= */

static double born_compute_z(const moonlab_born_machine_t* bm) {
    /* Exact transfer-matrix contraction E = sum_s (A_s kron A_s) in O(N * chi^3)! */
    size_t chi = bm->bond_dim;
    double* env = (double*)calloc(chi * chi, sizeof(double));
    double* nxt = (double*)calloc(chi * chi, sizeof(double));
    env[0] = 1.0;
    for (size_t k = 0; k < bm->num_bits; ++k) {
        size_t rL = (k == 0u) ? 1u : chi;
        size_t rR = (k + 1u == bm->num_bits) ? 1u : chi;
        const double* C = &bm->cores[k * chi * 2u * chi];
        memset(nxt, 0, chi * chi * sizeof(double));
        for (size_t s = 0; s < 2u; ++s) {
            for (size_t i1 = 0; i1 < rL; ++i1)
            for (size_t i2 = 0; i2 < rL; ++i2) {
                double e = env[i1 * chi + i2];
                if (fabs(e) < 1e-16) continue;
                for (size_t j1 = 0; j1 < rR; ++j1) {
                    double a1 = C[(i1 * 2u + s) * chi + j1];
                    for (size_t j2 = 0; j2 < rR; ++j2) {
                        nxt[j1 * chi + j2] += e * a1 * C[(i2 * 2u + s) * chi + j2];
                    }
                }
            }
        }
        memcpy(env, nxt, chi * chi * sizeof(double));
    }
    double z = env[0];
    free(env); free(nxt);
    return z;
}

moonlab_born_machine_t* moonlab_ml_born_create(size_t num_bits, size_t bond_dim, uint64_t seed) {
    if (num_bits < 2u || num_bits > 60u || bond_dim == 0u || bond_dim > 16u) return NULL;
    moonlab_born_machine_t* bm = (moonlab_born_machine_t*)calloc(1, sizeof(*bm));
    if (!bm) return NULL;
    bm->num_bits = num_bits;
    bm->bond_dim = bond_dim;
    bm->cores = (double*)calloc(num_bits * bond_dim * 2u * bond_dim, sizeof(double));
    if (!bm->cores) { free(bm); return NULL; }

    uint64_t rng = seed ? seed : 0xB0242026ULL;
    double scale = 1.0 / sqrt(2.0 * (double)bond_dim);
    for (size_t k = 0; k < num_bits; ++k) {
        size_t rL = (k == 0u) ? 1u : bond_dim;
        size_t rR = (k + 1u == num_bits) ? 1u : bond_dim;
        double* C = &bm->cores[k * bond_dim * 2u * bond_dim];
        for (size_t i = 0; i < rL; ++i)
            for (size_t s = 0; s < 2u; ++s)
                for (size_t j = 0; j < rR; ++j)
                    C[(i * 2u + s) * bond_dim + j] = scale * (2.0 * ml_uniform(&rng) - 1.0);
    }
    double z = born_compute_z(bm);
    bm->log_z = (z > 1e-300) ? log(z) : 0.0;
    return bm;
}

void moonlab_ml_born_free(moonlab_born_machine_t* bm) {
    if (!bm) return;
    free(bm->cores);
    free(bm);
}

double moonlab_ml_born_prob(const moonlab_born_machine_t* bm, uint64_t bitstring) {
    if (!bm) return 0.0;
    size_t chi = bm->bond_dim;
    double cur[16] = {0}, nxt[16] = {0};
    cur[0] = 1.0;
    for (size_t k = 0; k < bm->num_bits; ++k) {
        size_t rL = (k == 0u) ? 1u : chi;
        size_t rR = (k + 1u == bm->num_bits) ? 1u : chi;
        size_t bit = (size_t)((bitstring >> k) & 1ULL);
        const double* C = &bm->cores[k * chi * 2u * chi];
        memset(nxt, 0, sizeof(nxt));
        for (size_t i = 0; i < rL; ++i)
            for (size_t j = 0; j < rR; ++j)
                nxt[j] += cur[i] * C[(i * 2u + bit) * chi + j];
        memcpy(cur, nxt, sizeof(cur));
    }
    double amp2 = cur[0] * cur[0];
    return amp2 / exp(bm->log_z);
}

int moonlab_ml_born_sample(const moonlab_born_machine_t* bm, size_t num_shots,
                           uint64_t seed, uint64_t* out_bitstrings) {
    if (!bm || !out_bitstrings || num_shots == 0u) return -1;
    /* Precompute exact right environments R_k[chi x chi] for O(N chi^2) exact ancestral sampling! */
    size_t N = bm->num_bits, chi = bm->bond_dim;
    double* R = (double*)calloc((N + 1u) * chi * chi, sizeof(double));
    R[N * chi * chi + 0] = 1.0;
    for (size_t k = N; k-- > 0;) {
        size_t rL = (k == 0u) ? 1u : chi;
        size_t rR = (k + 1u == N) ? 1u : chi;
        const double* C = &bm->cores[k * chi * 2u * chi];
        const double* Rnext = &R[(k + 1u) * chi * chi];
        double* Rcur = &R[k * chi * chi];
        for (size_t s = 0; s < 2u; ++s) {
            for (size_t i1 = 0; i1 < rL; ++i1)
            for (size_t i2 = 0; i2 < rL; ++i2) {
                double sum = 0.0;
                for (size_t j1 = 0; j1 < rR; ++j1)
                for (size_t j2 = 0; j2 < rR; ++j2) {
                    sum += C[(i1 * 2u + s) * chi + j1] * C[(i2 * 2u + s) * chi + j2] * Rnext[j1 * chi + j2];
                }
                Rcur[i1 * chi + i2] += sum;
            }
        }
    }

    uint64_t rng = seed ? seed : 0x5A391EULL;
    for (size_t sh = 0; sh < num_shots; ++sh) {
        double v[16] = {0}, v0[16] = {0}, v1[16] = {0};
        v[0] = 1.0;
        uint64_t bits = 0ULL;
        for (size_t k = 0; k < N; ++k) {
            size_t rL = (k == 0u) ? 1u : chi;
            size_t rR = (k + 1u == N) ? 1u : chi;
            const double* C = &bm->cores[k * chi * 2u * chi];
            const double* Rn = &R[(k + 1u) * chi * chi];
            memset(v0, 0, sizeof(v0));
            memset(v1, 0, sizeof(v1));
            for (size_t i = 0; i < rL; ++i) {
                for (size_t j = 0; j < rR; ++j) {
                    v0[j] += v[i] * C[(i * 2u + 0u) * chi + j];
                    v1[j] += v[i] * C[(i * 2u + 1u) * chi + j];
                }
            }
            double p0 = 0.0, p1 = 0.0;
            for (size_t j1 = 0; j1 < rR; ++j1)
                for (size_t j2 = 0; j2 < rR; ++j2) {
                    p0 += v0[j1] * v0[j2] * Rn[j1 * chi + j2];
                    p1 += v1[j1] * v1[j2] * Rn[j1 * chi + j2];
                }
            if (p0 < 0.0) p0 = 0.0;
            if (p1 < 0.0) p1 = 0.0;
            double u = ml_uniform(&rng) * (p0 + p1);
            if (u < p0) {
                memcpy(v, v0, sizeof(v));
            } else {
                bits |= (1ULL << k);
                memcpy(v, v1, sizeof(v));
            }
        }
        out_bitstrings[sh] = bits;
    }
    free(R);
    return 0;
}

/* =========================================================================
 * 4. Pre-Flight Trainability Linter, PQK, Equivariant QNN, QRC & QBM
 * ========================================================================= */

int moonlab_ml_diagnose_trainability(size_t num_qubits, size_t depth,
                                     size_t num_samples, uint64_t seed,
                                     moonlab_trainability_report_t* out) {
    if (!out || num_qubits == 0u || num_qubits > 12u || depth == 0u || num_samples < 4u) return -1;
    size_t np = depth * num_qubits * 2u;
    double* x = (double*)calloc(num_qubits, sizeof(double));
    double* params = (double*)calloc(np, sizeof(double));
    double* y = (double*)calloc(num_qubits, sizeof(double));
    double* g_out = (double*)calloc(num_qubits, sizeof(double));
    double* g_p = (double*)calloc(np, sizeof(double));
    g_out[0] = 1.0; /* Measure local <Z_0> loss */

    uint64_t rng = seed ? seed : 0xD1A62026ULL;
    double sum_g0 = 0.0, sum_g0_sq = 0.0, sum_gnorm = 0.0, sum_y0 = 0.0, sum_y0_sq = 0.0;
    for (size_t s = 0; s < num_samples; ++s) {
        for (size_t q = 0; q < num_qubits; ++q) x[q] = 2.0 * M_PI * ml_uniform(&rng);
        for (size_t i = 0; i < np; ++i) params[i] = 2.0 * M_PI * ml_uniform(&rng);
        if (moonlab_ml_qnn_forward_backward_batch(1u, num_qubits, depth, x, params, g_out, y, NULL, g_p) != 0) {
            free(x); free(params); free(y); free(g_out); free(g_p); return -1;
        }
        double g0 = g_p[0];
        double gn = 0.0;
        for (size_t i = 0; i < np; ++i) gn += g_p[i] * g_p[i];
        sum_g0 += g0; sum_g0_sq += g0 * g0;
        sum_gnorm += sqrt(gn);
        sum_y0 += y[0]; sum_y0_sq += y[0] * y[0];
    }

    double m_g0 = sum_g0 / (double)num_samples;
    double var_g0 = fmax(0.0, sum_g0_sq / (double)num_samples - m_g0 * m_g0);
    double m_y0 = sum_y0 / (double)num_samples;
    double var_y0 = fmax(0.0, sum_y0_sq / (double)num_samples - m_y0 * m_y0);

    out->num_qubits = num_qubits;
    out->depth = depth;
    out->grad_variance_theta0 = var_g0;
    out->grad_norm_mean = sum_gnorm / (double)num_samples;
    out->pqk_feature_variance = var_y0;
    out->estimated_qfi_trace = (double)np * var_g0 * 4.0;
    if (var_g0 < 1e-4) out->status = MOONLAB_TRAINABLE_BARREN_PLATEAU;
    else if (var_g0 < 1e-2) out->status = MOONLAB_TRAINABLE_WARNING_FLAT;
    else out->status = MOONLAB_TRAINABLE_OK;

    free(x); free(params); free(y); free(g_out); free(g_p);
    return 0;
}

int moonlab_ml_projected_quantum_kernel(
    size_t n_samples, size_t num_qubits, size_t depth,
    const double* X, const double* params, double gamma,
    double* out_kernel_matrix) {
    if (n_samples == 0u || !X || !params || !out_kernel_matrix) return -1;
    double* feats = (double*)calloc(n_samples * num_qubits, sizeof(double));
    if (moonlab_ml_qnn_forward_backward_batch(n_samples, num_qubits, depth, X, params, NULL, feats, NULL, NULL) != 0) {
        free(feats); return -1;
    }
    for (size_t i = 0; i < n_samples; ++i) {
        for (size_t j = 0; j < n_samples; ++j) {
            double d2 = 0.0;
            for (size_t q = 0; q < num_qubits; ++q) {
                double d = feats[i * num_qubits + q] - feats[j * num_qubits + q];
                d2 += d * d;
            }
            out_kernel_matrix[i * n_samples + j] = exp(-gamma * d2);
        }
    }
    free(feats);
    return 0;
}

int moonlab_ml_eqnn_forward(
    size_t num_qubits, size_t depth,
    const double* x, const double* shared_w, double* out_z_exp) {
    if (num_qubits == 0u || num_qubits > 12u || depth == 0u || !x || !shared_w || !out_z_exp) return -1;
    /* S_n permutation-equivariant ansatz:
     *   Layer l: prod_q RY(x_q + w_{l,0}) followed by symmetric all-to-all exp(-i * w_{l,1} * sum_{i<j} Z_i Z_j)!
     * Because every generator commutes with qubit permutations pi in S_n, f(pi(x)) == pi(f(x)) EXACTLY! */
    size_t dim = (size_t)1u << num_qubits;
    double _Complex* psi = (double _Complex*)calloc(dim, sizeof(double _Complex));
    psi[0] = 1.0;

    for (size_t l = 0; l < depth; ++l) {
        double w_ry = shared_w[l * 2u + 0u];
        double w_zz = shared_w[l * 2u + 1u];
        for (size_t q = 0; q < num_qubits; ++q) apply_ry_vec(dim, psi, q, x[q] + w_ry);
        for (size_t idx = 0; idx < dim; ++idx) {
            int ones = __builtin_popcount((unsigned)idx);
            int m = (int)num_qubits - 2 * ones; /* sum_i Z_i */
            /* sum_{i<j} Z_i Z_j = 0.5 * ( (sum Z_i)^2 - N ) — manifestly S_n symmetric! */
            double zz_sum = 0.5 * ((double)(m * m) - (double)num_qubits);
            psi[idx] *= cexp(-I * w_zz * zz_sum);
        }
    }

    for (size_t q = 0; q < num_qubits; ++q) {
        double ez = 0.0;
        size_t mask = (size_t)1u << q;
        for (size_t idx = 0; idx < dim; ++idx) {
            double p = creal(psi[idx]) * creal(psi[idx]) + cimag(psi[idx]) * cimag(psi[idx]);
            ez += (idx & mask) ? -p : p;
        }
        out_z_exp[q] = ez;
    }
    free(psi);
    return 0;
}

int moonlab_ml_qrc_features(
    size_t num_qubits, size_t seq_len,
    const double* time_series, double coupling_j, uint64_t seed,
    double* out_features) {
    if (num_qubits == 0u || num_qubits > 10u || seq_len == 0u || !time_series || !out_features) return -1;
    size_t dim = (size_t)1u << num_qubits;
    double _Complex* psi = (double _Complex*)calloc(dim, sizeof(double _Complex));
    psi[0] = 1.0;

    uint64_t rng = seed ? seed : 0x02C2026ULL;
    double h_rand[10];
    for (size_t q = 0; q < num_qubits; ++q) h_rand[q] = 0.5 + ml_uniform(&rng);

    for (size_t t = 0; t < seq_len; ++t) {
        /* Input injection on qubit 0 + fixed disordered transverse-Ising reservoir step */
        apply_ry_vec(dim, psi, 0u, time_series[t]);
        for (size_t q = 0; q < num_qubits; ++q) apply_ry_vec(dim, psi, q, h_rand[q]);
        for (size_t idx = 0; idx < dim; ++idx) {
            double e = 0.0;
            for (size_t q = 0; q + 1u < num_qubits; ++q) {
                double z0 = ((idx >> q) & 1u) ? -1.0 : 1.0;
                double z1 = ((idx >> (q + 1u)) & 1u) ? -1.0 : 1.0;
                e += coupling_j * z0 * z1;
            }
            psi[idx] *= cexp(-I * e);
        }
        for (size_t q = 0; q < num_qubits; ++q) {
            double ez = 0.0;
            size_t mask = (size_t)1u << q;
            for (size_t idx = 0; idx < dim; ++idx) {
                double p = creal(psi[idx]) * creal(psi[idx]) + cimag(psi[idx]) * cimag(psi[idx]);
                ez += (idx & mask) ? -p : p;
            }
            out_features[t * num_qubits + q] = ez;
        }
    }
    free(psi);
    return 0;
}

int moonlab_ml_qbm_free_energy(
    size_t num_qubits, double beta,
    const double* fields_z, const double* fields_x, const double* couplings_zz,
    double* out_free_energy, double* out_z_expectations) {
    if (num_qubits == 0u || num_qubits > 7u || beta <= 0.0 || !out_free_energy) return -1;
    size_t dim = (size_t)1u << num_qubits;
    double* H = (double*)calloc(dim * dim, sizeof(double));
    double* ev = (double*)calloc(dim, sizeof(double));
    double* V = (double*)calloc(dim * dim, sizeof(double));

    for (size_t b = 0; b < dim; ++b) {
        double diag = 0.0;
        for (size_t i = 0; i < num_qubits; ++i) {
            double zi = ((b >> i) & 1u) ? -1.0 : 1.0;
            if (fields_z) diag += fields_z[i] * zi;
            if (couplings_zz) {
                for (size_t j = i + 1u; j < num_qubits; ++j) {
                    double zj = ((b >> j) & 1u) ? -1.0 : 1.0;
                    diag += couplings_zz[i * num_qubits + j] * zi * zj;
                }
            }
            if (fields_x && fabs(fields_x[i]) > 1e-15) {
                H[(b ^ ((size_t)1u << i)) * dim + b] += fields_x[i];
            }
        }
        H[b * dim + b] = diag;
    }

    sym_jacobi_ml(dim, H, ev, V);
    double emin = ev[0];
    for (size_t k = 1; k < dim; ++k) if (ev[k] < emin) emin = ev[k];
    double Z_shift = 0.0;
    double* weights = (double*)calloc(dim, sizeof(double));
    for (size_t k = 0; k < dim; ++k) {
        weights[k] = exp(-beta * (ev[k] - emin));
        Z_shift += weights[k];
    }
    *out_free_energy = emin - (1.0 / beta) * log(Z_shift);

    if (out_z_expectations) {
        for (size_t q = 0; q < num_qubits; ++q) {
            double ez = 0.0;
            for (size_t k = 0; k < dim; ++k) {
                double p_k = weights[k] / Z_shift;
                double z_k = 0.0;
                for (size_t b = 0; b < dim; ++b) {
                    double c2 = V[b * dim + k] * V[b * dim + k];
                    z_k += (((b >> q) & 1u) ? -1.0 : 1.0) * c2;
                }
                ez += p_k * z_k;
            }
            out_z_expectations[q] = ez;
        }
    }

    free(weights); free(H); free(ev); free(V);
    return 0;
}
