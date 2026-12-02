/**
 * @file    fuzz_target_abi_boundary.c
 * @brief   Surface: opaque-handle stable-ABI & K0/K2/Clifford boundary fuzzing.
 *
 * Covers:
 *   - `moonlab_qrng_bytes`, `moonlab_qrng_get_status`, `moonlab_get_runtime_capabilities`,
 *     `moonlab_status_string`, `moonlab_abi_version`
 *   - `moonlab_ca_mps_*`
 *   - `moonlab_vqe_gradient`
 *   - `moonlab_anneal_qubo_v1`, `moonlab_anneal_ising_v2`, `moonlab_anneal_qubo_v2`
 *   - `clifford_tableau_*` / `clifford_sample_all` (including n >= 64 probes)
 *   - `pauli_frame_*` / `pauli_frame_batch_*` (including p >= 1.0 probes)
 *   - `tn_frontier.h` (`moonlab_tn_plan_contraction`, `moonlab_mpdo_truncate_positive`,
 *     `moonlab_ipeps_*`, `moonlab_qtci_*`)
 */

#include "fuzz_common.h"

#include "applications/moonlab_export.h"
#include "algorithms/vqe.h"
#include "algorithms/quantum_annealing.h"
#include "algorithms/tensor_network/tn_frontier.h"
#include "backends/clifford/clifford.h"
#include "backends/clifford/pauli_frame.h"
#include "utils/quantum_entropy.h"

#include <assert.h>
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- moonlab_qrng_bytes ------------------------------------------------ */

static void fuzz_qrng(const uint8_t **p, const uint8_t *end)
{
    uint32_t n = fuzz_u32(p, end) % 4097u; /* 0..4096 bytes */

    /* NULL buffer with size > 0 must be rejected with -1, never written. */
    int rc_null = moonlab_qrng_bytes(NULL, n);
    if (n > 0) {
        assert(rc_null == -1);
    }

    if (n == 0) {
        /* size 0 is a documented no-op success. */
        assert(moonlab_qrng_bytes(NULL, 0) == 0);
        return;
    }

    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) return;
    int rc = moonlab_qrng_bytes(buf, n);
    /* Documented return set: 0 success, -1..-5 failure modes. */
    assert(rc == 0 || (rc <= -1 && rc >= -5));
    free(buf);
}

/* ---- moonlab_ca_mps_* -------------------------------------------------- */

static void fuzz_ca_mps(const uint8_t **p, const uint8_t *end)
{
    uint32_t nq  = 1u + (fuzz_u8(p, end) % 12u);  /* 1..12 qubits */
    uint32_t chi = 1u + (fuzz_u8(p, end) % 16u);  /* bond cap 1..16 */

    moonlab_ca_mps_t *s = moonlab_ca_mps_create(nq, chi);
    if (!s) return;

    assert(moonlab_ca_mps_num_qubits(s) == nq);

    int ops = 0;
    while (*p < end && ops < 256) {
        uint8_t op = fuzz_u8(p, end);
        uint32_t a = fuzz_u8(p, end);           /* deliberately unbounded */
        uint32_t b = fuzz_u8(p, end);
        double   t = (double)(int8_t)fuzz_u8(p, end) * 0.1;
        switch (op % 12u) {
        case 0:  (void)moonlab_ca_mps_h(s, a); break;
        case 1:  (void)moonlab_ca_mps_x(s, a); break;
        case 2:  (void)moonlab_ca_mps_z(s, a); break;
        case 3:  (void)moonlab_ca_mps_s(s, a); break;
        case 4:  (void)moonlab_ca_mps_cnot(s, a, b); break;
        case 5:  (void)moonlab_ca_mps_cz(s, a, b); break;
        case 6:  (void)moonlab_ca_mps_swap(s, a, b); break;
        case 7:  (void)moonlab_ca_mps_rx(s, a, t); break;
        case 8:  (void)moonlab_ca_mps_rz(s, a, t); break;
        case 9:  (void)moonlab_ca_mps_crz(s, a, b, t); break;
        case 10: (void)moonlab_ca_mps_toffoli(s, a, b, fuzz_u8(p, end)); break;
        default: (void)moonlab_ca_mps_phase(s, a, t); break;
        }
        ops++;
    }

    uint8_t pauli[12];
    for (uint32_t i = 0; i < nq; i++) pauli[i] = fuzz_u8(p, end);
    double _Complex ev = 0;
    (void)moonlab_ca_mps_expect_pauli(s, pauli, &ev);

    uint32_t nterms = 1u + (fuzz_u8(p, end) % 3u);
    uint8_t paulis[3 * 12];
    double _Complex coeffs[3];
    for (uint32_t k = 0; k < nterms; k++) {
        for (uint32_t i = 0; i < nq; i++)
            paulis[k * nq + i] = fuzz_u8(p, end);
        coeffs[k] = (double)(int8_t)fuzz_u8(p, end);
    }
    (void)moonlab_ca_mps_expect_pauli_sum(s, paulis, coeffs, nterms, &ev);

    double prob = 0.0;
    (void)moonlab_ca_mps_prob_z(s, fuzz_u8(p, end), &prob);

    moonlab_ca_mps_t *clone = moonlab_ca_mps_clone(s);
    if (clone) moonlab_ca_mps_free(clone);
    moonlab_ca_mps_free(s);
}

/* ---- moonlab_vqe_gradient --------------------------------------------- */

static vqe_solver_t        *g_solver;
static vqe_ansatz_t        *g_ansatz;
static pauli_hamiltonian_t *g_ham;
static vqe_optimizer_t     *g_opt;
static quantum_entropy_ctx_t *g_ent;
static int                  g_solver_tried;

static void ensure_solver(void)
{
    if (g_solver_tried) return;
    g_solver_tried = 1;

    g_ham = vqe_create_h2_hamiltonian(0.74);
    g_ansatz = vqe_create_hardware_efficient_ansatz(2, 1);
    g_opt = vqe_optimizer_create(VQE_OPTIMIZER_GRADIENT_DESCENT);
    g_ent = quantum_entropy_ctx_create_hw();
    if (g_ham && g_ansatz && g_opt && g_ent) {
        g_solver = vqe_solver_create(g_ham, g_ansatz, g_opt, g_ent);
    }
}

static void fuzz_vqe(const uint8_t **p, const uint8_t *end)
{
    double one = 0.0;
    assert(moonlab_vqe_gradient(NULL, &one, &one, 1) == -1);

    ensure_solver();
    if (!g_solver) return;

    size_t real_n = g_ansatz->num_parameters;
    size_t n = (fuzz_u8(p, end) & 1u)
                   ? real_n
                   : (size_t)(fuzz_u32(p, end) % 64u);

    double *params = (double *)calloc(n ? n : 1, sizeof(double));
    double *grad   = (double *)calloc(n ? n : 1, sizeof(double));
    if (params && grad) {
        for (size_t i = 0; i < n; i++)
            params[i] = (double)(int8_t)fuzz_u8(p, end) * 0.05;
        int rc = moonlab_vqe_gradient(g_solver, params, grad, n);
        assert(rc == 0 || rc == -1 || rc == -2 || rc == -3);
        if (n != real_n) assert(rc == -2);
    }
    free(params);
    free(grad);
}

/* ---- moonlab_anneal_qubo_v1 ------------------------------------------- */

static void fuzz_anneal(const uint8_t **p, const uint8_t *end)
{
    const size_t n = 1u + (fuzz_u8(p, end) % 5u);
    double Q[25] = {0};
    for (size_t i = 0; i < n * n; i++) {
        Q[i] = (double)(int8_t)fuzz_u8(p, end) / 8.0;
    }
    const size_t steps = 1u + (fuzz_u8(p, end) % 32u);
    const size_t samples = 1u + (fuzz_u8(p, end) % 16u);
    const int schedule = (int)(fuzz_u8(p, end) % 5u);
    const uint64_t seed = ((uint64_t)fuzz_u32(p, end) << 32) |
                          (uint64_t)fuzz_u32(p, end);
    uint64_t sample_bits[16] = {0};
    double sample_energy[16] = {0};
    moonlab_anneal_summary_v1 summary;

    assert(moonlab_anneal_qubo_v1(
        n, Q, 0.0, 1.0, steps, samples, seed, schedule,
        1.0, 1.0, 1, NULL, sample_bits, sample_energy) ==
        MOONLAB_ANNEAL_BAD_ARG);

    int rc = moonlab_anneal_qubo_v1(
        n, Q, 0.0, 1.0, steps, samples, seed, schedule,
        1.0, 1.0, 1, &summary, sample_bits, sample_energy);
    assert(rc == MOONLAB_ANNEAL_OK || rc == MOONLAB_ANNEAL_BAD_ARG ||
           rc == MOONLAB_ANNEAL_OOM || rc == MOONLAB_ANNEAL_STATE_ERROR ||
           rc == MOONLAB_ANNEAL_SCHEDULE_ERROR);
    if (schedule > MOONLAB_ANNEAL_SCHEDULE_COSINE) {
        assert(rc == MOONLAB_ANNEAL_SCHEDULE_ERROR);
    } else if (rc == MOONLAB_ANNEAL_OK) {
        assert(summary.final_norm > 0.999999 && summary.final_norm < 1.000001);
        assert(summary.success_probability >= 0.0 &&
               summary.success_probability <= 1.000001);
        assert(summary.best_energy >= summary.ground_energy - 1e-10);
    }
}

/* ---- capabilities, status, and anneal v2 ------------------------------- */

static void fuzz_capabilities_and_anneal_v2(const uint8_t **p, const uint8_t *end)
{
    int maj = -1, min = -1, pat = -1;
    moonlab_abi_version(&maj, &min, &pat);
    moonlab_abi_version(NULL, NULL, NULL);
    assert(maj == MOONLAB_ABI_VERSION_MAJOR);

    assert(moonlab_get_runtime_capabilities(NULL) == -1);
    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    assert(moonlab_get_runtime_capabilities(&caps) == 0);
    assert(caps.struct_size == sizeof(caps));
    assert(caps.state_dtype == MOONLAB_DTYPE_COMPLEX128);

    assert(moonlab_qrng_get_status(NULL) == -1);
    moonlab_qrng_status_t qst;
    memset(&qst, 0, sizeof(qst));
    int qrc = moonlab_qrng_get_status(&qst);
    assert(qrc == 0 || qrc == -2);

    int mod = (int)(int8_t)fuzz_u8(p, end);
    int stc = (int)(int8_t)fuzz_u8(p, end);
    const char *msg = moonlab_status_string(mod, stc);
    assert(msg != NULL);

    /* Ising / QUBO v2 annealing */
    const size_t n = 1u + (fuzz_u8(p, end) % 5u);
    double h[5] = {0};
    double J[25] = {0};
    double Q[25] = {0};
    double offsets[5] = {0};
    for (size_t i = 0; i < n; i++) {
        h[i] = (double)(int8_t)fuzz_u8(p, end) / 16.0;
        offsets[i] = (double)(int8_t)fuzz_u8(p, end) / 256.0;
    }
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            double v = (double)(int8_t)fuzz_u8(p, end) / 16.0;
            Q[i * n + j] = v;
            if (i < j) {
                J[i * n + j] = v;
                J[j * n + i] = v;
            }
        }
    }

    moonlab_anneal_options_v2 opts;
    moonlab_anneal_options_v2_default(&opts);
    opts.total_time = 1.0;
    opts.num_steps = 1u + (fuzz_u8(p, end) % 16u);
    opts.num_samples = 1u + (fuzz_u8(p, end) % 8u);
    opts.seed = ((uint64_t)fuzz_u32(p, end) << 32) | (uint64_t)fuzz_u32(p, end);
    opts.schedule = (int)(fuzz_u8(p, end) % 5u);

    moonlab_anneal_knot_v2 knots[4] = {
        {0.0, 0.0},
        {0.4, 0.5},
        {0.7, 0.5},
        {1.0, 1.0},
    };
    if (opts.schedule == 3) {
        opts.schedule_knots = knots;
        opts.num_schedule_knots = 4u;
    }
    uint8_t flags = fuzz_u8(p, end);
    if (flags & 1u) {
        opts.reverse_anneal = 1;
        opts.initial_bitstring = (uint64_t)fuzz_u32(p, end) & ((1ULL << n) - 1ULL);
        opts.reverse_s_target = 0.35;
        opts.reverse_hold_fraction = 0.25;
    }
    if (flags & 2u) {
        opts.anneal_offsets = offsets;
    }

    moonlab_anneal_summary_v1 sum;
    uint64_t sb[8] = {0};
    double se[8] = {0};
    if (flags & 4u) {
        (void)moonlab_anneal_ising_v2(n, h, J, 0.0, &opts, &sum, sb, se);
    } else {
        (void)moonlab_anneal_qubo_v2(n, Q, 0.0, &opts, &sum, sb, se);
    }
    /* NULL options uses default config (sample buffers NULL when unsized). */
    (void)moonlab_anneal_ising_v2(n, h, J, 0.0, NULL, &sum, NULL, NULL);
    moonlab_anneal_options_v2 bad_opts = opts;
    bad_opts.struct_size = 0u;
    assert(moonlab_anneal_ising_v2(n, h, J, 0.0, &bad_opts, &sum, sb, se) ==
           MOONLAB_ANNEAL_BAD_ARG);
}

/* ---- clifford tableau (incl. n >= 64 probes) --------------------------- */

static void fuzz_clifford_tableau(const uint8_t **p, const uint8_t *end)
{
    /* Covers both n < 64 and n >= 64 (clifford_sample_all shift probe). */
    size_t n = 1u + (size_t)(fuzz_u8(p, end) % 96u);
    clifford_tableau_t *t = clifford_tableau_create(n);
    if (!t) return;
    assert(clifford_num_qubits(t) == n);

    int steps = 0;
    while (*p < end && steps < 48) {
        uint8_t op = fuzz_u8(p, end);
        size_t q0 = (size_t)(fuzz_u8(p, end) % (n + 4u)); /* includes OOB check */
        size_t q1 = (size_t)(fuzz_u8(p, end) % (n + 4u));
        switch (op % 9u) {
        case 0: (void)clifford_h(t, q0); break;
        case 1: (void)clifford_s(t, q0); break;
        case 2: (void)clifford_s_dag(t, q0); break;
        case 3: (void)clifford_x(t, q0); break;
        case 4: (void)clifford_y(t, q0); break;
        case 5: (void)clifford_z(t, q0); break;
        case 6: (void)clifford_cnot(t, q0, q1); break;
        case 7: (void)clifford_cz(t, q0, q1); break;
        default: (void)clifford_swap(t, q0, q1); break;
        }
        steps++;
    }

    uint8_t row_p[96];
    int phase = 0;
    size_t row = (size_t)(fuzz_u8(p, end) % (2u * n + 2u));
    (void)clifford_row_pauli(t, row, row_p, &phase);

    uint8_t in_p[96], out_p[96];
    for (size_t i = 0; i < n; i++) in_p[i] = fuzz_u8(p, end) % 4u;
    (void)clifford_conjugate_pauli(t, in_p, (int)(fuzz_u8(p, end) % 4u), out_p, &phase);
    (void)clifford_conjugate_pauli_inverse(t, in_p, (int)(fuzz_u8(p, end) % 4u), out_p, &phase);

    clifford_tableau_t *cl = clifford_tableau_clone(t);
    uint64_t rng = ((uint64_t)fuzz_u32(p, end) << 32) | (uint64_t)fuzz_u32(p, end);
    if (!rng) rng = 0x123456789ABCDEF0ULL;

    int outcome = 0, kind = 0;
    (void)clifford_measure(t, fuzz_u8(p, end) % n, &rng, &outcome, &kind);

    if (cl) {
        uint64_t sample = 0;
        (void)clifford_sample_all(cl, &rng, &sample);
        clifford_tableau_free(cl);
    }
    clifford_tableau_free(t);
}

/* ---- pauli frame & batch sampler (incl. p >= 1.0 probes) --------------- */

static void fuzz_pauli_frame(const uint8_t **p, const uint8_t *end)
{
    size_t nq = 1u + (size_t)(fuzz_u8(p, end) % 16u);
    size_t nshots = 1u + (size_t)(fuzz_u8(p, end) % 64u);

    pauli_frame_t *f = pauli_frame_create(nq);
    if (f) {
        for (int i = 0; i < 16 && *p < end; i++) {
            size_t a = fuzz_u8(p, end) % (nq + 2u);
            size_t b = fuzz_u8(p, end) % (nq + 2u);
            switch (fuzz_u8(p, end) % 8u) {
            case 0: pauli_frame_h(f, a); break;
            case 1: pauli_frame_s(f, a); break;
            case 2: pauli_frame_cnot(f, a, b); break;
            case 3: pauli_frame_cz(f, a, b); break;
            case 4: pauli_frame_inject_x(f, a); break;
            case 5: pauli_frame_inject_z(f, a); break;
            case 6: pauli_frame_inject_y(f, a); break;
            default: pauli_frame_swap(f, a, b); break;
            }
        }
        uint8_t ox = 0, oz = 0;
        pauli_frame_read(f, 0, &ox, &oz);
        (void)pauli_frame_measure_z(f, 0);
        (void)pauli_frame_measure_x(f, 0);
        pauli_frame_clear(f);
        pauli_frame_free(f);
    }

    pauli_frame_batch_t *batch = pauli_frame_batch_create(nq, nshots);
    uint8_t *meas_out = (uint8_t *)calloc(nshots, 1u);
    uint64_t rng = ((uint64_t)fuzz_u32(p, end) << 32) | (uint64_t)fuzz_u32(p, end);
    if (!rng) rng = 0xCAFEBABE1234ULL;
    if (batch && meas_out) {
        double prob = (double)fuzz_u8(p, end) / 180.0; /* 0.0 .. ~1.416 (covers p >= 1.0) */
        pauli_frame_batch_h(batch, 0);
        pauli_frame_batch_s(batch, 0);
        if (nq >= 2u) pauli_frame_batch_cnot(batch, 0, 1);
        pauli_frame_batch_depolarising(batch, 0, prob, &rng);
        pauli_frame_batch_bit_flip(batch, 0, prob, &rng);
        pauli_frame_batch_measure_z(batch, 0, meas_out);
        pauli_frame_batch_measure_z_noisy(batch, 0, prob, &rng, meas_out);
        pauli_frame_batch_clear(batch);
    }
    free(meas_out);
    pauli_frame_batch_free(batch);

    /* Circuit batch sampler with fuzzed op stream including noise channels */
    pf_circuit_op_t ops[24];
    size_t nops = 1u + (size_t)(fuzz_u8(p, end) % 20u);
    size_t nmeas = 0;
    for (size_t i = 0; i < nops; i++) {
        uint8_t k = fuzz_u8(p, end) % 17u;
        uint32_t q0 = (uint32_t)(fuzz_u8(p, end) % nq);
        uint32_t q1 = (uint32_t)(fuzz_u8(p, end) % nq);
        if (q1 == q0 && nq > 1u) q1 = (uint32_t)((q0 + 1u) % nq);
        if ((k == PF_OP_CNOT || k == PF_OP_CZ || k == PF_OP_SWAP || k == PF_OP_DEPOLARIZE2) && nq < 2u) {
            k = PF_OP_H;
        }
        ops[i].kind = k;
        ops[i].q0 = q0;
        ops[i].q1 = q1;
        ops[i].p = (double)fuzz_u8(p, end) / 200.0; /* up to 1.275 */
        if (k == PF_OP_MEASURE || k == PF_OP_MEASURE_NOISY) nmeas++;
    }
    if (nmeas == 0) {
        ops[nops - 1u].kind = PF_OP_MEASURE;
        ops[nops - 1u].q0 = 0;
        nmeas = 1u;
    }
    uint8_t *circ_out = (uint8_t *)calloc(nmeas * nshots, 1u);
    if (circ_out) {
        (void)pauli_frame_batch_sample_circuit(nq, ops, nops, nshots, rng, 1, circ_out);
        free(circ_out);
    }
}

/* ---- tn_frontier.h (planner, MPDO, iPEPS, QTCI) ------------------------ */

static double qtci_test_fn(double x, void *ctx)
{
    double freq = ctx ? *(const double *)ctx : 1.0;
    return cos(freq * x) + 0.5 * x * x;
}

static void fuzz_tn_frontier(const uint8_t **p, const uint8_t *end)
{
    uint8_t sub = fuzz_u8(p, end) % 4u;
    if (sub == 0u) {
        moonlab_tn_hypergraph_t *hg = (moonlab_tn_hypergraph_t *)calloc(1, sizeof(*hg));
        if (!hg) return;
        hg->num_tensors = 2u + (size_t)(fuzz_u8(p, end) % 10u);
        hg->num_indices = 2u + (size_t)(fuzz_u8(p, end) % 16u);
        for (size_t i = 0; i < hg->num_indices; i++) {
            hg->index_dims[i] = 2u + (size_t)(fuzz_u8(p, end) % 3u);
        }
        for (size_t t = 0; t < hg->num_tensors; t++) {
            size_t r = 1u + (size_t)(fuzz_u8(p, end) % 4u);
            hg->tensor_ranks[t] = r;
            for (size_t k = 0; k < r; k++) {
                hg->tensor_indices[t][k] = (size_t)(fuzz_u8(p, end) % hg->num_indices);
            }
        }
        hg->output_rank = (size_t)(fuzz_u8(p, end) % 3u);
        for (size_t k = 0; k < hg->output_rank; k++) {
            hg->output_indices[k] = (size_t)(fuzz_u8(p, end) % hg->num_indices);
        }
        moonlab_tn_plan_t plan;
        memset(&plan, 0, sizeof(plan));
        size_t mem_lim = 64u + ((size_t)fuzz_u8(p, end) << 8);
        if (moonlab_tn_plan_contraction(hg, mem_lim, fuzz_u32(p, end), &plan) == 0) {
            moonlab_tn_plan_free(&plan);
        }
        free(hg);
    } else if (sub == 1u) {
        size_t dim = 1u + (size_t)(fuzz_u8(p, end) % 6u);
        size_t kr  = 1u + (size_t)(fuzz_u8(p, end) % 6u);
        size_t tr  = 1u + (size_t)(fuzz_u8(p, end) % dim);
        double _Complex *M = (double _Complex *)calloc(dim * kr, sizeof(double _Complex));
        double _Complex *rho = (double _Complex *)calloc(dim * dim, sizeof(double _Complex));
        if (M && rho) {
            for (size_t i = 0; i < dim * kr; i++) {
                double re = (double)(int8_t)fuzz_u8(p, end) / 32.0;
                double im = (double)(int8_t)fuzz_u8(p, end) / 32.0;
                M[i] = re + im * I;
            }
            moonlab_mpdo_trunc_result_t info;
            (void)moonlab_mpdo_truncate_positive(dim, kr, M, tr, rho, &info);
        }
        free(M);
        free(rho);
    } else if (sub == 2u) {
        /* Probes D=1..4, chi=1..12 (including D=3, chi=8 stack overflow in 33115942). */
        size_t D = 1u + (size_t)(fuzz_u8(p, end) % 4u);
        size_t chi = 1u + (size_t)(fuzz_u8(p, end) % 12u);
        moonlab_ipeps_t *ip = moonlab_ipeps_create(D, chi);
        if (ip) {
            moonlab_ipeps_set_product(ip, (double)(int8_t)fuzz_u8(p, end) * 0.05);
            (void)moonlab_ipeps_simple_update_tfim(ip, 1.0, 1.5, 0.05, 1u);
            double mz = 0.0, mx = 0.0, e = 0.0;
            (void)moonlab_ipeps_ctmrg_expect(ip, 1.0, 1.5, 1u, &mz, &mx, &e);
            moonlab_ipeps_free(ip);
        }
    } else {
        size_t nbits = 2u + (size_t)(fuzz_u8(p, end) % 4u);
        size_t mbd = 2u + (size_t)(fuzz_u8(p, end) % 3u);
        double freq = 0.5 + (double)(fuzz_u8(p, end) % 10u) * 0.25;
        moonlab_qtci_t *qt = moonlab_qtci_build(qtci_test_fn, &freq, 0.0, 1.0, nbits, mbd, 1e-6);
        if (qt) {
            uint64_t idx = (uint64_t)(fuzz_u8(p, end) % (1u << nbits));
            (void)moonlab_qtci_eval_index(qt, idx);
            (void)moonlab_qtci_integrate(qt);
            moonlab_qtci_free(qt);
        }
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    switch (fuzz_u8(&p, end) % 8u) {
    case 0: fuzz_qrng(&p, end); break;
    case 1: fuzz_ca_mps(&p, end); break;
    case 2: fuzz_vqe(&p, end); break;
    case 3: fuzz_anneal(&p, end); break;
    case 4: fuzz_capabilities_and_anneal_v2(&p, end); break;
    case 5: fuzz_clifford_tableau(&p, end); break;
    case 6: fuzz_pauli_frame(&p, end); break;
    default: fuzz_tn_frontier(&p, end); break;
    }
    return 0;
}
