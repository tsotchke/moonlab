/**
 * @file test_vqe_gradient_contract.c
 * @brief VQE exact-or-error gradient contract (Eshkol RFC 4.4).
 *
 * vqe_compute_gradient must return an exact gradient or an explicit error:
 *   - noise-free: succeeds (adjoint or exact parameter shift);
 *   - noise attached: returns VQE_GRADIENT_ERR_NOT_EXACT unless the caller
 *     opts into stochastic PSR via vqe_solver_set_allow_stochastic_gradient;
 *   - NULL ansatz: returns VQE_GRADIENT_ERR_INVALID (guarded, no deref).
 * Also exercises vqe_result_free.
 */

#include "../../src/algorithms/vqe.h"
#include "../../src/quantum/gates.h"
#include "../../src/utils/quantum_entropy.h"
#include "../../src/applications/hardware_entropy.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

/* Issue #49 reproducer: RY(t) applied twice on qubit 0 gives E(t) = cos(2t),
 * frequency = 2, so the 4-term {1/2, 1} shift rule cancels identically to 0. */
static qs_error_t custom_double_ry(quantum_state_t *state,
                                   const double *parameters,
                                   size_t num_parameters,
                                   const noise_model_t *noise,
                                   quantum_entropy_ctx_t *entropy,
                                   void *user_data) {
    (void)noise; (void)entropy; (void)user_data;
    if (!state || !parameters || num_parameters != 1) return QS_ERROR_INVALID_PARAM;
    qs_error_t rc = gate_ry(state, 0, parameters[0]);
    if (rc != QS_SUCCESS) return rc;
    return gate_ry(state, 0, parameters[0]);
}

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL " fmt "\n", ##__VA_ARGS__); \
        failures++; \
    } \
} while (0)

int main(void) {
    fprintf(stdout, "=== VQE exact-or-error gradient contract ===\n");

    pauli_hamiltonian_t *H = vqe_create_h2_hamiltonian(0.74);
    CHECK(H != NULL, "H2 Hamiltonian");
    if (!H) return 1;

    vqe_ansatz_t *ansatz = vqe_create_hardware_efficient_ansatz(H->num_qubits, 2);
    vqe_optimizer_t *opt = vqe_optimizer_create(VQE_OPTIMIZER_ADAM);
    entropy_ctx_t hw; entropy_init(&hw);
    quantum_entropy_ctx_t e;
    quantum_entropy_init(&e, (quantum_entropy_fn)entropy_get_bytes, &hw);
    vqe_solver_t *solver = vqe_solver_create(H, ansatz, opt, &e);
    CHECK(solver != NULL, "solver");
    if (!solver) { return 1; }

    double *grad = calloc(ansatz->num_parameters, sizeof(double));

    /* 1. Noise-free: exact gradient succeeds. */
    int rc0 = vqe_compute_gradient(solver, ansatz->parameters, grad);
    fprintf(stdout, "  noise-free rc = %d (expect %d)\n", rc0, VQE_GRADIENT_SUCCESS);
    CHECK(rc0 == VQE_GRADIENT_SUCCESS, "noise-free gradient must be exact");

    /* 2. Noise attached, default contract: refuse with NOT_EXACT. */
    noise_model_t *noise = vqe_create_depolarizing_noise(1e-3, 1e-2, 1e-2);
    CHECK(noise != NULL, "noise model");
    vqe_solver_set_noise(solver, noise);
    int rc1 = vqe_compute_gradient(solver, ansatz->parameters, grad);
    fprintf(stdout, "  noisy default rc = %d (expect %d)\n", rc1, VQE_GRADIENT_ERR_NOT_EXACT);
    CHECK(rc1 == VQE_GRADIENT_ERR_NOT_EXACT,
          "noisy gradient must refuse (exact-or-error), got %d", rc1);

    /* 3. Opt into stochastic PSR: now allowed. */
    vqe_solver_set_allow_stochastic_gradient(solver, 1);
    int rc2 = vqe_compute_gradient(solver, ansatz->parameters, grad);
    fprintf(stdout, "  noisy opted-in rc = %d (expect %d)\n", rc2, VQE_GRADIENT_SUCCESS);
    CHECK(rc2 == VQE_GRADIENT_SUCCESS, "opted-in stochastic PSR must run, got %d", rc2);

    /* 4. NULL-ansatz guard. */
    vqe_ansatz_t *saved = solver->ansatz;
    solver->ansatz = NULL;
    int rc3 = vqe_compute_gradient(solver, ansatz->parameters, grad);
    solver->ansatz = saved;
    fprintf(stdout, "  null-ansatz rc = %d (expect %d)\n", rc3, VQE_GRADIENT_ERR_INVALID);
    CHECK(rc3 == VQE_GRADIENT_ERR_INVALID, "null ansatz must be guarded, got %d", rc3);

    /* 5. vqe_result_free on a solve result (drop noise first to keep it fast). */
    vqe_solver_set_noise(solver, NULL);
    vqe_result_t result = vqe_solve(solver);
    vqe_result_free(&result);
    CHECK(result.optimal_parameters == NULL, "vqe_result_free nulls owned array");

    /* 6. Issue #49 regression: VQE_ANSATZ_CUSTOM with frequency-2 parameter
     *    (RY(t) applied twice, H = Z, t = 0.4, dE/dt = -2 sin(0.8)).
     *    Must refuse by default (exact-or-error, leaving output untouched)
     *    and compute accurate central differences when opted in. */
    {
        pauli_hamiltonian_t *Hz = pauli_hamiltonian_create(1, 1);
        CHECK(Hz != NULL, "1q Z Hamiltonian");
        if (Hz) {
            pauli_hamiltonian_add_term(Hz, 1.0, "Z", 0);
            Hz->hf_reference = 0;
            vqe_ansatz_t *ca = vqe_create_custom_ansatz(1, 1, custom_double_ry, NULL);
            vqe_optimizer_t *co = vqe_optimizer_create(VQE_OPTIMIZER_GRADIENT_DESCENT);
            vqe_solver_t *cs = vqe_solver_create(Hz, ca, co, &e);
            CHECK(ca && co && cs, "custom frequency-2 solver created");
            if (ca && co && cs) {
                double theta = 0.4;
                double cgrad = 1234.5;
                int crc0 = vqe_compute_gradient(cs, &theta, &cgrad);
                fprintf(stdout, "  custom default rc = %d (expect %d)\n",
                        crc0, VQE_GRADIENT_ERR_NOT_EXACT);
                CHECK(crc0 == VQE_GRADIENT_ERR_NOT_EXACT,
                      "custom ansatz must refuse by default (got %d)", crc0);
                CHECK(cgrad == 1234.5,
                      "refused custom gradient must not overwrite output");

                vqe_solver_set_allow_approximate_gradient(cs, 1);
                int crc1 = vqe_compute_gradient(cs, &theta, &cgrad);
                double expected = -2.0 * sin(2.0 * theta);
                fprintf(stdout, "  custom opted-in rc = %d, grad = %.12f (expect %.12f)\n",
                        crc1, cgrad, expected);
                CHECK(crc1 == VQE_GRADIENT_SUCCESS,
                      "opted-in custom gradient must succeed (got %d)", crc1);
                CHECK(fabs(cgrad - expected) < 1e-7,
                      "opted-in custom central-diff matches -2*sin(0.8) (err=%.3e)",
                      fabs(cgrad - expected));
            }
            vqe_solver_free(cs);
            vqe_optimizer_free(co);
            vqe_ansatz_free(ca);
            pauli_hamiltonian_free(Hz);
        }
    }

    free(grad);
    vqe_solver_free(solver);
    vqe_ansatz_free(ansatz);
    vqe_optimizer_free(opt);
    pauli_hamiltonian_free(H);

    if (failures == 0) {
        fprintf(stdout, "PASS\n");
        return 0;
    }
    fprintf(stderr, "FAIL: %d assertion failure(s)\n", failures);
    return 1;
}
