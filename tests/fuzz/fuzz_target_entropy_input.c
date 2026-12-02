/**
 * @file    fuzz_target_entropy_input.c
 * @brief   Surface: caller-supplied bytes into entropy, health, DI-QRNG, and EAT paths.
 *
 * Covers:
 *   - `entropy_util_extract` / `estimate` / `test_data` / `mix`
 *   - `health_tests_startup` / `health_tests_run_batch` (SP 800-90B RCT/APT)
 *   - `qrng_di_min_entropy_from_chsh`, `qrng_di_raw_bytes_for_output`,
 *     `qrng_di_toeplitz_extract` (`applications/qrng_di.h`)
 *   - `moonlab_eat_diqrng_certify`, `moonlab_qrng_probe_os_entropy` (`crypto/pqc_suite.h`)
 */

#include "fuzz_common.h"

#include "utils/entropy.h"
#include "applications/health_tests.h"
#include "applications/qrng_di.h"
#include "crypto/pqc_suite.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>

static void fuzz_di_qrng_and_eat(const uint8_t **p, const uint8_t *end)
{
    uint8_t sel = fuzz_u8(p, end);
    uint8_t s_raw = fuzz_u8(p, end);
    /* Map s_raw across [0.0, 3.2] including <= 2.0, (2.0, 2*sqrt(2)), and >= 2*sqrt(2). */
    double chsh = ((double)s_raw / 255.0) * 3.2;

    double h_min = qrng_di_min_entropy_from_chsh(chsh);
    assert(h_min >= 0.0 && h_min <= 1.0);
    if (chsh <= 2.0) {
        assert(h_min == 0.0);
    }

    size_t n_out = 1u + (size_t)(fuzz_u8(p, end) % 64u);
    size_t eps_bits = (size_t)(fuzz_u8(p, end) % 65u);
    size_t raw_needed = qrng_di_raw_bytes_for_output(chsh, n_out, eps_bits);
    if (h_min <= 0.0) {
        assert(raw_needed == 0u);
    } else {
        assert(raw_needed >= n_out);
    }

    /* Direct Toeplitz extractor fuzzing (valid, short-seed, and NULL-arg paths). */
    size_t n_in = (size_t)(fuzz_u8(p, end) % 65u);
    size_t n_out_t = (size_t)(fuzz_u8(p, end) % 65u);
    size_t n_seed = (size_t)(fuzz_u8(p, end) % 160u);
    if (sel & 1u && raw_needed > 0u && raw_needed <= 512u) {
        n_in = raw_needed;
        n_out_t = n_out;
        n_seed = (n_in * 8u + n_out_t * 8u - 1u + 7u) / 8u;
    }

    uint8_t *raw  = (uint8_t *)malloc(n_in ? n_in : 1u);
    uint8_t *seed = (uint8_t *)malloc(n_seed ? n_seed : 1u);
    uint8_t *out  = (uint8_t *)malloc(n_out_t ? n_out_t : 1u);
    if (raw && seed && out) {
        fuzz_fill(p, end, raw, n_in);
        fuzz_fill(p, end, seed, n_seed);
        int rc = qrng_di_toeplitz_extract(raw, n_in, seed, n_seed, out, n_out_t);
        if (n_in == 0u || n_out_t == 0u) {
            assert(rc == -1);
        } else {
            size_t need_bits = n_in * 8u + n_out_t * 8u - 1u;
            if (n_seed * 8u < need_bits) {
                assert(rc == -2);
            } else {
                assert(rc == 0);
            }
        }
        assert(qrng_di_toeplitz_extract(NULL, 1u, seed, 8u, out, 1u) == -1);
    }
    free(raw);
    free(seed);
    free(out);

    /* EAT finite-size DI-QRNG certifier. */
    size_t num_rounds = (size_t)(fuzz_u32(p, end) % 2000000u);
    double eps_s  = 1e-12 + ((double)(fuzz_u8(p, end) % 100u) + 1.0) * 1e-4;
    double eps_ea = 1e-12 + ((double)(fuzz_u8(p, end) % 100u) + 1.0) * 1e-4;
    if ((sel & 0x06u) == 0x06u) {
        /* Probe invalid argument rejection cleanly. */
        eps_s = 0.0;
    }
    moonlab_eat_diqrng_report_t report;
    int eat_rc = moonlab_eat_diqrng_certify(chsh, num_rounds, eps_s, eps_ea, &report);
    if (num_rounds == 0u || eps_s <= 0.0 || eps_ea <= 0.0) {
        assert(eat_rc == -1);
    } else {
        assert(eat_rc == 0);
        assert(!isnan(report.certified_min_entropy_bits));
        assert(report.certified_min_entropy_bits >= 0.0);
        assert(report.extractable_bits >= 0.0);
    }
    assert(moonlab_eat_diqrng_certify(chsh, 1000u, 1e-6, 1e-6, NULL) == -1);

    /* OS/hardware entropy probe (bounded <= 256 bytes + NULL/0 guard). */
    size_t probe_len = (size_t)(fuzz_u8(p, end) % 129u);
    uint8_t probe_buf[128];
    double shannon = 0.0;
    int probe_rc = moonlab_qrng_probe_os_entropy(
        probe_len ? probe_buf : NULL, probe_len, &shannon);
    if (probe_len == 0u) {
        assert(probe_rc == -1);
    } else {
        assert(probe_rc == 0 || probe_rc == -1);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    /* First byte selects an output length for the conditioner so both
     * the short-tail (< 8) and the exact-multiple cases are hit. */
    uint32_t out_len = (fuzz_u8(&p, end) % 129u); /* 0..128 */
    uint8_t mode = fuzz_u8(&p, end);
    const uint8_t *body = p;
    size_t body_len = (size_t)(end - p);

    /* Conditioner: extract out_len bytes from the remaining stream. */
    if (out_len > 0 && body_len > 0) {
        uint8_t out[128];
        (void)entropy_util_extract(body, body_len, out, out_len);
    } else {
        uint8_t one;
        (void)entropy_util_extract(body, body_len, &one, 0);
    }

    /* Statistical estimators over the raw stream. */
    (void)entropy_util_estimate(body, body_len);
    entropy_util_quality_t q;
    (void)entropy_util_test_data(body, body_len, &q);

    /* Pool mixing needs a live context. */
    entropy_util_ctx_t *ctx = entropy_util_create();
    if (ctx) {
        entropy_util_mix(ctx, body, body_len);
        entropy_util_destroy(ctx);
    }

    /* SP 800-90B health tests: startup + continuous batch. */
    health_test_ctx_t hctx;
    if (health_tests_init(&hctx) == HEALTH_SUCCESS) {
        (void)health_tests_startup(&hctx, body, body_len);
        (void)health_tests_run_batch(&hctx, body, body_len);
        health_tests_free(&hctx);
    }

    /* Exercise DI-QRNG Toeplitz + EAT certifier + OS entropy probe. */
    if (mode & 1u) {
        fuzz_di_qrng_and_eat(&p, end);
    }

    return 0;
}
