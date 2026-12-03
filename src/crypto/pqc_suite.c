/**
 * @file pqc_suite.c
 * @brief Thin dispatcher for Moonlab's K6 Post-Quantum Cryptography Suite
 *        (FIPS 204 ML-DSA, FIPS 205 SLH-DSA, FIPS 206 FN-DSA, NIST HQC)
 *        plus the Entropy Accumulation Theorem (EAT) DI-QRNG Certifier
 *        and OS Entropy Probe.
 *
 * Core PQC implementations live in modular files under src/crypto/pqc/:
 *   - src/crypto/pqc/mldsa_fips204.c
 *   - src/crypto/pqc/slhdsa_fips205.c
 *   - src/crypto/pqc/fndsa_fips206.c
 *   - src/crypto/pqc/hqc_nist.c
 */

#include "pqc_suite.h"
#include "pqc/pqc_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
#elif defined(__EMSCRIPTEN__)
#include <unistd.h>
#endif

/* =========================================================================
 * 1. FIPS 204 ML-DSA Dispatcher
 * ========================================================================= */

int moonlab_mldsa_keygen(moonlab_mldsa_level_t level, const uint8_t seed[32],
                         moonlab_mldsa_pk_t *pk, moonlab_mldsa_sk_t *sk) {
    return pqc_mldsa_struct_keygen(level, seed, pk, sk);
}

int moonlab_mldsa_sign(const moonlab_mldsa_sk_t *sk,
                       const uint8_t *msg, size_t msg_len,
                       moonlab_mldsa_sig_t *sig) {
    return pqc_mldsa_struct_sign(sk, msg, msg_len, sig);
}

bool moonlab_mldsa_verify(const moonlab_mldsa_pk_t *pk,
                          const uint8_t *msg, size_t msg_len,
                          const moonlab_mldsa_sig_t *sig) {
    return pqc_mldsa_struct_verify(pk, msg, msg_len, sig);
}

/* =========================================================================
 * 2. FIPS 205 SLH-DSA Dispatcher
 * ========================================================================= */

int moonlab_slhdsa_keygen(moonlab_slhdsa_level_t level, const uint8_t seed[48],
                          moonlab_slhdsa_pk_t *pk, moonlab_slhdsa_sk_t *sk) {
    return pqc_slhdsa_struct_keygen(level, seed, pk, sk);
}

int moonlab_slhdsa_sign(const moonlab_slhdsa_sk_t *sk,
                        const uint8_t *msg, size_t msg_len,
                        moonlab_slhdsa_sig_t *sig) {
    return pqc_slhdsa_struct_sign(sk, msg, msg_len, sig);
}

bool moonlab_slhdsa_verify(const moonlab_slhdsa_pk_t *pk,
                           const uint8_t *msg, size_t msg_len,
                           const moonlab_slhdsa_sig_t *sig) {
    return pqc_slhdsa_struct_verify(pk, msg, msg_len, sig);
}

/* =========================================================================
 * 3. FIPS 206 FN-DSA Dispatcher
 * ========================================================================= */

int moonlab_fndsa_keygen(moonlab_fndsa_level_t level, const uint8_t seed[32],
                         moonlab_fndsa_pk_t *pk, moonlab_fndsa_sk_t *sk) {
    return pqc_fndsa_struct_keygen(level, seed, pk, sk);
}

int moonlab_fndsa_sign(const moonlab_fndsa_sk_t *sk,
                       const uint8_t *msg, size_t msg_len,
                       moonlab_fndsa_sig_t *sig) {
    return pqc_fndsa_struct_sign(sk, msg, msg_len, sig);
}

bool moonlab_fndsa_verify(const moonlab_fndsa_pk_t *pk,
                          const uint8_t *msg, size_t msg_len,
                          const moonlab_fndsa_sig_t *sig) {
    return pqc_fndsa_struct_verify(pk, msg, msg_len, sig);
}

/* =========================================================================
 * 4. NIST HQC KEM Dispatcher
 * ========================================================================= */

int moonlab_hqc_keygen(moonlab_hqc_level_t level, const uint8_t seed[32],
                       moonlab_hqc_pk_t *pk, moonlab_hqc_sk_t *sk) {
    return pqc_hqc_struct_keygen(level, seed, pk, sk);
}

int moonlab_hqc_encaps(const moonlab_hqc_pk_t *pk, const uint8_t coins[32],
                       moonlab_hqc_ct_t *ct, uint8_t shared_secret[32]) {
    return pqc_hqc_struct_encaps(pk, coins, ct, shared_secret);
}

int moonlab_hqc_decaps(const moonlab_hqc_sk_t *sk, const moonlab_hqc_ct_t *ct,
                       uint8_t shared_secret[32]) {
    return pqc_hqc_struct_decaps(sk, ct, shared_secret);
}

/* =========================================================================
 * 5. Entropy Accumulation Theorem (EAT) Finite-Size DI-QRNG Certifier
 * ========================================================================= */

static double binary_entropy(double p) {
    if (p <= 1e-15 || p >= 1.0 - 1e-15) return 0.0;
    return -(p * log2(p) + (1.0 - p) * log2(1.0 - p));
}

int moonlab_eat_diqrng_certify(double observed_chsh_s,
                               size_t num_rounds,
                               double eps_smooth,
                               double eps_ea,
                               moonlab_eat_diqrng_report_t *out) {
    if (!out || num_rounds == 0u || eps_smooth <= 0.0 || eps_ea <= 0.0) return -1;
    memset(out, 0, sizeof(*out));
    const double tsirelson = 2.0 * sqrt(2.0);
    double S = observed_chsh_s;
    if (S > tsirelson) S = tsirelson;
    out->chsh_value = S;
    out->num_rounds = num_rounds;
    out->bell_violated = (S > 2.0);

    if (S <= 2.0) {
        return 0;
    }

    double disc = (0.5 * S) * (0.5 * S) - 1.0;
    if (disc < 0.0) disc = 0.0;
    double p_arg = 0.5 + 0.5 * sqrt(disc);
    double rate = 1.0 - binary_entropy(p_arg);
    if (rate < 0.0) rate = 0.0;

    double v_const = 2.0 * (log2(5.0) + 1.5);
    double log_eps = -2.0 * log2(eps_smooth * eps_ea);
    double penalty = v_const * sqrt(1.0 + log_eps) * sqrt((double)num_rounds);

    double hmin = rate * (double)num_rounds - penalty;
    if (hmin < 0.0) hmin = 0.0;
    double extractable = hmin - 2.0 * log2(1.0 / eps_smooth);
    if (extractable < 0.0) extractable = 0.0;

    out->asymptotic_rate_per_round = rate;
    out->finite_size_penalty_bits = penalty;
    out->certified_min_entropy_bits = hmin;
    out->extractable_bits = extractable;
    return 0;
}

int moonlab_qrng_probe_os_entropy(uint8_t *buf, size_t len, double *out_shannon_bits_per_byte) {
    if (!buf || len == 0u) return -1;
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
    arc4random_buf(buf, len);
#elif defined(_WIN32)
    if (BCryptGenRandom(NULL, (PUCHAR)buf, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        return -1;
    }
#elif defined(__EMSCRIPTEN__)
    size_t off = 0u;
    while (off < len) {
        size_t chunk = (len - off) > 256u ? 256u : (len - off);
        if (getentropy(buf + off, chunk) != 0) return -1;
        off += chunk;
    }
#else
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return -1;
    size_t got = fread(buf, 1u, len, f);
    fclose(f);
    if (got != len) return -1;
#endif
    if (out_shannon_bits_per_byte) {
        size_t hist[256] = {0};
        for (size_t i = 0u; i < len; ++i) hist[buf[i]]++;
        double H = 0.0;
        for (size_t b = 0u; b < 256u; ++b) {
            if (hist[b] == 0u) continue;
            double p = (double)hist[b] / (double)len;
            H -= p * log2(p);
        }
        *out_shannon_bits_per_byte = H;
    }
    return 0;
}
