/**
 * @file pqc_suite.h
 * @brief K6 Post-Quantum Cryptography Reference Suite & EAT DI-QRNG Certifier:
 *        - FIPS 204 ML-DSA (44 / 65 / 87) Module-Lattice Signatures
 *        - FIPS 205 SLH-DSA (128s / 128f / 256s) Stateless Hash-Based Signatures (WOTS+ / XMSS / FORS)
 *        - FIPS 206 FN-DSA (512 / 1024) Compact NTRU Lattice Signatures
 *        - HQC (128 / 192 / 256) NIST Round 4 Code-Based KEM (with Fujisaki-Okamoto)
 *        - Entropy Accumulation Theorem (EAT) Finite-Size DI-QRNG Min-Entropy Certifier
 *
 * Built on Moonlab's FIPS 202 SHA-3 / SHAKE-128 / SHAKE-256 engine.
 * Note: Clean-room reference implementations for research, benchmarking, and
 * protocol verification; for FIPS-140-3 adversarial HSM deployment pair with
 * BoringSSL / liboqs side-channel hardened providers.
 *
 * @stability evolving
 */

#ifndef MOONLAB_PQC_SUITE_H
#define MOONLAB_PQC_SUITE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. FIPS 204 ML-DSA (Dilithium) Module-Lattice Signatures
 * ========================================================================= */

typedef enum moonlab_mldsa_level {
    MOONLAB_MLDSA_44 = 44, /* k=4, l=4, eta=2, tau=39 */
    MOONLAB_MLDSA_65 = 65, /* k=6, l=5, eta=4, tau=49 */
    MOONLAB_MLDSA_87 = 87  /* k=8, l=7, eta=2, tau=60 */
} moonlab_mldsa_level_t;

#define MOONLAB_MLDSA_N 256u
#define MOONLAB_MLDSA_Q 8380417

typedef struct moonlab_mldsa_pk {
    moonlab_mldsa_level_t level;
    uint8_t rho[32];
    int32_t t[8][MOONLAB_MLDSA_N]; /* k polynomials mod q */
} moonlab_mldsa_pk_t;

typedef struct moonlab_mldsa_sk {
    moonlab_mldsa_level_t level;
    uint8_t rho[32];
    uint8_t key_k[32];
    uint8_t tr[64];
    int32_t s1[7][MOONLAB_MLDSA_N];
    int32_t s2[8][MOONLAB_MLDSA_N];
    int32_t t[8][MOONLAB_MLDSA_N];
} moonlab_mldsa_sk_t;

typedef struct moonlab_mldsa_sig {
    moonlab_mldsa_level_t level;
    uint8_t c_tilde[32];
    int32_t z[7][MOONLAB_MLDSA_N];
    size_t attempts_used;
} moonlab_mldsa_sig_t;

/** @stability beta */
MOONLAB_API int moonlab_mldsa_keygen(moonlab_mldsa_level_t level, const uint8_t seed[32],
                                     moonlab_mldsa_pk_t* pk, moonlab_mldsa_sk_t* sk);
/** @stability beta */
MOONLAB_API int moonlab_mldsa_sign(const moonlab_mldsa_sk_t* sk,
                                   const uint8_t* msg, size_t msg_len,
                                   moonlab_mldsa_sig_t* sig);
/** @stability beta */
MOONLAB_API bool moonlab_mldsa_verify(const moonlab_mldsa_pk_t* pk,
                                      const uint8_t* msg, size_t msg_len,
                                      const moonlab_mldsa_sig_t* sig);

/* =========================================================================
 * 2. FIPS 205 SLH-DSA (SPHINCS+ SHAKE) Stateless Hash-Based Signatures
 * ========================================================================= */

typedef enum moonlab_slhdsa_level {
    MOONLAB_SLHDSA_128S = 0,
    MOONLAB_SLHDSA_128F = 1,
    MOONLAB_SLHDSA_256S = 2
} moonlab_slhdsa_level_t;

#define MOONLAB_SLHDSA_MAX_N 32u
#define MOONLAB_SLHDSA_WOTS_LEN 67u /* Max WOTS+ chain count for n=32, w=16 */
#define MOONLAB_SLHDSA_TREE_H 4u    /* 16-leaf Merkle XMSS tree */

typedef struct moonlab_slhdsa_pk {
    moonlab_slhdsa_level_t level;
    size_t n_bytes;
    uint8_t pk_seed[MOONLAB_SLHDSA_MAX_N];
    uint8_t pk_root[MOONLAB_SLHDSA_MAX_N];
} moonlab_slhdsa_pk_t;

typedef struct moonlab_slhdsa_sk {
    moonlab_slhdsa_pk_t pk;
    uint8_t sk_seed[MOONLAB_SLHDSA_MAX_N];
    uint8_t sk_prf[MOONLAB_SLHDSA_MAX_N];
} moonlab_slhdsa_sk_t;

typedef struct moonlab_slhdsa_sig {
    moonlab_slhdsa_level_t level;
    uint8_t opt_rand[MOONLAB_SLHDSA_MAX_N];
    uint32_t leaf_idx;
    uint8_t wots_sig[MOONLAB_SLHDSA_WOTS_LEN][MOONLAB_SLHDSA_MAX_N];
    uint8_t auth_path[MOONLAB_SLHDSA_TREE_H][MOONLAB_SLHDSA_MAX_N];
} moonlab_slhdsa_sig_t;

/** @stability beta */
MOONLAB_API int moonlab_slhdsa_keygen(moonlab_slhdsa_level_t level, const uint8_t seed[48],
                                      moonlab_slhdsa_pk_t* pk, moonlab_slhdsa_sk_t* sk);
/** @stability beta */
MOONLAB_API int moonlab_slhdsa_sign(const moonlab_slhdsa_sk_t* sk,
                                    const uint8_t* msg, size_t msg_len,
                                    moonlab_slhdsa_sig_t* sig);
/** @stability beta */
MOONLAB_API bool moonlab_slhdsa_verify(const moonlab_slhdsa_pk_t* pk,
                                       const uint8_t* msg, size_t msg_len,
                                       const moonlab_slhdsa_sig_t* sig);

/* =========================================================================
 * 3. FIPS 206 FN-DSA (Falcon) Compact NTRU Lattice Signatures
 * ========================================================================= */

typedef enum moonlab_fndsa_level {
    MOONLAB_FNDSA_512 = 512,
    MOONLAB_FNDSA_1024 = 1024
} moonlab_fndsa_level_t;

#define MOONLAB_FNDSA_Q 12289

typedef struct moonlab_fndsa_pk {
    moonlab_fndsa_level_t level;
    int16_t h[1024]; /* Public NTRU polynomial h = g * f^{-1} mod q */
} moonlab_fndsa_pk_t;

typedef struct moonlab_fndsa_sk {
    moonlab_fndsa_level_t level;
    int16_t f[1024];
    int16_t g[1024];
    int16_t h[1024];
    uint8_t seed[32];
} moonlab_fndsa_sk_t;

typedef struct moonlab_fndsa_sig {
    moonlab_fndsa_level_t level;
    uint8_t salt[40];
    int16_t s2[1024]; /* Compact signature polynomial s2; s1 = c - s2*h mod q */
    double norm_sq;
} moonlab_fndsa_sig_t;

/** @stability beta */
MOONLAB_API int moonlab_fndsa_keygen(moonlab_fndsa_level_t level, const uint8_t seed[32],
                                     moonlab_fndsa_pk_t* pk, moonlab_fndsa_sk_t* sk);
/** @stability beta */
MOONLAB_API int moonlab_fndsa_sign(const moonlab_fndsa_sk_t* sk,
                                   const uint8_t* msg, size_t msg_len,
                                   moonlab_fndsa_sig_t* sig);
/** @stability beta */
MOONLAB_API bool moonlab_fndsa_verify(const moonlab_fndsa_pk_t* pk,
                                      const uint8_t* msg, size_t msg_len,
                                      const moonlab_fndsa_sig_t* sig);

/* =========================================================================
 * 4. HQC (NIST Round 4 Code-Based KEM with Fujisaki-Okamoto Transform)
 * ========================================================================= */

typedef enum moonlab_hqc_level {
    MOONLAB_HQC_128 = 128,
    MOONLAB_HQC_192 = 192,
    MOONLAB_HQC_256 = 256
} moonlab_hqc_level_t;

/* Compact quasi-cyclic binary ring GF(2)[X]/(X^N - 1), N = 1024 bits (16 x uint64) */
#define MOONLAB_HQC_WORDS 16u
#define MOONLAB_HQC_BITS  (MOONLAB_HQC_WORDS * 64u)

typedef struct moonlab_hqc_pk {
    moonlab_hqc_level_t level;
    uint64_t h[MOONLAB_HQC_WORDS];
    uint64_t s[MOONLAB_HQC_WORDS];
} moonlab_hqc_pk_t;

typedef struct moonlab_hqc_sk {
    moonlab_hqc_pk_t pk;
    uint64_t x[MOONLAB_HQC_WORDS];
    uint64_t y[MOONLAB_HQC_WORDS];
    uint8_t sigma[32]; /* Implicit rejection secret for Fujisaki-Okamoto */
} moonlab_hqc_sk_t;

typedef struct moonlab_hqc_ct {
    uint64_t u[MOONLAB_HQC_WORDS];
    uint64_t v[MOONLAB_HQC_WORDS];
    uint8_t d[32]; /* Confirmation tag */
} moonlab_hqc_ct_t;

/** @stability beta */
MOONLAB_API int moonlab_hqc_keygen(moonlab_hqc_level_t level, const uint8_t seed[32],
                                   moonlab_hqc_pk_t* pk, moonlab_hqc_sk_t* sk);
/** @stability beta */
MOONLAB_API int moonlab_hqc_encaps(const moonlab_hqc_pk_t* pk, const uint8_t coins[32],
                                   moonlab_hqc_ct_t* ct, uint8_t shared_secret[32]);
/** @stability beta */
MOONLAB_API int moonlab_hqc_decaps(const moonlab_hqc_sk_t* sk, const moonlab_hqc_ct_t* ct,
                                   uint8_t shared_secret[32]);

/* =========================================================================
 * 5. Entropy Accumulation Theorem (EAT) Finite-Size DI-QRNG Certifier
 * ========================================================================= */

typedef struct moonlab_eat_diqrng_report {
    double chsh_value;                /* Observed CHSH S in [0, 2*sqrt(2)] */
    size_t num_rounds;
    double asymptotic_rate_per_round; /* von Neumann entropy rate H(A|E) in [0, 1] */
    double finite_size_penalty_bits;  /* EAT second-order O(sqrt(n)) correction */
    double certified_min_entropy_bits;/* H_min^{eps_s}(A^n | E) >= 0 */
    double extractable_bits;          /* After Toeplitz privacy amplification */
    bool bell_violated;               /* S > 2.0 */
} moonlab_eat_diqrng_report_t;

/** @stability beta */
MOONLAB_API int moonlab_eat_diqrng_certify(double observed_chsh_s,
                                           size_t num_rounds,
                                           double eps_smooth,
                                           double eps_ea,
                                           moonlab_eat_diqrng_report_t* out);

/** @brief Non-deterministic OS/hardware entropy probe (fills buf and verifies non-zero Shannon entropy). @stability beta */
MOONLAB_API int moonlab_qrng_probe_os_entropy(uint8_t* buf, size_t len, double* out_shannon_bits_per_byte);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_PQC_SUITE_H */
