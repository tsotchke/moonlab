/**
 * @file test_k6_pqc_suite.c
 * @brief ICC Verification for K6 NIST PQC Suite (ML-DSA, SLH-DSA, FN-DSA, HQC)
 *        & Entropy Accumulation Theorem (EAT) DI-QRNG Certifier + OS Entropy Probe.
 */

#include "../../src/crypto/pqc_suite.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

static void test_mldsa_fips204(void) {
    printf("Testing K6 FIPS 204 ML-DSA-44 & ML-DSA-65 KeyGen / Sign / Verify / Tamper-Reject...\n");
    const uint8_t seed[32] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
                              17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32};
    const uint8_t msg[] = "Moonlab v1.4.0 FIPS 204 ML-DSA verification message";
    uint8_t bad_msg[sizeof(msg)];
    memcpy(bad_msg, msg, sizeof(msg));
    bad_msg[10] ^= 0x01u;

    const moonlab_mldsa_level_t levels[2] = {MOONLAB_MLDSA_44, MOONLAB_MLDSA_65};
    for (int i = 0; i < 2; ++i) {
        moonlab_mldsa_pk_t pk;
        moonlab_mldsa_sk_t sk;
        moonlab_mldsa_sig_t sig;
        CHECK(moonlab_mldsa_keygen(levels[i], seed, &pk, &sk) == 0);
        CHECK(moonlab_mldsa_sign(&sk, msg, sizeof(msg) - 1u, &sig) == 0);
        CHECK(moonlab_mldsa_verify(&pk, msg, sizeof(msg) - 1u, &sig) == true);
        /* Reject 1-bit message tamper */
        CHECK(moonlab_mldsa_verify(&pk, bad_msg, sizeof(bad_msg) - 1u, &sig) == false);
        /* Reject 1-bit signature tamper */
        sig.z[0][3] ^= 1;
        CHECK(moonlab_mldsa_verify(&pk, msg, sizeof(msg) - 1u, &sig) == false);
    }
    printf("  ok (ML-DSA-44 & ML-DSA-65 verified + message/sig tamper rejected)\n");
}

static void test_slhdsa_fips205(void) {
    printf("Testing K6 FIPS 205 SLH-DSA-128s & 256s KeyGen / Sign / Verify / Tamper-Reject...\n");
    uint8_t seed[48];
    for (int i = 0; i < 48; ++i) seed[i] = (uint8_t)(0xA0 + i);
    const uint8_t msg[] = "Moonlab v1.4.0 FIPS 205 SLH-DSA stateless hash signature";
    uint8_t bad_msg[sizeof(msg)];
    memcpy(bad_msg, msg, sizeof(msg));
    bad_msg[0] ^= 0x80u;

    const moonlab_slhdsa_level_t lvls[2] = {MOONLAB_SLHDSA_128S, MOONLAB_SLHDSA_256S};
    for (int i = 0; i < 2; ++i) {
        moonlab_slhdsa_pk_t pk;
        moonlab_slhdsa_sk_t sk;
        moonlab_slhdsa_sig_t sig;
        CHECK(moonlab_slhdsa_keygen(lvls[i], seed, &pk, &sk) == 0);
        CHECK(moonlab_slhdsa_sign(&sk, msg, sizeof(msg) - 1u, &sig) == 0);
        CHECK(moonlab_slhdsa_verify(&pk, msg, sizeof(msg) - 1u, &sig) == true);
        CHECK(moonlab_slhdsa_verify(&pk, bad_msg, sizeof(bad_msg) - 1u, &sig) == false);
        sig.auth_path[0][0] ^= 0x01u;
        CHECK(moonlab_slhdsa_verify(&pk, msg, sizeof(msg) - 1u, &sig) == false);
    }
    printf("  ok (SLH-DSA-128s & SLH-DSA-256s WOTS+/XMSS verified + tamper rejected)\n");
}

static void test_fndsa_fips206(void) {
    printf("Testing K6 FIPS 206 FN-DSA-512 Compact NTRU Lattice Signature...\n");
    uint8_t seed[32];
    for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)(0x33 ^ i);
    const uint8_t msg[] = "Moonlab v1.4.0 FIPS 206 FN-DSA NTRU signature";
    uint8_t bad_msg[sizeof(msg)];
    memcpy(bad_msg, msg, sizeof(msg));
    bad_msg[5] ^= 0x04u;

    moonlab_fndsa_pk_t pk;
    moonlab_fndsa_sk_t sk;
    moonlab_fndsa_sig_t sig;
    CHECK(moonlab_fndsa_keygen(MOONLAB_FNDSA_512, seed, &pk, &sk) == 0);
    CHECK(moonlab_fndsa_sign(&sk, msg, sizeof(msg) - 1u, &sig) == 0);
    CHECK(moonlab_fndsa_verify(&pk, msg, sizeof(msg) - 1u, &sig) == true);
    CHECK(moonlab_fndsa_verify(&pk, bad_msg, sizeof(bad_msg) - 1u, &sig) == false);
    printf("  ok (FN-DSA-512 verified, ||(s1,s2)||^2=%.0f, tampered msg rejected)\n", sig.norm_sq);
}

static void test_hqc_kem(void) {
    printf("Testing K6 HQC-128 Code-Based KEM (KeyGen/Encaps/Decaps + FO implicit rejection)...\n");
    uint8_t seed[32], coins[32], ss_enc[32], ss_dec[32], ss_bad[32];
    for (int i = 0; i < 32; ++i) { seed[i] = (uint8_t)(i * 7 + 3); coins[i] = (uint8_t)(0xF1 - i); }

    moonlab_hqc_pk_t pk;
    moonlab_hqc_sk_t sk;
    moonlab_hqc_ct_t ct;
    CHECK(moonlab_hqc_keygen(MOONLAB_HQC_128, seed, &pk, &sk) == 0);
    CHECK(moonlab_hqc_encaps(&pk, coins, &ct, ss_enc) == 0);
    CHECK(moonlab_hqc_decaps(&sk, &ct, ss_dec) == 0);
    CHECK(memcmp(ss_enc, ss_dec, 32u) == 0);

    /* Tamper 1 bit of ciphertext -> Fujisaki-Okamoto implicit rejection returns DIFFERENT key! */
    ct.u[0] ^= 1ULL;
    CHECK(moonlab_hqc_decaps(&sk, &ct, ss_bad) == 0);
    CHECK(memcmp(ss_enc, ss_bad, 32u) != 0);
    printf("  ok (HQC-128 shared secret matched + 1-bit ciphertext tamper implicitly rejected)\n");
}

static void test_eat_diqrng_and_os_entropy(void) {
    printf("Testing K6 EAT Finite-Size DI-QRNG Certifier & Non-Deterministic OS Entropy Probe...\n");
    moonlab_eat_diqrng_report_t r_tsir, r_mid, r_class;
    CHECK(moonlab_eat_diqrng_certify(2.0 * sqrt(2.0), 1000000u, 1e-6, 1e-6, &r_tsir) == 0);
    CHECK(moonlab_eat_diqrng_certify(2.60, 1000000u, 1e-6, 1e-6, &r_mid) == 0);
    CHECK(moonlab_eat_diqrng_certify(2.00, 1000000u, 1e-6, 1e-6, &r_class) == 0);

    CHECK(r_tsir.bell_violated && fabs(r_tsir.asymptotic_rate_per_round - 1.0) < 1e-12);
    CHECK(r_tsir.certified_min_entropy_bits > 900000.0);
    CHECK(r_mid.bell_violated && r_mid.certified_min_entropy_bits > 0.0 &&
          r_mid.certified_min_entropy_bits < r_tsir.certified_min_entropy_bits);
    CHECK(!r_class.bell_violated && r_class.certified_min_entropy_bits == 0.0);

    /* Tsotchke-chan non-determinism audit: two consecutive OS entropy probes MUST differ & have high Shannon entropy! */
    uint8_t b1[256], b2[256];
    double h1 = 0.0, h2 = 0.0;
    CHECK(moonlab_qrng_probe_os_entropy(b1, sizeof(b1), &h1) == 0);
    CHECK(moonlab_qrng_probe_os_entropy(b2, sizeof(b2), &h2) == 0);
    CHECK(memcmp(b1, b2, sizeof(b1)) != 0);
    CHECK(h1 > 6.5 && h2 > 6.5);
    printf("  ok (EAT S=2.828->%.0f bits, S=2.60->%.0f bits, S=2.0->0 bits; OS entropy %.2f bits/byte non-deterministic)\n",
           r_tsir.extractable_bits, r_mid.extractable_bits, h1);
}

int main(void) {
    test_mldsa_fips204();
    test_slhdsa_fips205();
    test_fndsa_fips206();
    test_hqc_kem();
    test_eat_diqrng_and_os_entropy();
    printf("All K6 NIST PQC & EAT DI-QRNG tests passed!\n");
    return 0;
}
