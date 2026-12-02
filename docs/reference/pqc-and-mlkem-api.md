# Post-Quantum Cryptography (PQC) and ML-KEM API Reference

Moonlab separates its cryptographic modules into two distinct engineering tiers across `src/crypto/mlkem/mlkem.h`, `src/crypto/sha3/sha3.h`, `src/crypto/aes/aes.h`, `src/crypto/drbg/ctr_drbg.h`, and `src/crypto/pqc_suite.h`:

- **Tier 1 (Production / KAT-Verified):** `src/crypto/mlkem/mlkem.c` and `src/crypto/mlkem/poly.c` (FIPS 203 ML-KEM verified against official NIST Automated Cryptographic Validation Protocol (ACVP) Known Answer Test (KAT) vectors in `tests/unit/test_mlkem_acvp.c`), `src/crypto/sha3/sha3.c` (FIPS 202 SHA-3 and SHAKE), `src/crypto/aes/aes.c` (FIPS 197 AES-256 ECB matched to Appendix C.3 vectors), and `src/crypto/drbg/ctr_drbg.c` (NIST SP 800-90A AES-256 CTR_DRBG).
- **Tier 2 (NON-FIPS / QUARANTINED PROTOTYPE):** `src/crypto/pqc_suite.h` and `src/crypto/pqc_suite.c` (prototype signature, KEM, and device-independent quantum random number generator (DI-QRNG) certifier implementations that are NOT NIST KAT-verified and NOT standards-compliant).

> **CRITICAL SECURITY WARNING (`src/crypto/pqc_suite.h` IS NON-FIPS AND CRYPTOGRAPHICALLY BROKEN):** Do NOT claim FIPS 204 (ML-DSA), FIPS 205 (SLH-DSA), FIPS 206 (FN-DSA), or NIST HQC compliance for `src/crypto/pqc_suite.h` or `src/crypto/pqc_suite.c`, and do NOT deploy `moonlab_mldsa_keygen`, `moonlab_slhdsa_keygen`, `moonlab_fndsa_keygen`, or `moonlab_hqc_keygen` for real cryptographic security. Specifically, (1) `moonlab_mldsa_sign` and `moonlab_mldsa_verify` in `src/crypto/pqc_suite.c` omit the NTT, Power2Round, MakeHint, and FIPS 204 bit-packing and leak secret polynomial sparsity through a secret-dependent branch; (2) `moonlab_slhdsa_sign` uses a single 16-leaf XMSS Merkle tree (`MOONLAB_SLHDSA_TREE_H` = 4) without a hypertree or FORS, breaking security after roughly four signatures; (3) `moonlab_fndsa_sign` never solves the NTRU equation fG - gF = q, uses deterministic rounding that leaks the secret lattice basis, and accepts a verification norm bound roughly 47 times looser than Falcon; (4) `moonlab_hqc_encaps` operates in the reducible binary ring GF(2)[X]/(X^1024 - 1) (`MOONLAB_HQC_BITS` = 1024) with a 16x repetition code rather than NIST HQC BCH/RM parameters; and (5) `src/crypto/pqc_suite.h` omits `MOONLAB_API` on every symbol.

---

## Tier 1: ML-KEM (FIPS 203, ACVP KAT-Verified)

`src/crypto/mlkem/mlkem.h`, `src/crypto/mlkem/params.h`, and `src/crypto/mlkem/poly.h` (guarded by `MOONLAB_MLKEM_H`, `MOONLAB_MLKEM_PARAMS_H`, and `MOONLAB_MLKEM_POLY_H`) implement FIPS 203 ML-KEM-512, ML-KEM-768, and ML-KEM-1024 over a shared engine in `src/crypto/mlkem/mlkem.c`. Conformance for KeyGen, Encaps, Decaps, encapsulation-key modulus validation, and decapsulation-key hash validation is verified against official NIST ACVP vectors in `tests/unit/test_mlkem_acvp.c` and `tests/unit/test_mlkem_nist_kat.c`, alongside unit tests in `tests/unit/test_mlkem.c` and `tests/unit/test_mlkem_poly.c`.

### Shared Ring and Parameter-Set Constants (`src/crypto/mlkem/params.h`)

The polynomial ring constants `MLKEM_N`, `MLKEM_Q`, `MLKEM_SYMBYTES`, `MLKEM_POLYBYTES`, and `MLKEM_MAX_K` in `src/crypto/mlkem/params.h` parameterize the three FIPS 203 security categories.

```c
#define MOONLAB_MLKEM_PARAMS_H

#define MLKEM_N         256
#define MLKEM_Q         3329
#define MLKEM_SYMBYTES  32
#define MLKEM_POLYBYTES 384
#define MLKEM_MAX_K     4

typedef struct {
    int k;
    int eta1;
    int eta2;
    int du;
    int dv;
    int polyvec_bytes;
    int polyvec_compressed;
    int poly_compressed;
    int publickey_bytes;
    int secretkey_bytes;
    int ciphertext_bytes;
} mlkem_params_t;

extern const mlkem_params_t MLKEM_512_PARAMS;
extern const mlkem_params_t MLKEM_768_PARAMS;
extern const mlkem_params_t MLKEM_1024_PARAMS;
```

All parameter-set constants in `src/crypto/mlkem/params.h` are preprocessor macros derived from FIPS 203 Table 2.

| Macro | ML-KEM-512 | ML-KEM-768 | ML-KEM-1024 | Description |
|---|---:|---:|---:|---|
| `MLKEM512_K` / `MLKEM768_K` / `MLKEM1024_K` | 2 | 3 | 4 | Module rank k |
| `MLKEM512_ETA1` / `MLKEM768_ETA1` / `MLKEM1024_ETA1` | 3 | 2 | 2 | Centered binomial parameter eta1 |
| `MLKEM512_ETA2` / `MLKEM768_ETA2` / `MLKEM1024_ETA2` | 2 | 2 | 2 | Centered binomial parameter eta2 |
| `MLKEM512_DU` / `MLKEM768_DU` / `MLKEM1024_DU` | 10 | 10 | 11 | Ciphertext u compression bits |
| `MLKEM512_DV` / `MLKEM768_DV` / `MLKEM1024_DV` | 4 | 4 | 5 | Ciphertext v compression bits |
| `MLKEM512_POLYVECBYTES` / `MLKEM768_POLYVECBYTES` / `MLKEM1024_POLYVECBYTES` | 768 | 1152 | 1536 | Encoded k-polynomial vector bytes |
| `MLKEM512_POLYVEC_COMPRESSED` / `MLKEM768_POLYVEC_COMPRESSED` / `MLKEM1024_POLYVEC_COMPRESSED` | 640 | 960 | 1408 | Compressed ciphertext u bytes |
| `MLKEM512_POLY_COMPRESSED` / `MLKEM768_POLY_COMPRESSED` / `MLKEM1024_POLY_COMPRESSED` | 128 | 128 | 160 | Compressed ciphertext v bytes |
| `MLKEM512_PUBLICKEYBYTES` / `MLKEM768_PUBLICKEYBYTES` / `MLKEM1024_PUBLICKEYBYTES` | 800 | 1184 | 1568 | Encapsulation key size in bytes |
| `MLKEM512_SECRETKEYBYTES` / `MLKEM768_SECRETKEYBYTES` / `MLKEM1024_SECRETKEYBYTES` | 1632 | 2400 | 3168 | Decapsulation key size in bytes |
| `MLKEM512_CIPHERTEXTBYTES` / `MLKEM768_CIPHERTEXTBYTES` / `MLKEM1024_CIPHERTEXTBYTES` | 768 | 1088 | 1568 | Ciphertext size in bytes |

Runtime parameter bundles MLKEM_512_PARAMS, MLKEM_768_PARAMS, and MLKEM_1024_PARAMS in `src/crypto/mlkem/mlkem.c` populate the internal parameter struct for engine dispatch.

### High-Level KEM API (`src/crypto/mlkem/mlkem.h`)

Every declaration in `src/crypto/mlkem/mlkem.h` carries the `MOONLAB_API` export macro from `src/applications/moonlab_api.h`, so all 21 functions survive hidden-visibility builds.

- `moonlab_mlkem512_keygen`, `moonlab_mlkem768_keygen`, and `moonlab_mlkem1024_keygen` accept explicit 32-byte randomness inputs d and z so deterministic KAT evaluation can bypass system RNGs.
- `moonlab_mlkem512_encaps`, `moonlab_mlkem768_encaps`, and `moonlab_mlkem1024_encaps` validate the encapsulation key per FIPS 203 Section 7.2 and zeroize outputs fail-closed if validation fails.
- `moonlab_mlkem512_decaps`, `moonlab_mlkem768_decaps`, and `moonlab_mlkem1024_decaps` validate the decapsulation key per FIPS 203 Section 7.3 and perform branchless Fujisaki-Okamoto implicit rejection via SHAKE256 on invalid ciphertexts.
- `moonlab_mlkem512_check_ek`, `moonlab_mlkem768_check_ek`, `moonlab_mlkem1024_check_ek`, `moonlab_mlkem512_check_dk`, `moonlab_mlkem768_check_dk`, and `moonlab_mlkem1024_check_dk` return 1 for valid keys and 0 for malformed keys.
- `moonlab_mlkem512_keygen_qrng`, `moonlab_mlkem768_keygen_qrng`, `moonlab_mlkem1024_keygen_qrng`, `moonlab_mlkem512_encaps_qrng`, `moonlab_mlkem768_encaps_qrng`, and `moonlab_mlkem1024_encaps_qrng` source randomness from `moonlab_qrng_bytes` in `src/applications/moonlab_export.h`, returning 0 on success, -1 on QRNG failure, and -2 if the encapsulation key fails the Section 7.2 check.
- `src/applications/moonlab_export.h` additionally pins `moonlab_mlkem512_keygen_qrng`, `moonlab_mlkem512_encaps_qrng`, `moonlab_mlkem512_decaps`, `moonlab_mlkem768_keygen_qrng`, `moonlab_mlkem768_encaps_qrng`, `moonlab_mlkem768_decaps`, `moonlab_mlkem1024_keygen_qrng`, `moonlab_mlkem1024_encaps_qrng`, and `moonlab_mlkem1024_decaps` as stable ABI entry points.

```c
#define MOONLAB_MLKEM_H

/* ML-KEM-512 */
MOONLAB_API void moonlab_mlkem512_keygen(uint8_t ek[MLKEM512_PUBLICKEYBYTES],
                                         uint8_t dk[MLKEM512_SECRETKEYBYTES],
                                         const uint8_t d[32],
                                         const uint8_t z[32]);
MOONLAB_API void moonlab_mlkem512_encaps(uint8_t c[MLKEM512_CIPHERTEXTBYTES],
                                         uint8_t K[32],
                                         const uint8_t ek[MLKEM512_PUBLICKEYBYTES],
                                         const uint8_t m[32]);
MOONLAB_API void moonlab_mlkem512_decaps(uint8_t K[32],
                                         const uint8_t c[MLKEM512_CIPHERTEXTBYTES],
                                         const uint8_t dk[MLKEM512_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem512_check_ek(const uint8_t ek[MLKEM512_PUBLICKEYBYTES]);
MOONLAB_API int  moonlab_mlkem512_check_dk(const uint8_t dk[MLKEM512_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem512_keygen_qrng(uint8_t ek[MLKEM512_PUBLICKEYBYTES],
                                              uint8_t dk[MLKEM512_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem512_encaps_qrng(uint8_t c[MLKEM512_CIPHERTEXTBYTES],
                                              uint8_t K[32],
                                              const uint8_t ek[MLKEM512_PUBLICKEYBYTES]);

/* ML-KEM-768 */
MOONLAB_API void moonlab_mlkem768_keygen(uint8_t ek[MLKEM768_PUBLICKEYBYTES],
                                         uint8_t dk[MLKEM768_SECRETKEYBYTES],
                                         const uint8_t d[32], const uint8_t z[32]);
MOONLAB_API void moonlab_mlkem768_encaps(uint8_t c[MLKEM768_CIPHERTEXTBYTES],
                                         uint8_t K[32],
                                         const uint8_t ek[MLKEM768_PUBLICKEYBYTES],
                                         const uint8_t m[32]);
MOONLAB_API void moonlab_mlkem768_decaps(uint8_t K[32],
                                         const uint8_t c[MLKEM768_CIPHERTEXTBYTES],
                                         const uint8_t dk[MLKEM768_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem768_check_ek(const uint8_t ek[MLKEM768_PUBLICKEYBYTES]);
MOONLAB_API int  moonlab_mlkem768_check_dk(const uint8_t dk[MLKEM768_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem768_keygen_qrng(uint8_t ek[MLKEM768_PUBLICKEYBYTES],
                                              uint8_t dk[MLKEM768_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem768_encaps_qrng(uint8_t c[MLKEM768_CIPHERTEXTBYTES],
                                              uint8_t K[32],
                                              const uint8_t ek[MLKEM768_PUBLICKEYBYTES]);

/* ML-KEM-1024 */
MOONLAB_API void moonlab_mlkem1024_keygen(uint8_t ek[MLKEM1024_PUBLICKEYBYTES],
                                          uint8_t dk[MLKEM1024_SECRETKEYBYTES],
                                          const uint8_t d[32], const uint8_t z[32]);
MOONLAB_API void moonlab_mlkem1024_encaps(uint8_t c[MLKEM1024_CIPHERTEXTBYTES],
                                          uint8_t K[32],
                                          const uint8_t ek[MLKEM1024_PUBLICKEYBYTES],
                                          const uint8_t m[32]);
MOONLAB_API void moonlab_mlkem1024_decaps(uint8_t K[32],
                                          const uint8_t c[MLKEM1024_CIPHERTEXTBYTES],
                                          const uint8_t dk[MLKEM1024_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem1024_check_ek(const uint8_t ek[MLKEM1024_PUBLICKEYBYTES]);
MOONLAB_API int  moonlab_mlkem1024_check_dk(const uint8_t dk[MLKEM1024_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem1024_keygen_qrng(uint8_t ek[MLKEM1024_PUBLICKEYBYTES],
                                               uint8_t dk[MLKEM1024_SECRETKEYBYTES]);
MOONLAB_API int  moonlab_mlkem1024_encaps_qrng(uint8_t c[MLKEM1024_CIPHERTEXTBYTES],
                                               uint8_t K[32],
                                               const uint8_t ek[MLKEM1024_PUBLICKEYBYTES]);
```

### Polynomial Ring Primitives (`src/crypto/mlkem/poly.h`)

`src/crypto/mlkem/poly.h` (guarded by `MOONLAB_MLKEM_POLY_H`) exposes arithmetic, NTT transforms, centered binomial sampling, compression, and matrix rejection sampling over `MLKEM_N` = 256 coefficients modulo `MLKEM_Q` = 3329. Only nine of its fifteen functions are tagged with `MOONLAB_API`; `mlkem_barrett_reduce`, `mlkem_montgomery_reduce`, `mlkem_poly_add`, `mlkem_poly_sub`, `mlkem_poly_reduce`, and `mlkem_poly_tomont` lack `MOONLAB_API` and are not exported when -DQSIM_HIDDEN_VISIBILITY=ON is enabled.

```c
#define MOONLAB_MLKEM_POLY_H

typedef struct {
    int16_t coeffs[MLKEM_N];
} mlkem_poly_t;

/* Untagged internal-visibility helpers (no MOONLAB_API) */
int16_t mlkem_barrett_reduce(int16_t a);
int16_t mlkem_montgomery_reduce(int32_t a);
void    mlkem_poly_add(mlkem_poly_t *dst, const mlkem_poly_t *a, const mlkem_poly_t *b);
void    mlkem_poly_sub(mlkem_poly_t *dst, const mlkem_poly_t *a, const mlkem_poly_t *b);
void    mlkem_poly_reduce(mlkem_poly_t *p);
void    mlkem_poly_tomont(mlkem_poly_t *p);

/* Exported MOONLAB_API primitives */
MOONLAB_API void mlkem_poly_ntt(mlkem_poly_t *p);
MOONLAB_API void mlkem_poly_invntt(mlkem_poly_t *p);
MOONLAB_API void mlkem_poly_basemul(mlkem_poly_t *dst,
                                    const mlkem_poly_t *a, const mlkem_poly_t *b);
MOONLAB_API void mlkem_poly_cbd(mlkem_poly_t *p, const uint8_t *buf, int eta);
MOONLAB_API void mlkem_poly_tobytes(uint8_t out[MLKEM_POLYBYTES], const mlkem_poly_t *p);
MOONLAB_API void mlkem_poly_frombytes(mlkem_poly_t *p, const uint8_t in[MLKEM_POLYBYTES]);
MOONLAB_API void mlkem_poly_compress(uint8_t *out, const mlkem_poly_t *p, int d);
MOONLAB_API void mlkem_poly_decompress(mlkem_poly_t *p, const uint8_t *in, int d);
MOONLAB_API void mlkem_gen_matrix(mlkem_poly_t *A, int k, const uint8_t seed[32],
                                  int transposed);
```

| Symbol | Export Visibility | Purpose in `src/crypto/mlkem/poly.h` |
|---|---|---|
| `mlkem_poly_t` | Type alias | Anonymous struct holding 256 `int16_t` polynomial coefficients |
| `mlkem_barrett_reduce` | Untagged | Reduces signed 16-bit integer into canonical modulo `MLKEM_Q` range |
| `mlkem_montgomery_reduce` | Untagged | Computes Montgomery reduction modulo `MLKEM_Q` |
| `mlkem_poly_add` | Untagged | Coefficient-wise polynomial addition modulo `MLKEM_Q` |
| `mlkem_poly_sub` | Untagged | Coefficient-wise polynomial subtraction modulo `MLKEM_Q` |
| `mlkem_poly_reduce` | Untagged | Reduces every coefficient of a polynomial modulo `MLKEM_Q` |
| `mlkem_poly_tomont` | Untagged | Multiplies coefficients by Montgomery factor 2^16 mod `MLKEM_Q` |
| `mlkem_poly_ntt` | `MOONLAB_API` | Forward Number-Theoretic Transform over 17 mod 3329 |
| `mlkem_poly_invntt` | `MOONLAB_API` | Inverse Number-Theoretic Transform with Montgomery scaling |
| `mlkem_poly_basemul` | `MOONLAB_API` | Pointwise degree-1 residue multiplication in NTT domain |
| `mlkem_poly_cbd` | `MOONLAB_API` | Centered binomial sampler CBD_eta (FIPS 203 Algorithm 6) |
| `mlkem_poly_tobytes` | `MOONLAB_API` | Canonical 12-bit packing into `MLKEM_POLYBYTES` bytes |
| `mlkem_poly_frombytes` | `MOONLAB_API` | Unpacks `MLKEM_POLYBYTES` bytes into polynomial coefficients |
| `mlkem_poly_compress` | `MOONLAB_API` | Lossy d-bit coefficient compression (FIPS 203 Section 4.2.1) |
| `mlkem_poly_decompress` | `MOONLAB_API` | Inverse d-bit coefficient decompression |
| `mlkem_gen_matrix` | `MOONLAB_API` | Rejection-samples public matrix A or A^T from SHAKE128 |

---

## Tier 1: SHA-3 and SHAKE XOF (FIPS 202)

`src/crypto/sha3/sha3.h` (guarded by `MOONLAB_SHA3_H`) and `src/crypto/sha3/sha3.c` implement a clean-room Keccak-f[1600] sponge supporting fixed-output hashes (`sha3_224`, `sha3_256`, `sha3_384`, `sha3_512`) and extendable-output functions (`shake128`, `shake256`). As documented in `src/crypto/sha3/sha3.h`, outputs match FIPS 202 byte-for-byte, though the implementation is not side-channel hardened against adversarial physical/cache attacks.

Four streaming helpers (`sha3_256_init`, `sha3_512_init`, `sha3_final`, and `shake256_init`) omit `MOONLAB_API` in `src/crypto/sha3/sha3.h`, whereas the nine remaining public entry points carry `MOONLAB_API`.

```c
#define MOONLAB_SHA3_H

typedef struct {
    uint64_t state[25];
    size_t   rate;
    size_t   offset;
    uint8_t  domain;
    uint8_t  finalized;
} sha3_ctx_t;

/* One-shot FIPS 202 hashes (MOONLAB_API) */
MOONLAB_API void sha3_256(const uint8_t *in, size_t inlen, uint8_t out[32]);
MOONLAB_API void sha3_512(const uint8_t *in, size_t inlen, uint8_t out[64]);
MOONLAB_API void sha3_224(const uint8_t *in, size_t inlen, uint8_t out[28]);
MOONLAB_API void sha3_384(const uint8_t *in, size_t inlen, uint8_t out[48]);

/* Streaming SHA-3 interface */
void             sha3_256_init(sha3_ctx_t *ctx);
void             sha3_512_init(sha3_ctx_t *ctx);
MOONLAB_API void sha3_update(sha3_ctx_t *ctx, const uint8_t *in, size_t inlen);
void             sha3_final(sha3_ctx_t *ctx, uint8_t *out);

/* SHAKE128 / SHAKE256 extendable-output interface */
MOONLAB_API void shake128_init(sha3_ctx_t *ctx);
void             shake256_init(sha3_ctx_t *ctx);
MOONLAB_API void shake_squeeze(sha3_ctx_t *ctx, uint8_t *out, size_t outlen);
MOONLAB_API void shake128(const uint8_t *in, size_t inlen, uint8_t *out, size_t outlen);
MOONLAB_API void shake256(const uint8_t *in, size_t inlen, uint8_t *out, size_t outlen);
```

| Symbol | Export Visibility | Role in `src/crypto/sha3/sha3.h` |
|---|---|---|
| `sha3_ctx_t` | Type alias | Anonymous Keccak-f[1600] sponge context structure |
| `sha3_224` / `sha3_256` / `sha3_384` / `sha3_512` | `MOONLAB_API` | One-shot fixed-digest SHA-3 hashes |
| `sha3_256_init` / `sha3_512_init` | Untagged | Initialize streaming SHA3-256 or SHA3-512 sponge |
| `sha3_update` | `MOONLAB_API` | Absorb input bytes into active SHA-3 or SHAKE sponge |
| `sha3_final` | Untagged | Finalize fixed-output SHA-3 sponge (not valid for SHAKE) |
| `shake128_init` | `MOONLAB_API` | Initialize SHAKE128 sponge (rate 168 bytes) |
| `shake256_init` | Untagged | Initialize SHAKE256 sponge (rate 136 bytes) |
| `shake_squeeze` | `MOONLAB_API` | Squeeze arbitrary-length output after absorption |
| `shake128` / `shake256` | `MOONLAB_API` | One-shot XOF absorb-and-squeeze functions |

---

## Tier 1: AES-256 ECB (FIPS 197) and SP 800-90A CTR_DRBG

`src/crypto/aes/aes.h` (guarded by `MOONLAB_AES_H`) and `src/crypto/aes/aes.c` provide a minimal ECB-only AES-256 block cipher (`aes256_init` and `aes256_encrypt_block`, both tagged `MOONLAB_API`) matched byte-for-byte to the FIPS 197 Appendix C.3 test vector. As stated in `src/crypto/aes/aes.h`, it is not hardened against power or cache-timing side-channel adversaries and is intended only to support KAT generation and `src/crypto/drbg/ctr_drbg.h`.

`src/crypto/drbg/ctr_drbg.h` (guarded by `MOONLAB_CTR_DRBG_H`) and `src/crypto/drbg/ctr_drbg.c` implement the NIST SP 800-90A AES-256 CTR_DRBG without a derivation function (`ctr_drbg_init` with a 48-byte seed and `ctr_drbg_generate`, both tagged `MOONLAB_API`), matching the pq-crystals KAT harness used by `tests/unit/test_mlkem_nist_kat.c`.

```c
/* src/crypto/aes/aes.h */
#define MOONLAB_AES_H

typedef struct {
    uint8_t round_keys[240];
} aes256_ctx_t;

MOONLAB_API void aes256_init(aes256_ctx_t *ctx, const uint8_t key[32]);
MOONLAB_API void aes256_encrypt_block(const aes256_ctx_t *ctx,
                                      const uint8_t in[16], uint8_t out[16]);

/* src/crypto/drbg/ctr_drbg.h */
#define MOONLAB_CTR_DRBG_H

typedef struct {
    aes256_ctx_t aes;
    uint8_t      key[32];
    uint8_t      V[16];
    uint64_t     reseed_counter;
} ctr_drbg_ctx_t;

MOONLAB_API void ctr_drbg_init(ctr_drbg_ctx_t *ctx, const uint8_t seed[48]);
MOONLAB_API void ctr_drbg_generate(ctr_drbg_ctx_t *ctx, uint8_t *out, size_t len);
```

---

## Tier 2 (QUARANTINED PROTOTYPE): `src/crypto/pqc_suite.h`

`src/crypto/pqc_suite.h` (guarded by `MOONLAB_PQC_SUITE_H`) and `src/crypto/pqc_suite.c` expose prototype APIs for ML-DSA, SLH-DSA, FN-DSA, HQC, and an entropy accumulation theorem (EAT) finite-size DI-QRNG certifier. Unlike `src/crypto/mlkem/mlkem.h`, `src/crypto/pqc_suite.h` applies `MOONLAB_API` to zero symbols, and none of its signature or KEM schemes pass NIST ACVP or KAT vectors.

### 1. Prototype ML-DSA (`moonlab_mldsa_keygen`, `moonlab_mldsa_sign`, `moonlab_mldsa_verify`)

`moonlab_mldsa_keygen`, `moonlab_mldsa_sign`, and `moonlab_mldsa_verify` in `src/crypto/pqc_suite.h` define an experimental module-lattice signature scheme over Z_q[X]/(X^N + 1) using `MOONLAB_MLDSA_N` = 256 and `MOONLAB_MLDSA_Q` = 8380417 with parameter levels in enum `moonlab_mldsa_level` and key/signature structures `moonlab_mldsa_pk`, `moonlab_mldsa_sk`, and `moonlab_mldsa_sig`.

**Quarantine defects verified in `src/crypto/pqc_suite.c`:**
- **Not FIPS 204 compliant:** `moonlab_mldsa_keygen`, `moonlab_mldsa_sign`, and `moonlab_mldsa_verify` omit the FIPS 204 Number-Theoretic Transform, Power2Round public-key compression, MakeHint/UseHint hint generation, and FIPS 204 byte-level bit packing, and they do not match NIST ACVP ML-DSA vectors.
- **Timing side-channel leak:** Polynomial multiplication in `src/crypto/pqc_suite.c` skips zero coefficients via a secret-dependent branch, leaking secret vector sparsity (s1 and s2) through execution timing.

```c
#define MOONLAB_PQC_SUITE_H
#define MOONLAB_MLDSA_N 256u
#define MOONLAB_MLDSA_Q 8380417

typedef enum moonlab_mldsa_level {
    MOONLAB_MLDSA_44 = 44,
    MOONLAB_MLDSA_65 = 65,
    MOONLAB_MLDSA_87 = 87
} moonlab_mldsa_level_t;

typedef struct moonlab_mldsa_pk {
    moonlab_mldsa_level_t level;
    uint8_t rho[32];
    int32_t t[8][MOONLAB_MLDSA_N];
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

int  moonlab_mldsa_keygen(moonlab_mldsa_level_t level, const uint8_t seed[32],
                          moonlab_mldsa_pk_t* pk, moonlab_mldsa_sk_t* sk);
int  moonlab_mldsa_sign(const moonlab_mldsa_sk_t* sk,
                        const uint8_t* msg, size_t msg_len,
                        moonlab_mldsa_sig_t* sig);
bool moonlab_mldsa_verify(const moonlab_mldsa_pk_t* pk,
                          const uint8_t* msg, size_t msg_len,
                          const moonlab_mldsa_sig_t* sig);
```

### 2. Prototype SLH-DSA (`moonlab_slhdsa_keygen`, `moonlab_slhdsa_sign`, `moonlab_slhdsa_verify`)

`moonlab_slhdsa_keygen`, `moonlab_slhdsa_sign`, and `moonlab_slhdsa_verify` in `src/crypto/pqc_suite.h` define an experimental hash-based signature prototype using `MOONLAB_SLHDSA_MAX_N` = 32, `MOONLAB_SLHDSA_WOTS_LEN` = 67, `MOONLAB_SLHDSA_TREE_H` = 4, enum `moonlab_slhdsa_level`, and structures `moonlab_slhdsa_pk`, `moonlab_slhdsa_sk`, and `moonlab_slhdsa_sig`.

**Quarantine defects verified in `src/crypto/pqc_suite.c`:**
- **Not FIPS 205 compliant:** `moonlab_slhdsa_sign` implements only a single 16-leaf XMSS Merkle tree (`MOONLAB_SLHDSA_TREE_H` = 4) with WOTS+ chains and omits both the FIPS 205 hypertree and FORS few-time signature layers.
- **Catastrophic multi-signature key exposure:** Because leaf selection indexes only 16 WOTS+ keypairs (`MOONLAB_SLHDSA_TREE_H` = 4), birthday collisions occur after roughly four signatures under the same keypair, allowing WOTS+ forgery; this implementation is NOT NIST ACVP/KAT verified.

```c
#define MOONLAB_SLHDSA_MAX_N    32u
#define MOONLAB_SLHDSA_WOTS_LEN 67u
#define MOONLAB_SLHDSA_TREE_H   4u

typedef enum moonlab_slhdsa_level {
    MOONLAB_SLHDSA_128S = 0,
    MOONLAB_SLHDSA_128F = 1,
    MOONLAB_SLHDSA_256S = 2
} moonlab_slhdsa_level_t;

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

int  moonlab_slhdsa_keygen(moonlab_slhdsa_level_t level, const uint8_t seed[48],
                           moonlab_slhdsa_pk_t* pk, moonlab_slhdsa_sk_t* sk);
int  moonlab_slhdsa_sign(const moonlab_slhdsa_sk_t* sk,
                         const uint8_t* msg, size_t msg_len,
                         moonlab_slhdsa_sig_t* sig);
bool moonlab_slhdsa_verify(const moonlab_slhdsa_pk_t* pk,
                           const uint8_t* msg, size_t msg_len,
                           const moonlab_slhdsa_sig_t* sig);
```

### 3. Prototype FN-DSA (`moonlab_fndsa_keygen`, `moonlab_fndsa_sign`, `moonlab_fndsa_verify`)

`moonlab_fndsa_keygen`, `moonlab_fndsa_sign`, and `moonlab_fndsa_verify` in `src/crypto/pqc_suite.h` define an experimental NTRU signature prototype modulo `MOONLAB_FNDSA_Q` = 12289 with enum `moonlab_fndsa_level` and structures `moonlab_fndsa_pk`, `moonlab_fndsa_sk`, and `moonlab_fndsa_sig`.

**Quarantine defects verified in `src/crypto/pqc_suite.c`:**
- **Not FIPS 206 compliant:** `moonlab_fndsa_keygen` never solves the NTRU equation fG - gF = q and instead biases the constant coefficients of f and g in `src/crypto/pqc_suite.c` rather than constructing a Falcon trapdoor basis and Fast Fourier sampling tree.
- **Secret-key leakage via deterministic rounding and loose bound:** `moonlab_fndsa_sign` applies a Tikhonov frequency solve with deterministic nearest-integer rounding (llround) rather than discrete Gaussian sampling over the trapdoor lattice, leaking the secret basis across signatures, while `moonlab_fndsa_verify` uses a squared-norm bound roughly 47 times looser than Falcon (0.25 * q^2 / 12 * N) and is NOT NIST KAT verified.

```c
#define MOONLAB_FNDSA_Q 12289

typedef enum moonlab_fndsa_level {
    MOONLAB_FNDSA_512 = 512,
    MOONLAB_FNDSA_1024 = 1024
} moonlab_fndsa_level_t;

typedef struct moonlab_fndsa_pk {
    moonlab_fndsa_level_t level;
    int16_t h[1024];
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
    int16_t s2[1024];
    double norm_sq;
} moonlab_fndsa_sig_t;

int  moonlab_fndsa_keygen(moonlab_fndsa_level_t level, const uint8_t seed[32],
                          moonlab_fndsa_pk_t* pk, moonlab_fndsa_sk_t* sk);
int  moonlab_fndsa_sign(const moonlab_fndsa_sk_t* sk,
                        const uint8_t* msg, size_t msg_len,
                        moonlab_fndsa_sig_t* sig);
bool moonlab_fndsa_verify(const moonlab_fndsa_pk_t* pk,
                          const uint8_t* msg, size_t msg_len,
                          const moonlab_fndsa_sig_t* sig);
```

### 4. Prototype HQC (`moonlab_hqc_keygen`, `moonlab_hqc_encaps`, `moonlab_hqc_decaps`)

`moonlab_hqc_keygen`, `moonlab_hqc_encaps`, and `moonlab_hqc_decaps` in `src/crypto/pqc_suite.h` define an experimental code-based KEM prototype over `MOONLAB_HQC_WORDS` = 16 machine words (`MOONLAB_HQC_BITS` = 1024) using enum `moonlab_hqc_level` and structures `moonlab_hqc_pk`, `moonlab_hqc_sk`, and `moonlab_hqc_ct`.

**Quarantine defects verified in `src/crypto/pqc_suite.c`:**
- **Not NIST HQC compliant:** `moonlab_hqc_keygen` and `moonlab_hqc_encaps` ignore security level differences (all levels share `MOONLAB_HQC_BITS` = 1024 with weight-7 secrets) and operate over the reducible polynomial ring GF(2)[X]/(X^1024 - 1) = GF(2)[X]/((X - 1)^1024) rather than a primitive-degree ring X^n - 1.
- **Toy 16x repetition ECC:** `moonlab_hqc_encaps` encodes only 64 message bits via a 16x repetition code rather than NIST HQC concatenated BCH and Reed-Muller codes, and is NOT NIST KAT verified.

```c
#define MOONLAB_HQC_WORDS 16u
#define MOONLAB_HQC_BITS  (MOONLAB_HQC_WORDS * 64u)

typedef enum moonlab_hqc_level {
    MOONLAB_HQC_128 = 128,
    MOONLAB_HQC_192 = 192,
    MOONLAB_HQC_256 = 256
} moonlab_hqc_level_t;

typedef struct moonlab_hqc_pk {
    moonlab_hqc_level_t level;
    uint64_t h[MOONLAB_HQC_WORDS];
    uint64_t s[MOONLAB_HQC_WORDS];
} moonlab_hqc_pk_t;

typedef struct moonlab_hqc_sk {
    moonlab_hqc_pk_t pk;
    uint64_t x[MOONLAB_HQC_WORDS];
    uint64_t y[MOONLAB_HQC_WORDS];
    uint8_t sigma[32];
} moonlab_hqc_sk_t;

typedef struct moonlab_hqc_ct {
    uint64_t u[MOONLAB_HQC_WORDS];
    uint64_t v[MOONLAB_HQC_WORDS];
    uint8_t d[32];
} moonlab_hqc_ct_t;

int moonlab_hqc_keygen(moonlab_hqc_level_t level, const uint8_t seed[32],
                       moonlab_hqc_pk_t* pk, moonlab_hqc_sk_t* sk);
int moonlab_hqc_encaps(const moonlab_hqc_pk_t* pk, const uint8_t coins[32],
                       moonlab_hqc_ct_t* ct, uint8_t shared_secret[32]);
int moonlab_hqc_decaps(const moonlab_hqc_sk_t* sk, const moonlab_hqc_ct_t* ct,
                       uint8_t shared_secret[32]);
```

### 5. EAT DI-QRNG Certifier and OS Entropy Probe (`src/crypto/pqc_suite.h`)

`moonlab_eat_diqrng_certify` in `src/crypto/pqc_suite.c` populates struct `moonlab_eat_diqrng_report` using the Pironio-Acin / Arnon-Friedman CHSH von Neumann min-tradeoff bound and finite-size second-order penalty for a caller-supplied CHSH score. Because `moonlab_eat_diqrng_certify` accepts observed_chsh_s as a scalar input without verifying an experimental Bell transcript, it serves strictly as an analytical finite-size bound calculator; `moonlab_qrng_probe_os_entropy` fills a caller buffer from the host OS RNG (arc4random_buf, BCryptGenRandom, or /dev/urandom) and reports empirical byte-wise Shannon entropy.

```c
typedef struct moonlab_eat_diqrng_report {
    double chsh_value;
    size_t num_rounds;
    double asymptotic_rate_per_round;
    double finite_size_penalty_bits;
    double certified_min_entropy_bits;
    double extractable_bits;
    bool bell_violated;
} moonlab_eat_diqrng_report_t;

int moonlab_eat_diqrng_certify(double observed_chsh_s,
                               size_t num_rounds,
                               double eps_smooth,
                               double eps_ea,
                               moonlab_eat_diqrng_report_t* out);

int moonlab_qrng_probe_os_entropy(uint8_t* buf, size_t len, double* out_shannon_bits_per_byte);
```

---

## Cluster Coverage Summary

Each feature cluster across `src/crypto/mlkem/mlkem.h`, `src/crypto/mlkem/params.h`, `src/crypto/mlkem/poly.h`, `src/crypto/sha3/sha3.h`, `src/crypto/aes/aes.h`, `src/crypto/drbg/ctr_drbg.h`, and `src/crypto/pqc_suite.h` carries the engineering tier and symbol-visibility status listed in the table.

| Cluster | Header(s) | Tier | Visibility Status |
|---|---|---|---|
| `src/crypto/mlkem/MLKEM` | `src/crypto/mlkem/params.h` | Tier 1 (FIPS 203 ACVP) | Header macros |
| `src/crypto/mlkem/MLKEM512` | `src/crypto/mlkem/params.h` | Tier 1 (FIPS 203 ACVP) | Header macros |
| `src/crypto/mlkem/MLKEM768` | `src/crypto/mlkem/params.h` | Tier 1 (FIPS 203 ACVP) | Header macros |
| `src/crypto/mlkem/MLKEM1024` | `src/crypto/mlkem/params.h` | Tier 1 (FIPS 203 ACVP) | Header macros |
| `src/crypto/mlkem/mlkem` | `src/crypto/mlkem/poly.h` | Tier 1 (FIPS 203 ACVP) | 9 `MOONLAB_API`, 6 untagged |
| `src/crypto/mlkem/MOONLAB` | `src/crypto/mlkem/mlkem.h`, `src/crypto/mlkem/params.h`, `src/crypto/mlkem/poly.h` | Tier 1 (FIPS 203 ACVP) | All 21 KEM functions `MOONLAB_API` |
| `src/crypto/sha3/MOONLAB` | `src/crypto/sha3/sha3.h` | Tier 1 (FIPS 202) | Header guard |
| `src/crypto/sha3/shake128` | `src/crypto/sha3/sha3.h` | Tier 1 (FIPS 202) | 9 `MOONLAB_API`, 4 untagged |
| `src/crypto/aes/MOONLAB` | `src/crypto/aes/aes.h` | Tier 1 (FIPS 197) | Header guard |
| `src/crypto/aes/aes256` | `src/crypto/aes/aes.h` | Tier 1 (FIPS 197) | All 2 functions `MOONLAB_API` |
| `src/crypto/drbg/MOONLAB` | `src/crypto/drbg/ctr_drbg.h` | Tier 1 (SP 800-90A) | Header guard |
| `src/crypto/drbg/ctr` | `src/crypto/drbg/ctr_drbg.h` | Tier 1 (SP 800-90A) | All 2 functions `MOONLAB_API` |
| `src/crypto/moonlab` | `src/crypto/pqc_suite.h` | Tier 2 (Quarantined non-FIPS) | Zero `MOONLAB_API` tags |
| `src/crypto/MOONLAB` | `src/crypto/pqc_suite.h` | Tier 2 (Quarantined non-FIPS) | Header macros only |
