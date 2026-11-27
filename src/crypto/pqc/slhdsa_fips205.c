/**
 * @file slhdsa_fips205.c
 * @brief NIST FIPS 205 SLH-DSA (SHAKE-128f/s, 192f/s, 256f/s) Stateless
 *        Hash-Based Digital Signature Standard.
 *
 * Implements:
 *   - All 6 SHAKE-256 parameter sets from FIPS 205 Table 2
 *   - Complete 32-byte ADRS big-endian address structure (FIPS 205 Sec. 4.2)
 *   - Complete SHAKE256 tweakable hash family (F, H, T_l, H_msg, PRF, PRF_msg)
 *   - Complete WOTS+ (chain, wots_pkGen, wots_sign, wots_pkFromSig)
 *   - Complete XMSS Merkle trees via O(hp)-space iterative TreeHash
 *   - Complete FORS (k trees of height a: fors_sign, fors_pkFromSig)
 *   - Complete d-layer Hypertree (ht_sign, ht_verify) for stateless signing
 *   - Pure SLH-DSA domain separation (M' = 0x00 || len(ctx) || ctx || M)
 *   - Constant-time root comparison and secret zeroization
 */

#include "pqc_internal.h"

#define SLH_MAX_N       32u
#define SLH_MAX_WOTS_L  67u /* 2*32 + 3 */
#define SLH_MAX_HP      9u
#define SLH_MAX_A       14u
#define SLH_MAX_K       35u
#define SLH_MAX_M       49u

/* FIPS 205 Section 4.2 ADRS type constants */
#define SLH_ADRS_WOTS_HASH  0u
#define SLH_ADRS_WOTS_PK    1u
#define SLH_ADRS_TREE       2u
#define SLH_ADRS_FORS_TREE  3u
#define SLH_ADRS_FORS_ROOTS 4u
#define SLH_ADRS_WOTS_PRF   5u
#define SLH_ADRS_FORS_PRF   6u

typedef struct slh_params {
    size_t n;       /* Security parameter in bytes (16, 24, 32) */
    size_t h;       /* Total hypertree height */
    size_t d;       /* Number of hypertree layers */
    size_t hp;      /* Subtree height h / d */
    size_t a;       /* FORS tree height */
    size_t k;       /* Number of FORS trees */
    size_t m;       /* Message digest bytes */
    size_t wots_l;  /* 2*n + 3 (lg_w = 4, w = 16) */
    size_t pk_bytes;
    size_t sk_bytes;
    size_t sig_bytes;
} slh_params_t;

static bool slh_get_params(pqc_slhdsa_variant_t v, slh_params_t *p) {
    switch (v) {
        case PQC_SLHDSA_SHAKE_128S:
            p->n = 16; p->h = 63; p->d = 7;  p->hp = 9; p->a = 12; p->k = 14; p->m = 30;
            break;
        case PQC_SLHDSA_SHAKE_128F:
            p->n = 16; p->h = 66; p->d = 22; p->hp = 3; p->a = 6;  p->k = 33; p->m = 34;
            break;
        case PQC_SLHDSA_SHAKE_192S:
            p->n = 24; p->h = 63; p->d = 7;  p->hp = 9; p->a = 14; p->k = 17; p->m = 39;
            break;
        case PQC_SLHDSA_SHAKE_192F:
            p->n = 24; p->h = 66; p->d = 22; p->hp = 3; p->a = 8;  p->k = 33; p->m = 42;
            break;
        case PQC_SLHDSA_SHAKE_256S:
            p->n = 32; p->h = 64; p->d = 8;  p->hp = 8; p->a = 14; p->k = 22; p->m = 47;
            break;
        case PQC_SLHDSA_SHAKE_256F:
            p->n = 32; p->h = 68; p->d = 17; p->hp = 4; p->a = 9;  p->k = 35; p->m = 49;
            break;
        default:
            return false;
    }
    p->wots_l    = 2u * p->n + 3u;
    p->pk_bytes  = 2u * p->n;
    p->sk_bytes  = 4u * p->n;
    p->sig_bytes = p->n + p->k * (p->a + 1u) * p->n + (p->h + p->d * p->wots_l) * p->n;
    return true;
}

size_t pqc_slhdsa_pk_bytes(pqc_slhdsa_variant_t variant) {
    slh_params_t p;
    return slh_get_params(variant, &p) ? p.pk_bytes : 0u;
}
size_t pqc_slhdsa_sk_bytes(pqc_slhdsa_variant_t variant) {
    slh_params_t p;
    return slh_get_params(variant, &p) ? p.sk_bytes : 0u;
}
size_t pqc_slhdsa_sig_bytes(pqc_slhdsa_variant_t variant) {
    slh_params_t p;
    return slh_get_params(variant, &p) ? p.sig_bytes : 0u;
}

/* =========================================================================
 * 32-Byte ADRS Structure (FIPS 205 Section 4.2)
 * ========================================================================= */

typedef struct slh_adrs {
    uint8_t b[32];
} slh_adrs_t;

static inline void adrs_zero(slh_adrs_t *a) {
    memset(a->b, 0, sizeof(a->b));
}
static inline void adrs_set_layer(slh_adrs_t *a, uint32_t layer) {
    pqc_store32_be(a->b + 0, layer);
}
static inline void adrs_set_tree(slh_adrs_t *a, uint64_t tree) {
    memset(a->b + 4, 0, 4u);
    pqc_store64_be(a->b + 8, tree);
}
static inline void adrs_set_type_and_clear(slh_adrs_t *a, uint32_t type) {
    pqc_store32_be(a->b + 16, type);
    memset(a->b + 20, 0, 12u);
}
static inline void adrs_set_keypair(slh_adrs_t *a, uint32_t kp) {
    pqc_store32_be(a->b + 20, kp);
}
static inline void adrs_copy_keypair(slh_adrs_t *dst, const slh_adrs_t *src) {
    memcpy(dst->b + 20, src->b + 20, 4u);
}
static inline void adrs_set_chain(slh_adrs_t *a, uint32_t chain) {
    pqc_store32_be(a->b + 24, chain);
}
static inline void adrs_set_hash(slh_adrs_t *a, uint32_t hash) {
    pqc_store32_be(a->b + 28, hash);
}
static inline void adrs_set_tree_height(slh_adrs_t *a, uint32_t h) {
    pqc_store32_be(a->b + 24, h);
}
static inline void adrs_set_tree_index(slh_adrs_t *a, uint32_t idx) {
    pqc_store32_be(a->b + 28, idx);
}

/* =========================================================================
 * SHAKE256 Tweakable Hash Family (FIPS 205 Section 11.1)
 * ========================================================================= */

static void slh_prf(const uint8_t *pk_seed, const uint8_t *sk_seed,
                    const slh_adrs_t *adrs, size_t n, uint8_t *out) {
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, pk_seed, n);
    sha3_update(&ctx, adrs->b, 32u);
    sha3_update(&ctx, sk_seed, n);
    shake_squeeze(&ctx, out, n);
    pqc_sha3_wipe(&ctx);
}

static void slh_prf_msg(const uint8_t *sk_prf, const uint8_t *opt_rand,
                        const uint8_t *ctx_buf, size_t ctx_len,
                        const uint8_t *msg, size_t msg_len,
                        size_t n, uint8_t *out) {
    uint8_t dom[2] = { 0x00u, (uint8_t)ctx_len };
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, sk_prf, n);
    sha3_update(&ctx, opt_rand, n);
    sha3_update(&ctx, dom, 2u);
    if (ctx_len > 0u) sha3_update(&ctx, ctx_buf, ctx_len);
    if (msg_len > 0u) sha3_update(&ctx, msg, msg_len);
    shake_squeeze(&ctx, out, n);
    pqc_sha3_wipe(&ctx);
}

static void slh_h_msg(const uint8_t *r, const uint8_t *pk_seed, const uint8_t *pk_root,
                      const uint8_t *ctx_buf, size_t ctx_len,
                      const uint8_t *msg, size_t msg_len,
                      size_t n, size_t m, uint8_t *out) {
    uint8_t dom[2] = { 0x00u, (uint8_t)ctx_len };
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, r, n);
    sha3_update(&ctx, pk_seed, n);
    sha3_update(&ctx, pk_root, n);
    sha3_update(&ctx, dom, 2u);
    if (ctx_len > 0u) sha3_update(&ctx, ctx_buf, ctx_len);
    if (msg_len > 0u) sha3_update(&ctx, msg, msg_len);
    shake_squeeze(&ctx, out, m);
    pqc_sha3_wipe(&ctx);
}

static void slh_f(const uint8_t *pk_seed, const slh_adrs_t *adrs,
                  const uint8_t *in, size_t n, uint8_t *out) {
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, pk_seed, n);
    sha3_update(&ctx, adrs->b, 32u);
    sha3_update(&ctx, in, n);
    shake_squeeze(&ctx, out, n);
    pqc_sha3_wipe(&ctx);
}

static void slh_h(const uint8_t *pk_seed, const slh_adrs_t *adrs,
                  const uint8_t *left, const uint8_t *right,
                  size_t n, uint8_t *out) {
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, pk_seed, n);
    sha3_update(&ctx, adrs->b, 32u);
    sha3_update(&ctx, left, n);
    sha3_update(&ctx, right, n);
    shake_squeeze(&ctx, out, n);
    pqc_sha3_wipe(&ctx);
}

static void slh_t_l(const uint8_t *pk_seed, const slh_adrs_t *adrs,
                    const uint8_t *in, size_t count, size_t n, uint8_t *out) {
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, pk_seed, n);
    sha3_update(&ctx, adrs->b, 32u);
    sha3_update(&ctx, in, count * n);
    shake_squeeze(&ctx, out, n);
    pqc_sha3_wipe(&ctx);
}

/* =========================================================================
 * WOTS+ (FIPS 205 Algorithms 5-8, w = 16, lg_w = 4)
 * ========================================================================= */

static void slh_chain(const uint8_t *in, uint32_t start, uint32_t steps,
                      const uint8_t *pk_seed, slh_adrs_t *adrs,
                      size_t n, uint8_t *out) {
    memcpy(out, in, n);
    uint8_t tmp[SLH_MAX_N];
    for (uint32_t s = 0u; s < steps; ++s) {
        adrs_set_hash(adrs, start + s);
        slh_f(pk_seed, adrs, out, n, tmp);
        memcpy(out, tmp, n);
    }
    secure_memzero(tmp, sizeof(tmp));
}

static void slh_wots_digits(const uint8_t *msg, size_t n, uint8_t digits[SLH_MAX_WOTS_L]) {
    uint32_t csum = 0u;
    for (size_t i = 0u; i < n; ++i) {
        uint8_t hi = (uint8_t)((msg[i] >> 4) & 0x0Fu);
        uint8_t lo = (uint8_t)(msg[i] & 0x0Fu);
        digits[2u * i]      = hi;
        digits[2u * i + 1u] = lo;
        csum += (15u - hi) + (15u - lo);
    }
    /* len2 = 3 nibbles big-endian: (csum << 4) top 3 nibbles */
    digits[2u * n + 0u] = (uint8_t)((csum >> 8) & 0x0Fu);
    digits[2u * n + 1u] = (uint8_t)((csum >> 4) & 0x0Fu);
    digits[2u * n + 2u] = (uint8_t)(csum & 0x0Fu);
}

static void slh_wots_pkgen(const uint8_t *sk_seed, const uint8_t *pk_seed,
                           const slh_adrs_t *base_adrs, size_t n,
                           uint8_t *pk_out) {
    const size_t len = 2u * n + 3u;
    slh_adrs_t sk_adrs = *base_adrs;
    adrs_set_type_and_clear(&sk_adrs, SLH_ADRS_WOTS_PRF);
    adrs_copy_keypair(&sk_adrs, base_adrs);

    slh_adrs_t ch_adrs = *base_adrs;
    adrs_set_type_and_clear(&ch_adrs, SLH_ADRS_WOTS_HASH);
    adrs_copy_keypair(&ch_adrs, base_adrs);

    uint8_t sk_i[SLH_MAX_N];
    uint8_t tmp[SLH_MAX_WOTS_L * SLH_MAX_N];
    for (size_t i = 0u; i < len; ++i) {
        adrs_set_chain(&sk_adrs, (uint32_t)i);
        slh_prf(pk_seed, sk_seed, &sk_adrs, n, sk_i);
        adrs_set_chain(&ch_adrs, (uint32_t)i);
        slh_chain(sk_i, 0u, 15u, pk_seed, &ch_adrs, n, tmp + i * n);
    }

    slh_adrs_t pk_adrs = *base_adrs;
    adrs_set_type_and_clear(&pk_adrs, SLH_ADRS_WOTS_PK);
    adrs_copy_keypair(&pk_adrs, base_adrs);
    slh_t_l(pk_seed, &pk_adrs, tmp, len, n, pk_out);

    secure_memzero(sk_i, sizeof(sk_i));
    secure_memzero(tmp, sizeof(tmp));
}

static void slh_wots_sign(const uint8_t *msg, const uint8_t *sk_seed,
                          const uint8_t *pk_seed, const slh_adrs_t *base_adrs,
                          size_t n, uint8_t *sig_out) {
    const size_t len = 2u * n + 3u;
    uint8_t digits[SLH_MAX_WOTS_L];
    slh_wots_digits(msg, n, digits);

    slh_adrs_t sk_adrs = *base_adrs;
    adrs_set_type_and_clear(&sk_adrs, SLH_ADRS_WOTS_PRF);
    adrs_copy_keypair(&sk_adrs, base_adrs);

    slh_adrs_t ch_adrs = *base_adrs;
    adrs_set_type_and_clear(&ch_adrs, SLH_ADRS_WOTS_HASH);
    adrs_copy_keypair(&ch_adrs, base_adrs);

    uint8_t sk_i[SLH_MAX_N];
    for (size_t i = 0u; i < len; ++i) {
        adrs_set_chain(&sk_adrs, (uint32_t)i);
        slh_prf(pk_seed, sk_seed, &sk_adrs, n, sk_i);
        adrs_set_chain(&ch_adrs, (uint32_t)i);
        slh_chain(sk_i, 0u, digits[i], pk_seed, &ch_adrs, n, sig_out + i * n);
    }
    secure_memzero(sk_i, sizeof(sk_i));
    secure_memzero(digits, sizeof(digits));
}

static void slh_wots_pk_from_sig(const uint8_t *sig, const uint8_t *msg,
                                 const uint8_t *pk_seed, const slh_adrs_t *base_adrs,
                                 size_t n, uint8_t *pk_out) {
    const size_t len = 2u * n + 3u;
    uint8_t digits[SLH_MAX_WOTS_L];
    slh_wots_digits(msg, n, digits);

    slh_adrs_t ch_adrs = *base_adrs;
    adrs_set_type_and_clear(&ch_adrs, SLH_ADRS_WOTS_HASH);
    adrs_copy_keypair(&ch_adrs, base_adrs);

    uint8_t tmp[SLH_MAX_WOTS_L * SLH_MAX_N];
    for (size_t i = 0u; i < len; ++i) {
        adrs_set_chain(&ch_adrs, (uint32_t)i);
        slh_chain(sig + i * n, digits[i], 15u - digits[i], pk_seed, &ch_adrs, n, tmp + i * n);
    }

    slh_adrs_t pk_adrs = *base_adrs;
    adrs_set_type_and_clear(&pk_adrs, SLH_ADRS_WOTS_PK);
    adrs_copy_keypair(&pk_adrs, base_adrs);
    slh_t_l(pk_seed, &pk_adrs, tmp, len, n, pk_out);
}

/* =========================================================================
 * XMSS (FIPS 205 Algorithms 9-11) using Iterative O(hp) TreeHash
 * ========================================================================= */

static void slh_xmss_treehash(const uint8_t *sk_seed, const uint8_t *pk_seed,
                              const slh_adrs_t *tree_adrs, size_t n, size_t hp,
                              uint32_t target_idx, bool capture_auth,
                              uint8_t *root_out, uint8_t *auth_out) {
    uint8_t stack[SLH_MAX_HP + 1u][SLH_MAX_N];
    uint32_t heights[SLH_MAX_HP + 1u];
    size_t sp = 0u;

    slh_adrs_t leaf_adrs = *tree_adrs;
    slh_adrs_t node_adrs = *tree_adrs;
    adrs_set_type_and_clear(&node_adrs, SLH_ADRS_TREE);

    const uint32_t n_leaves = 1u << hp;
    for (uint32_t leaf = 0u; leaf < n_leaves; ++leaf) {
        adrs_set_type_and_clear(&leaf_adrs, SLH_ADRS_WOTS_HASH);
        adrs_set_keypair(&leaf_adrs, leaf);
        slh_wots_pkgen(sk_seed, pk_seed, &leaf_adrs, n, stack[sp]);
        heights[sp] = 0u;
        uint32_t cur_idx = leaf;

        if (capture_auth && cur_idx == (target_idx ^ 1u)) {
            memcpy(auth_out, stack[sp], n);
        }
        sp++;

        while (sp >= 2u && heights[sp - 1u] == heights[sp - 2u]) {
            uint32_t h = heights[sp - 1u];
            cur_idx >>= 1;
            adrs_set_tree_height(&node_adrs, h + 1u);
            adrs_set_tree_index(&node_adrs, cur_idx);
            uint8_t merged[SLH_MAX_N];
            slh_h(pk_seed, &node_adrs, stack[sp - 2u], stack[sp - 1u], n, merged);
            memcpy(stack[sp - 2u], merged, n);
            heights[sp - 2u] = h + 1u;
            sp--;
            if (capture_auth && (h + 1u) < hp && cur_idx == ((target_idx >> (h + 1u)) ^ 1u)) {
                memcpy(auth_out + (h + 1u) * n, stack[sp - 1u], n);
            }
        }
    }
    memcpy(root_out, stack[0], n);
    secure_memzero(stack, sizeof(stack));
}

static void slh_xmss_sign(const uint8_t *msg, const uint8_t *sk_seed,
                          uint32_t idx, const uint8_t *pk_seed,
                          const slh_adrs_t *tree_adrs, size_t n, size_t hp,
                          uint8_t *sig_out, uint8_t *root_out) {
    const size_t wots_bytes = (2u * n + 3u) * n;
    slh_adrs_t wots_adrs = *tree_adrs;
    adrs_set_type_and_clear(&wots_adrs, SLH_ADRS_WOTS_HASH);
    adrs_set_keypair(&wots_adrs, idx);
    slh_wots_sign(msg, sk_seed, pk_seed, &wots_adrs, n, sig_out);
    slh_xmss_treehash(sk_seed, pk_seed, tree_adrs, n, hp, idx, true,
                      root_out, sig_out + wots_bytes);
}

static void slh_xmss_pk_from_sig(uint32_t idx, const uint8_t *sig,
                                 const uint8_t *msg, const uint8_t *pk_seed,
                                 const slh_adrs_t *tree_adrs, size_t n, size_t hp,
                                 uint8_t *root_out) {
    const size_t wots_bytes = (2u * n + 3u) * n;
    slh_adrs_t wots_adrs = *tree_adrs;
    adrs_set_type_and_clear(&wots_adrs, SLH_ADRS_WOTS_HASH);
    adrs_set_keypair(&wots_adrs, idx);

    uint8_t node[SLH_MAX_N], next[SLH_MAX_N];
    slh_wots_pk_from_sig(sig, msg, pk_seed, &wots_adrs, n, node);

    const uint8_t *auth = sig + wots_bytes;
    slh_adrs_t node_adrs = *tree_adrs;
    adrs_set_type_and_clear(&node_adrs, SLH_ADRS_TREE);

    for (size_t k = 0u; k < hp; ++k) {
        adrs_set_tree_height(&node_adrs, (uint32_t)(k + 1u));
        adrs_set_tree_index(&node_adrs, idx >> (k + 1u));
        if (((idx >> k) & 1u) == 0u) {
            slh_h(pk_seed, &node_adrs, node, auth + k * n, n, next);
        } else {
            slh_h(pk_seed, &node_adrs, auth + k * n, node, n, next);
        }
        memcpy(node, next, n);
    }
    memcpy(root_out, node, n);
}

/* =========================================================================
 * FORS (FIPS 205 Algorithms 14-17): k Trees of Height a
 * ========================================================================= */

static void slh_base_2b(const uint8_t *in, size_t b, size_t out_len, uint32_t *out) {
    size_t bit_pos = 0u;
    for (size_t i = 0u; i < out_len; ++i) {
        uint32_t val = 0u;
        for (size_t j = 0u; j < b; ++j) {
            uint8_t byte = in[bit_pos >> 3];
            uint32_t bit = (uint32_t)((byte >> (7u - (bit_pos & 7u))) & 1u);
            val = (val << 1) | bit;
            bit_pos++;
        }
        out[i] = val;
    }
}

static void slh_fors_skgen(const uint8_t *sk_seed, const uint8_t *pk_seed,
                           const slh_adrs_t *fors_adrs, uint32_t global_idx,
                           size_t n, uint8_t *out) {
    slh_adrs_t sk_adrs = *fors_adrs;
    adrs_set_type_and_clear(&sk_adrs, SLH_ADRS_FORS_PRF);
    adrs_copy_keypair(&sk_adrs, fors_adrs);
    adrs_set_tree_height(&sk_adrs, 0u);
    adrs_set_tree_index(&sk_adrs, global_idx);
    slh_prf(pk_seed, sk_seed, &sk_adrs, n, out);
}

static void slh_fors_sign(const uint8_t *md, const uint8_t *sk_seed,
                          const uint8_t *pk_seed, const slh_adrs_t *fors_adrs,
                          const slh_params_t *p, uint8_t *sig_out, uint8_t *pk_out) {
    uint32_t indices[SLH_MAX_K];
    slh_base_2b(md, p->a, p->k, indices);

    uint8_t roots[SLH_MAX_K * SLH_MAX_N];
    uint8_t stack[SLH_MAX_A + 1u][SLH_MAX_N];
    uint32_t heights[SLH_MAX_A + 1u];
    uint8_t sk_leaf[SLH_MAX_N];

    slh_adrs_t node_adrs = *fors_adrs;
    adrs_set_type_and_clear(&node_adrs, SLH_ADRS_FORS_TREE);
    adrs_copy_keypair(&node_adrs, fors_adrs);

    const uint32_t tree_leaves = 1u << p->a;
    uint8_t *sp_out = sig_out;

    for (size_t i = 0u; i < p->k; ++i) {
        const uint32_t target = indices[i];
        const uint32_t base = (uint32_t)i * tree_leaves;
        uint8_t *auth_out = sp_out + p->n;
        size_t sp = 0u;

        for (uint32_t j = 0u; j < tree_leaves; ++j) {
            uint32_t gidx = base + j;
            slh_fors_skgen(sk_seed, pk_seed, fors_adrs, gidx, p->n, sk_leaf);
            if (j == target) {
                memcpy(sp_out, sk_leaf, p->n);
            }
            adrs_set_tree_height(&node_adrs, 0u);
            adrs_set_tree_index(&node_adrs, gidx);
            slh_f(pk_seed, &node_adrs, sk_leaf, p->n, stack[sp]);
            heights[sp] = 0u;

            uint32_t local_idx = j;
            if (local_idx == (target ^ 1u)) {
                memcpy(auth_out, stack[sp], p->n);
            }
            sp++;

            while (sp >= 2u && heights[sp - 1u] == heights[sp - 2u]) {
                uint32_t h = heights[sp - 1u];
                local_idx >>= 1;
                uint32_t gnode = ((uint32_t)i << (p->a - (h + 1u))) + local_idx;
                adrs_set_tree_height(&node_adrs, h + 1u);
                adrs_set_tree_index(&node_adrs, gnode);
                uint8_t merged[SLH_MAX_N];
                slh_h(pk_seed, &node_adrs, stack[sp - 2u], stack[sp - 1u], p->n, merged);
                memcpy(stack[sp - 2u], merged, p->n);
                heights[sp - 2u] = h + 1u;
                sp--;
                if ((h + 1u) < p->a && local_idx == ((target >> (h + 1u)) ^ 1u)) {
                    memcpy(auth_out + (h + 1u) * p->n, stack[sp - 1u], p->n);
                }
            }
        }
        memcpy(roots + i * p->n, stack[0], p->n);
        sp_out += (p->a + 1u) * p->n;
    }

    slh_adrs_t roots_adrs = *fors_adrs;
    adrs_set_type_and_clear(&roots_adrs, SLH_ADRS_FORS_ROOTS);
    adrs_copy_keypair(&roots_adrs, fors_adrs);
    slh_t_l(pk_seed, &roots_adrs, roots, p->k, p->n, pk_out);

    secure_memzero(sk_leaf, sizeof(sk_leaf));
    secure_memzero(stack, sizeof(stack));
    secure_memzero(roots, sizeof(roots));
}

static void slh_fors_pk_from_sig(const uint8_t *sig, const uint8_t *md,
                                 const uint8_t *pk_seed, const slh_adrs_t *fors_adrs,
                                 const slh_params_t *p, uint8_t *pk_out) {
    uint32_t indices[SLH_MAX_K];
    slh_base_2b(md, p->a, p->k, indices);

    uint8_t roots[SLH_MAX_K * SLH_MAX_N];
    slh_adrs_t node_adrs = *fors_adrs;
    adrs_set_type_and_clear(&node_adrs, SLH_ADRS_FORS_TREE);
    adrs_copy_keypair(&node_adrs, fors_adrs);

    const uint8_t *sp = sig;
    uint8_t node[SLH_MAX_N], next[SLH_MAX_N];

    for (size_t i = 0u; i < p->k; ++i) {
        const uint8_t *sk_val = sp;
        const uint8_t *auth = sp + p->n;
        uint32_t local_idx = indices[i];
        uint32_t gidx = ((uint32_t)i << p->a) + local_idx;

        adrs_set_tree_height(&node_adrs, 0u);
        adrs_set_tree_index(&node_adrs, gidx);
        slh_f(pk_seed, &node_adrs, sk_val, p->n, node);

        for (size_t j = 0u; j < p->a; ++j) {
            uint32_t bit = (local_idx >> j) & 1u;
            uint32_t gnode = ((uint32_t)i << (p->a - (j + 1u))) + (local_idx >> (j + 1u));
            adrs_set_tree_height(&node_adrs, (uint32_t)(j + 1u));
            adrs_set_tree_index(&node_adrs, gnode);
            if (bit == 0u) {
                slh_h(pk_seed, &node_adrs, node, auth + j * p->n, p->n, next);
            } else {
                slh_h(pk_seed, &node_adrs, auth + j * p->n, node, p->n, next);
            }
            memcpy(node, next, p->n);
        }
        memcpy(roots + i * p->n, node, p->n);
        sp += (p->a + 1u) * p->n;
    }

    slh_adrs_t roots_adrs = *fors_adrs;
    adrs_set_type_and_clear(&roots_adrs, SLH_ADRS_FORS_ROOTS);
    adrs_copy_keypair(&roots_adrs, fors_adrs);
    slh_t_l(pk_seed, &roots_adrs, roots, p->k, p->n, pk_out);
}

/* =========================================================================
 * Hypertree (FIPS 205 Algorithms 12-13)
 * ========================================================================= */

static void slh_ht_sign(const uint8_t *msg, const uint8_t *sk_seed,
                        const uint8_t *pk_seed, uint64_t idx_tree, uint32_t idx_leaf,
                        const slh_params_t *p, uint8_t *sig_out) {
    const size_t xmss_sig_bytes = (p->wots_l + p->hp) * p->n;
    uint8_t cur_root[SLH_MAX_N];
    memcpy(cur_root, msg, p->n);

    slh_adrs_t adrs;
    const uint32_t leaf_mask = (1u << p->hp) - 1u;
    for (size_t layer = 0u; layer < p->d; ++layer) {
        adrs_zero(&adrs);
        adrs_set_layer(&adrs, (uint32_t)layer);
        adrs_set_tree(&adrs, idx_tree);
        slh_xmss_sign(cur_root, sk_seed, idx_leaf, pk_seed, &adrs, p->n, p->hp,
                      sig_out + layer * xmss_sig_bytes, cur_root);
        idx_leaf = (uint32_t)(idx_tree & leaf_mask);
        idx_tree >>= p->hp;
    }
    secure_memzero(cur_root, sizeof(cur_root));
}

static bool slh_ht_verify(const uint8_t *msg, const uint8_t *sig_ht,
                          const uint8_t *pk_seed, uint64_t idx_tree, uint32_t idx_leaf,
                          const uint8_t *pk_root, const slh_params_t *p) {
    const size_t xmss_sig_bytes = (p->wots_l + p->hp) * p->n;
    uint8_t cur_root[SLH_MAX_N];
    memcpy(cur_root, msg, p->n);

    slh_adrs_t adrs;
    const uint32_t leaf_mask = (1u << p->hp) - 1u;
    for (size_t layer = 0u; layer < p->d; ++layer) {
        adrs_zero(&adrs);
        adrs_set_layer(&adrs, (uint32_t)layer);
        adrs_set_tree(&adrs, idx_tree);
        slh_xmss_pk_from_sig(idx_leaf, sig_ht + layer * xmss_sig_bytes, cur_root,
                             pk_seed, &adrs, p->n, p->hp, cur_root);
        idx_leaf = (uint32_t)(idx_tree & leaf_mask);
        idx_tree >>= p->hp;
    }
    return pqc_ct_eq(cur_root, pk_root, p->n) == 1;
}

static uint64_t slh_be_to_u64(const uint8_t *b, size_t len) {
    uint64_t v = 0ULL;
    for (size_t i = 0u; i < len; ++i) {
        v = (v << 8) | (uint64_t)b[i];
    }
    return v;
}

static void slh_split_digest(const uint8_t *digest, const slh_params_t *p,
                             uint64_t *idx_tree_out, uint32_t *idx_leaf_out) {
    const size_t ka_bytes   = (p->k * p->a + 7u) / 8u;
    const size_t tree_bits  = p->h - p->hp;
    const size_t tree_bytes = (tree_bits + 7u) / 8u;
    const size_t leaf_bytes = (p->hp + 7u) / 8u;

    uint64_t tree_mask = (tree_bits >= 64u) ? ~0ULL : ((1ULL << tree_bits) - 1ULL);
    uint32_t leaf_mask = (1u << p->hp) - 1u;

    *idx_tree_out = slh_be_to_u64(digest + ka_bytes, tree_bytes) & tree_mask;
    *idx_leaf_out = (uint32_t)slh_be_to_u64(digest + ka_bytes + tree_bytes, leaf_bytes) & leaf_mask;
}

/* =========================================================================
 * Full FIPS 205 Byte-Serialized KeyGen / Sign / Verify
 * PK = PK.seed || PK.root (2n bytes)
 * SK = SK.seed || SK.prf || PK.seed || PK.root (4n bytes)
 * ========================================================================= */

int pqc_slhdsa_fips205_keygen(pqc_slhdsa_variant_t variant,
                              const uint8_t *seed, size_t seed_len,
                              uint8_t *pk, size_t pk_len,
                              uint8_t *sk, size_t sk_len) {
    slh_params_t p;
    if (!seed || !pk || !sk || !slh_get_params(variant, &p)) return -1;
    if (pk_len < p.pk_bytes || sk_len < p.sk_bytes) return -1;

    uint8_t seed_buf[3u * SLH_MAX_N];
    if (seed_len >= 3u * p.n) {
        memcpy(seed_buf, seed, 3u * p.n);
    } else {
        shake256(seed, seed_len, seed_buf, 3u * p.n);
    }

    const uint8_t *sk_seed = seed_buf;
    const uint8_t *sk_prf  = seed_buf + p.n;
    const uint8_t *pk_seed = seed_buf + 2u * p.n;

    slh_adrs_t adrs;
    adrs_zero(&adrs);
    adrs_set_layer(&adrs, (uint32_t)(p.d - 1u));
    adrs_set_tree(&adrs, 0ULL);

    uint8_t pk_root[SLH_MAX_N];
    slh_xmss_treehash(sk_seed, pk_seed, &adrs, p.n, p.hp, 0u, false, pk_root, NULL);

    memcpy(pk, pk_seed, p.n);
    memcpy(pk + p.n, pk_root, p.n);

    memcpy(sk, sk_seed, p.n);
    memcpy(sk + p.n, sk_prf, p.n);
    memcpy(sk + 2u * p.n, pk_seed, p.n);
    memcpy(sk + 3u * p.n, pk_root, p.n);

    secure_memzero(seed_buf, sizeof(seed_buf));
    return 0;
}

int pqc_slhdsa_fips205_sign(pqc_slhdsa_variant_t variant,
                            const uint8_t *sk, size_t sk_len,
                            const uint8_t *msg, size_t msg_len,
                            const uint8_t *ctx, size_t ctx_len,
                            const uint8_t *addrnd,
                            uint8_t *sig, size_t *sig_len) {
    slh_params_t p;
    if (!sk || (!msg && msg_len > 0u) || (!ctx && ctx_len > 0u) || ctx_len > 255u ||
        !sig || !sig_len || !slh_get_params(variant, &p)) {
        return -1;
    }
    if (sk_len < p.sk_bytes || *sig_len < p.sig_bytes) return -1;

    const uint8_t *sk_seed = sk;
    const uint8_t *sk_prf  = sk + p.n;
    const uint8_t *pk_seed = sk + 2u * p.n;
    const uint8_t *pk_root = sk + 3u * p.n;

    const uint8_t *opt_rand = addrnd ? addrnd : pk_seed;
    uint8_t *sig_r = sig;
    slh_prf_msg(sk_prf, opt_rand, ctx, ctx_len, msg, msg_len, p.n, sig_r);

    uint8_t digest[SLH_MAX_M];
    slh_h_msg(sig_r, pk_seed, pk_root, ctx, ctx_len, msg, msg_len, p.n, p.m, digest);

    uint64_t idx_tree = 0ULL;
    uint32_t idx_leaf = 0u;
    slh_split_digest(digest, &p, &idx_tree, &idx_leaf);

    slh_adrs_t fors_adrs;
    adrs_zero(&fors_adrs);
    adrs_set_layer(&fors_adrs, 0u);
    adrs_set_tree(&fors_adrs, idx_tree);
    adrs_set_type_and_clear(&fors_adrs, SLH_ADRS_FORS_TREE);
    adrs_set_keypair(&fors_adrs, idx_leaf);

    uint8_t pk_fors[SLH_MAX_N];
    uint8_t *sig_fors = sig + p.n;
    slh_fors_sign(digest, sk_seed, pk_seed, &fors_adrs, &p, sig_fors, pk_fors);

    uint8_t *sig_ht = sig_fors + p.k * (p.a + 1u) * p.n;
    slh_ht_sign(pk_fors, sk_seed, pk_seed, idx_tree, idx_leaf, &p, sig_ht);

    *sig_len = p.sig_bytes;
    secure_memzero(digest, sizeof(digest));
    secure_memzero(pk_fors, sizeof(pk_fors));
    return 0;
}

bool pqc_slhdsa_fips205_verify(pqc_slhdsa_variant_t variant,
                               const uint8_t *pk, size_t pk_len,
                               const uint8_t *msg, size_t msg_len,
                               const uint8_t *ctx, size_t ctx_len,
                               const uint8_t *sig, size_t sig_len) {
    slh_params_t p;
    if (!pk || (!msg && msg_len > 0u) || (!ctx && ctx_len > 0u) || ctx_len > 255u ||
        !sig || !slh_get_params(variant, &p)) {
        return false;
    }
    if (pk_len != p.pk_bytes || sig_len != p.sig_bytes) return false;

    const uint8_t *pk_seed = pk;
    const uint8_t *pk_root = pk + p.n;
    const uint8_t *sig_r   = sig;
    const uint8_t *sig_fors = sig + p.n;
    const uint8_t *sig_ht   = sig_fors + p.k * (p.a + 1u) * p.n;

    uint8_t digest[SLH_MAX_M];
    slh_h_msg(sig_r, pk_seed, pk_root, ctx, ctx_len, msg, msg_len, p.n, p.m, digest);

    uint64_t idx_tree = 0ULL;
    uint32_t idx_leaf = 0u;
    slh_split_digest(digest, &p, &idx_tree, &idx_leaf);

    slh_adrs_t fors_adrs;
    adrs_zero(&fors_adrs);
    adrs_set_layer(&fors_adrs, 0u);
    adrs_set_tree(&fors_adrs, idx_tree);
    adrs_set_type_and_clear(&fors_adrs, SLH_ADRS_FORS_TREE);
    adrs_set_keypair(&fors_adrs, idx_leaf);

    uint8_t pk_fors[SLH_MAX_N];
    slh_fors_pk_from_sig(sig_fors, digest, pk_seed, &fors_adrs, &p, pk_fors);

    return slh_ht_verify(pk_fors, sig_ht, pk_seed, idx_tree, idx_leaf, pk_root, &p);
}

/* =========================================================================
 * Public Struct API Implementation (pqc_suite.h fixed-struct compatibility)
 * Uses exact FIPS 205 32-byte ADRS, SHAKE256 tweakable hashes, WOTS+,
 * XMSS TreeHash (height MOONLAB_SLHDSA_TREE_H = 4), constant-time root check.
 * ========================================================================= */

static size_t slh_struct_n(moonlab_slhdsa_level_t lvl) {
    return (lvl == MOONLAB_SLHDSA_256S) ? 32u : 16u;
}

int pqc_slhdsa_struct_keygen(moonlab_slhdsa_level_t level, const uint8_t seed[48],
                             moonlab_slhdsa_pk_t *pk, moonlab_slhdsa_sk_t *sk) {
    if (!seed || !pk || !sk) return -1;
    if (level != MOONLAB_SLHDSA_128S && level != MOONLAB_SLHDSA_128F &&
        level != MOONLAB_SLHDSA_256S) {
        return -1;
    }
    memset(pk, 0, sizeof(*pk));
    memset(sk, 0, sizeof(*sk));
    size_t n = slh_struct_n(level);
    uint8_t exp_seed[3u * SLH_MAX_N];
    shake256(seed, 48u, exp_seed, 3u * n);

    pk->level = level;
    pk->n_bytes = n;
    memcpy(sk->sk_seed, exp_seed, n);
    memcpy(sk->sk_prf,  exp_seed + n, n);
    memcpy(pk->pk_seed, exp_seed + 2u * n, n);

    slh_adrs_t adrs;
    adrs_zero(&adrs);
    adrs_set_layer(&adrs, 0u);
    adrs_set_tree(&adrs, 0ULL);
    slh_xmss_treehash(sk->sk_seed, pk->pk_seed, &adrs, n, MOONLAB_SLHDSA_TREE_H,
                      0u, false, pk->pk_root, NULL);
    sk->pk = *pk;
    secure_memzero(exp_seed, sizeof(exp_seed));
    return 0;
}

int pqc_slhdsa_struct_sign(const moonlab_slhdsa_sk_t *sk,
                           const uint8_t *msg, size_t msg_len,
                           moonlab_slhdsa_sig_t *sig) {
    if (!sk || (!msg && msg_len > 0u) || !sig) return -1;
    size_t n = sk->pk.n_bytes;
    if (n != 16u && n != 32u) return -1;
    memset(sig, 0, sizeof(*sig));
    sig->level = sk->pk.level;

    slh_prf_msg(sk->sk_prf, sk->pk.pk_seed, NULL, 0u, msg, msg_len, n, sig->opt_rand);

    uint8_t digest[SLH_MAX_N + 4u];
    slh_h_msg(sig->opt_rand, sk->pk.pk_seed, sk->pk.pk_root,
              NULL, 0u, msg, msg_len, n, n + 4u, digest);

    uint32_t leaf = ((uint32_t)digest[n]) & ((1u << MOONLAB_SLHDSA_TREE_H) - 1u);
    sig->leaf_idx = leaf;

    slh_adrs_t adrs;
    adrs_zero(&adrs);
    uint8_t xmss_buf[(SLH_MAX_WOTS_L + MOONLAB_SLHDSA_TREE_H) * SLH_MAX_N];
    uint8_t root_unused[SLH_MAX_N];
    slh_xmss_sign(digest, sk->sk_seed, leaf, sk->pk.pk_seed, &adrs, n,
                  MOONLAB_SLHDSA_TREE_H, xmss_buf, root_unused);

    size_t wots_len = 2u * n + 3u;
    for (size_t i = 0u; i < wots_len; ++i) {
        memcpy(sig->wots_sig[i], xmss_buf + i * n, n);
    }
    const uint8_t *auth = xmss_buf + wots_len * n;
    for (size_t h = 0u; h < MOONLAB_SLHDSA_TREE_H; ++h) {
        memcpy(sig->auth_path[h], auth + h * n, n);
    }

    secure_memzero(digest, sizeof(digest));
    secure_memzero(xmss_buf, sizeof(xmss_buf));
    return 0;
}

bool pqc_slhdsa_struct_verify(const moonlab_slhdsa_pk_t *pk,
                              const uint8_t *msg, size_t msg_len,
                              const moonlab_slhdsa_sig_t *sig) {
    if (!pk || (!msg && msg_len > 0u) || !sig || pk->level != sig->level) return false;
    size_t n = pk->n_bytes;
    if (n != 16u && n != 32u) return false;

    uint8_t digest[SLH_MAX_N + 4u];
    slh_h_msg(sig->opt_rand, pk->pk_seed, pk->pk_root,
              NULL, 0u, msg, msg_len, n, n + 4u, digest);

    uint32_t leaf = ((uint32_t)digest[n]) & ((1u << MOONLAB_SLHDSA_TREE_H) - 1u);
    if (leaf != sig->leaf_idx) return false;

    size_t wots_len = 2u * n + 3u;
    uint8_t xmss_buf[(SLH_MAX_WOTS_L + MOONLAB_SLHDSA_TREE_H) * SLH_MAX_N];
    for (size_t i = 0u; i < wots_len; ++i) {
        memcpy(xmss_buf + i * n, sig->wots_sig[i], n);
    }
    uint8_t *auth = xmss_buf + wots_len * n;
    for (size_t h = 0u; h < MOONLAB_SLHDSA_TREE_H; ++h) {
        memcpy(auth + h * n, sig->auth_path[h], n);
    }

    slh_adrs_t adrs;
    adrs_zero(&adrs);
    uint8_t root[SLH_MAX_N];
    slh_xmss_pk_from_sig(leaf, xmss_buf, digest, pk->pk_seed, &adrs, n,
                         MOONLAB_SLHDSA_TREE_H, root);
    return pqc_ct_eq(root, pk->pk_root, n) == 1;
}
