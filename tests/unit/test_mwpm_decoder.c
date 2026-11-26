/**
 * @file test_mwpm_decoder.c
 * @brief Unit test for the exact minimum-weight perfect matching decoder.
 *
 * The decoder's whole claim is exactness, so the test is a brute-force
 * cross-check: on thousands of random small instances, the blossom matcher's
 * answer is compared against the minimum found by literally enumerating every
 * way to resolve the defect set -- every pairing of defects plus every choice
 * of which defects go to the boundary.  Enumeration is exponential and the
 * blossom is polynomial, so agreement on the minimum total cost over
 * randomised inputs is the strongest statement available short of a proof.
 *
 * The matcher is reached directly rather than through the decoder handle,
 * because feeding it an arbitrary distance matrix exercises far more of its
 * state space (odd cycles, nested blossoms, ties) than any error model does.
 * That is why this file includes the implementation instead of linking it.
 *
 * The rest of the file pins the decoder end to end: boundary handling, empty
 * syndromes, odd defect counts, single-edge graphs, both weight modes, and
 * the correlated constructor.
 */
#include "../../src/qec/mwpm_decoder.c"
#include "../../src/qec/sparse_blossom.c"

#include <stdio.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); return 1; } \
} while (0)

/* ------------------------------------------------------------------ */
/*  Brute-force reference                                              */
/* ------------------------------------------------------------------ */
/* Minimum cost of resolving the defects in `mask`, by exhaustive
 * enumeration: the lowest-indexed remaining defect either goes to the
 * boundary or pairs with each of the others in turn.  No memoisation, so
 * this really does walk every matching -- I(k) of them for k defects, which
 * is 9496 at k = 10 and 140152 at k = 12. */
static double brute_min(uint32_t mask, size_t k, const double* d,
                        const double* bd) {
    if (!mask) return 0.0;
    unsigned i = 0;
    while (!(mask & (1u << i))) i++;
    double best = bd[i] + brute_min(mask & ~(1u << i), k, d, bd);
    for (unsigned j = i + 1; j < k; j++) {
        if (!(mask & (1u << j))) continue;
        double c = d[i * k + j]
                 + brute_min(mask & ~(1u << i) & ~(1u << j), k, d, bd);
        if (c < best) best = c;
    }
    return best;
}

/* xorshift so the cases are reproducible on every platform */
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}
static double rng_unit(void) {
    return (double)(rng_next() >> 11) / (double)(1ull << 53);
}

/* Cross-check the new detector-graph matcher against exhaustive enumeration.
 * The random matrix is treated as a complete detector graph; Floyd-Warshall
 * and boundary relaxation derive the embedded-matching metric independently
 * before brute_min enumerates every resolution. */
static int sparse_blossom_random_cross_check(size_t k, const double* edge_dist,
                                             const double* edge_bd) {
    enum { KMAX = 12, EMAX = KMAX * (KMAX - 1) / 2 + KMAX };
    uint32_t ea[EMAX], eb[EMAX], defs[KMAX];
    double ew[EMAX], metric[KMAX * KMAX], bd[KMAX];
    uint64_t eo[EMAX];
    size_t ne = 0;
    for (size_t i = 0; i < k; i++) {
        defs[i] = (uint32_t)i;
        for (size_t j = i + 1; j < k; j++) {
            ea[ne] = (uint32_t)i;
            eb[ne] = (uint32_t)j;
            ew[ne] = edge_dist[i * k + j];
            eo[ne++] = 0;
        }
        ea[ne] = (uint32_t)i;
        eb[ne] = MOONLAB_DEM_BOUNDARY;
        ew[ne] = edge_bd[i];
        eo[ne++] = 0;
    }
    for (size_t i = 0; i < k; i++)
        for (size_t j = 0; j < k; j++)
            metric[i * k + j] = i == j ? 0.0 : edge_dist[i * k + j];
    for (size_t m = 0; m < k; m++)
        for (size_t i = 0; i < k; i++)
            for (size_t j = 0; j < k; j++) {
                const double via = metric[i * k + m] + metric[m * k + j];
                if (via < metric[i * k + j]) metric[i * k + j] = via;
            }
    for (size_t i = 0; i < k; i++) {
        bd[i] = edge_bd[i];
        for (size_t j = 0; j < k; j++) {
            const double via = metric[i * k + j] + edge_bd[j];
            if (via < bd[i]) bd[i] = via;
        }
    }
    const double want = brute_min((uint32_t)((1u << k) - 1u), k,
                                  metric, bd);
    moonlab_dem_graph dem;
    if (moonlab_dem_graph_build(&dem, k, 0, ea, eb, ew, eo, ne,
                                NULL, NULL, NULL, NULL, 0) != 0)
        return 1;
    moonlab_sb_graph graph;
    if (moonlab_sb_graph_init(&graph, &dem) != 0) {
        moonlab_dem_graph_free(&dem);
        return 1;
    }
    moonlab_sb_engine* engine = moonlab_sb_engine_new(&graph);
    uint64_t obs = 0;
    double got = 0;
    const int rc = engine
        ? moonlab_sb_decode(engine, defs, k, &obs, &got) : -1;
    moonlab_sb_engine_free(engine);
    moonlab_sb_graph_free(&graph);
    moonlab_dem_graph_free(&dem);
    const double tol = 1e-9 + (double)k / MOONLAB_MWPM_SCALE;
    if (rc != 0 || fabs(got - want) > tol || obs != 0) {
        fprintf(stderr,
                "FAIL sparse blossom k=%zu: rc=%d weight %.12f want %.12f "
                "obs=%llu\n", k, rc, got, want,
                (unsigned long long)obs);
        return 1;
    }
    return 0;
}

static int test_sparse_blossom_weight_overlay(void) {
    size_t off[3] = {0, 2, 4};
    uint32_t boundary_count[2] = {1, 1};
    moonlab_sb_arc arc[4] = {
        {MOONLAB_DEM_BOUNDARY, 4, 0}, {1, 20, 1},
        {MOONLAB_DEM_BOUNDARY, 4, 0}, {0, 20, 1},
    };
    uint32_t edge[4] = {1, 0, 2, 0};
    moonlab_sb_graph graph = {
        .nnode = 2, .narc = 4, .nedge = 3,
        .off = off, .boundary_count = boundary_count,
        .arc = arc, .edge = edge, .weight_scale = 2.0,
    };
    moonlab_sb_engine* overlaid = moonlab_sb_engine_new(&graph);
    moonlab_sb_engine* plain = moonlab_sb_engine_new(&graph);
    CHECK(overlaid && plain, "overlay engine allocation");
    const uint32_t defects[2] = {0, 1};
    uint64_t obs = 0;
    double weight = 0.0;
    CHECK(moonlab_sb_decode(overlaid, defects, 2, &obs, &weight) == 0,
          "base overlay decode");
    CHECK(obs == 0 && fabs(weight - 4.0) < 1e-12,
          "base graph should prefer two boundaries");

    const uint32_t invalid_edge[1] = {3};
    const uint32_t invalid_weight[1] = {2};
    const uint32_t odd_edge[1] = {0};
    const uint32_t odd_weight[1] = {3};
    CHECK(moonlab_sb_overlay_begin(overlaid, invalid_edge, invalid_weight, 1) < 0,
          "invalid inactive overlay edge accepted");
    CHECK(moonlab_sb_overlay_begin(overlaid, odd_edge, odd_weight, 1) < 0,
          "odd inactive overlay weight accepted");

    uint32_t adjusted = 0;
    CHECK(moonlab_sb_quantize_weight(&graph, 1.0, &adjusted) == 0 &&
          adjusted == 2, "overlay quantization point");
    const uint32_t edges[2] = {0, 0};
    const uint32_t weights[2] = {6, adjusted};
    CHECK(moonlab_sb_overlay_begin(overlaid, edges, weights, 2) == 0,
          "install duplicate overlay deltas");
    CHECK(moonlab_sb_overlay_begin(overlaid, odd_edge, odd_weight, 1) < 0,
          "nested overlay begin accepted");
    CHECK(moonlab_sb_engine_set_graph(overlaid, &graph) < 0,
          "set graph while overlay is active accepted");
    CHECK(arc[1].weight == 20 && arc[3].weight == 20,
          "overlay mutated the shared graph");
    CHECK(moonlab_sb_decode(plain, defects, 2, &obs, &weight) == 0 &&
          obs == 0 && fabs(weight - 4.0) < 1e-12,
          "overlay leaked into a second worker");
    CHECK(moonlab_sb_decode(overlaid, defects, 2, &obs, &weight) == 0,
          "decode under overlay");
    CHECK(obs == 1 && fabs(weight - 1.0) < 1e-12,
          "overlay did not select its minimum duplicate weight");
    moonlab_sb_overlay_end(overlaid);
    CHECK(moonlab_sb_decode(overlaid, defects, 2, &obs, &weight) == 0 &&
          obs == 0 && fabs(weight - 4.0) < 1e-12,
          "overlay did not revert in O(1) state reset");
    CHECK(moonlab_sb_overlay_begin(overlaid, edges, weights + 1, 1) == 0,
          "overlay did not allow reuse after end");
    moonlab_sb_overlay_end(overlaid);
    moonlab_sb_engine_free(overlaid);
    moonlab_sb_engine_free(plain);
    return 0;
}

static int test_sparse_blossom_overlay_quantization(void) {
    moonlab_sb_graph graph;
    memset(&graph, 0, sizeof(graph));
    graph.weight_scale = 2.0;
    uint32_t base = 0, subquantum = 0, strict = 0, boundary = 0;
    CHECK(moonlab_sb_quantize_weight(&graph, 1.0, &base) == 0 && base == 2,
          "quantization base point");
    CHECK(moonlab_sb_quantize_weight(&graph, 0.51, &subquantum) == 0 &&
          subquantum == base,
          "sub-quantum conditional decrease changed overlay lattice weight");
    CHECK(moonlab_sb_quantize_weight(&graph, 0.49, &strict) == 0 &&
          strict < base,
          "strict conditional decrease missed overlay lattice weight");
    CHECK(moonlab_sb_quantize_weight(&graph, 1.50, &boundary) == 0 &&
          boundary == 4,
          "half-quantum rounding boundary changed");
    return 0;
}

/* One random instance: k defects, a random symmetric cost matrix, random
 * boundary costs, random path observables.  `quantised` restricts costs to a
 * coarse grid so ties -- the case where blossom implementations go wrong --
 * happen constantly instead of never. */
static int random_case(size_t k, int quantised, int degen) {
    enum { KMAX = 12 };
    static double dist[KMAX * KMAX], lm[KMAX * KMAX], bd[KMAX], blm[KMAX];
    static double eff[KMAX * KMAX], effb[KMAX];
    static uint64_t obsm[KMAX * KMAX], bo[KMAX];
    static uint32_t ids[KMAX], pairs[2 * KMAX];
    static uint32_t parent[KMAX], member[KMAX], rowbuf[KMAX];
    static uint8_t drop[KMAX * KMAX];

    for (size_t i = 0; i < k; i++) {
        ids[i] = (uint32_t)i;
        bd[i] = quantised ? (double)(1 + (rng_next() % 5))
                          : 0.5 + 4.0 * rng_unit();
        blm[i] = degen ? (quantised ? (double)(rng_next() % 3)
                                    : 1.5 * rng_unit())
                       : 0.0;
        bo[i] = rng_next() & 0xFull;
        dist[i * k + i] = 0.0;
        lm[i * k + i] = 0.0;
        obsm[i * k + i] = 0;
    }
    for (size_t i = 0; i < k; i++)
        for (size_t j = i + 1; j < k; j++) {
            double w = quantised ? (double)(1 + (rng_next() % 7))
                                 : 0.5 + 6.0 * rng_unit();
            double m = degen ? (quantised ? (double)(rng_next() % 3)
                                          : 1.5 * rng_unit())
                             : 0.0;
            uint64_t o = rng_next() & 0xFull;
            dist[i * k + j] = dist[j * k + i] = w;
            lm[i * k + j] = lm[j * k + i] = m;
            obsm[i * k + j] = obsm[j * k + i] = o;
        }
    /* the cost the matcher actually minimises */
    for (size_t i = 0; i < k; i++) {
        effb[i] = bd[i] - blm[i];
        for (size_t j = 0; j < k; j++)
            eff[i * k + j] = dist[i * k + j] - lm[i * k + j];
    }

    moonlab_dem_dctx c;
    c.dist = dist; c.obsm = obsm; c.lm = lm;
    c.bd = bd; c.bo = bo; c.blm = blm;
    c.stride = k;

    mwpm_blossom bl;
    memset(&bl, 0, sizeof(bl));
    size_t np = 0;
    uint64_t obs = 0;
    int rc = mwpm_match(&bl, &c, degen, ids, k, parent, member, rowbuf,
                        drop, KMAX, pairs, &np, &obs);
    if (rc != 0) {
        fprintf(stderr, "FAIL matcher returned %d at k=%zu\n", rc, k);
        mb_free(&bl);
        return 1;
    }

    /* the matcher's own cost, and a check that the pairing is a partition */
    double got = 0.0;
    uint64_t want_obs = 0;
    int seen[KMAX];
    for (size_t i = 0; i < k; i++) seen[i] = 0;
    for (size_t i = 0; i < np; i++) {
        uint32_t a = pairs[2 * i], b = pairs[2 * i + 1];
        if (a >= k || seen[a]) {
            fprintf(stderr, "FAIL pairing is not a partition at k=%zu\n", k);
            mb_free(&bl); return 1;
        }
        seen[a] = 1;
        if (b == UINT32_MAX) {
            got += effb[a];
            want_obs ^= bo[a];
        } else {
            if (b >= k || seen[b]) {
                fprintf(stderr, "FAIL pairing is not a partition at k=%zu\n", k);
                mb_free(&bl); return 1;
            }
            seen[b] = 1;
            got += eff[a * k + b];
            want_obs ^= obsm[a * k + b];
        }
    }
    for (size_t i = 0; i < k; i++)
        if (!seen[i]) {
            fprintf(stderr, "FAIL defect %zu left unresolved at k=%zu\n", i, k);
            mb_free(&bl); return 1;
        }
    if (obs != want_obs) {
        fprintf(stderr, "FAIL observable mask does not match the pairing\n");
        mb_free(&bl); return 1;
    }
    mb_free(&bl);

    const double want = brute_min((uint32_t)((1u << k) - 1u), k, eff, effb);
    /* the matcher works on costs quantised at MWPM_SCALE, so allow that
     * much slack per pairing and no more */
    const double tol = 1e-9 + (double)k / MWPM_SCALE;
    if (got > want + tol) {
        fprintf(stderr,
                "FAIL k=%zu quantised=%d degen=%d: blossom cost %.12f exceeds "
                "the enumerated minimum %.12f by %.3g\n",
                k, quantised, degen, got, want, got - want);
        return 1;
    }
    if (got < want - tol) {
        fprintf(stderr,
                "FAIL k=%zu: blossom cost %.12f is BELOW the enumerated "
                "minimum %.12f -- the pairing is not feasible\n",
                k, got, want);
        return 1;
    }
    return sparse_blossom_random_cross_check(k, dist, bd);
}

static int test_brute_force_agreement(void) {
    /* Small k gets many cases because that is where every structural corner
     * -- odd cycles, nested blossoms, exact ties -- fits in one instance. */
    static const size_t sizes[] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++)
        for (int quantised = 0; quantised < 2; quantised++)
            for (int degen = 0; degen < 2; degen++)
                for (int rep = 0; rep < 1500; rep++)
                    if (random_case(sizes[si], quantised, degen)) return 1;
    /* A smaller number of larger cases: 12 defects is 24 matching vertices
     * and 140152 enumerated matchings apiece. */
    for (size_t k = 9; k <= 12; k++)
        for (int quantised = 0; quantised < 2; quantised++)
            for (int rep = 0; rep < 60; rep++)
                if (random_case(k, quantised, 1)) return 1;
    return 0;
}

/* Weights spanning six orders of magnitude, where an integer matcher with a
 * badly chosen scale would collapse the small ones onto zero. */
static int test_wide_weight_range(void) {
    enum { K = 6 };
    double dist[K * K], lm[K * K], bd[K], blm[K], eff[K * K], effb[K];
    uint64_t obsm[K * K], bo[K];
    uint32_t ids[K], pairs[2 * K];
    uint32_t parent[K], member[K], rowbuf[K];
    uint8_t drop[K * K];
    for (size_t i = 0; i < K; i++) {
        ids[i] = (uint32_t)i;
        bd[i] = 1e-3 * (double)(i + 1);
        blm[i] = 0.0; bo[i] = 1;
        effb[i] = bd[i];
        for (size_t j = 0; j < K; j++) {
            double w = (i == j) ? 0.0 : 1e2 * (double)((i * 7 + j * 3) % 5 + 1);
            dist[i * K + j] = w; lm[i * K + j] = 0.0;
            obsm[i * K + j] = 0; eff[i * K + j] = w;
        }
    }
    moonlab_dem_dctx c;
    c.dist = dist; c.obsm = obsm; c.lm = lm;
    c.bd = bd; c.bo = bo; c.blm = blm; c.stride = K;
    mwpm_blossom bl;
    memset(&bl, 0, sizeof(bl));
    size_t np = 0; uint64_t obs = 0;
    int rc = mwpm_match(&bl, &c, 0, ids, K, parent, member, rowbuf,
                        drop, K, pairs, &np, &obs);
    mb_free(&bl);
    CHECK(rc == 0, "matcher failed on a wide weight range");
    /* every defect is far cheaper to send to the boundary than to pair */
    CHECK(np == K, "expected every defect on the boundary");
    for (size_t i = 0; i < np; i++)
        CHECK(pairs[2 * i + 1] == UINT32_MAX, "expected a boundary partner");
    CHECK(obs == ((K % 2) ? 1u : 0u), "boundary observables did not XOR");
    return 0;
}

/* ------------------------------------------------------------------ */
/*  End-to-end decoder behaviour                                       */
/* ------------------------------------------------------------------ */
/* Repetition code: D0 -- boundary (flips the observable), D0 -- D1 (flips
 * nothing), D1 -- boundary (flips nothing).  Every syndrome has one correct
 * answer, so this is checkable by hand. */
static int test_repetition_chain(void) {
    const uint32_t ea[3] = {0, 0, 1};
    const uint32_t eb[3] = {MOONLAB_MWPM_BOUNDARY, 1, MOONLAB_MWPM_BOUNDARY};
    const double   ew[3] = {1.0, 1.0, 1.0};
    const uint64_t eo[3] = {1, 0, 0};

    for (int mode = 0; mode < 2; mode++) {
        moonlab_mwpm_decoder_t* d =
            moonlab_mwpm_decoder_new(2, 1, ea, eb, ew, eo, 3);
        CHECK(d, "decoder construction");
        CHECK(moonlab_mwpm_decoder_set_weight_mode(d, mode) == 0, "set mode");
        CHECK(moonlab_mwpm_decoder_weight_mode(d) == mode, "read mode back");
        CHECK(moonlab_mwpm_decoder_num_edges(d) == 3, "edge count");

        enum { SHOTS = 4 };
        /* detector-major: D0 over shots, then D1 over shots */
        uint8_t det[2 * SHOTS] = { 0, 1, 1, 0,
                                   0, 0, 1, 1 };
        const uint8_t want[SHOTS] = {0, 1, 0, 0};
        uint8_t out[SHOTS] = {0};
        double w[SHOTS] = {0};

        long rc = moonlab_mwpm_decode_batch_weights(d, det, SHOTS, 1, out, w);
        CHECK(rc == (long)SHOTS, "decode_batch_weights return");
        for (int s = 0; s < SHOTS; s++) {
            if (out[s] != want[s]) {
                fprintf(stderr, "FAIL mode %d shot %d: obs %u, expected %u\n",
                        mode, s, out[s], want[s]);
                moonlab_mwpm_decoder_free(d);
                return 1;
            }
        }
        /* shot 0 is empty, shot 1 pairs D0 to the boundary, shot 2 pairs the
         * two defects, shot 3 sends D1 to the boundary */
        CHECK(w[0] == 0.0, "empty syndrome has zero weight");
        CHECK(fabs(w[1] - 1.0) < 1e-12, "single boundary pairing weight");
        CHECK(fabs(w[2] - 1.0) < 1e-12, "two-defect pairing weight");
        CHECK(fabs(w[3] - 1.0) < 1e-12, "single boundary pairing weight");
        moonlab_mwpm_decoder_free(d);
    }
    return 0;
}

/* An odd number of defects can only be resolved by sending at least one of
 * them to the boundary, and the matcher must find the cheapest such choice
 * rather than the first. */
static int test_odd_defect_count(void) {
    /* D0 -- D1 -- D2 chain, only D2 near a boundary; every edge flips a
     * distinct observable so the chosen route is readable from the answer. */
    const uint32_t ea[3] = {0, 1, 2};
    const uint32_t eb[3] = {1, 2, MOONLAB_MWPM_BOUNDARY};
    const double   ew[3] = {1.0, 1.0, 1.0};
    const uint64_t eo[3] = {1, 2, 4};

    moonlab_mwpm_decoder_t* d =
        moonlab_mwpm_decoder_new(3, 3, ea, eb, ew, eo, 3);
    CHECK(d, "decoder construction");

    /* one shot, all three lit: the minimum is D0-D1 paired (weight 1) plus
     * D2 to the boundary (weight 1), total 2 */
    uint8_t det[3] = {1, 1, 1};
    uint8_t out[3] = {0};
    double w = 0.0;
    long rc = moonlab_mwpm_decode_batch_weights(d, det, 1, 1, out, &w);
    CHECK(rc == 1, "decode return");
    CHECK(fabs(w - 2.0) < 1e-12, "odd syndrome takes the cheapest boundary");
    CHECK(out[0] == 1 && out[1] == 0 && out[2] == 1,
          "expected the D0-D1 edge and the D2 boundary edge");
    moonlab_mwpm_decoder_free(d);
    return 0;
}

/* A single edge to the boundary is the smallest graph that decodes anything;
 * an all-zero syndrome must produce an all-zero correction. */
static int test_single_edge_and_empty(void) {
    const uint32_t ea[1] = {0};
    const uint32_t eb[1] = {MOONLAB_MWPM_BOUNDARY};
    const double   ew[1] = {2.5};
    const uint64_t eo[1] = {1};

    moonlab_mwpm_decoder_t* d =
        moonlab_mwpm_decoder_new(1, 1, ea, eb, ew, eo, 1);
    CHECK(d, "decoder construction");
    enum { SHOTS = 2 };
    uint8_t det[SHOTS] = {0, 1};
    uint8_t out[SHOTS] = {9, 9};
    double w[SHOTS] = {-1.0, -1.0};
    long rc = moonlab_mwpm_decode_batch_weights(d, det, SHOTS, 1, out, w);
    CHECK(rc == (long)SHOTS, "decode return");
    CHECK(out[0] == 0 && w[0] == 0.0, "empty syndrome decodes to nothing");
    CHECK(out[1] == 1 && fabs(w[1] - 2.5) < 1e-12, "lone defect to boundary");
    moonlab_mwpm_decoder_free(d);
    return 0;
}

/* The sparse-blossom compiler keeps boundary half-edges first in each row,
 * doubles every integer weight, and never carries the virtual boundary nodes
 * from the shared DEM graph into the flooding graph. */
static int test_sparse_blossom_graph_compilation(void) {
    const uint32_t ea[4] = {0, 0, 1, 2};
    const uint32_t eb[4] = {MOONLAB_DEM_BOUNDARY, 1,
                            MOONLAB_DEM_BOUNDARY, 1};
    const double ew[4] = {2.5, 1.25, 3.0, 0.75};
    const uint64_t eo[4] = {1, 2, 4, 8};
    moonlab_dem_graph dem;
    CHECK(moonlab_dem_graph_build(&dem, 3, 4, ea, eb, ew, eo, 4,
                                  NULL, NULL, NULL, NULL, 0) == 0,
          "sparse-blossom DEM construction");
    moonlab_sb_graph graph;
    CHECK(moonlab_sb_graph_init(&graph, &dem) == 0,
          "sparse-blossom graph compilation");
    CHECK(graph.nnode == 3 && graph.narc == 6,
          "compiled graph shape");
    CHECK(graph.boundary_count[0] == 1 && graph.boundary_count[1] == 1 &&
          graph.boundary_count[2] == 0,
          "compiled boundary counts");
    CHECK(graph.arc[graph.off[0]].dst == MOONLAB_DEM_BOUNDARY,
          "boundary half-edge is first");
    CHECK((graph.arc[graph.off[0]].weight & 1u) == 0,
          "compiled weights are even");
    CHECK(fabs((double)graph.arc[graph.off[0]].weight /
                   graph.weight_scale - 2.5) <= 1.0 / MOONLAB_MWPM_SCALE,
          "compiled weight round-trip");
    int found_obs = 0;
    for (size_t a = graph.off[2]; a < graph.off[3]; a++)
        if (graph.arc[a].dst == 1 && graph.arc[a].obs == 8)
            found_obs = 1;
    CHECK(found_obs, "compiled arc observable metadata");
    moonlab_sb_graph_free(&graph);
    moonlab_dem_graph_free(&dem);
    return 0;
}

/* Two integer graph-fill regions meet at the midpoint of a two-edge path.
 * This drives the monotone cyclic queue, node reminders, ARRIVE handling,
 * and lazy same-time revalidation without involving matcher policy. */
static int test_sparse_blossom_flooder_tracker(void) {
    const uint32_t ea[4] = {0, 2, 1, 0};
    const uint32_t eb[4] = {2, 1, MOONLAB_DEM_BOUNDARY,
                            MOONLAB_DEM_BOUNDARY};
    const double ew[4] = {1.0, 1.0, 100.0, 100.0};
    const uint64_t eo[4] = {0, 0, 0, 0};
    moonlab_dem_graph dem;
    CHECK(moonlab_dem_graph_build(&dem, 3, 0, ea, eb, ew, eo, 4,
                                  NULL, NULL, NULL, NULL, 0) == 0,
          "flooder DEM construction");
    moonlab_sb_graph graph;
    CHECK(moonlab_sb_graph_init(&graph, &dem) == 0,
          "flooder graph compilation");
    moonlab_sb_engine* engine = moonlab_sb_engine_new(&graph);
    CHECK(engine, "flooder engine construction");
    uint32_t r0 = sb_region_alloc(engine);
    uint32_t r1 = sb_region_alloc(engine);
    uint32_t a0 = sb_alt_alloc(engine);
    uint32_t a1 = sb_alt_alloc(engine);
    CHECK(r0 != SB_NONE && r1 != SB_NONE && a0 != SB_NONE && a1 != SB_NONE,
          "flooder arenas");
    engine->alt[a0].outer = r0;
    engine->alt[a1].outer = r1;
    engine->region[r0].alt = a0;
    engine->region[r1].alt = a1;
    CHECK(sb_seed_region(engine, r0, 0) == 0 &&
          sb_seed_region(engine, r1, 1) == 0,
          "flooder region seeds");
    sb_notice notice = sb_run_until_notice(engine);
    CHECK(notice.type == SB_NOTICE_HIT_REGION,
          "flooder did not report region collision");
    CHECK((notice.region1 == r0 && notice.region2 == r1) ||
          (notice.region1 == r1 && notice.region2 == r0),
          "flooder collision regions");
    CHECK(engine->queue.time == (int64_t)graph.weight_scale,
          "flooder collision time");
    CHECK((notice.edge.from == 0 && notice.edge.to == 1) ||
          (notice.edge.from == 1 && notice.edge.to == 0),
          "flooder compressed endpoints");
    moonlab_sb_engine_free(engine);
    moonlab_sb_graph_free(&graph);
    moonlab_dem_graph_free(&dem);
    return 0;
}

/* Flooding carries observable masks through compressed match edges, and the
 * same engine is then reused for a boundary match without retaining the first
 * shot's state. */
static int test_sparse_blossom_path_extraction(void) {
    const uint32_t ea[5] = {0, 2, 0, 1, 2};
    const uint32_t eb[5] = {2, 1, MOONLAB_DEM_BOUNDARY,
                            MOONLAB_DEM_BOUNDARY,
                            MOONLAB_DEM_BOUNDARY};
    const double ew[5] = {1.0, 1.0, 4.0, 5.0, 20.0};
    const uint64_t eo[5] = {1, 2, 8, 16, 32};
    moonlab_dem_graph dem;
    CHECK(moonlab_dem_graph_build(&dem, 3, 6, ea, eb, ew, eo, 5,
                                  NULL, NULL, NULL, NULL, 0) == 0,
          "path-extraction DEM construction");
    moonlab_sb_graph graph;
    CHECK(moonlab_sb_graph_init(&graph, &dem) == 0,
          "path-extraction graph compilation");
    moonlab_sb_engine* engine = moonlab_sb_engine_new(&graph);
    CHECK(engine, "path-extraction engine");
    const uint32_t pair[2] = {0, 1};
    uint64_t obs = 0;
    double weight = 0;
    CHECK(moonlab_sb_decode(engine, pair, 2, &obs, &weight) == 0,
          "path-extraction pair decode");
    CHECK(obs == 3, "two-edge observable XOR");
    CHECK(fabs(weight - 2.0) <= 2.0 / MOONLAB_MWPM_SCALE,
          "two-edge matching weight");
    const uint32_t single[1] = {0};
    obs = 0;
    weight = 0;
    CHECK(moonlab_sb_decode(engine, single, 1, &obs, &weight) == 0,
          "path-extraction boundary decode");
    CHECK(obs == 8, "boundary observable extraction");
    CHECK(fabs(weight - 4.0) <= 1.0 / MOONLAB_MWPM_SCALE,
          "boundary matching weight");
    moonlab_sb_engine_free(engine);
    moonlab_sb_graph_free(&graph);
    moonlab_dem_graph_free(&dem);
    return 0;
}

/* Degeneracy mode must prefer the pairing realisable in more ways when the
 * plain weights tie.  Two defects sit at equal distance from each other by
 * TWO routes and from the boundary by one; plain mode is indifferent,
 * degeneracy mode is not. */
static int test_degeneracy_prefers_multiplicity(void) {
    /* D0 -- D1 through two parallel-but-distinct two-hop routes via D2 and
     * D3, total weight 2 each; D0 and D1 each reach a boundary at weight 1.
     * Pairing D0-D1 costs 2 with multiplicity 2 (-ln 2 discount); sending
     * both to the boundary costs 2 with multiplicity 1. */
    const uint32_t ea[6] = {0, 2, 0, 3, 0, 1};
    const uint32_t eb[6] = {2, 1, 3, 1,
                            MOONLAB_MWPM_BOUNDARY, MOONLAB_MWPM_BOUNDARY};
    const double   ew[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const uint64_t eo[6] = {0, 0, 0, 0, 1, 1};

    uint8_t det[4] = {1, 1, 0, 0};      /* D0 and D1 lit */
    for (int mode = 0; mode < 2; mode++) {
        moonlab_mwpm_decoder_t* d =
            moonlab_mwpm_decoder_new(4, 1, ea, eb, ew, eo, 6);
        CHECK(d, "decoder construction");
        CHECK(moonlab_mwpm_decoder_set_weight_mode(d, mode) == 0, "set mode");
        uint8_t out = 9;
        double w = 0.0;
        long rc = moonlab_mwpm_decode_batch_weights(d, det, 1, 1, &out, &w);
        CHECK(rc == 1, "decode return");
        if (mode == MOONLAB_MWPM_MODE_DEGENERACY) {
            CHECK(out == 0, "degeneracy mode must take the degenerate pairing");
        }
        /* both candidate resolutions weigh 2 in the plain metric */
        CHECK(fabs(w - 2.0) < 1e-12, "plain weight of the chosen resolution");
        moonlab_mwpm_decoder_free(d);
    }
    return 0;
}

/* Checkpoint P0.1 keeps the established ball builder live while the region
 * event machinery is brought up beside it.  With only two defects there is
 * no alternating-tree contest or blossom: the one collision and the two
 * boundary contacts must reproduce the old metric exactly. */
static int test_region_events_without_blossom(void) {
    const uint32_t ea[4] = {0, 2, 0, 1};
    const uint32_t eb[4] = {2, 1,
                            MOONLAB_DEM_BOUNDARY, MOONLAB_DEM_BOUNDARY};
    const double   ew[4] = {1.0, 1.0, 1.5, 1.5};
    const uint64_t eo[4] = {1, 2, 4, 8};
    const uint32_t defs[2] = {0, 1};

    moonlab_dem_graph g;
    CHECK(moonlab_dem_graph_build(&g, 3, 4, ea, eb, ew, eo, 4,
                                  NULL, NULL, NULL, NULL, 0) == 0,
          "region-test graph construction");
    moonlab_dem_local ball, region;
    CHECK(moonlab_dem_local_init(&ball, &g) == 0, "ball scratch init");
    CHECK(moonlab_dem_local_init(&region, &g) == 0, "region scratch init");
    for (int want_lm = 0; want_lm < 2; want_lm++) {
        CHECK(moonlab_dem_local_build(&g, &ball, defs, 2, want_lm) == 0,
              "ball metric build");
        CHECK(moonlab_dem_local_build_regions(&g, &region, defs, 2,
                                              want_lm) == 0,
              "region metric build");
        for (size_t i = 0; i < 4; i++) {
            CHECK(fabs(ball.dist_to[i] - region.dist_to[i]) < 1e-12,
                  "region pair distance differs from ball path");
            CHECK(ball.obs_to[i] == region.obs_to[i],
                  "region pair observable differs from ball path");
            CHECK(fabs(ball.lm_to[i] - region.lm_to[i]) < 1e-12,
                  "region pair multiplicity differs from ball path");
        }
        for (size_t i = 0; i < 2; i++) {
            CHECK(fabs(ball.bd[i] - region.bd[i]) < 1e-12,
                  "region boundary distance differs from ball path");
            CHECK(ball.bo[i] == region.bo[i],
                  "region boundary observable differs from ball path");
            CHECK(fabs(ball.blm[i] - region.blm[i]) < 1e-12,
                  "region boundary multiplicity differs from ball path");
        }
    }
    moonlab_dem_local_free(&ball);
    moonlab_dem_local_free(&region);
    moonlab_dem_graph_free(&g);
    return 0;
}

/* The region column generator reuses the verified blossom engine for its
 * live duals.  Exercise all three alternating-tree transitions explicitly:
 * cross-tree augmentation, same-tree contraction, and zero-dual expansion. */
static int test_region_alternating_tree_events(void) {
    enum { K = 9 };
    double dist[K * K], lm[K * K], bd[K], blm[K];
    int64_t pot[K];
    moonlab_mwpm_dual_state* s = moonlab_mwpm_dual_state_new();
    CHECK(s, "dual-state allocation");
    int saw_augment = 0, saw_blossom = 0, saw_expand = 0;
    rng_state = 0x2b992ddfa23249d6ull;
    for (int rep = 0; rep < 4000 && !saw_expand; rep++) {
        for (size_t i = 0; i < K; i++) {
            bd[i] = 50.0; blm[i] = 0.0;
            dist[i * K + i] = 0.0; lm[i * K + i] = 0.0;
            for (size_t j = i + 1; j < K; j++) {
                const double w = 1.0 + (double)(rng_next() % 31u);
                dist[i * K + j] = dist[j * K + i] = w;
                lm[i * K + j] = lm[j * K + i] = 0.0;
            }
        }
        uint64_t stats[3] = {0, 0, 0};
        CHECK(moonlab_mwpm_dual_solve(s, dist, lm, bd, blm, K, K, 0,
                                      pot, stats) == 0,
              "alternating-tree dual solve");
        saw_augment |= stats[0] != 0;
        saw_blossom |= stats[1] != 0;
        saw_expand |= stats[2] != 0;
    }
    moonlab_mwpm_dual_state_free(s);
    CHECK(saw_augment, "no cross-tree augmentation was exercised");
    CHECK(saw_blossom, "no same-tree blossom was exercised");
    CHECK(saw_expand, "no zero-dual T-blossom expansion was exercised");
    return 0;
}

/* The correlated constructor must build, decode, and reject malformed link
 * lists rather than accepting them. */
static int test_correlated_construction(void) {
    const uint32_t ea[3] = {0, 0, 1};
    const uint32_t eb[3] = {MOONLAB_MWPM_BOUNDARY, 1, MOONLAB_MWPM_BOUNDARY};
    const double   ew[3] = {1.0, 1.0, 1.0};
    const uint64_t eo[3] = {1, 0, 0};
    const double   ep[3] = {0.1, 0.1, 0.1};
    const uint32_t ca[1] = {0};
    const uint32_t cb[1] = {1};
    const double   cq[1] = {0.05};

    moonlab_mwpm_decoder_t* d = moonlab_mwpm_decoder_new_correlated(
        2, 1, ea, eb, ew, eo, 3, ep, ca, cb, cq, 1);
    CHECK(d, "correlated decoder construction");
    enum { SHOTS = 4 };
    uint8_t det[2 * SHOTS] = { 0, 1, 1, 0,
                               0, 0, 1, 1 };
    const uint8_t want[SHOTS] = {0, 1, 0, 0};
    uint8_t out[SHOTS] = {0};
    long rc = moonlab_mwpm_decode_batch(d, det, SHOTS, 1, out);
    CHECK(rc == (long)SHOTS, "correlated decode return");
    for (int s = 0; s < SHOTS; s++)
        CHECK(out[s] == want[s], "correlated correction");
    moonlab_mwpm_decoder_free(d);

    d = moonlab_mwpm_decoder_new_sparse_correlated(
        2, 1, ea, eb, ew, eo, 3, ep, ca, cb, cq, 1);
    CHECK(d, "sparse correlated decoder construction");
    memset(out, 0, sizeof(out));
    rc = moonlab_mwpm_decode_batch(d, det, SHOTS, 1, out);
    CHECK(rc == (long)SHOTS, "sparse correlated decode return");
    for (int s = 0; s < SHOTS; s++)
        CHECK(out[s] == want[s], "sparse correlated correction");
    moonlab_mwpm_decoder_free(d);

    /* a joint probability at or above 1/2 is not a probability of a joint
     * mechanism and must be refused */
    const double bad[1] = {0.5};
    CHECK(!moonlab_mwpm_decoder_new_correlated(2, 1, ea, eb, ew, eo, 3, ep,
                                               ca, cb, bad, 1),
          "expected rejection of q >= 1/2");
    /* an out-of-range edge index likewise */
    const uint32_t badc[1] = {7};
    CHECK(!moonlab_mwpm_decoder_new_correlated(2, 1, ea, eb, ew, eo, 3, ep,
                                               badc, cb, cq, 1),
          "expected rejection of an out-of-range link");
    return 0;
}

/* The sparse PLAIN overlay has to follow both an interior pass-1 path and a
 * boundary path, then report the selected pass-2 match with static cost. */
static int test_sparse_correlated_plain_overlay(void) {
    const uint32_t ea[5] = {0, 1, 2, 0, 1};
    const uint32_t eb[5] = {1, 2, MOONLAB_MWPM_BOUNDARY,
                            MOONLAB_MWPM_BOUNDARY,
                            MOONLAB_MWPM_BOUNDARY};
    const double ew[5] = {1.0, 10.0, 5.0, 2.0, 20.0};
    const uint64_t eo[5] = {0, 1, 0, 0, 0};
    const double ep[5] = {0.1, 0.1, 0.1, 0.1, 0.1};
    const uint32_t ca[1] = {0};
    const uint32_t cb[1] = {1};
    const double cq[1] = {0.05};
    moonlab_mwpm_decoder_t* d = moonlab_mwpm_decoder_new_sparse_correlated(
        3, 1, ea, eb, ew, eo, 5, ep, ca, cb, cq, 1);
    CHECK(d, "sparse correlated plain construction");
    CHECK(moonlab_mwpm_decoder_set_weight_mode(d,
                                                MOONLAB_MWPM_MODE_PLAIN) == 0,
          "sparse correlated plain mode");

    enum { SHOTS = 8 };
    uint8_t det[3 * SHOTS];
    uint8_t out1[SHOTS], outn[SHOTS], out2[SHOTS];
    double weight1[SHOTS], weightn[SHOTS], weight2[SHOTS];
    memset(det, 1, sizeof(det));
    memset(out1, 0, sizeof(out1));
    memset(outn, 0, sizeof(outn));
    memset(out2, 0, sizeof(out2));
    CHECK(moonlab_mwpm_decode_batch_weights(d, det, SHOTS, 1, out1, weight1) ==
              SHOTS,
          "sparse correlated plain single-thread batch");
    CHECK(out1[0] == 1 && fabs(weight1[0] - 12.0) < 1e-12,
          "sparse correlated overlay did not reroute interior and boundary");
    CHECK(moonlab_mwpm_decode_batch_weights(d, det, SHOTS, 0, outn, weightn) ==
              SHOTS,
          "sparse correlated plain all-core batch");
    CHECK(moonlab_mwpm_decode_batch_weights(d, det, SHOTS, 1, out2, weight2) ==
              SHOTS,
          "sparse correlated plain reuse batch");
    for (size_t shot = 0; shot < SHOTS; shot++) {
        CHECK(out1[shot] == outn[shot] && out1[shot] == out2[shot],
              "sparse correlated batch observable is not deterministic");
        CHECK(weight1[shot] == weightn[shot] && weight1[shot] == weight2[shot],
              "sparse correlated batch static cost is not deterministic");
    }
    moonlab_mwpm_decoder_free(d);
    return 0;
}

static int test_sparse_correlated_apsp_cap_fails(void) {
    const size_t nd = MWPM_ACCURACY_APSP_MAX + 1;
    uint32_t* ea = (uint32_t*)malloc(nd * sizeof(uint32_t));
    uint32_t* eb = (uint32_t*)malloc(nd * sizeof(uint32_t));
    double* ew = (double*)malloc(nd * sizeof(double));
    uint64_t* eo = (uint64_t*)calloc(nd, sizeof(uint64_t));
    double* ep = (double*)malloc(nd * sizeof(double));
    uint8_t* det = (uint8_t*)calloc(nd, sizeof(uint8_t));
    const uint32_t ca[1] = {0};
    const uint32_t cb[1] = {1};
    const double cq[1] = {0.05};
    CHECK(ea && eb && ew && eo && ep && det, "APSP-cap test allocation");
    for (size_t i = 0; i < nd; i++) {
        ea[i] = (uint32_t)i;
        eb[i] = MOONLAB_MWPM_BOUNDARY;
        ew[i] = 1.0;
        ep[i] = 0.1;
    }
    det[0] = 1;
    moonlab_mwpm_decoder_t* d = moonlab_mwpm_decoder_new_sparse_correlated(
        nd, 1, ea, eb, ew, eo, nd, ep, ca, cb, cq, 1);
    CHECK(d, "APSP-cap sparse correlated construction");
    CHECK(moonlab_mwpm_decoder_set_weight_mode(d,
                                                MOONLAB_MWPM_MODE_PLAIN) == 0,
          "APSP-cap plain mode");
    uint8_t out = 0;
    CHECK(moonlab_mwpm_decode_batch(d, det, 1, 1, &out) < 0,
          "APSP-cap sparse correlated decode silently fell back");
    moonlab_mwpm_decoder_free(d);
    free(ea); free(eb); free(ew); free(eo); free(ep); free(det);
    return 0;
}

/* The instance that rules out every static growth-stopping rule.
 *
 * Four defects whose metric is
 *
 *     d(A,C)= 5   d(B,C)=15   d(C,D)=20
 *     d(A,B)=20   d(A,D)=25   d(B,D)=34
 *
 * (a real metric: every triangle inequality holds, two of them tightly).
 * The unique optimum is (A,C) + (B,D) = 39, beating (A,B)+(C,D) = 40 and
 * (A,D)+(B,C) = 40.
 *
 * Now grow a region around each defect at a common rate and stop each one
 * when it first collides.  A and C meet at radius 2.5 and stop; B grows to
 * 12.5 before reaching C's stopped region; D grows to 17.5 before reaching
 * it.  A pair (i,j) is discovered only where r_i + r_j >= d(i,j), so the
 * discovered set is exactly the three pairs through C: (A,B) needs 20
 * against 15, (A,D) needs 25 against 20, and the optimum's own second pair
 * (B,D) needs 34 against 30.  The discovered graph is a star and admits no
 * perfect matching at all.
 *
 * The lesson is that a region which has collided is NOT finished: if its
 * partner is taken by a better match it has to resume growing, which is
 * what an alternating tree encodes and what no radius rule can imitate.
 * Any future growth-driven discovery must keep this instance exact, so it
 * is pinned here against both cores.
 */
static int test_collision_stopping_counterexample(void) {
    /* star through C, plus the direct B-D edge that a first-collision rule
     * never reaches; distant boundary so nothing is sent there */
    enum { NE = 8 };
    const uint32_t ea[NE] = {0, 1, 2, 1, 0, 1, 2, 3};
    const uint32_t eb[NE] = {2, 2, 3, 3,
                             MOONLAB_MWPM_BOUNDARY, MOONLAB_MWPM_BOUNDARY,
                             MOONLAB_MWPM_BOUNDARY, MOONLAB_MWPM_BOUNDARY};
    const double   ew[NE] = {5.0, 15.0, 20.0, 34.0,
                             1000.0, 1000.0, 1000.0, 1000.0};
    /* the two edges of the optimal pairing carry the only observables, so a
     * decoder that takes either 40-weight alternative reports 1, not 3 */
    const uint64_t eo[NE] = {1, 0, 0, 2, 0, 0, 0, 0};

    uint8_t det[4] = {1, 1, 1, 1};      /* one shot, every defect lit */
    for (int core = 0; core < 2; core++) {
        moonlab_mwpm_decoder_t* d = core
            ? moonlab_mwpm_decoder_new_sparse(4, 2, ea, eb, ew, eo, NE)
            : moonlab_mwpm_decoder_new(4, 2, ea, eb, ew, eo, NE);
        CHECK(d, "decoder construction");
        CHECK(moonlab_mwpm_decoder_set_weight_mode(
                  d, MOONLAB_MWPM_MODE_PLAIN) == 0, "set plain mode");
        uint8_t out[2] = {9, 9};
        double w = 0.0;
        long rc = moonlab_mwpm_decode_batch_weights(d, det, 1, 1, out, &w);
        moonlab_mwpm_decoder_free(d);
        CHECK(rc == 1, "decode return");
        if (fabs(w - 39.0) > 1e-9) {
            fprintf(stderr,
                    "FAIL %s core: matching weight %.6f, expected 39 -- the "
                    "(B,D) pairing was not discovered, which is what a "
                    "first-collision stopping rule does\n",
                    core ? "sparse" : "dense", w);
            return 1;
        }
        CHECK(out[0] == 1 && out[1] == 1,
              "expected the (A,C) and (B,D) observables");
    }

    /* Before checkpoint P0.3 swaps the wrapper, drive the staged region
     * builder directly through the same matcher.  This is the contested
     * partner case that requires the dual-driven second growth round. */
    moonlab_dem_graph g;
    CHECK(moonlab_dem_graph_build(&g, 4, 2, ea, eb, ew, eo, NE,
                                  NULL, NULL, NULL, NULL, 0) == 0,
          "counterexample graph construction");
    moonlab_dem_local l;
    CHECK(moonlab_dem_local_init(&l, &g) == 0,
          "counterexample region scratch");
    const uint32_t defs[4] = {0, 1, 2, 3};
    moonlab_dem_router router;
    CHECK(moonlab_dem_router_init(&router, &g) == 0,
          "counterexample router scratch");
    /* Force a deliberately small first horizon so this fixture tests the
     * resume/doubling path independently of the production r0 experiment. */
    router.edge_quantum = 2.5;
    CHECK(moonlab_dem_router_build(&g, &router, defs, 4,
                                   l.static_bd, l.static_bo,
                                   l.static_blm, 0) == 0,
          "counterexample router build");
    CHECK(fabs(router.dist_to[1 * 4 + 3] - 34.0) < 1e-9,
          "router missed the resumed (B,D) pairing");
    CHECK(router.level[1] > 0 || router.level[3] > 0,
          "counterexample did not exercise adaptive escalation");
    moonlab_dem_router_free(&router);
    moonlab_sb_graph sb_graph;
    CHECK(moonlab_sb_graph_init(&sb_graph, &g) == 0,
          "counterexample sparse-blossom graph");
    moonlab_sb_engine* sb = moonlab_sb_engine_new(&sb_graph);
    CHECK(sb, "counterexample sparse-blossom engine");
    uint64_t sb_obs = 0;
    double sb_weight = 0;
    CHECK(moonlab_sb_decode(sb, defs, 4, &sb_obs, &sb_weight) == 0,
          "counterexample sparse-blossom decode");
    CHECK(fabs(sb_weight - 39.0) <= 4.0 / MOONLAB_MWPM_SCALE,
          "sparse blossom missed the resumed (B,D) pairing");
    CHECK(sb_obs == 3, "sparse-blossom counterexample observables");
    moonlab_sb_engine_free(sb);
    moonlab_sb_graph_free(&sb_graph);
    CHECK(moonlab_dem_local_build_regions(&g, &l, defs, 4, 0) == 0,
          "counterexample region build");
    moonlab_dem_dctx c = {l.dist_to, l.obs_to, l.lm_to,
                          l.bd, l.bo, l.blm, l.stride};
    uint32_t ids[4] = {0, 1, 2, 3}, parent[4], member[4], rows[4];
    uint32_t pairs[8];
    uint8_t drop[16];
    mwpm_blossom bl;
    memset(&bl, 0, sizeof(bl));
    size_t np = 0; uint64_t obs = 0;
    CHECK(mwpm_match(&bl, &c, 0, ids, 4, parent, member, rows,
                     drop, 4, pairs, &np, &obs) == 0,
          "counterexample region matching");
    double rw = 0.0;
    for (size_t i = 0; i < np; i++) {
        const uint32_t a = pairs[2 * i], b = pairs[2 * i + 1];
        rw += b == UINT32_MAX ? l.bd[a] : l.dist_to[(size_t)a * 4 + b];
    }
    CHECK(fabs(rw - 39.0) < 1e-9,
          "dual region growth missed the resumed (B,D) pairing");
    CHECK(obs == 3, "region counterexample observables");
    mb_free(&bl);
    moonlab_dem_local_free(&l);
    moonlab_dem_graph_free(&g);
    return 0;
}

/* A long two-defect component is deliberately outside several initial
 * horizons.  The only exact answer is still local, but the closure
 * certificate must double three times before it is allowed to see it. */
static int test_router_multi_doubling_closure(void) {
    enum { ND = 41, NE = 42 };
    uint32_t ea[NE], eb[NE];
    double ew[NE];
    uint64_t eo[NE];
    size_t ne = 0;
    for (uint32_t i = 0; i + 1 < ND; i++) {
        ea[ne] = i; eb[ne] = i + 1; ew[ne] = 1.0; eo[ne] = 0; ne++;
    }
    ea[ne] = 0; eb[ne] = MOONLAB_MWPM_BOUNDARY;
    ew[ne] = 100.0; eo[ne] = 1; ne++;
    ea[ne] = ND - 1; eb[ne] = MOONLAB_MWPM_BOUNDARY;
    ew[ne] = 100.0; eo[ne] = 2; ne++;

    moonlab_dem_graph g;
    CHECK(moonlab_dem_graph_build(&g, ND, 2, ea, eb, ew, eo, ne,
                                  NULL, NULL, NULL, NULL, 0) == 0,
          "multi-doubling graph construction");
    moonlab_dem_local boundary;
    CHECK(moonlab_dem_local_init(&boundary, &g) == 0,
          "multi-doubling boundary precompute");
    moonlab_dem_router router;
    CHECK(moonlab_dem_router_init(&router, &g) == 0,
          "multi-doubling router scratch");
    const uint32_t defs[2] = {0, ND - 1};
    CHECK(moonlab_dem_router_build(&g, &router, defs, 2,
                                   boundary.static_bd, boundary.static_bo,
                                   boundary.static_blm, 0) == 0,
          "multi-doubling router build");
    CHECK(fabs(router.dist_to[1] - 40.0) < 1e-9,
          "multi-doubling router distance");
    CHECK(router.level[0] >= 3 && router.level[1] >= 3,
          "closure did not require the expected several doublings");
    moonlab_sb_graph sb_graph;
    CHECK(moonlab_sb_graph_init(&sb_graph, &g) == 0,
          "multi-doubling sparse-blossom graph");
    moonlab_sb_engine* sb = moonlab_sb_engine_new(&sb_graph);
    CHECK(sb, "multi-doubling sparse-blossom engine");
    uint64_t sb_obs = 99;
    double sb_weight = 0;
    CHECK(moonlab_sb_decode(sb, defs, 2, &sb_obs, &sb_weight) == 0,
          "multi-doubling sparse-blossom decode");
    CHECK(fabs(sb_weight - 40.0) <= 2.0 / MOONLAB_MWPM_SCALE,
          "multi-doubling sparse-blossom weight");
    CHECK(sb_obs == 0, "multi-doubling sparse-blossom observables");
    moonlab_sb_engine_free(sb);
    moonlab_sb_graph_free(&sb_graph);
    moonlab_dem_router_free(&router);
    moonlab_dem_local_free(&boundary);
    moonlab_dem_graph_free(&g);
    return 0;
}

/* Threaded decoding must agree with single-threaded decoding shot for shot. */
static int test_threading_is_deterministic(void) {
    enum { ND = 8, NE = 15, SHOTS = 512 };
    uint32_t ea[NE], eb[NE];
    double ew[NE];
    uint64_t eo[NE];
    size_t ne = 0;
    for (uint32_t i = 0; i + 1 < ND; i++) {
        ea[ne] = i; eb[ne] = i + 1; ew[ne] = 1.0 + 0.1 * (double)i;
        eo[ne] = (i % 3) ? 0u : 1u; ne++;
    }
    for (uint32_t i = 0; i < ND; i++) {
        ea[ne] = i; eb[ne] = MOONLAB_MWPM_BOUNDARY;
        ew[ne] = 2.0 + 0.05 * (double)i; eo[ne] = (i < ND / 2) ? 1u : 0u; ne++;
    }
    moonlab_mwpm_decoder_t* dense =
        moonlab_mwpm_decoder_new(ND, 1, ea, eb, ew, eo, ne);
    moonlab_mwpm_decoder_t* sparse =
        moonlab_mwpm_decoder_new_sparse(ND, 1, ea, eb, ew, eo, ne);
    CHECK(dense && sparse, "decoder construction");
    CHECK(moonlab_mwpm_decoder_set_weight_mode(dense,
                                                MOONLAB_MWPM_MODE_PLAIN) == 0,
          "dense plain mode");
    CHECK(moonlab_mwpm_decoder_set_weight_mode(sparse,
                                                MOONLAB_MWPM_MODE_PLAIN) == 0,
          "sparse plain mode");
    static uint8_t det[ND * SHOTS];
    rng_state = 0x1234567890ABCDEFull;
    for (size_t i = 0; i < ND * SHOTS; i++) det[i] = (uint8_t)(rng_next() & 1u);
    static uint8_t od[SHOTS], os1[SHOTS], osn[SHOTS];
    static double wd[SHOTS], ws1[SHOTS], wsn[SHOTS];
    CHECK(moonlab_mwpm_decode_batch_weights(dense, det, SHOTS, 1, od, wd) ==
              SHOTS,
          "dense single-thread decode");
    CHECK(moonlab_mwpm_decode_batch_weights(sparse, det, SHOTS, 1, os1, ws1) ==
              SHOTS,
          "sparse single-thread decode");
    CHECK(moonlab_mwpm_decode_batch_weights(sparse, det, SHOTS, 0, osn, wsn) ==
              SHOTS,
          "sparse multi-thread decode");
    for (size_t shot = 0; shot < SHOTS; shot++) {
        CHECK(os1[shot] == osn[shot],
              "sparse threaded observables disagree with single-thread");
        CHECK(ws1[shot] == wsn[shot],
              "sparse threaded weights disagree with single-thread");
        CHECK(fabs(wd[shot] - ws1[shot]) <= 2.0 / MOONLAB_MWPM_SCALE,
              "sparse batch weight disagrees with dense oracle");
    }
    moonlab_mwpm_decoder_free(sparse);
    moonlab_mwpm_decoder_free(dense);
    return 0;
}

/* Invalid inputs must be refused, not crashed on. */
static int test_rejects_bad_input(void) {
    const uint32_t ea[1] = {0};
    const uint32_t eb[1] = {MOONLAB_MWPM_BOUNDARY};
    const double   ew[1] = {1.0};
    const uint64_t eo[1] = {1};
    CHECK(!moonlab_mwpm_decoder_new(0, 1, ea, eb, ew, eo, 1), "zero detectors");
    CHECK(!moonlab_mwpm_decoder_new(1, 1, ea, eb, ew, eo, 0), "zero edges");
    CHECK(!moonlab_mwpm_decoder_new(1, 65, ea, eb, ew, eo, 1), "65 observables");
    CHECK(!moonlab_mwpm_decoder_new(1, 1, NULL, eb, ew, eo, 1), "null edge_a");
    CHECK(moonlab_mwpm_decoder_weight_mode(NULL) == -1, "mode of NULL");
    CHECK(moonlab_mwpm_decoder_num_edges(NULL) == 0, "edges of NULL");
    moonlab_mwpm_decoder_free(NULL);
    moonlab_mwpm_decoder_t* d =
        moonlab_mwpm_decoder_new(1, 1, ea, eb, ew, eo, 1);
    CHECK(d, "decoder construction");
    CHECK(moonlab_mwpm_decoder_set_weight_mode(d, 42) == -1, "unknown mode");
    uint8_t det = 1, out = 0;
    CHECK(moonlab_mwpm_decode_batch(d, &det, 0, 1, &out) < 0, "zero shots");
    CHECK(moonlab_mwpm_decode_batch(d, NULL, 1, 1, &out) < 0, "null detectors");
    moonlab_mwpm_decoder_free(d);
    return 0;
}

int main(void) {
    struct { const char* name; int (*fn)(void); } tests[] = {
        {"brute_force_agreement",        test_brute_force_agreement},
        {"wide_weight_range",            test_wide_weight_range},
        {"repetition_chain",             test_repetition_chain},
        {"odd_defect_count",             test_odd_defect_count},
        {"single_edge_and_empty",        test_single_edge_and_empty},
        {"sparse_blossom_graph_compilation",
                                         test_sparse_blossom_graph_compilation},
        {"sparse_blossom_flooder_tracker",
                                         test_sparse_blossom_flooder_tracker},
        {"sparse_blossom_path_extraction",
                                         test_sparse_blossom_path_extraction},
        {"sparse_blossom_weight_overlay",
                                         test_sparse_blossom_weight_overlay},
        {"sparse_blossom_overlay_quantization",
                                         test_sparse_blossom_overlay_quantization},
        {"degeneracy_prefers_multiplicity",
                                         test_degeneracy_prefers_multiplicity},
        {"region_events_without_blossom",
                                         test_region_events_without_blossom},
        {"region_alternating_tree_events",
                                         test_region_alternating_tree_events},
        {"correlated_construction",      test_correlated_construction},
        {"sparse_correlated_plain_overlay",
                                         test_sparse_correlated_plain_overlay},
        {"sparse_correlated_apsp_cap_fails",
                                         test_sparse_correlated_apsp_cap_fails},
        {"collision_stopping_counterexample",
                                         test_collision_stopping_counterexample},
        {"router_multi_doubling_closure",
                                         test_router_multi_doubling_closure},
        {"threading_is_deterministic",   test_threading_is_deterministic},
        {"rejects_bad_input",            test_rejects_bad_input},
    };
    int failed = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        int rc = tests[i].fn();
        printf("%-34s %s\n", tests[i].name, rc ? "FAIL" : "ok");
        failed |= rc;
    }
    if (failed) {
        printf("test_mwpm_decoder: FAILED\n");
        return 1;
    }
    printf("test_mwpm_decoder: all tests passed\n");
    return 0;
}
