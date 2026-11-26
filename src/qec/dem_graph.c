/**
 * @file dem_graph.c
 * @brief Detector-error-model graph shared by the QEC decoders.
 *
 * Construction, all-pairs shortest paths with observable masks and path
 * multiplicities, and the correlated second pass's boosted-distance
 * machinery.  Extracted from uf_decoder.c so the exact-MWPM decoder consumes
 * the same tables rather than a second copy of them.
 */
#include "dem_graph.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if MOONLAB_BOOST_NEON_AVAILABLE
#include <arm_neon.h>
#endif

/* Only called when moonlab_dem_boost::trace is non-NULL.  Keeping all clock
 * reads behind that opt-in sink leaves the normal decoder path unchanged. */
static uint64_t boost_trace_lap(struct timespec* mark) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    const uint64_t ns = (uint64_t)(now.tv_sec - mark->tv_sec) *
                        UINT64_C(1000000000) +
                        (uint64_t)(now.tv_nsec - mark->tv_nsec);
    *mark = now;
    return ns;
}

/* ------------------------------------------------------------------ */
/*  Construction                                                       */
/* ------------------------------------------------------------------ */
double moonlab_dem_cond_weight(double p_trig, double p_par, double q) {
    if (q > p_trig) q = p_trig;      /* a joint source is one of the sources */
    if (q > p_par) q = p_par;
    if (q > 0.499999) q = 0.499999;
    double qt = (p_trig - q) / (1.0 - 2.0 * q);
    double qp = (p_par - q) / (1.0 - 2.0 * q);
    if (qt < 0.0) qt = 0.0;
    if (qp < 0.0) qp = 0.0;
    double num = q * (1.0 - qt);
    double den = num + qt * (1.0 - q);
    double r = (den > 0.0) ? num / den : 1.0;
    double pc = r * (1.0 - qp) + (1.0 - r) * qp;
    if (pc < 1e-15) pc = 1e-15;
    if (pc > 1.0 - 1e-9) pc = 1.0 - 1e-9;
    double w = log((1.0 - pc) / pc);
    if (w < 1e-6) w = 1e-6;
    return w;
}

void moonlab_dem_graph_free(moonlab_dem_graph* g) {
    if (!g) return;
    free(g->ea); free(g->eb); free(g->ewt); free(g->eobs);
    free(g->adj_off); free(g->adj_edge);
    free(g->dist_to); free(g->obs_to); free(g->lm_to);
    free(g->bdist); free(g->bobs); free(g->lm_b);
    free(g->pred); free(g->bpred);
    free(g->corr_off); free(g->corr_dst); free(g->corr_w);
    memset(g, 0, sizeof(*g));
}

int moonlab_dem_graph_build(moonlab_dem_graph* g,
                            size_t num_detectors, size_t num_observables,
                            const uint32_t* edge_a, const uint32_t* edge_b,
                            const double* edge_weight, const uint64_t* edge_obs,
                            size_t num_edges,
                            const double* edge_prob,
                            const uint32_t* corr_a, const uint32_t* corr_b,
                            const double* corr_joint_p, size_t num_corr) {
    if (!g) return -1;
    memset(g, 0, sizeof(*g));
    if (num_detectors == 0 || num_edges == 0 || !edge_a || !edge_b || !edge_obs)
        return -1;
    if (num_observables > 64) return -1;
    if (num_corr > 0 && (!edge_prob || !corr_a || !corr_b || !corr_joint_p))
        return -1;

    /* Every boundary edge gets its OWN virtual boundary node.  Sharing one
     * node makes the boundary a hub: two clusters on opposite sides of the
     * code that each reach it become a single cluster, and a correction is
     * then free to route a defect across the whole patch through that hub.
     * The damage grows with code size, which shows up as a logical error
     * rate that rises with distance instead of falling. */
    size_t nb = 0;
    for (size_t e = 0; e < num_edges; e++)
        if (edge_a[e] == MOONLAB_DEM_BOUNDARY || edge_b[e] == MOONLAB_DEM_BOUNDARY)
            nb++;
    g->ndet  = num_detectors;
    g->nnode = num_detectors + (nb ? nb : 1);
    g->nobs  = num_observables;
    g->nedge = num_edges;
    g->ea   = (uint32_t*)malloc(num_edges * sizeof(uint32_t));
    g->eb   = (uint32_t*)malloc(num_edges * sizeof(uint32_t));
    g->ewt  = (double*)malloc(num_edges * sizeof(double));
    g->eobs = (uint64_t*)malloc(num_edges * sizeof(uint64_t));
    g->adj_off  = (size_t*)calloc(g->nnode + 1, sizeof(size_t));
    g->adj_edge = (uint32_t*)malloc(2 * num_edges * sizeof(uint32_t));
    if (!g->ea || !g->eb || !g->ewt || !g->eobs || !g->adj_off || !g->adj_edge)
        return -1;

    size_t next_bnode = num_detectors;
    for (size_t e = 0; e < num_edges; e++) {
        uint32_t a = edge_a[e];
        uint32_t b = edge_b[e];
        if (a == MOONLAB_DEM_BOUNDARY) a = (uint32_t)next_bnode++;
        if (b == MOONLAB_DEM_BOUNDARY) b = (uint32_t)next_bnode++;
        if (a >= g->nnode || b >= g->nnode) return -1;
        g->ea[e] = a;
        g->eb[e] = b;
        g->eobs[e] = edge_obs[e];
        /* Shortest paths use the real weight; a non-positive or missing
         * weight falls back to unit so the graph stays connected. */
        g->ewt[e] = (edge_weight && edge_weight[e] > 0.0) ? edge_weight[e] : 1.0;
        g->adj_off[a + 1]++;
        g->adj_off[b + 1]++;
    }
    for (size_t v = 0; v < g->nnode; v++) g->adj_off[v + 1] += g->adj_off[v];
    size_t* cur = (size_t*)malloc(g->nnode * sizeof(size_t));
    if (!cur) return -1;
    memcpy(cur, g->adj_off, g->nnode * sizeof(size_t));
    for (size_t e = 0; e < num_edges; e++) {
        g->adj_edge[cur[g->ea[e]]++] = (uint32_t)e;
        g->adj_edge[cur[g->eb[e]]++] = (uint32_t)e;
    }
    free(cur);

    /* Correlation links: the directed CSR of (trigger -> partner,
     * conditional weight). */
    if (num_corr > 0) {
        for (size_t l = 0; l < num_corr; l++) {
            if (corr_a[l] >= num_edges || corr_b[l] >= num_edges ||
                corr_a[l] == corr_b[l] ||
                !(corr_joint_p[l] > 0.0) || corr_joint_p[l] >= 0.5)
                return -1;
        }
        for (size_t e = 0; e < num_edges; e++) {
            if (!(edge_prob[e] > 0.0) || edge_prob[e] >= 1.0) return -1;
        }
        g->corr_off = (size_t*)calloc(num_edges + 1, sizeof(size_t));
        g->corr_dst = (uint32_t*)malloc(2 * num_corr * sizeof(uint32_t));
        g->corr_w   = (double*)malloc(2 * num_corr * sizeof(double));
        size_t* ccur = (size_t*)malloc(num_edges * sizeof(size_t));
        if (!g->corr_off || !g->corr_dst || !g->corr_w || !ccur) {
            free(ccur); return -1;
        }
        for (size_t l = 0; l < num_corr; l++) {
            g->corr_off[corr_a[l] + 1]++;
            g->corr_off[corr_b[l] + 1]++;
        }
        for (size_t e = 0; e < num_edges; e++)
            g->corr_off[e + 1] += g->corr_off[e];
        memcpy(ccur, g->corr_off, num_edges * sizeof(size_t));
        for (size_t l = 0; l < num_corr; l++) {
            uint32_t u = corr_a[l], v = corr_b[l];
            double q = corr_joint_p[l];
            size_t su = ccur[u]++;
            g->corr_dst[su] = v;
            g->corr_w[su] = moonlab_dem_cond_weight(edge_prob[u], edge_prob[v], q);
            size_t sv = ccur[v]++;
            g->corr_dst[sv] = u;
            g->corr_w[sv] = moonlab_dem_cond_weight(edge_prob[v], edge_prob[u], q);
        }
        free(ccur);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/*  All-pairs shortest paths (Dijkstra, binary heap)                   */
/* ------------------------------------------------------------------ */
typedef struct { double key; uint32_t node; } dem_heap_item;

static void dem_heap_push(dem_heap_item* h, size_t* n, double key, uint32_t node) {
    size_t i = (*n)++;
    h[i].key = key; h[i].node = node;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (h[p].key <= h[i].key) break;
        dem_heap_item t = h[p]; h[p] = h[i]; h[i] = t; i = p;
    }
}

static dem_heap_item dem_heap_pop(dem_heap_item* h, size_t* n) {
    dem_heap_item top = h[0];
    h[0] = h[--(*n)];
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < *n && h[l].key < h[m].key) m = l;
        if (r < *n && h[r].key < h[m].key) m = r;
        if (m == i) break;
        dem_heap_item t = h[m]; h[m] = h[i]; h[i] = t; i = m;
    }
    return top;
}

/* ln(e^a + e^b) without overflow. */
static inline double dem_logaddexp(double a, double b) {
    double hi = a > b ? a : b, lo = a > b ? b : a;
    return hi + log1p(exp(lo - hi));
}

/* Dijkstra from `src` (a single node, or every boundary node at distance 0
 * when src == UINT32_MAX), writing the shortest distance, the XOR of edge
 * observables along one shortest path, and the LOG MULTIPLICITY of
 * minimum-weight paths into dist[] / obsm[] / lmult[] for the detector nodes.
 * Multiplicity accumulates on ties relaxed from finalised nodes; ties
 * discovered after a node is finalised are dropped, which undercounts
 * slightly but never corrupts distances.
 *
 * When `pred` is non-NULL it receives, for every node, the edge into it on
 * the SAME shortest path whose observables were stored -- pred is updated
 * exactly when the stored obs is, so walking pred from a target back to the
 * source reproduces the path the matcher's obs mask came from.  The
 * correlated pass needs this to know which edges a pairing used. */
static void dem_dijkstra(const moonlab_dem_graph* g, uint32_t src,
                         double* dist, uint64_t* obsm, double* lmult,
                         double* dscratch, uint64_t* oscratch, double* lscratch,
                         uint8_t* done, dem_heap_item* heap, uint32_t* pred) {
    const size_t nn = g->nnode;
    for (size_t v = 0; v < nn; v++) {
        dscratch[v] = 1e300; oscratch[v] = 0; lscratch[v] = 0.0; done[v] = 0;
    }
    if (pred)
        for (size_t v = 0; v < nn; v++) pred[v] = UINT32_MAX;
    size_t hn = 0;
    if (src == UINT32_MAX) {
        for (size_t v = g->ndet; v < nn; v++) {
            dscratch[v] = 0.0; dem_heap_push(heap, &hn, 0.0, (uint32_t)v);
        }
    } else {
        dscratch[src] = 0.0; dem_heap_push(heap, &hn, 0.0, src);
    }
    while (hn > 0) {
        dem_heap_item it = dem_heap_pop(heap, &hn);
        uint32_t u = it.node;
        if (done[u]) continue;
        done[u] = 1;
        for (size_t k = g->adj_off[u]; k < g->adj_off[u + 1]; k++) {
            uint32_t e = g->adj_edge[k];
            uint32_t w = (g->ea[e] == u) ? g->eb[e] : g->ea[e];
            double nd = dscratch[u] + g->ewt[e];
            double eps = 1e-9 * (1.0 + nd);
            if (nd < dscratch[w] - eps) {
                dscratch[w] = nd;
                oscratch[w] = oscratch[u] ^ g->eobs[e];
                lscratch[w] = lscratch[u];
                if (pred) pred[w] = e;
                dem_heap_push(heap, &hn, nd, w);
            } else if (!done[w] && nd <= dscratch[w] + eps) {
                /* another minimum-weight route into w */
                lscratch[w] = dem_logaddexp(lscratch[w], lscratch[u]);
            }
        }
    }
    for (size_t j = 0; j < g->ndet; j++) {
        dist[j] = dscratch[j]; obsm[j] = oscratch[j]; lmult[j] = lscratch[j];
    }
}

int moonlab_dem_graph_build_apsp(moonlab_dem_graph* g, int want_pred,
                                 size_t max_detectors) {
    const size_t nd = g->ndet;
    if (nd == 0 || nd > max_detectors) return 0;      /* dense table cap */
    g->dist_to = (double*)malloc(nd * nd * sizeof(double));
    g->obs_to  = (uint64_t*)malloc(nd * nd * sizeof(uint64_t));
    g->bdist   = (double*)malloc(nd * sizeof(double));
    g->bobs    = (uint64_t*)malloc(nd * sizeof(uint64_t));
    g->lm_to   = (double*)malloc(nd * nd * sizeof(double));
    g->lm_b    = (double*)malloc(nd * sizeof(double));
    double*   ds = (double*)malloc(g->nnode * sizeof(double));
    uint64_t* os = (uint64_t*)malloc(g->nnode * sizeof(uint64_t));
    double*   ls = (double*)malloc(g->nnode * sizeof(double));
    uint8_t*  dn = (uint8_t*)malloc(g->nnode);
    dem_heap_item* hp = (dem_heap_item*)malloc(
        (2 * g->nedge + g->nnode) * sizeof(dem_heap_item));
    if (!g->dist_to || !g->obs_to || !g->bdist || !g->bobs || !g->lm_to ||
        !g->lm_b || !ds || !os || !ls || !dn || !hp) {
        free(g->dist_to); free(g->obs_to); free(g->bdist); free(g->bobs);
        free(g->lm_to); free(g->lm_b);
        g->dist_to = NULL; g->obs_to = NULL; g->bdist = NULL; g->bobs = NULL;
        g->lm_to = NULL; g->lm_b = NULL;
        free(ds); free(os); free(ls); free(dn); free(hp);
        return 0;
    }
    /* The correlated pass needs the predecessor traces; without them the
     * decoder degrades to plain single-pass behaviour. */
    if (want_pred) {
        g->pred  = (uint32_t*)malloc(nd * g->nnode * sizeof(uint32_t));
        g->bpred = (uint32_t*)malloc(g->nnode * sizeof(uint32_t));
        if (!g->pred || !g->bpred) {
            free(g->pred); free(g->bpred);
            g->pred = NULL; g->bpred = NULL;
        }
    }
    for (size_t i = 0; i < nd; i++)
        dem_dijkstra(g, (uint32_t)i, g->dist_to + i * nd, g->obs_to + i * nd,
                     g->lm_to + i * nd, ds, os, ls, dn, hp,
                     g->pred ? g->pred + i * g->nnode : NULL);
    dem_dijkstra(g, UINT32_MAX, g->bdist, g->bobs, g->lm_b, ds, os, ls, dn, hp,
                 g->bpred);
    free(ds); free(os); free(ls); free(dn); free(hp);
    g->have_apsp = 1;
    return 1;
}

/* ------------------------------------------------------------------ */
/*  Correlated second pass: boosted distances                          */
/* ------------------------------------------------------------------ */
void moonlab_dem_boost_free(moonlab_dem_boost* b) {
    if (!b) return;
    free(b->ulist); free(b->estamp); free(b->ostamp); free(b->oval);
    free(b->olist); free(b->klist); free(b->ov_sa); free(b->ov_sb);
    free(b->tnod); free(b->ddist); free(b->dobsm); free(b->dlm);
    free(b->md); free(b->mo); free(b->mlm);
    free(b->mbd); free(b->mbo); free(b->mblm);
    free(b->dbd); free(b->dbo); free(b->dblm);
    free(b->wdist); free(b->wobs); free(b->wlm);
    memset(b, 0, sizeof(*b));
}

int moonlab_dem_boost_init(moonlab_dem_boost* b, const moonlab_dem_graph* g,
                           size_t maxt) {
    memset(b, 0, sizeof(*b));
    const size_t ne = g->nedge ? g->nedge : 1;
    const size_t T  = maxt ? maxt : 1;
    b->maxt  = T;
    b->nedge = ne;
    b->ulist  = (uint32_t*)malloc(ne * sizeof(uint32_t));
    b->estamp = (uint32_t*)calloc(ne, sizeof(uint32_t));
    b->ostamp = (uint32_t*)calloc(ne, sizeof(uint32_t));
    b->oval   = (double*)malloc(ne * sizeof(double));
    b->olist  = (uint32_t*)malloc(ne * sizeof(uint32_t));
    b->klist  = (uint32_t*)malloc(ne * sizeof(uint32_t));
    b->ov_sa  = (uint32_t*)malloc(ne * sizeof(uint32_t));
    b->ov_sb  = (uint32_t*)malloc(ne * sizeof(uint32_t));
    b->tnod   = (uint32_t*)malloc(T * sizeof(uint32_t));
    b->md     = (double*)malloc(T * T * sizeof(double));
    b->mo     = (uint64_t*)malloc(T * T * sizeof(uint64_t));
    b->mlm    = (double*)malloc(T * T * sizeof(double));
    b->mbd    = (double*)malloc(T * sizeof(double));
    b->mbo    = (uint64_t*)malloc(T * sizeof(uint64_t));
    b->mblm   = (double*)malloc(T * sizeof(double));
    b->ddist  = (double*)malloc(T * T * sizeof(double));
    b->dobsm  = (uint64_t*)malloc(T * T * sizeof(uint64_t));
    b->dlm    = (double*)malloc(T * T * sizeof(double));
    b->dbd    = (double*)malloc(T * sizeof(double));
    b->dbo    = (uint64_t*)malloc(T * sizeof(uint64_t));
    b->dblm   = (double*)malloc(T * sizeof(double));
    b->wdist  = (double*)malloc((T + 1) * sizeof(double));
    b->wobs   = (uint64_t*)malloc((T + 1) * sizeof(uint64_t));
    b->wlm    = (double*)malloc((T + 1) * sizeof(double));
    if (!b->md || !b->mo || !b->mlm || !b->mbd || !b->mbo || !b->mblm ||
        !b->ulist || !b->estamp || !b->ostamp || !b->oval || !b->olist ||
        !b->klist || !b->ov_sa || !b->ov_sb || !b->tnod || !b->ddist || !b->dobsm ||
        !b->dlm || !b->dbd || !b->dbo || !b->dblm ||
        !b->wdist || !b->wobs || !b->wlm) {
        moonlab_dem_boost_free(b);
        return -1;
    }
    return 0;
}

int moonlab_dem_boost_init_overlay(moonlab_dem_boost* b,
                                   const moonlab_dem_graph* g) {
    if (!b || !g) return -1;
    memset(b, 0, sizeof(*b));
    const size_t ne = g->nedge ? g->nedge : 1;
    b->nedge = ne;
    b->ulist = (uint32_t*)malloc(ne * sizeof(uint32_t));
    b->estamp = (uint32_t*)calloc(ne, sizeof(uint32_t));
    b->ostamp = (uint32_t*)calloc(ne, sizeof(uint32_t));
    b->oval = (double*)malloc(ne * sizeof(double));
    b->olist = (uint32_t*)malloc(ne * sizeof(uint32_t));
    b->klist = (uint32_t*)malloc(ne * sizeof(uint32_t));
    if (!b->ulist || !b->estamp || !b->ostamp || !b->oval ||
        !b->olist || !b->klist) {
        moonlab_dem_boost_free(b);
        return -1;
    }
    return 0;
}

void moonlab_dem_boost_begin(moonlab_dem_boost* b) {
    b->stamp++;
    b->nused = 0;
    b->nov_all = 0;
}

void moonlab_dem_boost_mark_pair(const moonlab_dem_graph* g,
                                 moonlab_dem_boost* b,
                                 uint32_t u, uint32_t v) {
    /* This is a defensive backstop for callers outside the MWPM readiness
     * gate.  Without both predecessor tables there is no correlated path to
     * mark, and dereferencing either pointer would be invalid. */
    if (!g || !b || !g->pred || !g->bpred) return;
    const size_t nd = g->ndet;
    const size_t nn = g->nnode;
    if (v == UINT32_MAX) {
        uint32_t x = u; size_t guard = 0;
        while (x < nd && guard++ < nn) {
            uint32_t e = g->bpred[x];
            if (e == UINT32_MAX) break;
            if (b->estamp[e] != b->stamp) {
                b->estamp[e] = b->stamp; b->ulist[b->nused++] = e;
            }
            x = (g->ea[e] == x) ? g->eb[e] : g->ea[e];
        }
    } else {
        const uint32_t* pr = g->pred + (size_t)u * nn;
        uint32_t x = v; size_t guard = 0;
        while (x != u && guard++ < nn) {
            uint32_t e = pr[x];
            if (e == UINT32_MAX) break;
            if (b->estamp[e] != b->stamp) {
                b->estamp[e] = b->stamp; b->ulist[b->nused++] = e;
            }
            x = (g->ea[e] == x) ? g->eb[e] : g->ea[e];
        }
    }
}

size_t moonlab_dem_boost_reweight(const moonlab_dem_graph* g,
                                  moonlab_dem_boost* b) {
    size_t nov = 0;
    for (size_t i = 0; i < b->nused; i++) {
        uint32_t e = b->ulist[i];
        for (size_t k = g->corr_off[e]; k < g->corr_off[e + 1]; k++) {
            uint32_t f = g->corr_dst[k];
            double w = g->corr_w[k];
            if (w >= g->ewt[f]) continue;          /* no gain */
            if (b->ostamp[f] != b->stamp) {
                b->ostamp[f] = b->stamp; b->oval[f] = w; b->olist[nov++] = f;
            } else if (w < b->oval[f]) {
                b->oval[f] = w;                     /* strongest trigger wins */
            }
        }
    }
    b->nov_all = nov;
    return nov;
}

/* This preserves the shortcut's deliberately
 * conservative tolerance and accepts the 1e300 unreachable sentinel without
 * a special case. */
static inline int boost_improves(double cand, double current) {
    return cand < current * (1.0 - 1e-12) - 1e-12;
}

/* Build exact shot-local shortcut tables for the candidate boosts that pass
 * the conservative relevance screen.  boost_improves() supplies the shared
 * strict tolerance used by every relaxation update. */
int moonlab_dem_boost_build(const moonlab_dem_graph* g, moonlab_dem_boost* b,
                            const uint32_t* defs, size_t ndef, uint8_t* flags) {
    const size_t nd = g->ndet;
    const size_t T  = b->maxt;
    size_t nov = b->nov_all;
    moonlab_dem_boost_trace* const trace = b->trace;
    struct timespec mark = {0, 0};
    if (trace) {
        trace->builds++;
        trace->candidates_in += nov;
        clock_gettime(CLOCK_MONOTONIC, &mark);
    }
    if (nov == 0) return 0;

    /* --- which boosts matter, and which defects do they touch? --------- */
    /* A boosted edge changes a matching decision only if it improves some
     * defect-pair or defect-boundary distance.  Test each boosted edge
     * against the static tables -- path i -> endpoint, cross, endpoint -> j
     * (or boundary) -- keeping only the edges that improve something and
     * flagging the defects whose rows they improve.  Most first-pass
     * corrections boost partners whose region holds no defects, so most
     * shots keep nothing and skip the whole second pass; when it does run,
     * only the flagged defects need a mini-graph relaxation, the rest keep
     * their static rows.  An improving pair flags BOTH endpoints (each
     * orientation of the test flags its entry side), so an unflagged defect
     * provably has every pairwise and boundary distance unchanged.
     * Reroutes that need two boosts where neither improves anything alone
     * are the one thing this drops; single-boost reroutes, the entire
     * first-order effect, are kept exactly. */
    if (ndef > T) return 0;
    {
        size_t nkeep = 0;
        for (size_t o = 0; o < nov; o++) {
            uint32_t f = b->olist[o];
            const double w = b->oval[f];
            int keep = 0;
            for (int orient = 0; orient < 2; orient++) {
                uint32_t a = orient ? g->eb[f] : g->ea[f];
                uint32_t bb = orient ? g->ea[f] : g->eb[f];
                if (a >= nd) continue;    /* cannot enter through the boundary */
                const double* rowa = g->dist_to + (size_t)a * nd;
                const double* rowb = (bb < nd) ? g->dist_to + (size_t)bb * nd : NULL;
                for (size_t ii = 0; ii < ndef; ii++) {
                    uint32_t di = defs[ii];
                    double head = rowa[di] + w;
                    if (!rowb) {          /* boosted boundary edge */
                        if (head < g->bdist[di] * (1.0 - 1e-9)) {
                            keep = 1;
                            break;
                        }
                        continue;
                    }
                    /* Triangle prune: d(i,j) <= d(i,b) + d(b,j) and
                     * bdist(i) <= d(i,b) + bdist(b), so improving EITHER
                     * through entry a needs d(i,a) + w < d(i,b).  One load
                     * rejects this defect for this edge orientation. */
                    if (head >= rowb[di]) continue;
                    if (head + g->bdist[bb] < g->bdist[di] * (1.0 - 1e-9)) {
                        keep = 1;
                        break;
                    }
                    const double* rowi = g->dist_to + (size_t)di * nd;
                    for (size_t jj = 0; jj < ndef; jj++) {
                        if (jj == ii) continue;
                        uint32_t dj = defs[jj];
                        if (head + rowb[dj] < rowi[dj] * (1.0 - 1e-9)) {
                            keep = 1;
                            break;
                        }
                    }
                    if (keep) break;
                }
                if (keep) break;
            }
            if (keep) b->klist[nkeep++] = f;
        }
        nov = nkeep;
    }
    if (trace) {
        trace->candidate_screen_ns += boost_trace_lap(&mark);
        trace->candidates_kept += nov;
    }
    if (nov == 0) return 0;
    /* Candidate screening only needs to prove that an edge improves at
    * least one row.  Recomputing every row is a conservative overestimate
     * of the affected set and therefore preserves exactness, while avoiding
     * an O(nov * ndef^2) pass that continued solely to recover precise flags.
     * Correlated surface-code shots already change essentially every row. */
    memset(flags, 1, ndef);

    /* --- mini-graph: shot defects, then boosted interior endpoints ----- */
    size_t nt = ndef;
    for (size_t i = 0; i < ndef; i++) b->tnod[i] = defs[i];
    for (size_t o = 0; o < nov; o++) {
        uint32_t f = b->klist[o];
        uint32_t ends[2]; ends[0] = g->ea[f]; ends[1] = g->eb[f];
        uint32_t slot[2];
        for (int side = 0; side < 2; side++) {
            uint32_t x = ends[side];
            if (x >= nd) { slot[side] = UINT32_MAX; continue; }   /* boundary */
            size_t j = 0;
            while (j < nt && b->tnod[j] != x) j++;
            if (j == nt) {
                if (nt >= T) {
                    if (trace) {
                        trace->mini_graph_ns += boost_trace_lap(&mark);
                        trace->mini_nodes += nt;
                    }
                    return 0;
                }
                b->tnod[nt++] = x;
            }
            slot[side] = (uint32_t)j;
        }
        if (slot[0] == UINT32_MAX && slot[1] == UINT32_MAX) {
            slot[0] = 0;    /* degenerate boundary-boundary edge: inert */
            b->oval[f] = 1e300;
        }
        b->ov_sa[o] = slot[0];
        b->ov_sb[o] = slot[1];
    }
    if (trace) {
        trace->mini_graph_ns += boost_trace_lap(&mark);
        trace->mini_nodes += nt;
    }

    /* --- the static tables, restricted to the mini-graph ---------------- */
    /* Gathered once here so the relaxation below reads contiguous rows.  It
     * touches these for every improving crossing, which at high defect
     * density is over a million reads per shot; through the global rows
     * every one of them is a gather. */
    for (size_t u = 0; u < nt; u++) {
        const uint32_t gu = b->tnod[u];
        const double*   rd = g->dist_to + (size_t)gu * nd;
        const uint64_t* ro = g->obs_to + (size_t)gu * nd;
        const double*   rl = g->lm_to + (size_t)gu * nd;
        double*   mdu = b->md + u * T;
        uint64_t* mou = b->mo + u * T;
        double*   mlu = b->mlm + u * T;
        for (size_t y = 0; y < nt; y++) {
            const uint32_t gy = b->tnod[y];
            mdu[y] = rd[gy]; mou[y] = ro[gy]; mlu[y] = rl[gy];
        }
        b->mbd[u] = g->bdist[gu];
        b->mbo[u] = g->bobs[gu];
        b->mblm[u] = g->lm_b[gu];
    }
    if (trace) trace->static_gather_ns += boost_trace_lap(&mark);

    /* --- exact boosted distances by shortcut relaxation ----------------- */
    /* Any boosted shortest path decomposes at its LAST boosted crossing:
     * prefix (source to the entry endpoint, itself possibly boosted), the
     * boosted edge, then a purely static tail (exit endpoint to target) --
     * virtual boundary nodes have degree 1, so no path passes through the
     * boundary.  Iterating that relaxation to fixpoint over the kept boosted
     * edges therefore reproduces the exact boosted distance for arbitrarily
     * chained crossings, with the chain length bounding the round count.
     * Path log-multiplicity rides along on strict improvements; tie
     * accumulation is not attempted here (the static segments'
     * multiplicities, the dominant term, come from the tables). */
    const size_t bnd = nt;                          /* boundary sink slot */
    for (size_t src = 0; src < ndef; src++) {
        /* Defect slots occupy the first ndef mini-graph slots, so row src of
         * the compacted tables is this defect's row. */
        if (!flags[src]) {
            /* nothing involving this defect improved: its rows ARE the
             * static tables */
            memcpy(b->ddist + src * T, b->md + src * T, ndef * sizeof(double));
            memcpy(b->dobsm + src * T, b->mo + src * T, ndef * sizeof(uint64_t));
            memcpy(b->dlm + src * T, b->mlm + src * T, ndef * sizeof(double));
            b->dbd[src] = b->mbd[src];
            b->dbo[src] = b->mbo[src];
            b->dblm[src] = b->mblm[src];
            continue;
        }
        memcpy(b->wdist, b->md + src * T, nt * sizeof(double));
        memcpy(b->wobs, b->mo + src * T, nt * sizeof(uint64_t));
        memcpy(b->wlm, b->mlm + src * T, nt * sizeof(double));
        b->wdist[bnd] = b->mbd[src];
        b->wobs[bnd] = b->mbo[src];
        b->wlm[bnd] = b->mblm[src];
        /* With positive edge weights a shortest boosted path is simple, so
         * it crosses each of the `nov` kept boosted edges at most once.
         * Gauss--Seidel propagation therefore converges within nov waves;
         * unlike the former fixed cap, this remains exact for long chains. */
        for (size_t round = 0; round < nov; round++) {
            int changed = 0;
            if (trace) trace->relaxation_rounds++;
            for (size_t o = 0; o < nov; o++) {
                const uint32_t f = b->klist[o];
                const double w = b->oval[f];
                for (int orient = 0; orient < 2; orient++) {
                    if (trace) trace->relaxation_edge_attempts++;
                    const uint32_t sl_in  = orient ? b->ov_sb[o] : b->ov_sa[o];
                    const uint32_t sl_out = orient ? b->ov_sa[o] : b->ov_sb[o];
                    if (sl_in == UINT32_MAX) continue;   /* no entry via boundary */
                    const double base = b->wdist[sl_in] + w;
                    if (base >= 1e300) continue;
                    const uint64_t eobs_in = b->wobs[sl_in] ^ g->eobs[f];
                    const double lm_in = b->wlm[sl_in];
                    if (sl_out == UINT32_MAX) {          /* exit straight to bnd */
                        if (boost_improves(base, b->wdist[bnd])) {
                            b->wdist[bnd] = base;
                            b->wobs[bnd] = eobs_in;
                            b->wlm[bnd] = lm_in;
                            changed = 1;
                            if (trace) trace->relaxation_improvements++;
                        }
                        continue;
                    }
                    /* Reaching the exit endpoint through this edge is the
                     * only way the edge can help: every label already
                     * respects the static triangle inequality from that
                     * endpoint, so if entering it this way is no
                     * improvement, base + d(exit, y) cannot beat wdist[y]
                     * for any y either.  At the fixpoint the labels are true
                     * boosted distances, which satisfy that inequality, so
                     * the prune drops only work, never a relaxation. */
                    if (!boost_improves(base, b->wdist[sl_out])) continue;
                    const double*   trd = b->md + (size_t)sl_out * T;
                    const uint64_t* tro = b->mo + (size_t)sl_out * T;
                    const double*   trl = b->mlm + (size_t)sl_out * T;
#if MOONLAB_BOOST_NEON_AVAILABLE
                    size_t y = 0;
                    if (b->kernel_neon) {
                        const float64x2_t vbase = vdupq_n_f64(base);
                        const float64x2_t vmul = vdupq_n_f64(1.0 - 1e-12);
                        const float64x2_t vsub = vdupq_n_f64(1e-12);
                        for (; y + 1 < nt; y += 2) {
                            const float64x2_t old = vld1q_f64(b->wdist + y);
                            const float64x2_t cand = vaddq_f64(
                                vbase, vld1q_f64(trd + y));
                            const float64x2_t threshold = vsubq_f64(
                                vmulq_f64(old, vmul), vsub);
                            const uint64x2_t improved = vcltq_f64(cand, threshold);
                            vst1q_f64(b->wdist + y,
                                      vbslq_f64(improved, cand, old));
                            /* Keep metadata and trace updates in the same
                             * lane order as scalar, after the vector store.
                             * Lanes write disjoint target rows, so this does
                             * not alter the relaxation schedule. */
                            if (vgetq_lane_u64(improved, 0)) {
                                b->wobs[y] = eobs_in ^ tro[y];
                                b->wlm[y] = lm_in + trl[y];
                                changed = 1;
                                if (trace) trace->relaxation_improvements++;
                            }
                            if (vgetq_lane_u64(improved, 1)) {
                                b->wobs[y + 1] = eobs_in ^ tro[y + 1];
                                b->wlm[y + 1] = lm_in + trl[y + 1];
                                changed = 1;
                                if (trace) trace->relaxation_improvements++;
                            }
                        }
                    }
#else
                    size_t y = 0;
#endif
                    for (; y < nt; y++) {
                        const double cand = base + trd[y];
                        if (boost_improves(cand, b->wdist[y])) {
                            b->wdist[y] = cand;
                            b->wobs[y] = eobs_in ^ tro[y];
                            b->wlm[y] = lm_in + trl[y];
                            changed = 1;
                            if (trace) trace->relaxation_improvements++;
                        }
                    }
                    {
                        const double cand = base + b->mbd[sl_out];
                        if (boost_improves(cand, b->wdist[bnd])) {
                            b->wdist[bnd] = cand;
                            b->wobs[bnd] = eobs_in ^ b->mbo[sl_out];
                            b->wlm[bnd] = lm_in + b->mblm[sl_out];
                            changed = 1;
                            if (trace) trace->relaxation_improvements++;
                        }
                    }
                }
            }
            if (!changed) break;
        }
        memcpy(b->ddist + src * T, b->wdist, ndef * sizeof(double));
        memcpy(b->dobsm + src * T, b->wobs, ndef * sizeof(uint64_t));
        memcpy(b->dlm + src * T, b->wlm, ndef * sizeof(double));
        b->dbd[src] = b->wdist[bnd];
        b->dbo[src] = b->wobs[bnd];
        b->dblm[src] = b->wlm[bnd];
    }
    if (trace) {
        trace->relaxation_ns += boost_trace_lap(&mark);
        trace->affected_rows += ndef;
    }
    return 1;
}


/* ------------------------------------------------------------------ */
/*  Certified adaptive local discovery                                */
/* ------------------------------------------------------------------ */
#ifndef MOONLAB_ROUTER_R0_QUANTA
#define MOONLAB_ROUTER_R0_QUANTA 4.0
#endif
#ifndef MOONLAB_ROUTER_GROWTH_FACTOR
#define MOONLAB_ROUTER_GROWTH_FACTOR 2.0
#endif
#ifndef MOONLAB_ROUTER_HEAP_ARITY
#define MOONLAB_ROUTER_HEAP_ARITY 4u
#endif

void moonlab_dem_router_free(moonlab_dem_router* r) {
    if (!r) return;
    free(r->heap_node); free(r->heap_key);
    free(r->dist); free(r->obsm); free(r->lmv);
    free(r->stamp); free(r->done_stamp); free(r->defect_of);
    free(r->radius); free(r->level); free(r->complete); free(r->grow);
    free(r->ball_off); free(r->ball_node); free(r->ball_dist);
    free(r->ball_obs); free(r->ball_lm); free(r->ball_src);
    free(r->nsrc_off); free(r->nsrc_idx); free(r->nsrc_cnt); free(r->seen);
    free(r->dist_to); free(r->obs_to); free(r->lm_to);
    free(r->bd); free(r->bo); free(r->blm);
    memset(r, 0, sizeof(*r));
}

int moonlab_dem_router_init(moonlab_dem_router* r,
                            const moonlab_dem_graph* g) {
    if (!r || !g) return -1;
    memset(r, 0, sizeof(*r));
    const size_t nn = g->nnode ? g->nnode : 1;
    r->nnode = nn;
    r->heap_cap = 2 * g->nedge + nn + 16;
    r->heap_node = (uint32_t*)malloc(r->heap_cap * sizeof(uint32_t));
    r->heap_key = (double*)malloc(r->heap_cap * sizeof(double));
    r->dist = (double*)malloc(nn * sizeof(double));
    r->obsm = (uint64_t*)malloc(nn * sizeof(uint64_t));
    r->lmv = (double*)malloc(nn * sizeof(double));
    r->stamp = (uint32_t*)calloc(nn, sizeof(uint32_t));
    r->done_stamp = (uint32_t*)calloc(nn, sizeof(uint32_t));
    r->defect_of = (uint32_t*)malloc(nn * sizeof(uint32_t));
    r->nsrc_off = (uint32_t*)malloc(nn * sizeof(uint32_t));
    r->nsrc_cnt = (uint32_t*)calloc(nn, sizeof(uint32_t));
    r->seen = (uint32_t*)malloc(nn * sizeof(uint32_t));
    if (!r->heap_node || !r->heap_key || !r->dist || !r->obsm ||
        !r->lmv || !r->stamp || !r->done_stamp || !r->defect_of ||
        !r->nsrc_off || !r->nsrc_cnt || !r->seen) {
        moonlab_dem_router_free(r);
        return -1;
    }
    for (size_t v = 0; v < nn; v++) {
        r->defect_of[v] = UINT32_MAX;
        r->nsrc_off[v] = UINT32_MAX;
    }
    r->edge_quantum = 1e300;
    for (size_t e = 0; e < g->nedge; e++)
        if (g->ewt[e] > 0.0 && g->ewt[e] < r->edge_quantum)
            r->edge_quantum = g->ewt[e];
    if (r->edge_quantum >= 1e300) r->edge_quantum = 1.0;
    return 0;
}

static int router_ensure_def(moonlab_dem_router* r, size_t ndef) {
    if (ndef <= r->cap_def) return 0;
    size_t c = r->cap_def ? r->cap_def : 32;
    while (c < ndef) c *= 2;
    free(r->radius); free(r->level); free(r->complete); free(r->grow);
    free(r->ball_off);
    free(r->dist_to); free(r->obs_to); free(r->lm_to);
    free(r->bd); free(r->bo); free(r->blm);
    r->radius = (double*)malloc(c * sizeof(double));
    r->level = (uint8_t*)malloc(c);
    r->complete = (uint8_t*)malloc(c);
    r->grow = (uint8_t*)malloc(c);
    r->ball_off = (uint32_t*)malloc((c + 1) * sizeof(uint32_t));
    r->dist_to = (double*)malloc(c * c * sizeof(double));
    r->obs_to = (uint64_t*)malloc(c * c * sizeof(uint64_t));
    r->lm_to = (double*)malloc(c * c * sizeof(double));
    r->bd = (double*)malloc(c * sizeof(double));
    r->bo = (uint64_t*)malloc(c * sizeof(uint64_t));
    r->blm = (double*)malloc(c * sizeof(double));
    if (!r->radius || !r->level || !r->complete || !r->grow ||
        !r->ball_off ||
        !r->dist_to || !r->obs_to || !r->lm_to || !r->bd || !r->bo ||
        !r->blm) {
        r->cap_def = 0;
        return -1;
    }
    r->cap_def = c;
    return 0;
}

static int router_ensure_ball(moonlab_dem_router* r, size_t need) {
    if (need <= r->cap_ball) return 0;
    size_t c = r->cap_ball ? r->cap_ball : 4096;
    while (c < need) c *= 2;
    uint32_t* n = (uint32_t*)realloc(r->ball_node, c * sizeof(uint32_t));
    if (!n) return -1;
    r->ball_node = n;
    double* d = (double*)realloc(r->ball_dist, c * sizeof(double));
    if (!d) return -1;
    r->ball_dist = d;
    uint64_t* o = (uint64_t*)realloc(r->ball_obs, c * sizeof(uint64_t));
    if (!o) return -1;
    r->ball_obs = o;
    double* lm = (double*)realloc(r->ball_lm, c * sizeof(double));
    if (!lm) return -1;
    r->ball_lm = lm;
    n = (uint32_t*)realloc(r->ball_src, c * sizeof(uint32_t));
    if (!n) return -1;
    r->ball_src = n;
    n = (uint32_t*)realloc(r->nsrc_idx, c * sizeof(uint32_t));
    if (!n) return -1;
    r->nsrc_idx = n;
    r->cap_ball = c;
    return 0;
}

static void router_next_stamp(moonlab_dem_router* r) {
    r->cur++;
    if (r->cur == 0) {
        memset(r->stamp, 0, r->nnode * sizeof(uint32_t));
        memset(r->done_stamp, 0, r->nnode * sizeof(uint32_t));
        r->cur = 1;
    }
}

static int router_heap_push(moonlab_dem_router* r, double key,
                            uint32_t node) {
    if (r->hn == r->heap_cap) {
        const size_t nc = 2 * r->heap_cap;
        uint32_t* np = (uint32_t*)realloc(r->heap_node,
                                          nc * sizeof(uint32_t));
        if (!np) return -1;
        r->heap_node = np;
        double* kp = (double*)realloc(r->heap_key, nc * sizeof(double));
        if (!kp) return -1;
        r->heap_key = kp;
        r->heap_cap = nc;
    }
    size_t i = r->hn++;
    r->heap_key[i] = key;
    r->heap_node[i] = node;
    while (i > 0) {
        const size_t p = (i - 1) / MOONLAB_ROUTER_HEAP_ARITY;
        if (r->heap_key[p] <= r->heap_key[i]) break;
        const double dk = r->heap_key[p];
        r->heap_key[p] = r->heap_key[i]; r->heap_key[i] = dk;
        const uint32_t dn = r->heap_node[p];
        r->heap_node[p] = r->heap_node[i]; r->heap_node[i] = dn;
        i = p;
    }
    return 0;
}

static void router_heap_pop(moonlab_dem_router* r, double* key,
                            uint32_t* node) {
    *key = r->heap_key[0];
    *node = r->heap_node[0];
    r->hn--;
    r->heap_key[0] = r->heap_key[r->hn];
    r->heap_node[0] = r->heap_node[r->hn];
    size_t i = 0;
    for (;;) {
        size_t m = i;
        const size_t first = MOONLAB_ROUTER_HEAP_ARITY * i + 1;
        for (size_t z = 0; z < MOONLAB_ROUTER_HEAP_ARITY; z++) {
            const size_t child = first + z;
            if (child < r->hn && r->heap_key[child] < r->heap_key[m])
                m = child;
        }
        if (m == i) break;
        const double dk = r->heap_key[m];
        r->heap_key[m] = r->heap_key[i]; r->heap_key[i] = dk;
        const uint32_t dn = r->heap_node[m];
        r->heap_node[m] = r->heap_node[i]; r->heap_node[i] = dn;
        i = m;
    }
}

int moonlab_dem_router_build(const moonlab_dem_graph* g,
                             moonlab_dem_router* r,
                             const uint32_t* defs, size_t ndef,
                             const double* static_bd,
                             const uint64_t* static_bo,
                             const double* static_blm,
                             int want_lm) {
    if (!g || !r || !defs || !static_bd || !static_bo || !static_blm)
        return -1;
    if (router_ensure_def(r, ndef ? ndef : 1) != 0) return -1;
    r->stride = ndef;
    for (size_t q = 0; q < ndef * ndef; q++) {
        r->dist_to[q] = 1e300;
        r->obs_to[q] = 0;
        r->lm_to[q] = 0.0;
    }
    const double r0 = MOONLAB_ROUTER_R0_QUANTA * r->edge_quantum;
    for (size_t s = 0; s < ndef; s++) {
        const uint32_t v = defs[s];
        if (v >= g->ndet) return -1;
        r->defect_of[v] = (uint32_t)s;
        r->dist_to[s * ndef + s] = 0.0;
        r->bd[s] = static_bd[v];
        r->bo[s] = static_bo[v];
        r->blm[s] = want_lm ? static_blm[v] : 0.0;
        r->radius[s] = (r->bd[s] < r0) ? r->bd[s] : r0;
        if (!(r->radius[s] > 0.0) || r->radius[s] >= 1e300)
            r->radius[s] = r0;
        r->level[s] = 0;
        r->complete[s] = 0;
    }

    int rc = -1;
    for (unsigned round = 0; round < 64; round++) {
        r->nball = 0;
        /* Materialise one closed metric ball per still-open source.  Their
         * edge overlaps are the d(i,j)<=r_i+r_j certificate from the header. */
        for (size_t s = 0; s < ndef; s++) {
            if (r->complete[s]) continue;
            r->ball_off[s] = (uint32_t)r->nball;
            double limit = r->radius[s];
            if (limit >= 1e299) limit = 1e300;
            router_next_stamp(r);
            r->hn = 0;
            const uint32_t src = defs[s];
            r->stamp[src] = r->cur;
            r->dist[src] = 0.0;
            r->obsm[src] = 0;
            r->lmv[src] = 0.0;
            if (router_heap_push(r, 0.0, src) != 0) goto done;
            int truncated = 0;
            while (r->hn > 0) {
                double key; uint32_t u;
                router_heap_pop(r, &key, &u);
                if (key > r->dist[u] + 1e-12 ||
                    r->done_stamp[u] == r->cur) continue;
                if (key > limit + 1e-9 * (1.0 + limit)) {
                    truncated = 1;
                    break;
                }
                r->done_stamp[u] = r->cur;
                if (router_ensure_ball(r, r->nball + 1) != 0) goto done;
                r->ball_node[r->nball] = u;
                r->ball_dist[r->nball] = key;
                r->ball_obs[r->nball] = r->obsm[u];
                r->ball_lm[r->nball] = r->lmv[u];
                r->ball_src[r->nball] = (uint32_t)s;
                r->nball++;
                const uint32_t t = r->defect_of[u];
                if (t != UINT32_MAX && t != s) {
                    const size_t st = s < t ? s * ndef + t : t * ndef + s;
                    const size_t ts = s < t ? t * ndef + s : s * ndef + t;
                    if (r->dist_to[st] >= 1e300) {
                        r->dist_to[st] = r->dist_to[ts] = key;
                        r->obs_to[st] = r->obs_to[ts] = r->obsm[u];
                        r->lm_to[st] = r->lm_to[ts] =
                            want_lm ? r->lmv[u] : 0.0;
                    }
                }
                for (size_t k = g->adj_off[u]; k < g->adj_off[u + 1]; k++) {
                    const uint32_t e = g->adj_edge[k];
                    const uint32_t v = g->ea[e] == u ? g->eb[e] : g->ea[e];
                    if (v >= g->ndet) continue; /* boundary nodes are leaves */
                    const double nd = key + g->ewt[e];
                    if (nd > limit + 1e-9 * (1.0 + limit)) {
                        truncated = 1;
                        continue;
                    }
                    const double eps = 1e-9 * (1.0 + nd);
                    if (r->stamp[v] != r->cur || nd < r->dist[v] - eps) {
                        r->stamp[v] = r->cur;
                        r->dist[v] = nd;
                        r->obsm[v] = r->obsm[u] ^ g->eobs[e];
                        r->lmv[v] = r->lmv[u];
                        if (router_heap_push(r, nd, v) != 0) goto done;
                    } else if (want_lm && r->done_stamp[v] != r->cur &&
                               nd <= r->dist[v] + eps) {
                        r->lmv[v] = dem_logaddexp(r->lmv[v], r->lmv[u]);
                    }
                }
            }
            if (!truncated && r->hn == 0) r->complete[s] = 1;
        }
        r->ball_off[ndef] = (uint32_t)r->nball;

        /* Invert the balls by graph node, then test every edge at which two
         * balls meet.  Only candidates within the sum of their caps prove an
         * overlap; among those crossings the shortest-path split is present
         * and supplies the exact distance. */
        size_t nseen = 0;
        for (size_t q = 0; q < r->nball; q++) {
            const uint32_t v = r->ball_node[q];
            if (r->nsrc_cnt[v] == 0) r->seen[nseen++] = v;
            r->nsrc_cnt[v]++;
        }
        uint32_t off = 0;
        for (size_t q = 0; q < nseen; q++) {
            const uint32_t v = r->seen[q];
            r->nsrc_off[v] = off;
            off += r->nsrc_cnt[v];
            r->nsrc_cnt[v] = r->nsrc_off[v];
        }
        for (size_t q = 0; q < r->nball; q++)
            r->nsrc_idx[r->nsrc_cnt[r->ball_node[q]]++] = (uint32_t)q;

        for (size_t q = 0; q < r->nball; q++) {
            const uint32_t s = r->ball_src[q];
            const uint32_t u = r->ball_node[q];
            const double du = r->ball_dist[q];
            const uint64_t ou = r->ball_obs[q];
            const double lu = r->ball_lm[q];
            for (size_t k = g->adj_off[u]; k < g->adj_off[u + 1]; k++) {
                const uint32_t e = g->adj_edge[k];
                const uint32_t x = g->ea[e] == u ? g->eb[e] : g->ea[e];
                if (x >= g->ndet || r->nsrc_off[x] == UINT32_MAX)
                    continue;
                const double head = du + g->ewt[e];
                const uint64_t hobs = ou ^ g->eobs[e];
                for (uint32_t z = r->nsrc_off[x]; z < r->nsrc_cnt[x]; z++) {
                    const uint32_t j = r->nsrc_idx[z];
                    const uint32_t t = r->ball_src[j];
                    if (t <= s) continue;
                    const double cand = head + r->ball_dist[j];
                    const double eps = 1e-9 * (1.0 + cand);
                    if (cand > r->radius[s] + r->radius[t] + eps) continue;
                    const size_t st = (size_t)s * ndef + t;
                    const size_t ts = (size_t)t * ndef + s;
                    if (cand < r->dist_to[st] - eps) {
                        r->dist_to[st] = r->dist_to[ts] = cand;
                        r->obs_to[st] = r->obs_to[ts] =
                            hobs ^ r->ball_obs[j];
                        r->lm_to[st] = r->lm_to[ts] = want_lm
                            ? lu + r->ball_lm[j] : 0.0;
                    }
                }
            }
        }
        for (size_t q = 0; q < nseen; q++) {
            const uint32_t v = r->seen[q];
            r->nsrc_cnt[v] = 0;
            r->nsrc_off[v] = UINT32_MAX;
        }

        memset(r->grow, 0, ndef);
        int open = 0;
        for (size_t i = 0; i < ndef; i++)
            for (size_t j = i + 1; j < ndef; j++) {
                if (r->dist_to[i * ndef + j] < 1e300) continue;
                /* Degeneracy discounts cannot be bounded by the plain prune
                 * theorem alone.  Its conservative router mode therefore
                 * closes only after a source exhausted the graph. */
                if (r->complete[i] || r->complete[j]) continue;
                if (!want_lm && r->radius[i] >= r->bd[i] &&
                    r->radius[j] >= r->bd[j])
                    continue;
                r->grow[i] = r->grow[j] = 1;
                open = 1;
            }
        if (!open) {
            rc = 0;
            goto done;
        }

        int changed = 0;
        for (size_t s = 0; s < ndef; s++) {
            if (!r->grow[s] || r->complete[s]) continue;
            double nr = r->radius[s] * MOONLAB_ROUTER_GROWTH_FACTOR;
            if (r->bd[s] < 1e300 && nr >= r->bd[s]) nr = r->bd[s];
            if (nr > r->radius[s]) {
                r->radius[s] = nr;
                if (r->level[s] != UINT8_MAX) r->level[s]++;
                changed = 1;
            }
        }
        if (!changed) goto done;
    }

done:
    for (size_t s = 0; s < ndef; s++) r->defect_of[defs[s]] = UINT32_MAX;
    return rc;
}


/* ------------------------------------------------------------------ */
/*  Local growth                                                       */
/* ------------------------------------------------------------------ */
void moonlab_dem_local_free(moonlab_dem_local* l) {
    if (!l) return;
    free(l->heap_node); free(l->heap_key);
    free(l->dist); free(l->obsm); free(l->lmv); free(l->stamp);
    free(l->defect_of);
    free(l->region); free(l->owner); free(l->owned_next); free(l->done_stamp);
    moonlab_mwpm_dual_state_free(l->dual_state);
    free(l->dual_potential);
    free(l->event);
    free(l->static_bd); free(l->static_bo); free(l->static_blm);
    free(l->dist_to); free(l->obs_to); free(l->lm_to);
    free(l->bd); free(l->bo); free(l->blm);
    memset(l, 0, sizeof(*l));
}

int moonlab_dem_local_init(moonlab_dem_local* l, const moonlab_dem_graph* g) {
    memset(l, 0, sizeof(*l));
    const size_t nn = g->nnode;
    l->nnode = nn;
    l->heap_cap = 2 * g->nedge + nn + 16;
    l->heap_node = (uint32_t*)malloc(l->heap_cap * sizeof(uint32_t));
    l->heap_key  = (double*)malloc(l->heap_cap * sizeof(double));
    l->dist   = (double*)malloc(nn * sizeof(double));
    l->obsm   = (uint64_t*)malloc(nn * sizeof(uint64_t));
    l->lmv    = (double*)malloc(nn * sizeof(double));
    l->stamp  = (uint32_t*)calloc(nn, sizeof(uint32_t));
    l->defect_of= (uint32_t*)malloc(nn * sizeof(uint32_t));
    l->owner    = (uint32_t*)malloc(nn * sizeof(uint32_t));
    l->owned_next = (uint32_t*)malloc(nn * sizeof(uint32_t));
    l->done_stamp = (uint32_t*)calloc(nn, sizeof(uint32_t));
    l->static_bd = (double*)malloc(g->ndet * sizeof(double));
    l->static_bo = (uint64_t*)malloc(g->ndet * sizeof(uint64_t));
    l->static_blm = (double*)malloc(g->ndet * sizeof(double));
    l->dual_state = moonlab_mwpm_dual_state_new();
    if (l->defect_of)
        for (size_t v = 0; v < nn; v++) l->defect_of[v] = UINT32_MAX;
    if (!l->heap_node || !l->heap_key || !l->dist || !l->obsm || !l->lmv ||
        !l->stamp || !l->defect_of || !l->owner || !l->owned_next ||
        !l->done_stamp || !l->static_bd || !l->static_bo ||
        !l->static_blm || !l->dual_state) {
        moonlab_dem_local_free(l);
        return -1;
    }

    /* Boundary distance is independent of the syndrome.  The old ball path
     * rediscovers it once per defect per shot; region growth needs it as a
     * terminal dual, so compute it once with all virtual boundaries seeded. */
    uint8_t* done = (uint8_t*)malloc(nn);
    dem_heap_item* heap = (dem_heap_item*)malloc(
        (2 * g->nedge + nn) * sizeof(dem_heap_item));
    if (!done || !heap) {
        free(done); free(heap);
        moonlab_dem_local_free(l);
        return -1;
    }
    dem_dijkstra(g, UINT32_MAX, l->static_bd, l->static_bo, l->static_blm,
                 l->dist, l->obsm, l->lmv, done, heap, NULL);
    free(done);
    free(heap);

    /* Path-multiplicity certificates for degeneracy scoring.  For a chosen
     * lambda, let R be the maximum weighted row sum
     * sum_(u,v) exp(-lambda*w(u,v)).  If R<1, all walks from a node have
     * total weight at most sum_h R^h = 1/(1-R).  N shortest paths of weight
     * d contribute N*exp(-lambda*d), hence
     * ln N <= lambda*d - ln(1-R).  Several lambdas are retained because the
     * tightest resulting distance horizon depends on the live dual. */
    static const double lambdas[12] = {
        0.10, 0.20, 0.30, 0.40, 0.50, 0.60,
        0.70, 0.80, 0.90, 0.95, 0.98, 0.99
    };
    l->npath_bound = 0;
    for (size_t z = 0; z < 12; z++) {
        double rmax = 0.0;
        for (size_t u = 0; u < nn; u++) {
            double row = 0.0;
            for (size_t k = g->adj_off[u]; k < g->adj_off[u + 1]; k++)
                row += exp(-lambdas[z] * g->ewt[g->adj_edge[k]]);
            if (row > rmax) rmax = row;
        }
        if (rmax < 1.0 - 1e-12) {
            const size_t q = l->npath_bound++;
            l->path_bound_lambda[q] = lambdas[z];
            l->path_bound_const[q] = -log(1.0 - rmax);
        }
    }
    return 0;
}

/* Grow the defect-indexed output block on demand.  A batch settles into its
 * typical defect count after a handful of shots. */
static int local_ensure_def(moonlab_dem_local* l, size_t ndef) {
    if (ndef <= l->cap_def) return 0;
    size_t c = l->cap_def ? l->cap_def : 32;
    while (c < ndef) c *= 2;
    free(l->dist_to); free(l->obs_to); free(l->lm_to);
    free(l->bd); free(l->bo); free(l->blm);
    free(l->region); free(l->dual_potential);
    l->dist_to = (double*)malloc(c * c * sizeof(double));
    l->obs_to  = (uint64_t*)malloc(c * c * sizeof(uint64_t));
    l->lm_to   = (double*)malloc(c * c * sizeof(double));
    l->bd      = (double*)malloc(c * sizeof(double));
    l->bo      = (uint64_t*)malloc(c * sizeof(uint64_t));
    l->blm     = (double*)malloc(c * sizeof(double));
    l->region  = (moonlab_dem_region*)malloc(c * sizeof(moonlab_dem_region));
    l->dual_potential = (int64_t*)malloc(c * sizeof(int64_t));
    l->cap_def = c;
    if (!l->dist_to || !l->obs_to || !l->lm_to || !l->bd || !l->bo ||
        !l->blm || !l->region || !l->dual_potential) {
        l->cap_def = 0;
        return -1;
    }
    return 0;
}

static void lheap_push(moonlab_dem_local* l, double key, uint32_t node) {
    size_t i = l->hn++;
    l->heap_key[i] = key; l->heap_node[i] = node;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (l->heap_key[p] <= l->heap_key[i]) break;
        double tk = l->heap_key[p]; l->heap_key[p] = l->heap_key[i];
        l->heap_key[i] = tk;
        uint32_t tn = l->heap_node[p]; l->heap_node[p] = l->heap_node[i];
        l->heap_node[i] = tn;
        i = p;
    }
}

static void lheap_pop(moonlab_dem_local* l, double* key, uint32_t* node) {
    *key = l->heap_key[0]; *node = l->heap_node[0];
    l->hn--;
    l->heap_key[0] = l->heap_key[l->hn];
    l->heap_node[0] = l->heap_node[l->hn];
    size_t i = 0;
    for (;;) {
        size_t a = 2 * i + 1, b = a + 1, m = i;
        if (a < l->hn && l->heap_key[a] < l->heap_key[m]) m = a;
        if (b < l->hn && l->heap_key[b] < l->heap_key[m]) m = b;
        if (m == i) break;
        double tk = l->heap_key[m]; l->heap_key[m] = l->heap_key[i];
        l->heap_key[i] = tk;
        uint32_t tn = l->heap_node[m]; l->heap_node[m] = l->heap_node[i];
        l->heap_node[i] = tn;
        i = m;
    }
}

static int levent_less(const moonlab_dem_event* a,
                       const moonlab_dem_event* b) {
    if (a->fire != b->fire) return a->fire < b->fire;
    if (a->kind != b->kind) return a->kind < b->kind;
    if (a->a != b->a) return a->a < b->a;
    if (a->b != b->b) return a->b < b->b;
    return a->edge < b->edge;
}

static int levent_push(moonlab_dem_local* l, moonlab_dem_event ev) {
    if (l->nevent == l->event_cap) {
        size_t c = l->event_cap ? 2 * l->event_cap : 1024;
        moonlab_dem_event* p = (moonlab_dem_event*)realloc(
            l->event, c * sizeof(moonlab_dem_event));
        if (!p) return -1;
        l->event = p;
        l->event_cap = c;
    }
    size_t i = l->nevent++;
    l->event[i] = ev;
    while (i > 0) {
        const size_t p = (i - 1) / 2;
        if (levent_less(&l->event[p], &l->event[i])) break;
        moonlab_dem_event t = l->event[p];
        l->event[p] = l->event[i]; l->event[i] = t;
        i = p;
    }
    return 0;
}

static moonlab_dem_event levent_pop(moonlab_dem_local* l) {
    moonlab_dem_event top = l->event[0];
    l->event[0] = l->event[--l->nevent];
    size_t i = 0;
    for (;;) {
        const size_t a = 2 * i + 1, b = a + 1;
        size_t m = i;
        if (a < l->nevent && levent_less(&l->event[a], &l->event[m])) m = a;
        if (b < l->nevent && levent_less(&l->event[b], &l->event[m])) m = b;
        if (m == i) break;
        moonlab_dem_event t = l->event[m];
        l->event[m] = l->event[i]; l->event[i] = t;
        i = m;
    }
    return top;
}

static void local_next_stamp(moonlab_dem_local* l) {
    l->cur++;
    if (l->cur == 0) {
        memset(l->stamp, 0, l->nnode * sizeof(uint32_t));
        memset(l->done_stamp, 0, l->nnode * sizeof(uint32_t));
        l->cur = 1;
    }
}

/* Run one ordinary shortest-path refinement only as far as the farthest
 * region neighbour already discovered for source s.  Region collisions give
 * exact distances and one path directly; this pass is needed in degeneracy
 * mode to reproduce the dense core's shortest-path multiplicities. */
static void local_refine_region_row(const moonlab_dem_graph* g,
                                    moonlab_dem_local* l,
                                    const uint32_t* defs, size_t ndef,
                                    size_t s, int want_lm) {
    double limit = -1.0;
    for (size_t t = s + 1; t < ndef; t++) {
        const double d = l->dist_to[s * ndef + t];
        if (d < 1e300 && d > limit) limit = d;
    }
    if (limit < 0.0) return;

    local_next_stamp(l);
    l->hn = 0;
    const uint32_t src = defs[s];
    l->stamp[src] = l->cur;
    l->dist[src] = 0.0;
    l->obsm[src] = 0;
    l->lmv[src] = 0.0;
    lheap_push(l, 0.0, src);
    while (l->hn > 0) {
        double key; uint32_t u;
        lheap_pop(l, &key, &u);
        if (key > l->dist[u] + 1e-12 || l->done_stamp[u] == l->cur) continue;
        if (key > limit + 1e-9 * (1.0 + limit)) break;
        l->done_stamp[u] = l->cur;
        for (size_t k = g->adj_off[u]; k < g->adj_off[u + 1]; k++) {
            const uint32_t e = g->adj_edge[k];
            const uint32_t v = (g->ea[e] == u) ? g->eb[e] : g->ea[e];
            const double nd = key + g->ewt[e];
            if (nd > limit + 1e-9 * (1.0 + limit)) continue;
            const double eps = 1e-9 * (1.0 + nd);
            if (l->stamp[v] != l->cur || nd < l->dist[v] - eps) {
                l->stamp[v] = l->cur;
                l->dist[v] = nd;
                l->obsm[v] = l->obsm[u] ^ g->eobs[e];
                l->lmv[v] = l->lmv[u];
                lheap_push(l, nd, v);
            } else if (want_lm && l->done_stamp[v] != l->cur &&
                       nd <= l->dist[v] + eps) {
                l->lmv[v] = dem_logaddexp(l->lmv[v], l->lmv[u]);
            }
        }
    }
    for (size_t t = s + 1; t < ndef; t++) {
        const size_t st = s * ndef + t;
        if (l->dist_to[st] >= 1e300) continue;
        const uint32_t v = defs[t];
        if (l->stamp[v] != l->cur) continue;
        l->dist_to[st] = l->dist[v];
        l->obs_to[st] = l->obsm[v];
        l->lm_to[st] = want_lm ? l->lmv[v] : 0.0;
    }
}

/* Enumerate exactly the omitted columns that violate the current blossom
 * vertex dual.  Unlike the old bd(i)-ball, the stopping radius here is the
 * live dual threshold alpha(i)+max_j alpha(j).  It therefore follows the
 * alternating forest's local contest and can shrink again after an
 * augmentation instead of scaling with the code's boundary distance. */
static int local_dual_discover(const moonlab_dem_graph* g,
                               moonlab_dem_local* l,
                               const uint32_t* defs, size_t ndef,
                               int want_lm) {
    int64_t maxp = l->dual_potential[0];
    for (size_t i = 1; i < ndef; i++)
        if (l->dual_potential[i] > maxp) maxp = l->dual_potential[i];
    int added = 0;
    for (size_t s = 0; s < ndef; s++) {
        const int64_t limq2 = l->dual_potential[s] + maxp + 4;
        double limit = (double)limq2 / (2.0 * MOONLAB_MWPM_SCALE);
        if (want_lm) {
            /* If d-lm < A violates the dual and lm <= lambda*d+C,
             * then d < (A+C)/(1-lambda).  Take the tightest certified
             * exponential-walk bound computed at scratch initialisation. */
            double bounded = 1e300;
            for (size_t z = 0; z < l->npath_bound; z++) {
                const double cand =
                    (limit + l->path_bound_const[z])
                    / (1.0 - l->path_bound_lambda[z]);
                if (cand < bounded) bounded = cand;
            }
            limit = bounded;
        }
        if (limit <= 0.0) continue;
        local_next_stamp(l);
        l->hn = 0;
        const uint32_t src = defs[s];
        l->stamp[src] = l->cur;
        l->dist[src] = 0.0; l->obsm[src] = 0; l->lmv[src] = 0.0;
        lheap_push(l, 0.0, src);
        while (l->hn > 0) {
            double key; uint32_t u;
            lheap_pop(l, &key, &u);
            if (key > l->dist[u] + 1e-12 ||
                l->done_stamp[u] == l->cur) continue;
            if (key > limit + 1e-9 * (1.0 + limit)) break;
            l->done_stamp[u] = l->cur;
            const uint32_t t = u < g->ndet ? l->defect_of[u] : UINT32_MAX;
            if (t != UINT32_MAX && t > s) {
                const size_t st = s * ndef + t;
                const double eps = 1e-9 * (1.0 + key);
                const double cost = want_lm ? key - l->lmv[u] : key;
                const int64_t qcost = (int64_t)llround(
                    cost * MOONLAB_MWPM_SCALE);
                if (key < l->dist_to[st] - eps ||
                    (l->dist_to[st] >= 1e300 &&
                     2 * qcost < l->dual_potential[s]
                                   + l->dual_potential[t])) {
                    if (l->dist_to[st] >= 1e300 ||
                        key < l->dist_to[st] - eps) {
                        l->dist_to[st] = key;
                        l->obs_to[st] = l->obsm[u];
                        l->lm_to[st] = want_lm ? l->lmv[u] : 0.0;
                        added++;
                    }
                }
            }
            for (size_t k = g->adj_off[u]; k < g->adj_off[u + 1]; k++) {
                const uint32_t e = g->adj_edge[k];
                const uint32_t v = (g->ea[e] == u) ? g->eb[e] : g->ea[e];
                const double d = key + g->ewt[e];
                if (d > limit + 1e-9 * (1.0 + limit)) continue;
                const double eps = 1e-9 * (1.0 + d);
                if (l->stamp[v] != l->cur || d < l->dist[v] - eps) {
                    l->stamp[v] = l->cur;
                    l->dist[v] = d;
                    l->obsm[v] = l->obsm[u] ^ g->eobs[e];
                    l->lmv[v] = l->lmv[u];
                    lheap_push(l, d, v);
                } else if (want_lm && l->done_stamp[v] != l->cur &&
                           d <= l->dist[v] + eps) {
                    l->lmv[v] = dem_logaddexp(l->lmv[v], l->lmv[u]);
                }
            }
        }
    }
    return added;
}

int moonlab_dem_local_build_regions(const moonlab_dem_graph* g,
                                    moonlab_dem_local* l,
                                    const uint32_t* defs, size_t ndef,
                                    int want_lm) {
    const size_t nd = g->ndet;
    if (local_ensure_def(l, ndef ? ndef : 1) != 0) return -1;
    l->stride = ndef;
    for (size_t i = 0; i < ndef * ndef; i++) {
        l->dist_to[i] = 1e300;
        l->obs_to[i] = 0;
        l->lm_to[i] = 0.0;
    }
    for (size_t s = 0; s < ndef; s++) {
        l->dist_to[s * ndef + s] = 0.0;
        l->bd[s] = l->static_bd[defs[s]];
        l->bo[s] = l->static_bo[defs[s]];
        l->blm[s] = want_lm ? l->static_blm[defs[s]] : 0.0;
        moonlab_dem_region* r = &l->region[s];
        r->dual = 0.0; r->clock = 0.0;
        r->growth = MOONLAB_DEM_REGION_GROW;
        r->label = MOONLAB_DEM_REGION_S;
        r->tree = (uint32_t)s;
        r->parent = r->match = UINT32_MAX;
        r->blossom = (uint32_t)s;
        r->owned_head = r->owned_tail = UINT32_MAX;
    }
    if (ndef == 0) return 0;

    /* Simultaneous shortest-path growth gives the graph Voronoi regions.
     * Their owned-node lists are disjoint, while every edge crossing two
     * lists is a region-region collision event. */
    local_next_stamp(l);
    l->hn = 0;
    for (size_t s = 0; s < ndef; s++) {
        const uint32_t v = defs[s];
        l->stamp[v] = l->cur;
        l->dist[v] = 0.0; l->obsm[v] = 0; l->lmv[v] = 0.0;
        l->owner[v] = (uint32_t)s;
        lheap_push(l, 0.0, v);
    }
    while (l->hn > 0) {
        double key; uint32_t u;
        lheap_pop(l, &key, &u);
        if (key > l->dist[u] + 1e-12 || l->done_stamp[u] == l->cur) continue;
        l->done_stamp[u] = l->cur;
        moonlab_dem_region* r = &l->region[l->owner[u]];
        l->owned_next[u] = UINT32_MAX;
        if (r->owned_tail == UINT32_MAX) r->owned_head = u;
        else l->owned_next[r->owned_tail] = u;
        r->owned_tail = u;
        if (u >= nd) continue;
        for (size_t k = g->adj_off[u]; k < g->adj_off[u + 1]; k++) {
            const uint32_t e = g->adj_edge[k];
            const uint32_t v = (g->ea[e] == u) ? g->eb[e] : g->ea[e];
            if (v >= nd) continue; /* boundary contacts become events below */
            const double d = key + g->ewt[e];
            const double eps = 1e-9 * (1.0 + d);
            if (l->stamp[v] != l->cur || d < l->dist[v] - eps) {
                l->stamp[v] = l->cur;
                l->dist[v] = d;
                l->obsm[v] = l->obsm[u] ^ g->eobs[e];
                l->lmv[v] = 0.0;
                l->owner[v] = l->owner[u];
                lheap_push(l, d, v);
            }
        }
    }

    l->nevent = 0;
    for (size_t e = 0; e < g->nedge; e++) {
        const uint32_t u = g->ea[e], v = g->eb[e];
        if (u >= nd || v >= nd) {
            const uint32_t x = (u < nd) ? u : v;
            if (l->stamp[x] != l->cur) continue;
            moonlab_dem_event ev;
            ev.distance = l->dist[x] + g->ewt[e];
            ev.fire = ev.distance;
            ev.a = l->owner[x]; ev.b = UINT32_MAX;
            ev.edge = (uint32_t)e;
            ev.obsm = l->obsm[x] ^ g->eobs[e];
            ev.kind = MOONLAB_DEM_EVENT_BOUNDARY;
            if (levent_push(l, ev) != 0) return -1;
            continue;
        }
        if (l->stamp[u] != l->cur || l->stamp[v] != l->cur ||
            l->owner[u] == l->owner[v]) continue;
        moonlab_dem_event ev;
        ev.distance = l->dist[u] + g->ewt[e] + l->dist[v];
        ev.fire = 0.5 * ev.distance;
        ev.a = l->owner[u]; ev.b = l->owner[v];
        ev.edge = (uint32_t)e;
        ev.obsm = l->obsm[u] ^ g->eobs[e] ^ l->obsm[v];
        ev.kind = MOONLAB_DEM_EVENT_COLLISION;
        if (levent_push(l, ev) != 0) return -1;
    }

    while (l->nevent > 0) {
        moonlab_dem_event ev = levent_pop(l);
        if (ev.kind == MOONLAB_DEM_EVENT_BOUNDARY) {
            /* The graph-static multi-boundary Dijkstra is authoritative;
             * this event records where the growing owned set first touched. */
            continue;
        }
        uint32_t a = ev.a, b = ev.b;
        if (a > b) { uint32_t t = a; a = b; b = t; }
        const size_t ab = (size_t)a * ndef + b;
        const double eps = 1e-9 * (1.0 + ev.distance);
        if (ev.distance < l->dist_to[ab] - eps) {
            l->dist_to[ab] = ev.distance;
            l->obs_to[ab] = ev.obsm;
            l->lm_to[ab] = 0.0;
        }
    }

    for (size_t s = 0; s < ndef; s++)
        local_refine_region_row(g, l, defs, ndef, s, want_lm);

    for (size_t s = 0; s < ndef; s++)
        for (size_t t = s + 1; t < ndef; t++) {
            const size_t st = s * ndef + t, ts = t * ndef + s;
            l->dist_to[ts] = l->dist_to[st];
            l->obs_to[ts] = l->obs_to[st];
            l->lm_to[ts] = l->lm_to[st];
        }

    /* Column generation driven by the exact blossom duals.  A cross-tree
     * tight edge augments; a same-tree tight edge is contracted as a blossom;
     * and a T blossom whose dual reaches zero is expanded by mb_solve.  Once
     * the additive-dual Voronoi wave finds no new crossing, the current dual
     * is feasible for every omitted metric edge, not just the discovered
     * graph, and the sparse graph contains an exact optimum. */
    for (size_t s = 0; s < ndef; s++) l->defect_of[defs[s]] = (uint32_t)s;
    for (size_t round = 0; round <= ndef + 1; round++) {
        uint64_t stats[3];
        if (moonlab_mwpm_dual_solve(l->dual_state,
                                    l->dist_to, l->lm_to,
                                    l->bd, l->blm, ndef, ndef, want_lm,
                                    l->dual_potential, stats) != 0) {
            for (size_t s = 0; s < ndef; s++)
                l->defect_of[defs[s]] = UINT32_MAX;
            return -1;
        }
        const int added = local_dual_discover(g, l, defs, ndef, want_lm);
        if (added == 0) {
            for (size_t s = 0; s < ndef; s++)
                l->defect_of[defs[s]] = UINT32_MAX;
            return 0;
        }
        for (size_t s = 0; s < ndef; s++)
            for (size_t t = s + 1; t < ndef; t++) {
                const size_t st = s * ndef + t, ts = t * ndef + s;
                l->dist_to[ts] = l->dist_to[st];
                l->obs_to[ts] = l->obs_to[st];
                l->lm_to[ts] = l->lm_to[st];
            }
    }
    for (size_t s = 0; s < ndef; s++) l->defect_of[defs[s]] = UINT32_MAX;
    return -1; /* more rounds than columns means a broken dual certificate */
}

int moonlab_dem_local_build(const moonlab_dem_graph* g, moonlab_dem_local* l,
                            const uint32_t* defs, size_t ndef, int want_lm) {
    return moonlab_dem_local_build_regions(g, l, defs, ndef, want_lm);
}
