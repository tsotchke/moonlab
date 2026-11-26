/**
 * @file mwpm_decoder.c
 * @brief Exact minimum-weight perfect matching decoder.
 *
 * One global matching problem per shot, solved exactly by Galil's O(V^3)
 * blossom algorithm with dual variables, over the all-pairs shortest-path
 * metric the shared graph module precomputes.  Where the union-find decoder
 * resolves clusters separately -- exact within a cluster, blind across
 * cluster boundaries -- this decoder has no cluster boundaries at all, which
 * is the difference that matters once clusters percolate.
 *
 * The matcher runs on INTEGER weights.  Costs are quantised at
 * ::MWPM_SCALE quanta per unit of log-likelihood weight, which keeps every
 * dual update exact and the algorithm's termination unconditional; the
 * quantisation error, below 1e-6 per pairing, is four orders of magnitude
 * finer than the weight differences that decide a matching.
 */
#include "mwpm_decoder.h"

#include "dem_graph.h"
#include "sparse_blossom.h"

#include <inttypes.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Shots per transpose tile; sized so one tile of syndromes stays in cache. */
#define MWPM_TILE 256u

/* Mini-graph node cap for the correlated second pass: the shot's defects
 * plus the endpoints of every boosted edge.  A shot exceeding it keeps its
 * pass-1 answer.  The cap is load bearing: halving it to 128
 * makes the correlated decoder seven times faster at d=9/p=0.01 and gives
 * back every bit of its accuracy advantage, because the shots it then
 * refuses are exactly the dense ones the correlation was there to fix. */
#define MWPM_PASS2_MAXT 256u

/* Quanta per unit weight for the integer matcher.  2^20 is exact in binary
 * so scaling introduces no representation error of its own. */
#define MWPM_SCALE MOONLAB_MWPM_SCALE

/* Largest dense all-pairs table the decoder will build, in detectors. */
#define MWPM_MAX_DETECTORS 20000

/* Accuracy modes use graph-static detector-pair multiplicities.  Keeping the
 * table bounded preserves the sparse constructor's large-distance memory
 * contract; above this cap the verified local reference remains available. */
#define MWPM_ACCURACY_APSP_MAX 4096

/* Initial adjusted columns per active terminal.  Missing columns are added
 * by exact dual separation, so this changes work only, never the answer. */
#ifndef MWPM_DEGEN_SEED_DEGREE
#define MWPM_DEGEN_SEED_DEGREE 3u
#endif

/* The adaptive seed policy below raises the configured degree by at most one.
 * Keep its on-stack candidate list deliberately small and bounded. */
#define MWPM_DEGEN_SEED_CAP 4u
_Static_assert(MWPM_DEGEN_SEED_DEGREE < MWPM_DEGEN_SEED_CAP,
               "MWPM degeneracy seed degree exceeds local candidate capacity");

/* Safety bound on dual adjustments within one augmentation.  The algorithm
 * needs O(V) of them; anything past this is a broken instance rather than a
 * slow one, and is reported instead of spun on. */
#define MWPM_MAX_ROUNDS 64

/* ------------------------------------------------------------------ */
/*  Blossom matcher                                                    */
/* ------------------------------------------------------------------ */
/* Galil's O(V^3) weighted matching with blossom shrinking, specialised to
 * MAXIMUM weight.  Minimum-weight PERFECT matching is obtained by handing it
 * w(e) = BASE - cost(e) with BASE large enough that (a) every weight is
 * positive, so no edge is mistaken for an absent one, and (b) a matching
 * with more edges always outscores one with fewer, so the maximum-weight
 * matching is forced to be perfect.  Over perfect matchings, all of which
 * use the same number of edges, maximising sum(BASE - cost) is minimising
 * sum(cost).
 *
 * Vertices are 1-based; index 0 is the "no vertex" sentinel that `mate` and
 * `slack` use.  Indices above `n` are blossom slots.  Row `u` of the edge
 * matrix stores, for every `v`, the ORIGINAL endpoint pair whose slack
 * represents the edge between the (possibly shrunken) nodes u and v, which
 * is why the endpoints are carried alongside the weight. */
typedef struct {
    int      cap_n;      /* allocated original-vertex capacity */
    int      cap_x;      /* allocated total capacity, blossom slots included */
    int      W;          /* edge-matrix row stride, cap_x + 1 */
    int      FW;         /* flower / flower-from row stride, cap_n + 1 */
    int      n;          /* original vertices this instance */
    int      nx;         /* highest slot in use */
    int32_t* gu;         /* original first endpoint of edge (u, v) */
    int32_t* gv;         /* original second endpoint */
    int64_t* gw;         /* weight; 0 means no edge */
    double*  gplain;     /* direct core: plain metric distance of the edge */
    uint64_t* gobsm;     /* direct core: path observable mask */
    int64_t* lab;        /* vertex duals (doubled) and blossom duals */
    int*     mate;       /* current partner, 0 if unmatched */
    int*     slack;      /* per node: tightest incident original vertex */
    int*     st;         /* per node: outermost blossom containing it */
    int*     pa;         /* per node: parent edge's outside endpoint */
    int*     S;          /* -1 free, 0 outer (S), 1 inner (T) */
    int*     vis;        /* least-common-ancestor stamps */
    int*     fl;         /* blossom child cycles, row stride FW */
    int*     fl_len;
    int32_t* ffrom;      /* ffrom[b][x]: child of b containing vertex x */
    int*     rot;        /* rotate scratch */
    int*     q;          /* work queue of original vertices */
    int      qh, qt, qcap;
    int      tvis;
    uint64_t naugment, nblossom, nexpand;
} mwpm_blossom;

struct moonlab_mwpm_dual_state {
    mwpm_blossom bl;
};

static void mb_free(mwpm_blossom* b) {
    if (!b) return;
    free(b->gu); free(b->gv); free(b->gw); free(b->gplain); free(b->gobsm);
    free(b->lab);
    free(b->mate); free(b->slack); free(b->st); free(b->pa);
    free(b->S); free(b->vis); free(b->fl); free(b->fl_len);
    free(b->ffrom); free(b->rot); free(b->q);
    memset(b, 0, sizeof(*b));
}

/* Size the matcher for `need` original vertices, growing geometrically so a
 * batch pays a handful of reallocations rather than one per shot. */
static int mb_ensure(mwpm_blossom* b, int need) {
    if (need <= b->cap_n) return 0;
    int cn = b->cap_n ? b->cap_n : 16;
    while (cn < need) cn *= 2;
    /* One blossom slot per two vertices is the most that can be live, and
     * expanded slots are reused, so cap_n + cap_n/2 + 2 is enough. */
    int cx = cn + cn / 2 + 2;
    mb_free(b);
    b->cap_n = cn;
    b->cap_x = cx;
    b->W = cx + 1;
    b->FW = cn + 1;
    const size_t m = (size_t)b->W * (size_t)b->W;
    const size_t fm = (size_t)(cx + 1) * (size_t)b->FW;
    b->gu = (int32_t*)malloc(m * sizeof(int32_t));
    b->gv = (int32_t*)malloc(m * sizeof(int32_t));
    b->gw = (int64_t*)malloc(m * sizeof(int64_t));
    b->gplain = (double*)malloc(m * sizeof(double));
    b->gobsm = (uint64_t*)malloc(m * sizeof(uint64_t));
    b->lab = (int64_t*)calloc((size_t)cx + 1, sizeof(int64_t));
    b->mate = (int*)calloc((size_t)cx + 1, sizeof(int));
    b->slack = (int*)calloc((size_t)cx + 1, sizeof(int));
    b->st = (int*)calloc((size_t)cx + 1, sizeof(int));
    b->pa = (int*)calloc((size_t)cx + 1, sizeof(int));
    b->S = (int*)calloc((size_t)cx + 1, sizeof(int));
    b->vis = (int*)calloc((size_t)cx + 1, sizeof(int));
    b->fl = (int*)malloc(fm * sizeof(int));
    b->fl_len = (int*)calloc((size_t)cx + 1, sizeof(int));
    b->ffrom = (int32_t*)calloc(fm, sizeof(int32_t));
    b->rot = (int*)malloc(((size_t)cn + 1) * sizeof(int));
    b->qcap = 8 * (cn + 1);
    b->q = (int*)malloc((size_t)b->qcap * sizeof(int));
    b->tvis = 0;
    if (!b->gu || !b->gv || !b->gw || !b->gplain || !b->gobsm ||
        !b->lab || !b->mate || !b->slack || !b->st || !b->pa || !b->S ||
        !b->vis || !b->fl || !b->fl_len || !b->ffrom || !b->rot || !b->q) {
        mb_free(b);
        return -1;
    }
    return 0;
}

static inline int64_t mb_ed(const mwpm_blossom* b, int eu, int ev) {
    return b->lab[eu] + b->lab[ev]
         - 2 * b->gw[(size_t)eu * (size_t)b->W + (size_t)ev];
}

/* Slack of the matrix entry (u, v), evaluated on its stored original
 * endpoints. */
static inline int64_t mb_ed_at(const mwpm_blossom* b, int u, int v) {
    const size_t k = (size_t)u * (size_t)b->W + (size_t)v;
    return mb_ed(b, b->gu[k], b->gv[k]);
}

static void mb_qpush(mwpm_blossom* b, int x) {
    if (x <= b->n) {
        if (b->qt == b->qcap) {
            int nc = b->qcap * 2;
            int* nq = (int*)realloc(b->q, (size_t)nc * sizeof(int));
            if (!nq) return;         /* dropping a push only costs a round */
            b->q = nq; b->qcap = nc;
        }
        b->q[b->qt++] = x;
        return;
    }
    const int* f = b->fl + (size_t)x * (size_t)b->FW;
    for (int i = 0; i < b->fl_len[x]; i++) mb_qpush(b, f[i]);
}

static void mb_set_st(mwpm_blossom* b, int x, int root) {
    b->st[x] = root;
    if (x <= b->n) return;
    const int* f = b->fl + (size_t)x * (size_t)b->FW;
    for (int i = 0; i < b->fl_len[x]; i++) mb_set_st(b, f[i], root);
}

static void mb_update_slack(mwpm_blossom* b, int u, int x) {
    if (!b->slack[x] || mb_ed_at(b, u, x) < mb_ed_at(b, b->slack[x], x))
        b->slack[x] = u;
}

static void mb_set_slack(mwpm_blossom* b, int x) {
    b->slack[x] = 0;
    for (int u = 1; u <= b->n; u++)
        if (b->gw[(size_t)u * (size_t)b->W + (size_t)x] > 0 &&
            b->st[u] != x && b->S[b->st[u]] == 0)
            mb_update_slack(b, u, x);
}

/* Position of child `xr` in blossom `bl`'s cycle, normalised so the walk
 * from it back to the base is even-length; an odd position is fixed by
 * reversing the cycle's tail. */
static int mb_get_pr(mwpm_blossom* b, int bl, int xr) {
    int* f = b->fl + (size_t)bl * (size_t)b->FW;
    const int len = b->fl_len[bl];
    int pr = 0;
    while (pr < len && f[pr] != xr) pr++;
    if (pr % 2 == 1) {
        for (int i = 1, j = len - 1; i < j; i++, j--) {
            int t = f[i]; f[i] = f[j]; f[j] = t;
        }
        return len - pr;
    }
    return pr;
}

static void mb_set_match(mwpm_blossom* b, int u, int v) {
    const size_t uv = (size_t)u * (size_t)b->W + (size_t)v;
    b->mate[u] = b->gv[uv];
    if (u <= b->n) return;
    const int eu = b->gu[uv];
    const int xr = b->ffrom[(size_t)u * (size_t)b->FW + (size_t)eu];
    const int pr = mb_get_pr(b, u, xr);
    int* f = b->fl + (size_t)u * (size_t)b->FW;
    const int len = b->fl_len[u];
    for (int i = 0; i < pr; i++) mb_set_match(b, f[i], f[i ^ 1]);
    mb_set_match(b, xr, v);
    /* rotate the cycle so the new base leads */
    for (int i = 0; i < len; i++) b->rot[i] = f[(i + pr) % len];
    for (int i = 0; i < len; i++) f[i] = b->rot[i];
}

static void mb_augment(mwpm_blossom* b, int u, int v) {
    for (;;) {
        int xnv = b->st[b->mate[u]];
        mb_set_match(b, u, v);
        if (!xnv) return;
        mb_set_match(b, xnv, b->st[b->pa[xnv]]);
        u = b->st[b->pa[xnv]];
        v = xnv;
    }
}

static int mb_get_lca(mwpm_blossom* b, int u, int v) {
    const int t = ++b->tvis;
    while (u || v) {
        if (u) {
            if (b->vis[u] == t) return u;
            b->vis[u] = t;
            u = b->st[b->mate[u]];
            if (u) u = b->st[b->pa[u]];
        }
        int tmp = u; u = v; v = tmp;
    }
    return 0;
}

static void mb_add_blossom(mwpm_blossom* b, int u, int lca, int v) {
    b->nblossom++;
    int bl = b->n + 1;
    while (bl <= b->nx && b->st[bl]) bl++;
    if (bl > b->nx) b->nx++;
    b->lab[bl] = 0;
    b->S[bl] = 0;
    b->mate[bl] = b->mate[lca];
    int* f = b->fl + (size_t)bl * (size_t)b->FW;
    int len = 0;
    f[len++] = lca;
    for (int x = u; x != lca;) {
        f[len++] = x;
        int y = b->st[b->mate[x]];
        f[len++] = y;
        mb_qpush(b, y);
        x = b->st[b->pa[y]];
    }
    for (int i = 1, j = len - 1; i < j; i++, j--) {
        int t = f[i]; f[i] = f[j]; f[j] = t;
    }
    for (int x = v; x != lca;) {
        f[len++] = x;
        int y = b->st[b->mate[x]];
        f[len++] = y;
        mb_qpush(b, y);
        x = b->st[b->pa[y]];
    }
    b->fl_len[bl] = len;
    mb_set_st(b, bl, bl);
    for (int x = 1; x <= b->nx; x++) {
        b->gw[(size_t)bl * (size_t)b->W + (size_t)x] = 0;
        b->gw[(size_t)x * (size_t)b->W + (size_t)bl] = 0;
    }
    for (int x = 1; x <= b->n; x++)
        b->ffrom[(size_t)bl * (size_t)b->FW + (size_t)x] = 0;
    for (int i = 0; i < len; i++) {
        const int xs = f[i];
        for (int x = 1; x <= b->nx; x++) {
            const size_t bx = (size_t)bl * (size_t)b->W + (size_t)x;
            const size_t sx = (size_t)xs * (size_t)b->W + (size_t)x;
            /* The direct core is genuinely sparse.  The original complete
             * metric never exercised this case, but an absent child edge
             * has no representative endpoints to compare or copy. */
            if (b->gw[sx] <= 0) continue;
            if (b->gw[bx] == 0 || mb_ed_at(b, xs, x) < mb_ed_at(b, bl, x)) {
                b->gu[bx] = b->gu[sx];
                b->gv[bx] = b->gv[sx];
                b->gw[bx] = b->gw[sx];
                const size_t xb = (size_t)x * (size_t)b->W + (size_t)bl;
                const size_t xs2 = (size_t)x * (size_t)b->W + (size_t)xs;
                b->gu[xb] = b->gu[xs2];
                b->gv[xb] = b->gv[xs2];
                b->gw[xb] = b->gw[xs2];
            }
        }
        for (int x = 1; x <= b->n; x++)
            if (b->ffrom[(size_t)xs * (size_t)b->FW + (size_t)x])
                b->ffrom[(size_t)bl * (size_t)b->FW + (size_t)x] = xs;
    }
    mb_set_slack(b, bl);
}

static void mb_expand_blossom(mwpm_blossom* b, int bl) {
    b->nexpand++;
    int* f = b->fl + (size_t)bl * (size_t)b->FW;
    const int len = b->fl_len[bl];
    for (int i = 0; i < len; i++) mb_set_st(b, f[i], f[i]);
    const int eu = b->gu[(size_t)bl * (size_t)b->W + (size_t)b->pa[bl]];
    const int xr = b->ffrom[(size_t)bl * (size_t)b->FW + (size_t)eu];
    const int pr = mb_get_pr(b, bl, xr);
    for (int i = 0; i < pr; i += 2) {
        const int xs = f[i], xns = f[i + 1];
        b->pa[xs] = b->gu[(size_t)xns * (size_t)b->W + (size_t)xs];
        b->S[xs] = 1;
        b->S[xns] = 0;
        b->slack[xs] = 0;
        mb_set_slack(b, xns);
        mb_qpush(b, xns);
    }
    b->S[xr] = 1;
    b->pa[xr] = b->pa[bl];
    for (int i = pr + 1; i < len; i++) {
        const int xs = f[i];
        b->S[xs] = -1;
        mb_set_slack(b, xs);
    }
    b->st[bl] = 0;
}

/* Returns 1 when the tight edge closed an augmenting path. */
static int mb_on_found_edge(mwpm_blossom* b, int eu, int ev) {
    const int u = b->st[eu], v = b->st[ev];
    if (b->S[v] == -1) {
        b->pa[v] = eu;
        b->S[v] = 1;
        const int nu = b->st[b->mate[v]];
        b->slack[v] = 0;
        b->slack[nu] = 0;
        b->S[nu] = 0;
        mb_qpush(b, nu);
    } else if (b->S[v] == 0) {
        const int lca = mb_get_lca(b, u, v);
        if (!lca) {
            b->naugment++;
            mb_augment(b, u, v);
            mb_augment(b, v, u);
            return 1;
        }
        mb_add_blossom(b, u, lca, v);
    }
    return 0;
}

/* One augmentation: 1 if the matching grew, 0 if no augmenting path exists,
 * -1 if the dual adjustment made no progress (a broken instance). */
static int mb_matching(mwpm_blossom* b) {
    for (int x = 0; x <= b->nx; x++) { b->S[x] = -1; b->slack[x] = 0; }
    b->qh = b->qt = 0;
    for (int x = 1; x <= b->nx; x++)
        if (b->st[x] == x && !b->mate[x]) {
            b->pa[x] = 0; b->S[x] = 0; mb_qpush(b, x);
        }
    if (b->qh == b->qt) return 0;
    for (int round = 0; round <= MWPM_MAX_ROUNDS * (b->n + 1); round++) {
        while (b->qh < b->qt) {
            const int u = b->q[b->qh++];
            if (b->S[b->st[u]] == 1) continue;
            for (int v = 1; v <= b->n; v++) {
                const size_t uv = (size_t)u * (size_t)b->W + (size_t)v;
                if (b->gw[uv] <= 0 || b->st[u] == b->st[v]) continue;
                if (mb_ed(b, b->gu[uv], b->gv[uv]) == 0) {
                    if (mb_on_found_edge(b, b->gu[uv], b->gv[uv])) return 1;
                } else {
                    mb_update_slack(b, u, b->st[v]);
                }
            }
        }
        int64_t d = INT64_MAX;
        for (int bl = b->n + 1; bl <= b->nx; bl++)
            if (b->st[bl] == bl && b->S[bl] == 1 && b->lab[bl] / 2 < d)
                d = b->lab[bl] / 2;
        for (int x = 1; x <= b->nx; x++)
            if (b->st[x] == x && b->slack[x]) {
                const int64_t e = mb_ed_at(b, b->slack[x], x);
                if (b->S[x] == -1) { if (e < d) d = e; }
                else if (b->S[x] == 0) { if (e / 2 < d) d = e / 2; }
            }
        for (int u = 1; u <= b->n; u++) {
            if (b->S[b->st[u]] == 0) {
                if (b->lab[u] <= d) return 0;      /* no augmenting path */
                b->lab[u] -= d;
            } else if (b->S[b->st[u]] == 1) {
                b->lab[u] += d;
            }
        }
        for (int bl = b->n + 1; bl <= b->nx; bl++)
            if (b->st[bl] == bl) {
                if (b->S[bl] == 0) b->lab[bl] += d * 2;
                else if (b->S[bl] == 1) b->lab[bl] -= d * 2;
            }
        b->qh = b->qt = 0;
        for (int x = 1; x <= b->nx; x++)
            if (b->st[x] == x && b->slack[x] && b->st[b->slack[x]] != x &&
                mb_ed_at(b, b->slack[x], x) == 0) {
                const size_t sx = (size_t)b->slack[x] * (size_t)b->W + (size_t)x;
                if (mb_on_found_edge(b, b->gu[sx], b->gv[sx])) return 1;
            }
        for (int bl = b->n + 1; bl <= b->nx; bl++)
            if (b->st[bl] == bl && b->S[bl] == 1 && b->lab[bl] == 0)
                mb_expand_blossom(b, bl);
    }
    return -1;
}

/* Solve the instance already loaded into `b` (n set, gu/gv/gw filled).
 * Returns 0 on a perfect matching, -1 if none was reached. */
static int mb_solve(mwpm_blossom* b) {
    b->naugment = b->nblossom = b->nexpand = 0;
    b->nx = b->n;
    for (int u = 0; u <= b->cap_x; u++) {
        b->st[u] = (u <= b->n) ? u : 0;
        b->mate[u] = 0;
        b->fl_len[u] = 0;
        b->lab[u] = 0;
    }
    int64_t wmax = 0;
    for (int u = 1; u <= b->n; u++) {
        for (int v = 1; v <= b->n; v++) {
            b->ffrom[(size_t)u * (size_t)b->FW + (size_t)v] = (u == v) ? u : 0;
            const int64_t w = b->gw[(size_t)u * (size_t)b->W + (size_t)v];
            if (w > wmax) wmax = w;
        }
    }
    for (int u = 1; u <= b->n; u++) b->lab[u] = wmax;
    for (;;) {
        const int r = mb_matching(b);
        if (r == 1) continue;
        if (r < 0) return -1;
        break;
    }
    for (int u = 1; u <= b->n; u++)
        if (!b->mate[u]) return -1;
    return 0;
}

moonlab_mwpm_dual_state* moonlab_mwpm_dual_state_new(void) {
    return (moonlab_mwpm_dual_state*)calloc(1, sizeof(moonlab_mwpm_dual_state));
}

void moonlab_mwpm_dual_state_free(moonlab_mwpm_dual_state* s) {
    if (!s) return;
    mb_free(&s->bl);
    free(s);
}

/* ------------------------------------------------------------------ */
/*  Decoder                                                            */
/* ------------------------------------------------------------------ */
struct moonlab_mwpm_decoder {
    moonlab_dem_graph g;
    moonlab_sb_graph sb_graph;
    moonlab_sb_graph degen_sb_graph;
    int have_sb_graph;
    int have_degen_sb_graph;
    int mode;         /* MOONLAB_MWPM_MODE_* */
    int correlated;   /* two-pass decoding requested and available */
    int sparse;       /* metric from local growth, not all-pairs tables */
    /* The direct sparse core only needs the graph-static nearest boundary.
     * These arrays are built once with the decoder and shared read-only by
     * every shot/thread. */
    double*   direct_bd;
    uint64_t* direct_bo;
    double*   direct_blm;
    int       sparse_path; /* certified router, or a retained P0 reference */
    int       accuracy_apsp; /* sparse accuracy modes have static pair tables */
    int       accuracy_apsp_attempted;
    int       correlated_apsp_ready; /* APSP plus both predecessor traces */
    int       correlated_apsp_attempted;
    int       boost_kernel_neon; /* construction-time experimental knob */
    size_t*   degen_off; /* exact useful-pair graph under d-ln multiplicity */
    uint32_t* degen_dst; /* useful pairs ranked by quantized weight */
    uint32_t* degen_weight; /* parallel ranked pair weights */
    uint32_t* degen_weight_plus1; /* dense quantized useful-pair lookup */
    int       accuracy_trace;
    _Atomic uint64_t degen_shots;
    _Atomic uint64_t degen_certified;
    _Atomic uint64_t degen_fallback;
    _Atomic uint64_t degen_build_ns;
    _Atomic uint64_t degen_match_ns;
    _Atomic uint64_t degen_finish_ns;
    _Atomic uint64_t degen_seed_ns;
    _Atomic uint64_t degen_separator_ns;
    _Atomic uint64_t degen_seed_scans;
    _Atomic uint64_t degen_separator_scans;
    _Atomic uint64_t degen_dual_queries;
    _Atomic uint64_t corr_shots;
    _Atomic uint64_t corr_skipped;
    _Atomic uint64_t corr_pass2;
    _Atomic uint64_t corr_overlay_edges;
    _Atomic uint64_t corr_affected_defects;
    _Atomic uint64_t corr_total_defects;
    _Atomic uint64_t corr_pass1_ns;
    _Atomic uint64_t corr_mark_reweight_ns;
    _Atomic uint64_t corr_boost_build_ns;
    _Atomic uint64_t corr_pass2_ns;
    _Atomic uint64_t corr_finish_ns;
    _Atomic uint64_t corr_boost_builds;
    _Atomic uint64_t corr_boost_candidate_screen_ns;
    _Atomic uint64_t corr_boost_mini_graph_ns;
    _Atomic uint64_t corr_boost_static_gather_ns;
    _Atomic uint64_t corr_boost_relaxation_ns;
    _Atomic uint64_t corr_boost_candidates_in;
    _Atomic uint64_t corr_boost_candidates_kept;
    _Atomic uint64_t corr_boost_mini_nodes;
    _Atomic uint64_t corr_boost_affected_rows;
    _Atomic uint64_t corr_boost_relaxation_rounds;
    _Atomic uint64_t corr_boost_relaxation_edge_attempts;
    _Atomic uint64_t corr_boost_relaxation_improvements;
    int       router_trace;
    _Atomic uint64_t router_shots;
    _Atomic uint64_t router_defects;
    _Atomic uint64_t router_level[16];
    _Atomic uint64_t router_components[3]; /* sizes 1, 2, >=3 */
    _Atomic uint64_t router_blossom_shots;
};

enum {
    MWPM_SPARSE_BLOSSOM = 0,
    MWPM_SPARSE_ROUTER_REFERENCE = 1,
    MWPM_SPARSE_REGION_REFERENCE = 2,
    MWPM_SPARSE_DIRECT_REFERENCE = 3
};

typedef struct {
    double key;
    uint32_t node;
    uint32_t src;
    uint32_t group;
} mwpm_front_item;

/* Persistent shortest-path frontier for one alternating forest.  The nearest
 * few labels from distinct top-level S regions are retained at each detector.
 * Region collisions are emitted while those labels propagate, so an edge
 * already materialised at a defect cannot hide the next region boundary.
 * Labels survive dual-only clock advances; the frontier is rebuilt only when
 * the S-region membership changes. */
typedef struct {
    double*   key;        /* nearest distinct-region labels per graph node */
    uint32_t* src;        /* defect slot that seeded each label */
    uint32_t* group;      /* top-level S blossom at frontier construction */
    uint64_t* obsm;       /* path observable mask from src to node */
    double*   seed;       /* seed value for each defect slot */
    uint32_t* signature;  /* S top-level blossom per slot, or zero */
    uint32_t* defect_of;  /* detector node -> defect slot this shot */
    mwpm_front_item* heap;
    size_t hn, hcap;
    size_t nnode;
    size_t nlabel;
    double clock;         /* common half-dual shift since frontier rebuild */
    int valid;
} mwpm_direct;

/* Per-thread scratch. */
typedef struct {
    uint8_t*  tile;      /* MWPM_TILE x ndet, shot-major syndrome scratch */
    uint64_t* packed;    /* sparse path: bit-packed shot-major syndromes */
    size_t    packed_words;
    uint32_t* defs;      /* lit detectors this shot */
    uint32_t* ids;       /* row index per defect in the active tables */
    uint32_t* defect_of; /* detector id -> live defect slot */
    uint16_t* degen_defect_of; /* compact accuracy-mode live slot */
    uint32_t* pairs;     /* chosen pairings, (slot, slot|UINT32_MAX) */
    uint32_t* work_pairs;/* terminal-graph matches before slot conversion */
    uint8_t*  flags;     /* per defect: boosted rows (correlated pass) */
    int64_t*  cert;      /* active boundary-dual left sides */
    size_t*   degen_seed_end; /* first unseeded arc in each live row */
    uint32_t* degen_columns; /* compact selected-column rows */
    size_t    dual_cap;
    uint32_t* parent;    /* union-find over defects, for the decomposition */
    uint32_t* member;    /* one component's defect slots, increasing */
    uint32_t* rows;      /* their rows in the active distance tables */
    uint8_t*  drop;      /* ndef x ndef: pairings the optimum never uses */
    size_t    drop_cap;  /* defects it is sized for */
    mwpm_blossom bl;
    moonlab_dem_boost boost;
    int       have_boost;
    moonlab_dem_local local;   /* sparse core: this shot's defect metric */
    int       have_local;
    moonlab_dem_router router; /* certified adaptive local discovery */
    int       have_router;
    moonlab_sb_engine* sparse_blossom; /* one reusable engine per worker */
    moonlab_sb_graph degen_graph;      /* compact active terminal graph */
    size_t degen_arc_capacity;
    mwpm_direct direct;        /* plain sparse core: fused matching frontier */
    uint64_t  router_shots;
    uint64_t  router_defects;
    uint64_t  router_level[16];
    uint64_t  router_components[3];
    uint64_t  router_blossom_shots;
    uint64_t  degen_shots, degen_certified, degen_fallback;
    uint64_t  degen_build_ns, degen_match_ns, degen_finish_ns;
    uint64_t  degen_seed_ns, degen_separator_ns;
    uint64_t  degen_seed_scans, degen_separator_scans, degen_dual_queries;
    uint64_t  corr_shots, corr_skipped, corr_pass2;
    uint64_t  corr_overlay_edges;
    uint64_t  corr_affected_defects, corr_total_defects;
    uint64_t  corr_pass1_ns, corr_mark_reweight_ns, corr_boost_build_ns;
    uint64_t  corr_pass2_ns, corr_finish_ns;
    moonlab_dem_boost_trace corr_boost_trace;
} mwpm_scratch;

static void mwpm_direct_free(mwpm_direct* x) {
    if (!x) return;
    free(x->key); free(x->src); free(x->group); free(x->obsm);
    free(x->seed); free(x->signature); free(x->defect_of); free(x->heap);
    memset(x, 0, sizeof(*x));
}

static int mwpm_direct_init(mwpm_direct* x, size_t nnode, size_t ndef_cap) {
    memset(x, 0, sizeof(*x));
    x->nnode = nnode;
    x->nlabel = ndef_cap < 4 ? ndef_cap : 4;
    x->key = (double*)malloc(x->nlabel * nnode * sizeof(double));
    x->src = (uint32_t*)malloc(x->nlabel * nnode * sizeof(uint32_t));
    x->group = (uint32_t*)malloc(x->nlabel * nnode * sizeof(uint32_t));
    x->obsm = (uint64_t*)malloc(x->nlabel * nnode * sizeof(uint64_t));
    x->seed = (double*)malloc(ndef_cap * sizeof(double));
    x->signature = (uint32_t*)malloc(ndef_cap * sizeof(uint32_t));
    x->defect_of = (uint32_t*)malloc(nnode * sizeof(uint32_t));
    x->hcap = 4 * nnode + 16;
    x->heap = (mwpm_front_item*)malloc(x->hcap * sizeof(mwpm_front_item));
    if (!x->key || !x->src || !x->group || !x->obsm || !x->seed ||
        !x->signature || !x->defect_of || !x->heap) {
        mwpm_direct_free(x);
        return -1;
    }
    for (size_t i = 0; i < nnode; i++) x->defect_of[i] = UINT32_MAX;
    return 0;
}

static void mwpm_scratch_free(mwpm_scratch* s) {
    if (!s) return;
    free(s->tile); free(s->packed);
    free(s->defs); free(s->ids); free(s->defect_of);
    free(s->degen_defect_of); free(s->pairs);
    free(s->work_pairs);
    free(s->flags); free(s->cert); free(s->degen_seed_end);
    free(s->degen_columns);
    free(s->parent); free(s->member); free(s->rows); free(s->drop);
    mb_free(&s->bl);
    if (s->have_boost) moonlab_dem_boost_free(&s->boost);
    if (s->have_local) moonlab_dem_local_free(&s->local);
    if (s->have_router) moonlab_dem_router_free(&s->router);
    moonlab_sb_engine_free(s->sparse_blossom);
    if (s->degen_graph.off) moonlab_sb_graph_free(&s->degen_graph);
    mwpm_direct_free(&s->direct);
    memset(s, 0, sizeof(*s));
}

static int mwpm_scratch_init(mwpm_scratch* s, const moonlab_mwpm_decoder_t* d) {
    memset(s, 0, sizeof(*s));
    const size_t nd = d->g.ndet ? d->g.ndet : 1;
    s->packed_words = (nd + 63) / 64;
    if (d->sparse)
        s->packed = (uint64_t*)malloc(MWPM_TILE * s->packed_words *
                                      sizeof(uint64_t));
    else
        s->tile = (uint8_t*)malloc(MWPM_TILE * nd);
    s->defs  = (uint32_t*)malloc(nd * sizeof(uint32_t));
    s->ids   = (uint32_t*)malloc(nd * sizeof(uint32_t));
    s->defect_of = (uint32_t*)malloc(nd * sizeof(uint32_t));
    s->degen_defect_of = (uint16_t*)malloc(nd * sizeof(uint16_t));
    s->pairs = (uint32_t*)malloc(2 * nd * sizeof(uint32_t));
    s->work_pairs = (uint32_t*)malloc(2 * nd * sizeof(uint32_t));
    s->flags = (uint8_t*)malloc(nd);
    s->cert = (int64_t*)malloc(nd * sizeof(int64_t));
    s->degen_seed_end = (size_t*)malloc(nd * sizeof(size_t));
    s->parent = (uint32_t*)malloc(nd * sizeof(uint32_t));
    s->member = (uint32_t*)malloc(nd * sizeof(uint32_t));
    s->rows = (uint32_t*)malloc(nd * sizeof(uint32_t));

    if ((!s->tile && !s->packed) || !s->defs || !s->ids || !s->defect_of ||
        !s->degen_defect_of ||
        !s->pairs || !s->work_pairs ||
        !s->flags || !s->cert || !s->degen_seed_end ||
        !s->parent || !s->member || !s->rows) {
        mwpm_scratch_free(s);
        return -1;
    }
    for (size_t i = 0; i < nd; i++) s->defect_of[i] = UINT32_MAX;
    if (d->sparse && d->sparse_path == MWPM_SPARSE_ROUTER_REFERENCE &&
        d->mode == MOONLAB_MWPM_MODE_PLAIN) {
        if (moonlab_dem_router_init(&s->router, &d->g) != 0) {
            mwpm_scratch_free(s);
            return -1;
        }
        s->have_router = 1;
    }
    if (d->sparse && d->sparse_path == MWPM_SPARSE_BLOSSOM &&
        (d->mode == MOONLAB_MWPM_MODE_PLAIN || d->accuracy_apsp)) {
        const moonlab_sb_graph* graph = &d->sb_graph;
        if (d->mode == MOONLAB_MWPM_MODE_DEGENERACY && d->accuracy_apsp) {
            s->degen_graph.nnode = d->g.ndet;
            s->degen_graph.off = (size_t*)calloc(d->g.ndet + 1,
                                                  sizeof(size_t));
            s->degen_graph.boundary_count = (uint32_t*)calloc(
                d->g.ndet, sizeof(uint32_t));
            s->degen_arc_capacity = 16;
            s->degen_graph.arc = (moonlab_sb_arc*)malloc(
                s->degen_arc_capacity * sizeof(moonlab_sb_arc));
            s->degen_graph.weight_scale = d->degen_sb_graph.weight_scale;
            s->degen_graph.terminal_only = 1;
            s->degen_graph.all_nodes_active = 1;
            if (!s->degen_graph.off || !s->degen_graph.boundary_count ||
                !s->degen_graph.arc) {
                mwpm_scratch_free(s);
                return -1;
            }
            if (!d->correlated) graph = &s->degen_graph;
        }
        s->sparse_blossom = moonlab_sb_engine_new(graph);
        if (!s->sparse_blossom) {
            mwpm_scratch_free(s);
            return -1;
        }
    }
    if (d->sparse && ((d->mode == MOONLAB_MWPM_MODE_DEGENERACY &&
        !d->accuracy_apsp) ||
        d->sparse_path == MWPM_SPARSE_REGION_REFERENCE)) {
        if (moonlab_dem_local_init(&s->local, &d->g) != 0) {
            mwpm_scratch_free(s);
            return -1;
        }
        s->have_local = 1;
    }
    if (d->sparse && d->mode == MOONLAB_MWPM_MODE_PLAIN &&
        d->sparse_path == MWPM_SPARSE_DIRECT_REFERENCE &&
        mwpm_direct_init(&s->direct, d->g.nnode, nd) != 0) {
        mwpm_scratch_free(s);
        return -1;
    }
    if (d->correlated) {
        const int boost_rc = d->sparse &&
                             d->mode == MOONLAB_MWPM_MODE_PLAIN
            ? moonlab_dem_boost_init_overlay(&s->boost, &d->g)
            : moonlab_dem_boost_init(&s->boost, &d->g, MWPM_PASS2_MAXT);
        if (boost_rc != 0) {
            mwpm_scratch_free(s);
            return -1;
        }
        if (d->accuracy_trace)
            s->boost.trace = &s->corr_boost_trace;
        s->boost.kernel_neon = d->boost_kernel_neon;
        s->have_boost = 1;
    }
    return 0;
}

/* The prune mask is square in the DEFECT count, which is a small fraction of
 * the detector count and unknown until the shot arrives.  Sizing it ndet x
 * ndet up front costs 593 MB per thread at d=29 for a shot that uses a few
 * megabytes of it, so it grows on demand instead. */
static int mwpm_ensure_drop(mwpm_scratch* s, size_t ndef) {
    if (ndef <= s->drop_cap) return 0;
    size_t c = s->drop_cap ? s->drop_cap : 64;
    while (c < ndef) c *= 2;
    uint8_t* n = (uint8_t*)realloc(s->drop, c * c);
    if (!n) return -1;
    s->drop = n;
    s->drop_cap = c;
    return 0;
}

static int mwpm_ensure_dual(mwpm_scratch* s, size_t ndef) {
    if (ndef <= s->dual_cap) return 0;
    size_t c = s->dual_cap ? s->dual_cap : 64;
    while (c < ndef) c *= 2;
    uint32_t* columns = (uint32_t*)realloc(
        s->degen_columns, c * c * sizeof(uint32_t));
    if (!columns) return -1;
    s->degen_columns = columns;
    s->dual_cap = c;
    return 0;
}

/* ------------------------------------------------------------------ */
/*  Direct sparse matching                                             */
/* ------------------------------------------------------------------ */

static int front_less(const mwpm_front_item* a, const mwpm_front_item* b) {
    if (a->key != b->key) return a->key < b->key;
    if (a->node != b->node) return a->node < b->node;
    if (a->group != b->group) return a->group < b->group;
    return a->src < b->src;
}

static int front_push(mwpm_direct* x, mwpm_front_item it) {
    if (x->hn == x->hcap) {
        const size_t nc = 2 * x->hcap;
        mwpm_front_item* p = (mwpm_front_item*)realloc(
            x->heap, nc * sizeof(mwpm_front_item));
        if (!p) return -1;
        x->heap = p;
        x->hcap = nc;
    }
    size_t i = x->hn++;
    x->heap[i] = it;
    while (i) {
        const size_t p = (i - 1) / 2;
        if (front_less(&x->heap[p], &x->heap[i])) break;
        mwpm_front_item t = x->heap[p];
        x->heap[p] = x->heap[i]; x->heap[i] = t;
        i = p;
    }
    return 0;
}

static mwpm_front_item front_pop(mwpm_direct* x) {
    mwpm_front_item r = x->heap[0];
    x->heap[0] = x->heap[--x->hn];
    size_t i = 0;
    for (;;) {
        const size_t a = 2 * i + 1, bb = a + 1;
        size_t m = i;
        if (a < x->hn && front_less(&x->heap[a], &x->heap[m])) m = a;
        if (bb < x->hn && front_less(&x->heap[bb], &x->heap[m])) m = bb;
        if (m == i) break;
        mwpm_front_item t = x->heap[m];
        x->heap[m] = x->heap[i]; x->heap[i] = t;
        i = m;
    }
    return r;
}

static int direct_ensure_labels(mwpm_direct* x, size_t need) {
    if (need <= x->nlabel) return 0;
    size_t nc = x->nlabel;
    while (nc < need) nc *= 2;
    double* key = (double*)realloc(
        x->key, nc * x->nnode * sizeof(double));
    if (!key) return -1;
    x->key = key;
    uint32_t* src = (uint32_t*)realloc(
        x->src, nc * x->nnode * sizeof(uint32_t));
    if (!src) return -1;
    x->src = src;
    uint32_t* group = (uint32_t*)realloc(
        x->group, nc * x->nnode * sizeof(uint32_t));
    if (!group) return -1;
    x->group = group;
    uint64_t* obsm = (uint64_t*)realloc(
        x->obsm, nc * x->nnode * sizeof(uint64_t));
    if (!obsm) return -1;
    x->obsm = obsm;
    x->nlabel = nc;
    x->valid = 0;
    return 0;
}

static int front_offer(mwpm_direct* x, uint32_t node, uint32_t group,
                       uint32_t src, double key, uint64_t obsm) {
    const size_t z = x->nlabel * (size_t)node;
    size_t slot = x->nlabel;
    for (size_t q = 0; q < x->nlabel; q++)
        if (x->group[z + q] == group) { slot = q; break; }
    if (slot < x->nlabel) {
        const double old = x->key[z + slot];
        if (key > old + 1e-7 ||
            (fabs(key - old) <= 1e-7 && src >= x->src[z + slot]))
            return 0;
    } else {
        if (key >= x->key[z + x->nlabel - 1] - 1e-7) return 0;
        slot = x->nlabel - 1;
    }
    x->key[z + slot] = key;
    x->src[z + slot] = src;
    x->group[z + slot] = group;
    x->obsm[z + slot] = obsm;
    while (slot > 0 &&
           (x->key[z + slot] < x->key[z + slot - 1] ||
            (x->key[z + slot] == x->key[z + slot - 1] &&
             x->group[z + slot] < x->group[z + slot - 1]))) {
        double dk = x->key[z + slot - 1];
        x->key[z + slot - 1] = x->key[z + slot];
        x->key[z + slot] = dk;
        uint32_t u = x->src[z + slot - 1];
        x->src[z + slot - 1] = x->src[z + slot];
        x->src[z + slot] = u;
        u = x->group[z + slot - 1];
        x->group[z + slot - 1] = x->group[z + slot];
        x->group[z + slot] = u;
        uint64_t o = x->obsm[z + slot - 1];
        x->obsm[z + slot - 1] = x->obsm[z + slot];
        x->obsm[z + slot] = o;
        slot--;
    }
    mwpm_front_item it = {key, node, src, group};
    return front_push(x, it) == 0 ? 1 : -1;
}

static size_t front_current_index(const mwpm_direct* x,
                                  const mwpm_front_item* it) {
    const size_t z = x->nlabel * (size_t)it->node;
    for (size_t q = 0; q < x->nlabel; q++)
        if (x->group[z + q] == it->group && x->src[z + q] == it->src &&
            fabs(x->key[z + q] - it->key) <= 1e-7)
            return z + q;
    return SIZE_MAX;
}

/* Synchronise the shortest-path frontier with the current alternating
 * forest.  Growing the forest only adds seeds to the live heap.  A blossom
 * contraction/expansion changes group identities and is the sole reason to
 * rebuild; dual-only clock advances preserve every nearest-source ordering.
 */
static int direct_frontier_sync(const moonlab_mwpm_decoder_t* d,
                                mwpm_scratch* s, size_t ndef) {
    mwpm_blossom* b = &s->bl;
    mwpm_direct* x = &s->direct;
    int rebuild = !x->valid;
    for (size_t i = 0; i < ndef; i++) {
        const int top = b->st[(int)i + 1];
        const uint32_t sig = (top && b->S[top] == 0) ? (uint32_t)top : 0u;
        if (x->valid && x->signature[i] && x->signature[i] != sig)
            rebuild = 1;
    }
    if (rebuild) {
        for (size_t i = 0; i < x->nlabel * x->nnode; i++) {
            x->key[i] = 1e300;
            x->src[i] = UINT32_MAX;
            x->group[i] = UINT32_MAX;
            x->obsm[i] = 0;
        }
        memset(x->signature, 0, ndef * sizeof(uint32_t));
        x->hn = 0;
        x->clock = 0.0;
    }

    for (size_t i = 0; i < ndef; i++) {
        const int top = b->st[(int)i + 1];
        const uint32_t sig = (top && b->S[top] == 0) ? (uint32_t)top : 0u;
        if (!sig || x->signature[i] == sig) continue;
        const double bd = d->direct_bd[s->defs[i]];
        if (bd >= 1e300) continue;
        const int64_t qb = (int64_t)llround(bd * MWPM_SCALE);
        x->seed[i] = 0.5 * (double)b->lab[(int)i + 1]
                   - 2.0 * (double)qb + x->clock;
        x->signature[i] = sig;
        const int r = front_offer(x, s->defs[i], sig,
                                  (uint32_t)i, x->seed[i], 0);
        if (r < 0) return -1;
    }
    x->valid = 1;
    return 0;
}

static void direct_set_repr(mwpm_blossom* b, int a, int bb,
                            int eu, int ev, int64_t w) {
    if (!a || !bb || a == bb || w <= 0) return;
    const size_t ab = (size_t)a * (size_t)b->W + (size_t)bb;
    if (b->gw[ab] > 0 && mb_ed_at(b, a, bb) <= mb_ed(b, eu, ev)) return;
    b->gu[ab] = eu; b->gv[ab] = ev; b->gw[ab] = w;
    const size_t ba = (size_t)bb * (size_t)b->W + (size_t)a;
    b->gu[ba] = ev; b->gv[ba] = eu; b->gw[ba] = w;
}

/* Dynamic edges can arrive after blossoms have contracted.  Rebuild their
 * representative rows from the original sparse edge block so every active
 * top-level node sees the new edge without restarting the dual system. */
static void direct_rebuild_blossom_rows(mwpm_blossom* b) {
    for (int bl = b->n + 1; bl <= b->cap_x; bl++)
        for (int x = 1; x <= b->cap_x; x++) {
            const size_t bx = (size_t)bl * (size_t)b->W + (size_t)x;
            const size_t xb = (size_t)x * (size_t)b->W + (size_t)bl;
            b->gw[bx] = b->gw[xb] = 0;
        }
    /* Re-derive every active blossom representative from the authoritative
     * original-edge block.  Dynamic edges may arrive after contraction and
     * expansions can expose nested children again; rebuilding only the
     * current top-level rows loses one of those two cases.  ffrom[bl][u] is
     * nonzero exactly when active blossom bl contains original vertex u. */
    for (int u = 1; u <= b->n; u++)
        for (int v = u + 1; v <= b->n; v++) {
            const size_t uv = (size_t)u * (size_t)b->W + (size_t)v;
            if (b->gw[uv] <= 0) continue;
            direct_set_repr(b, u, v, u, v, b->gw[uv]);
            for (int a = b->n + 1; a <= b->nx; a++) {
                if (!b->st[a] ||
                    !b->ffrom[(size_t)a * (size_t)b->FW + (size_t)u])
                    continue;
                direct_set_repr(b, a, v, u, v, b->gw[uv]);
                for (int bb = b->n + 1; bb <= b->nx; bb++) {
                    if (!b->st[bb] || a == bb ||
                        !b->ffrom[(size_t)bb * (size_t)b->FW + (size_t)v])
                        continue;
                    direct_set_repr(b, a, bb, u, v, b->gw[uv]);
                }
            }
            for (int bb = b->n + 1; bb <= b->nx; bb++)
                if (b->st[bb] &&
                    b->ffrom[(size_t)bb * (size_t)b->FW + (size_t)v])
                    direct_set_repr(b, u, bb, u, v, b->gw[uv]);
        }
}

static int direct_add_original_edge(mwpm_blossom* b, int u, int v,
                                    int64_t saving, double plain,
                                    uint64_t obsm) {
    const size_t uv = (size_t)u * (size_t)b->W + (size_t)v;
    if (b->gw[uv] >= saving) return 0;
    b->gu[uv] = u; b->gv[uv] = v; b->gw[uv] = saving;
    b->gplain[uv] = plain; b->gobsm[uv] = obsm;
    const size_t vu = (size_t)v * (size_t)b->W + (size_t)u;
    b->gu[vu] = v; b->gv[vu] = u; b->gw[vu] = saving;
    b->gplain[vu] = plain; b->gobsm[vu] = obsm;
    return 1;
}

/* Price one realised graph path between two live S regions.  The path need
 * not be shortest: inserting it is always dual-feasible and a later, shorter
 * collision replaces it.  Dijkstra's ordered frontier guarantees that the
 * first path capable of beating the next visible blossom event is seen in
 * time. */
static int direct_price_pair(const moonlab_mwpm_decoder_t* d,
                             mwpm_scratch* s, uint32_t i, uint32_t j,
                             double plain, uint64_t obsm, int64_t limit) {
    mwpm_blossom* b = &s->bl;
    if (i == j) return 0;
    const int u = (int)i + 1, v = (int)j + 1;
    const int tu = b->st[u], tv = b->st[v];
    if (!tu || !tv || tu == tv || b->S[tu] != 0 || b->S[tv] != 0)
        return 0;
    const int64_t qd = (int64_t)llround(plain * MWPM_SCALE);
    const int64_t bi = (int64_t)llround(
        d->direct_bd[s->defs[i]] * MWPM_SCALE);
    const int64_t bj = (int64_t)llround(
        d->direct_bd[s->defs[j]] * MWPM_SCALE);
    const int64_t saving = bi + bj - qd;
    if (saving <= 0) return 0;
    const int64_t w = 2 * saving;
    const int64_t slack = b->lab[u] + b->lab[v] - 2 * w;
    if (slack < 0) {
        (void)direct_add_original_edge(b, u, v, w, plain, obsm);
        return -2;
    }
    if (slack / 2 > limit ||
        b->gw[(size_t)u * (size_t)b->W + (size_t)v] >= w)
        return 0;
    return direct_add_original_edge(b, u, v, w, plain, obsm);
}

static int direct_price_free(const moonlab_mwpm_decoder_t* d,
                             mwpm_scratch* s, uint32_t i, uint32_t j,
                             double plain, uint64_t obsm, int64_t limit) {
    mwpm_blossom* b = &s->bl;
    if (i == j) return 0;
    const int u = (int)i + 1, v = (int)j + 1;
    const int tu = b->st[u], tv = b->st[v];
    if (!tu || !tv || b->S[tu] != 0 || b->S[tv] != -1) return 0;
    const int64_t qd = (int64_t)llround(plain * MWPM_SCALE);
    const int64_t bi = (int64_t)llround(
        d->direct_bd[s->defs[i]] * MWPM_SCALE);
    const int64_t bj = (int64_t)llround(
        d->direct_bd[s->defs[j]] * MWPM_SCALE);
    const int64_t saving = bi + bj - qd;
    if (saving <= 0) return 0;
    const int64_t w = 2 * saving;
    const int64_t slack = b->lab[u] + b->lab[v] - 2 * w;
    if (slack < 0) {
        (void)direct_add_original_edge(b, u, v, w, plain, obsm);
        return -2;
    }
    if (slack > limit ||
        b->gw[(size_t)u * (size_t)b->W + (size_t)v] >= w)
        return 0;
    return direct_add_original_edge(b, u, v, w, plain, obsm);
}

/* Advance the persistent graph frontier only far enough to certify that no
 * undiscovered metric edge fires before `limit`, the next event already
 * visible to the blossom.  This is the fused engine's central invariant:
 * graph growth and dual growth share one clock, rather than completing a
 * shortest-path pass and handing a graph to a second solver. */
static int direct_discover(const moonlab_mwpm_decoder_t* d, mwpm_scratch* s,
                           size_t ndef, int64_t limit) {
    /* If target j already has deg(j) materialised neighbours, a hidden
     * cheapest admissible source can sit behind those deg(j) groups and j's
     * own (excluded) group.  Retaining max_degree+2 labels is therefore a
     * certificate: if a shorter hidden source were pruned, one of the labels
     * ahead of it would itself expose an equally early missing edge. */
    size_t max_degree = 0;
    for (int u = 1; u <= s->bl.n; u++) {
        size_t degree = 0;
        for (int v = 1; v <= s->bl.n; v++)
            if (s->bl.gw[(size_t)u * (size_t)s->bl.W + (size_t)v] > 0)
                degree++;
        if (degree > max_degree) max_degree = degree;
    }
    size_t need = max_degree + 2;
    if (need > ndef) need = ndef;
    if (need > 8) need = 8;
    if (direct_ensure_labels(&s->direct, need) != 0) return -1;
    if (direct_frontier_sync(d, s, ndef) != 0) return -1;
    mwpm_blossom* b = &s->bl;
    mwpm_direct* x = &s->direct;
    int added_any = 0;

    while (x->hn) {
        double min_s = 1e300, min_free = 1e300;
        for (size_t j = 0; j < ndef; j++) {
            const int top = b->st[(int)j + 1];
            if (!top || b->S[top] == 1) continue;
            const int64_t qb = (int64_t)llround(
                d->direct_bd[s->defs[j]] * MWPM_SCALE);
            const double term = 0.5 * (double)b->lab[(int)j + 1]
                              - 2.0 * (double)qb;
            if (b->S[top] == 0) {
                if (term < min_s) min_s = term;
            } else if (term < min_free) {
                min_free = term;
            }
        }
        const double head = x->heap[0].key - x->clock;
        double bound = head + min_s;
        const double free_bound = 2.0 * (head + min_free);
        if (free_bound < bound) bound = free_bound;
        /* Exact path rounding can lower the integer event by at most a
         * handful of quanta; retain that margin in the certificate. */
        if (bound >= (double)limit + 4.0) break;

        const mwpm_front_item it = front_pop(x);
        const size_t zi = front_current_index(x, &it);
        if (zi == SIZE_MAX) continue;
        const uint64_t ou = x->obsm[zi];

        {
            const size_t zn0 = x->nlabel * (size_t)it.node;
            for (size_t a = 0; a < x->nlabel; a++) {
                const size_t zn = zn0 + a;
                if (x->group[zn] == UINT32_MAX ||
                    x->group[zn] == it.group) continue;
                const uint32_t j = x->src[zn];
                const double path_q = (it.key - x->seed[it.src])
                                    + (x->key[zn] - x->seed[j]);
                if (path_q < -1e-6) return -1;
                const int r = direct_price_pair(
                    d, s, it.src, j, path_q / (2.0 * MWPM_SCALE),
                    ou ^ x->obsm[zn], limit);
                if (r < 0) return r;
                if (r > 0) added_any = 1;
            }
        }
        {
            const uint32_t j = x->defect_of[it.node];
            if (j != UINT32_MAX) {
                const double path_q = it.key - x->seed[it.src];
                if (path_q < -1e-6) return -1;
                int r;
                const int top = b->st[(int)j + 1];
                if (top && b->S[top] == 0)
                    r = direct_price_pair(
                        d, s, it.src, j,
                        path_q / (2.0 * MWPM_SCALE), ou, limit);
                else
                    r = direct_price_free(
                        d, s, it.src, j,
                        path_q / (2.0 * MWPM_SCALE), ou, limit);
                if (r < 0) return r;
                if (r > 0) added_any = 1;
            }
        }
        for (size_t q = d->g.adj_off[it.node];
             q < d->g.adj_off[it.node + 1]; q++) {
            const uint32_t e = d->g.adj_edge[q];
            const uint32_t v = d->g.ea[e] == it.node
                             ? d->g.eb[e] : d->g.ea[e];
            if (v >= d->g.ndet) continue;
            const double edge_q = 2.0 * d->g.ewt[e] * MWPM_SCALE;
            const size_t zv0 = x->nlabel * (size_t)v;
            for (size_t a = 0; a < x->nlabel; a++) {
                const size_t zv = zv0 + a;
                if (x->group[zv] == UINT32_MAX ||
                    x->group[zv] == it.group) continue;
                const uint32_t j = x->src[zv];
                const double path_q = (it.key - x->seed[it.src]) + edge_q
                                    + (x->key[zv] - x->seed[j]);
                if (path_q < -1e-6) return -1;
                const int rr = direct_price_pair(
                    d, s, it.src, j, path_q / (2.0 * MWPM_SCALE),
                    ou ^ d->g.eobs[e] ^ x->obsm[zv], limit);
                if (rr < 0) return rr;
                if (rr > 0) added_any = 1;
            }
            const double nk = it.key + edge_q;
            const int r = front_offer(x, v, it.group, it.src, nk,
                                      ou ^ d->g.eobs[e]);
            if (r < 0) return r;
        }
    }
    if (!added_any) return 0;
    direct_rebuild_blossom_rows(b);
    for (int xnode = 1; xnode <= b->nx; xnode++)
        if (b->st[xnode] == xnode) mb_set_slack(b, xnode);
    return 1;
}

/* One augmentation of maximum-weight (not necessarily perfect) matching on
 * the dynamically priced positive-savings graph. */
static int mb_matching_direct(mwpm_blossom* b,
                              const moonlab_mwpm_decoder_t* d,
                              mwpm_scratch* s, size_t ndef) {
    for (int x = 0; x <= b->nx; x++) { b->S[x] = -1; b->slack[x] = 0; }
    b->qh = b->qt = 0;
    for (int x = 1; x <= b->nx; x++)
        if (b->st[x] == x && !b->mate[x]) {
            b->pa[x] = 0; b->S[x] = 0; mb_qpush(b, x);
        }
    if (b->qh == b->qt) return 0;
    s->direct.valid = 0;

    for (int round = 0; round <= MWPM_MAX_ROUNDS * (b->n + 1); round++) {
        while (b->qh < b->qt) {
            const int u = b->q[b->qh++];
            if (b->S[b->st[u]] == 1) continue;
            for (int v = 1; v <= b->n; v++) {
                const size_t uv = (size_t)u * (size_t)b->W + (size_t)v;
                if (b->gw[uv] <= 0 || b->st[u] == b->st[v]) continue;
                if (mb_ed(b, b->gu[uv], b->gv[uv]) == 0) {
                    if (mb_on_found_edge(b, b->gu[uv], b->gv[uv])) return 1;
                } else {
                    mb_update_slack(b, u, b->st[v]);
                }
            }
        }

        int64_t visible = INT64_MAX;
        for (int bl = b->n + 1; bl <= b->nx; bl++)
            if (b->st[bl] == bl && b->S[bl] == 1 && b->lab[bl] / 2 < visible)
                visible = b->lab[bl] / 2;
        for (int x = 1; x <= b->nx; x++)
            if (b->st[x] == x && b->slack[x]) {
                const int64_t e = mb_ed_at(b, b->slack[x], x);
                if (b->S[x] == -1) { if (e < visible) visible = e; }
                else if (b->S[x] == 0 && e / 2 < visible) visible = e / 2;
            }
        for (int u = 1; u <= b->n; u++)
            if (b->S[b->st[u]] == 0 && b->lab[u] < visible)
                visible = b->lab[u];

        const int found = direct_discover(d, s, ndef, visible);
        if (found < 0) return found;
        {
            int transitioned = 0;
            for (int x = 1; x <= b->nx; x++)
                if (b->st[x] == x && b->S[x] != 1 && b->slack[x] &&
                    b->st[b->slack[x]] != x &&
                    mb_ed_at(b, b->slack[x], x) == 0) {
                    const size_t sx = (size_t)b->slack[x] * (size_t)b->W
                                    + (size_t)x;
                    if (mb_on_found_edge(b, b->gu[sx], b->gv[sx])) return 1;
                    transitioned = 1;
                    break;
                }
            if (transitioned || b->qh < b->qt) {
                s->direct.valid = 0;
                continue;
            }
        }

        int64_t delta = INT64_MAX;
        for (int bl = b->n + 1; bl <= b->nx; bl++)
            if (b->st[bl] == bl && b->S[bl] == 1 && b->lab[bl] / 2 < delta)
                delta = b->lab[bl] / 2;
        for (int x = 1; x <= b->nx; x++)
            if (b->st[x] == x && b->slack[x]) {
                const int64_t e = mb_ed_at(b, b->slack[x], x);
                if (e < 0) return -1;
                if (b->S[x] == -1) { if (e < delta) delta = e; }
                else if (b->S[x] == 0) { if (e / 2 < delta) delta = e / 2; }
            }
        for (int u = 1; u <= b->n; u++)
            if (b->S[b->st[u]] == 0 && b->lab[u] <= delta)
                return 0; /* this exposed root has reached zero dual */
        if (delta == 0) {
            int expanded = 0;
            for (int bl = b->n + 1; bl <= b->nx; bl++)
                if (b->st[bl] == bl && b->S[bl] == 1 && b->lab[bl] == 0) {
                    mb_expand_blossom(b, bl);
                    expanded = 1;
                }
            if (!expanded) return -1;
            direct_rebuild_blossom_rows(b);
            for (int x = 1; x <= b->nx; x++)
                if (b->st[x] == x) mb_set_slack(b, x);
            s->direct.valid = 0;
            continue;
        }
        if (delta == INT64_MAX || delta < 0) return -1;

        for (int u = 1; u <= b->n; u++) {
            if (b->S[b->st[u]] == 0) b->lab[u] -= delta;
            else if (b->S[b->st[u]] == 1) b->lab[u] += delta;
        }
        s->direct.clock += 0.5 * (double)delta;
        for (int bl = b->n + 1; bl <= b->nx; bl++)
            if (b->st[bl] == bl) {
                if (b->S[bl] == 0) b->lab[bl] += delta * 2;
                else if (b->S[bl] == 1) b->lab[bl] -= delta * 2;
            }
        b->qh = b->qt = 0;
        for (int x = 1; x <= b->nx; x++)
            if (b->st[x] == x && b->slack[x] && b->st[b->slack[x]] != x &&
                mb_ed_at(b, b->slack[x], x) == 0) {
                const size_t sx = (size_t)b->slack[x] * (size_t)b->W
                                + (size_t)x;
                if (mb_on_found_edge(b, b->gu[sx], b->gv[sx])) return 1;
            }
        for (int bl = b->n + 1; bl <= b->nx; bl++)
            if (b->st[bl] == bl && b->S[bl] == 1 && b->lab[bl] == 0) {
                mb_expand_blossom(b, bl);
                s->direct.valid = 0;
            }
        if (!s->direct.valid) {
            direct_rebuild_blossom_rows(b);
            for (int x = 1; x <= b->nx; x++)
                if (b->st[x] == x) mb_set_slack(b, x);
        }
    }
    return -1;
}

static void direct_reset_matching(mwpm_blossom* b, int64_t initial) {
    b->nx = b->n;
    for (int u = 0; u <= b->cap_x; u++) {
        b->st[u] = (u <= b->n) ? u : 0;
        b->mate[u] = 0;
        b->fl_len[u] = 0;
        b->lab[u] = (u && u <= b->n) ? initial : 0;
    }
    for (int u = 1; u <= b->n; u++)
        for (int v = 1; v <= b->n; v++)
            b->ffrom[(size_t)u * (size_t)b->FW + (size_t)v]
                = (u == v) ? u : 0;
}

static int mwpm_direct_match(const moonlab_mwpm_decoder_t* d,
                             mwpm_scratch* s, size_t ndef,
                             size_t* npairs_out, uint64_t* obs_out,
                             double* weight_out) {
    mwpm_blossom* b = &s->bl;
    if (ndef > (size_t)INT32_MAX || mb_ensure(b, (int)ndef) != 0) return -1;
    b->n = (int)ndef;
    b->nx = b->n;
    const size_t matrix = (size_t)b->W * (size_t)b->W;
    memset(b->gw, 0, matrix * sizeof(int64_t));
    memset(b->gplain, 0, matrix * sizeof(double));
    memset(b->gobsm, 0, matrix * sizeof(uint64_t));
    int64_t hi = 0, hi2 = 0;
    for (size_t i = 0; i < ndef; i++) {
        const double bd = d->direct_bd[s->defs[i]];
        if (bd >= 1e300) return -1;
        const int64_t q = (int64_t)llround(bd * MWPM_SCALE);
        if (q >= hi) { hi2 = hi; hi = q; }
        else if (q > hi2) hi2 = q;
    }
    /* Double savings once more so every S-S slack is even.  The blossom
     * implementation stores doubled duals and takes half an S-S slack; this
     * extra exact factor prevents an integer half-step from truncating to a
     * zero clock advance. */
    const int64_t initial = 2 * (hi + hi2);
    direct_reset_matching(b, initial);
    b->naugment = b->nblossom = b->nexpand = 0;
    s->direct.valid = 0;
    for (size_t i = 0; i < ndef; i++)
        s->direct.defect_of[s->defs[i]] = (uint32_t)i;
    size_t nrestart = 0;
    for (;;) {
        const int r = mb_matching_direct(b, d, s, ndef);
        if (r > 0) continue;
        if (r == -2 && nrestart++ < ndef * ndef) {
            direct_reset_matching(b, initial);
            s->direct.valid = 0;
            continue;
        }
        if (r < 0) {
            for (size_t i = 0; i < ndef; i++)
                s->direct.defect_of[s->defs[i]] = UINT32_MAX;
            return -1;
        }
        break;
    }
    size_t np = 0;
    uint64_t obs = 0;
    double weight = 0.0;
    for (size_t i = 0; i < ndef; i++) {
        const int partner = b->mate[(int)i + 1] - 1;
        if (partner < 0) {
            obs ^= d->direct_bo[s->defs[i]];
            weight += d->direct_bd[s->defs[i]];
            s->pairs[2 * np] = (uint32_t)i;
            s->pairs[2 * np + 1] = UINT32_MAX;
            np++;
        } else if ((size_t)partner > i) {
            const size_t uv = ((size_t)i + 1) * (size_t)b->W
                            + (size_t)partner + 1;
            obs ^= b->gobsm[uv];
            weight += b->gplain[uv];
            s->pairs[2 * np] = (uint32_t)i;
            s->pairs[2 * np + 1] = (uint32_t)partner;
            np++;
        }
    }
    *npairs_out = np;
    *obs_out = obs;
    if (weight_out) *weight_out = weight;
    for (size_t i = 0; i < ndef; i++)
        s->direct.defect_of[s->defs[i]] = UINT32_MAX;
    return 0;
}

/* Cost of pairing defect slots i and j, and of sending slot i to the
 * boundary, in the decoder's scoring metric.  Degeneracy mode subtracts the
 * log path multiplicity: a pairing realisable in N equally cheap ways is N
 * times as probable, and -ln P = w - ln N. */
static inline double mwpm_cost_pair(const moonlab_dem_dctx* c, int degen,
                                    uint32_t a, uint32_t b) {
    const size_t k = (size_t)a * c->stride + (size_t)b;
    return degen ? c->dist[k] - c->lm[k] : c->dist[k];
}

static inline double mwpm_cost_bnd(const moonlab_dem_dctx* c, int degen,
                                   uint32_t a) {
    return degen ? c->bd[a] - c->blm[a] : c->bd[a];
}

/*
 * Exact minimum-weight resolution of the defect subset `rows` (dctx row
 * indices, k of them) against the distance context `c`.
 *
 * The problem is to split the defects into pairs and singletons, a pair
 * costing the shortest-path weight between its members and a singleton the
 * weight to the nearest boundary.  The textbook encoding gives every defect
 * its own virtual boundary partner and matches 2k vertices; this one matches
 * k, because the count of singletons has the same parity as k.
 *
 * For even k the singletons come in pairs, so a pairing that sends both its
 * members to the boundary is indistinguishable from any other matched pair.
 * Give edge (i, j) the cost min(pair cost, boundary cost of i + boundary
 * cost of j) and a minimum-weight perfect matching on k vertices is exactly
 * the minimum-cost resolution: each matched edge independently reports
 * whichever of the two readings was cheaper.  For odd k one singleton is
 * left over, so a single extra vertex is added that connects to defect i at
 * i's boundary cost and absorbs it.
 *
 * Halving the vertex count is worth eight times the matching work in an
 * O(V^3) matcher, and it is the same optimum: the encodings are in cost
 * preserving bijection.
 *
 * Pairings are written to `pairs` in LOCAL indices, with UINT32_MAX marking
 * a boundary partner.
 */
static int mwpm_match_group(mwpm_blossom* b, const moonlab_dem_dctx* c,
                            int degen, const uint32_t* rows, size_t k,
                            uint32_t* pairs, size_t* npairs_out,
                            uint64_t* obs_out) {
    const int odd = (int)(k & 1u);
    const int nv = (int)k + odd;          /* the spare absorbs the leftover */
    const int vz = (int)k + 1;            /* its 1-based index, if present */
    if (mb_ensure(b, nv) != 0) return -1;
    b->n = nv;

    /* Pass one: collect the finite costs so the offset can be chosen. */
    double cmin = 1e300, cmax = -1e300;
    int any_unreachable = 0;
    for (size_t i = 0; i < k; i++) {
        const double bi = (c->bd[rows[i]] >= 1e300)
                        ? 1e300 : mwpm_cost_bnd(c, degen, rows[i]);
        if (odd) {
            if (bi >= 1e300) any_unreachable = 1;
            else { if (bi < cmin) cmin = bi; if (bi > cmax) cmax = bi; }
        }
        for (size_t j = i + 1; j < k; j++) {
            const size_t q = (size_t)rows[i] * c->stride + (size_t)rows[j];
            double v = (c->dist[q] >= 1e300)
                     ? 1e300 : mwpm_cost_pair(c, degen, rows[i], rows[j]);
            const double bj = (c->bd[rows[j]] >= 1e300)
                            ? 1e300 : mwpm_cost_bnd(c, degen, rows[j]);
            if (bi < 1e300 && bj < 1e300 && bi + bj < v) v = bi + bj;
            if (v >= 1e300) { any_unreachable = 1; continue; }
            if (v < cmin) cmin = v;
            if (v > cmax) cmax = v;
        }
    }
    if (cmin > cmax) { cmin = 0.0; cmax = 0.0; }
    int64_t qmin = (int64_t)llround(cmin * MWPM_SCALE);
    int64_t qmax = (int64_t)llround(cmax * MWPM_SCALE);
    /* A pair with no finite route anywhere still has to be matched, so its
     * edge carries a penalty that no alternative can beat.  Only a
     * disconnected error model produces one. */
    int64_t pen = qmax;
    if (any_unreachable) {
        pen = qmax + 1 + (int64_t)(k + 1) * (qmax - qmin + 1);
        qmax = pen;
    }
    /* BASE makes every weight positive and every extra matched edge worth
     * more than any cost difference, so maximum weight forces perfection. */
    const int64_t base = qmax + 1 + (int64_t)(k + 1) * (qmax - qmin + 1);

    for (int u = 0; u <= nv; u++) {
        for (int v = 0; v <= nv; v++) {
            const size_t q = (size_t)u * (size_t)b->W + (size_t)v;
            b->gu[q] = u; b->gv[q] = v; b->gw[q] = 0;
        }
    }
#define MB_SET(uu, vv, ww) do {                                            \
        const int64_t w_ = (ww);                                           \
        b->gw[(size_t)(uu) * (size_t)b->W + (size_t)(vv)] = w_;            \
        b->gw[(size_t)(vv) * (size_t)b->W + (size_t)(uu)] = w_;            \
    } while (0)
    for (size_t i = 0; i < k; i++) {
        const double bi = (c->bd[rows[i]] >= 1e300)
                        ? 1e300 : mwpm_cost_bnd(c, degen, rows[i]);
        if (odd)
            MB_SET((int)i + 1, vz,
                   base - (bi >= 1e300 ? pen
                                       : (int64_t)llround(bi * MWPM_SCALE)));
        for (size_t j = i + 1; j < k; j++) {
            const size_t q = (size_t)rows[i] * c->stride + (size_t)rows[j];
            double v = (c->dist[q] >= 1e300)
                     ? 1e300 : mwpm_cost_pair(c, degen, rows[i], rows[j]);
            const double bj = (c->bd[rows[j]] >= 1e300)
                            ? 1e300 : mwpm_cost_bnd(c, degen, rows[j]);
            if (bi < 1e300 && bj < 1e300 && bi + bj < v) v = bi + bj;
            MB_SET((int)i + 1, (int)j + 1,
                   base - (v >= 1e300 ? pen
                                      : (int64_t)llround(v * MWPM_SCALE)));
        }
    }
#undef MB_SET

    if (mb_solve(b) != 0) return -1;

    uint64_t obs = 0;
    size_t np = 0;
    for (size_t i = 0; i < k; i++) {
        const int partner = b->mate[(int)i + 1] - 1;   /* to 0-based */
        if (partner >= (int)k) {          /* absorbed by the spare vertex */
            obs ^= c->bo[rows[i]];
            pairs[2 * np] = (uint32_t)i;
            pairs[2 * np + 1] = UINT32_MAX;
            np++;
            continue;
        }
        if ((size_t)partner < i) continue;
        /* Read the matched edge back the way it was priced: whichever of
         * the two options was cheaper is the one the cost represents. */
        const size_t j = (size_t)partner;
        const size_t q = (size_t)rows[i] * c->stride + (size_t)rows[j];
        const double v = (c->dist[q] >= 1e300)
                       ? 1e300 : mwpm_cost_pair(c, degen, rows[i], rows[j]);
        const double bi = (c->bd[rows[i]] >= 1e300)
                        ? 1e300 : mwpm_cost_bnd(c, degen, rows[i]);
        const double bj = (c->bd[rows[j]] >= 1e300)
                        ? 1e300 : mwpm_cost_bnd(c, degen, rows[j]);
        if (bi < 1e300 && bj < 1e300 && bi + bj < v) {
            obs ^= c->bo[rows[i]] ^ c->bo[rows[j]];
            pairs[2 * np] = (uint32_t)i;
            pairs[2 * np + 1] = UINT32_MAX;
            np++;
            pairs[2 * np] = (uint32_t)j;
            pairs[2 * np + 1] = UINT32_MAX;
            np++;
        } else {
            obs ^= c->obsm[(size_t)rows[i] * c->stride + (size_t)rows[j]];
            pairs[2 * np] = (uint32_t)i;
            pairs[2 * np + 1] = (uint32_t)j;
            np++;
        }
    }
    *npairs_out = np;
    *obs_out = obs;
    return 0;
}

/* Solve the current sparse region graph only to obtain a dual certificate.
 * Missing defect edges are priced as the already-present alternative of
 * sending both endpoints to the boundary.  Consequently the BASE and all
 * vertex labels stay in the same cost space as columns are added.  For an
 * omitted pair (i,j), `two_alpha[i] + two_alpha[j]` is twice the largest
 * quantised pair cost allowed by the vertex part of the dual constraint;
 * graph growth searches for a path below that value.  Blossom duals are
 * non-negative, so using only the vertex part can add an unnecessary column
 * inside a blossom but can never miss a violating one. */
int moonlab_mwpm_dual_solve(moonlab_mwpm_dual_state* s,
                            const double* dist, const double* lm,
                            const double* bd, const double* blm,
                            size_t stride, size_t ndef, int degen,
                            int64_t* two_alpha, uint64_t stats[3]) {
    if (!s || !dist || !lm || !bd || !blm || !two_alpha || ndef == 0 ||
        ndef > (size_t)(INT32_MAX - 1)) return -1;
    mwpm_blossom* b = &s->bl;
    const int odd = (int)(ndef & 1u);
    const int nv = (int)ndef + odd;
    const int vz = (int)ndef + 1;
    if (mb_ensure(b, nv) != 0) return -1;
    b->n = nv;

    double cmin = 1e300, cmax = -1e300;
    int any_unreachable = 0;
    for (size_t i = 0; i < ndef; i++) {
        const double bi = bd[i] >= 1e300 ? 1e300
                                        : (degen ? bd[i] - blm[i] : bd[i]);
        if (odd) {
            if (bi >= 1e300) any_unreachable = 1;
            else { if (bi < cmin) cmin = bi; if (bi > cmax) cmax = bi; }
        }
        for (size_t j = i + 1; j < ndef; j++) {
            const double bj = bd[j] >= 1e300 ? 1e300
                                            : (degen ? bd[j] - blm[j] : bd[j]);
            const size_t q = i * stride + j;
            double v = dist[q] >= 1e300 ? 1e300
                         : (degen ? dist[q] - lm[q] : dist[q]);
            if (bi < 1e300 && bj < 1e300 && bi + bj < v) v = bi + bj;
            if (v >= 1e300) { any_unreachable = 1; continue; }
            if (v < cmin) cmin = v;
            if (v > cmax) cmax = v;
        }
    }
    if (cmin > cmax) cmin = cmax = 0.0;
    const int64_t qmin = (int64_t)llround(cmin * MWPM_SCALE);
    int64_t qmax = (int64_t)llround(cmax * MWPM_SCALE);
    int64_t pen = qmax;
    if (any_unreachable) {
        pen = qmax + 1 + (int64_t)(ndef + 1) * (qmax - qmin + 1);
        qmax = pen;
    }
    const int64_t base = qmax + 1
                       + (int64_t)(ndef + 1) * (qmax - qmin + 1);

    for (int u = 0; u <= nv; u++)
        for (int v = 0; v <= nv; v++) {
            const size_t q = (size_t)u * (size_t)b->W + (size_t)v;
            b->gu[q] = u; b->gv[q] = v; b->gw[q] = 0;
        }
#define DUAL_SET(uu, vv, ww) do {                                          \
        const int64_t w_ = (ww);                                           \
        b->gw[(size_t)(uu) * (size_t)b->W + (size_t)(vv)] = w_;            \
        b->gw[(size_t)(vv) * (size_t)b->W + (size_t)(uu)] = w_;            \
    } while (0)
    for (size_t i = 0; i < ndef; i++) {
        const double bi = bd[i] >= 1e300 ? 1e300
                                        : (degen ? bd[i] - blm[i] : bd[i]);
        if (odd)
            DUAL_SET((int)i + 1, vz,
                     base - (bi >= 1e300 ? pen
                                : (int64_t)llround(bi * MWPM_SCALE)));
        for (size_t j = i + 1; j < ndef; j++) {
            const double bj = bd[j] >= 1e300 ? 1e300
                                            : (degen ? bd[j] - blm[j] : bd[j]);
            const size_t q = i * stride + j;
            double v = dist[q] >= 1e300 ? 1e300
                         : (degen ? dist[q] - lm[q] : dist[q]);
            if (bi < 1e300 && bj < 1e300 && bi + bj < v) v = bi + bj;
            DUAL_SET((int)i + 1, (int)j + 1,
                     base - (v >= 1e300 ? pen
                                : (int64_t)llround(v * MWPM_SCALE)));
        }
    }
#undef DUAL_SET

    if (mb_solve(b) != 0) return -1;
    for (size_t i = 0; i < ndef; i++)
        two_alpha[i] = base - b->lab[(int)i + 1];
    if (stats) {
        stats[0] = b->naugment;
        stats[1] = b->nblossom;
        stats[2] = b->nexpand;
    }
    return 0;
}

static uint32_t mwpm_find(uint32_t* parent, uint32_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];     /* path halving */
        x = parent[x];
    }
    return x;
}

/*
 * Exact minimum-weight resolution of `ndef` defects, whose row in the
 * distance context is ids[i].
 *
 * Solving one 2*ndef-vertex blossom instance would be exact but needlessly
 * global: a pairing (i, j) whose cost is at least the cost of sending BOTH
 * defects to the boundary can always be replaced by those two boundary
 * assignments without raising the total, so some minimum-cost solution uses
 * no such pairing.  Deleting those pairs therefore preserves the optimum
 * exactly -- and it disconnects the defect graph, because two defects far
 * apart in a code with a nearby boundary can never be worth pairing.  The
 * surviving components are then independent subproblems whose optima sum to
 * the global optimum, and each is solved on its own.
 *
 * That is where the decoder's speed comes from.  The blossom itself is a
 * dense O(V^3) matcher, but V is the size of one local component -- a
 * handful of defects even at high density -- rather than the whole shot, so
 * the per-shot cost tracks the defect count rather than its cube.  Exactness
 * is not traded for it: the decomposition is a theorem about the optimum,
 * not a heuristic.
 *
 * Writes the chosen pairings into `pairs` as (defect slot, defect slot) with
 * UINT32_MAX marking a boundary partner, the XOR of the observables along
 * the chosen paths into *obs_out, and returns 0 on success, -1 if the
 * matcher failed to reach a perfect matching.
 */
static int mwpm_match(mwpm_blossom* b, const moonlab_dem_dctx* c, int degen,
                      const uint32_t* ids, size_t ndef,
                      uint32_t* parent, uint32_t* member, uint32_t* rows,
                      uint8_t* drop, size_t drop_stride,
                      uint32_t* pairs, size_t* npairs_out, uint64_t* obs_out) {
    /* --- prune the never-useful pairings and take what is left apart --- */
    for (size_t i = 0; i < ndef; i++) parent[i] = (uint32_t)i;
    for (size_t i = 0; i < ndef; i++) {
        const double bi = mwpm_cost_bnd(c, degen, ids[i]);
        for (size_t j = i + 1; j < ndef; j++) {
            const size_t q = (size_t)ids[i] * c->stride + (size_t)ids[j];
            uint8_t keep = 0;
            if (c->dist[q] < 1e300) {
                const double bj = mwpm_cost_bnd(c, degen, ids[j]);
                const double lim = bi + bj;
                /* strictly cheaper than two boundary assignments, by more
                 * than rounding noise */
                keep = mwpm_cost_pair(c, degen, ids[i], ids[j])
                       < lim - 1e-12 * (1.0 + fabs(lim));
            }
            drop[i * drop_stride + j] = (uint8_t)!keep;
            if (keep) {
                uint32_t ri = mwpm_find(parent, (uint32_t)i);
                uint32_t rj = mwpm_find(parent, (uint32_t)j);
                /* the SMALLER index becomes the root, so a component is
                 * discovered at its first member and collecting forward
                 * from there reaches all of it */
                if (ri < rj) parent[rj] = ri;
                else if (rj < ri) parent[ri] = rj;
            }
        }
    }

    uint64_t obs = 0;
    size_t np = 0;
    for (size_t a = 0; a < ndef; a++) {
        if (mwpm_find(parent, (uint32_t)a) != (uint32_t)a) continue;
        size_t k = 0;
        for (size_t i = a; i < ndef; i++)
            if (mwpm_find(parent, (uint32_t)i) == (uint32_t)a)
                member[k++] = (uint32_t)i;
        if (k == 1) {                       /* nothing worth pairing with */
            obs ^= c->bo[ids[member[0]]];
            pairs[2 * np] = member[0];
            pairs[2 * np + 1] = UINT32_MAX;
            np++;
            continue;
        }
        if (k == 2) {
            /* the component exists only because the pair beats two boundary
             * assignments, which are the only alternative for two defects */
            obs ^= c->obsm[(size_t)ids[member[0]] * c->stride
                           + (size_t)ids[member[1]]];
            pairs[2 * np] = member[0];
            pairs[2 * np + 1] = member[1];
            np++;
            continue;
        }
        for (size_t i = 0; i < k; i++) rows[i] = ids[member[i]];
        size_t gnp = 0;
        uint64_t gobs = 0;
        (void)drop_stride;
        if (mwpm_match_group(b, c, degen, rows, k,
                             pairs + 2 * np, &gnp, &gobs) != 0)
            return -1;
        for (size_t i = 0; i < gnp; i++) {
            pairs[2 * (np + i)] = member[pairs[2 * (np + i)]];
            if (pairs[2 * (np + i) + 1] != UINT32_MAX)
                pairs[2 * (np + i) + 1] = member[pairs[2 * (np + i) + 1]];
        }
        np += gnp;
        obs ^= gobs;
    }
    *npairs_out = np;
    *obs_out = obs;
    return 0;
}

static int mwpm_build_active_degeneracy_graph(
    const moonlab_mwpm_decoder_t* d, mwpm_scratch* s, size_t ndef) {
    moonlab_sb_graph* out = &s->degen_graph;
    const moonlab_sb_graph* all = &d->degen_sb_graph;
    /* A complete active graph is the hard upper bound.  Reserve once, then
     * emit each compact row in a single pass; this avoids clearing/prefixing
     * detector-sized arrays and avoids copying the global row twice. */
    const size_t need = ndef > 0 && ndef > SIZE_MAX / ndef
                      ? SIZE_MAX : ndef * ndef;
    if (need > s->degen_arc_capacity) {
        size_t capacity = s->degen_arc_capacity;
        while (capacity < need) capacity *= 2;
        moonlab_sb_arc* arc = (moonlab_sb_arc*)realloc(
            out->arc, capacity * sizeof(moonlab_sb_arc));
        if (!arc) return -1;
        out->arc = arc;
        s->degen_arc_capacity = capacity;
    }
    size_t narc = 0;
    for (size_t i = 0; i < ndef; i++) {
        const uint32_t u = s->defs[i];
        out->off[i] = narc;
        out->boundary_count[i] = 1;
        out->arc[narc++] = all->arc[all->off[u]];
        const size_t row = (size_t)u * d->g.ndet;
        for (size_t k = 0; k < s->rows[i]; k++) {
            const size_t j = s->degen_columns[i * s->dual_cap + k];
            const uint32_t v = s->defs[j];
            const uint32_t packed = d->degen_weight_plus1[row + v];
            out->arc[narc++] = (moonlab_sb_arc){
                (uint32_t)j, packed - 1, d->g.obs_to[row + v]
            };
        }
    }
    out->off[ndef] = narc;
    out->nnode = ndef;
    out->narc = narc;
    return 0;
}

/* Accuracy tracing is opt-in and keeps its clock reads out of the normal
 * decoder path.  Updating the mark here makes adjacent pipeline stages
 * exactly partition the measured correlated shot. */
static uint64_t mwpm_trace_lap(struct timespec* mark) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    const uint64_t ns = (uint64_t)(now.tv_sec - mark->tv_sec) *
                      UINT64_C(1000000000) +
                      (uint64_t)(now.tv_nsec - mark->tv_nsec);
    *mark = now;
    return ns;
}

/* Exact column generation for the non-edge-decomposable degeneracy metric.
 * Start with a bounded-degree direct terminal graph.  After each sparse
 * blossom solve, its laminar dual gives the left side of every omitted pair
 * constraint.  Add every adjusted pair whose cost is below that value and
 * solve again.  When no constraint is violated, the sparse primal and the
 * exported dual are feasible for the COMPLETE adjusted graph, so strong
 * duality certifies equality with a complete-graph solve. */
static int mwpm_sparse_degeneracy_pass(const moonlab_mwpm_decoder_t* d,
                                       mwpm_scratch* s, size_t ndef,
                                       size_t* np_out, uint64_t* obs_out,
                                       double* weight_out) {
    if (mwpm_ensure_drop(s, ndef) != 0 ||
        mwpm_ensure_dual(s, ndef) != 0) return -1;
    if (d->correlated && moonlab_sb_engine_set_graph(
            s->sparse_blossom, &s->degen_graph) != 0)
        return -1;
    struct timespec mark = {0, 0};
    if (d->accuracy_trace) clock_gettime(CLOCK_MONOTONIC, &mark);

    memset(s->degen_defect_of, 0xff,
           d->g.ndet * sizeof(uint16_t));
    memset(s->drop, 0, ndef * s->drop_cap);
    memset(s->rows, 0, ndef * sizeof(uint32_t));
    size_t seed_degree;
    if (d->g.ndet >= 1000) {
        seed_degree = ndef < 80u
                    ? MWPM_DEGEN_SEED_DEGREE - 1u
                    : MWPM_DEGEN_SEED_DEGREE;
    } else {
        seed_degree = ndef >= 96u
                    ? MWPM_DEGEN_SEED_DEGREE + 1u
                    : MWPM_DEGEN_SEED_DEGREE;
        if (ndef * 12u <= d->g.ndet && seed_degree > 1u)
            seed_degree--;
    }
    for (size_t i = 0; i < ndef; i++) {
        const uint32_t u = s->defs[i];
        s->ids[i] = (uint32_t)i;
        s->degen_defect_of[u] = (uint16_t)i;
    }
    for (size_t i = 0; i < ndef; i++) {
        uint16_t seed[MWPM_DEGEN_SEED_CAP];
        size_t count = 0;
        const uint32_t u = s->defs[i];
        size_t a = d->degen_off[u];
        const size_t scan_begin = a;
        for (; a < d->degen_off[u + 1] &&
               count < seed_degree; a++) {
            const uint32_t v = d->degen_dst[a];
            const uint16_t j = s->degen_defect_of[v];
            /* Every visited arc writes the current compacted position.  A
             * non-live sentinel is overwritten by the next live slot, while
             * count advances only for live slots. */
            seed[count] = j;
            count += (size_t)(j != UINT16_MAX);
        }
        for (size_t k = 0; k < count; k++) {
            const size_t j = seed[k];
            if (!s->drop[i * s->drop_cap + j]) {
                s->drop[i * s->drop_cap + j] = 1u;
                s->drop[j * s->drop_cap + i] = 1u;
                s->degen_columns[i * s->dual_cap + s->rows[i]++] =
                    (uint32_t)j;
                s->degen_columns[j * s->dual_cap + s->rows[j]++] =
                    (uint32_t)i;
            }
        }
        s->degen_seed_end[i] = a;
        if (d->accuracy_trace) s->degen_seed_scans += a - scan_begin;
    }
    if (d->accuracy_trace) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        s->degen_seed_ns +=
            (uint64_t)(now.tv_sec - mark.tv_sec) * UINT64_C(1000000000)
            + (uint64_t)(now.tv_nsec - mark.tv_nsec);
        mark = now;
    }

    uint64_t adjusted_obs = 0;
    double adjusted_weight = 0.0;
    size_t np = 0;
    size_t rounds = 0;
    for (;;) {
        if (mwpm_build_active_degeneracy_graph(d, s, ndef) != 0) return -1;
        if (d->accuracy_trace) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            s->degen_build_ns +=
                (uint64_t)(now.tv_sec - mark.tv_sec) * UINT64_C(1000000000)
                + (uint64_t)(now.tv_nsec - mark.tv_nsec);
            mark = now;
        }
        if (moonlab_sb_solve_begin(s->sparse_blossom,
                                   s->ids, ndef) != 0)
            return -1;
        rounds++;
        if (d->accuracy_trace) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            s->degen_match_ns +=
                (uint64_t)(now.tv_sec - mark.tv_sec) * UINT64_C(1000000000)
                + (uint64_t)(now.tv_nsec - mark.tv_nsec);
            mark = now;
        }

        size_t violations = 0;
        int64_t max_boundary_dual = 0;
        for (size_t i = 0; i < ndef; i++) {
            const uint32_t u = s->defs[i];
            const moonlab_sb_arc* boundary =
                &d->degen_sb_graph.arc[d->degen_sb_graph.off[u]];
            const int64_t lhs = moonlab_sb_dual_boundary_lhs(
                s->sparse_blossom, (uint32_t)i);
            if (lhs < 0 || (int64_t)boundary->weight < lhs) return -1;
            s->cert[i] = lhs;
            if (lhs > max_boundary_dual) max_boundary_dual = lhs;
        }
        for (size_t i = 0; i < ndef; i++) {
            const uint32_t u = s->defs[i];
            const int64_t bound = s->cert[i] + max_boundary_dual;
            const size_t scan_begin = s->degen_seed_end[i];
            size_t a = scan_begin;
            for (; a < d->degen_off[u + 1]; a++) {
                const uint32_t pair_weight = d->degen_weight[a];
                if ((int64_t)pair_weight >= bound) break;
                const uint32_t v = d->degen_dst[a];
                const size_t j = s->degen_defect_of[v];
                if (j == UINT16_MAX) continue;
                if (j > i && !s->drop[i * s->drop_cap + j]) {
                    if (d->accuracy_trace) s->degen_dual_queries++;
                    if ((int64_t)pair_weight >= moonlab_sb_dual_pair_lhs(
                            s->sparse_blossom, (uint32_t)i, (uint32_t)j))
                        continue;
                    s->drop[i * s->drop_cap + j] = 1u;
                    s->drop[j * s->drop_cap + i] = 1u;
                    s->degen_columns[i * s->dual_cap + s->rows[i]++] =
                        (uint32_t)j;
                    s->degen_columns[j * s->dual_cap + s->rows[j]++] =
                        (uint32_t)i;
                    violations++;
                }
            }
            if (d->accuracy_trace)
                s->degen_separator_scans += a - scan_begin
                    + (a < d->degen_off[u + 1]);
        }
        if (d->accuracy_trace) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            s->degen_separator_ns +=
                (uint64_t)(now.tv_sec - mark.tv_sec) * UINT64_C(1000000000)
                + (uint64_t)(now.tv_nsec - mark.tv_nsec);
            mark = now;
        }
        if (!violations) {
            if (moonlab_sb_solve_finish(
                    s->sparse_blossom, s->ids, ndef,
                    &adjusted_obs, &adjusted_weight,
                    s->work_pairs, &np) != 0)
                return -1;
            break;
        }
        if (rounds > ndef * ndef) return -1;
        if (d->accuracy_trace) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            s->degen_build_ns +=
                (uint64_t)(now.tv_sec - mark.tv_sec) * UINT64_C(1000000000)
                + (uint64_t)(now.tv_nsec - mark.tv_nsec);
            mark = now;
        }
    }
    for (size_t i = 0; i < np; i++) {
        const uint32_t aa = s->work_pairs[2 * i];
        const uint32_t bb = s->work_pairs[2 * i + 1] == MOONLAB_DEM_BOUNDARY
                          ? UINT32_MAX
                          : s->work_pairs[2 * i + 1];
        if (aa >= ndef || (bb != UINT32_MAX && bb >= ndef))
            return -1;
        s->pairs[2 * i] = aa;
        s->pairs[2 * i + 1] = bb;
    }
    s->degen_shots++;
    s->degen_certified++;
    s->degen_fallback += rounds - 1;
    if (weight_out) {
        moonlab_dem_dctx st = {
            d->g.dist_to, d->g.obs_to, d->g.lm_to,
            d->g.bdist, d->g.bobs, d->g.lm_b, d->g.ndet
        };
        double weight = 0.0;
        for (size_t i = 0; i < np; i++) {
            const uint32_t a = s->defs[s->pairs[2 * i]];
            const uint32_t b = s->pairs[2 * i + 1];
            if (b == UINT32_MAX) {
                weight += st.bd[a];
            } else {
                const uint32_t db = s->defs[b];
                weight += st.dist[(size_t)a * st.stride + db];
            }
        }
        *weight_out = weight;
    }
    *np_out = np;
    *obs_out = adjusted_obs;
    if (d->accuracy_trace) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        s->degen_finish_ns += (uint64_t)(now.tv_sec - mark.tv_sec) * UINT64_C(1000000000)
                              + (uint64_t)(now.tv_nsec - mark.tv_nsec);
    }
    return 0;
}

/* Sparse correlated matching uses the same reusable flooder for both passes.
 * Pass 1 selects correction paths on the immutable graph.  Its physical DEM
 * edges trigger the established conditional-weight rules, quantized at the
 * same even-integer boundary as graph construction.  Pass 2 runs after a
 * worker-local sparse overlay has been installed; ending the overlay restores
 * the base graph without writing any shared state or scanning untouched
 * edges. */
static int mwpm_sparse_correlated_overlay_pass(
    const moonlab_mwpm_decoder_t* d, mwpm_scratch* s, size_t ndef,
    uint64_t* obs_out, double* weight_out) {
    size_t np = 0;
    uint64_t obs = 0;
    double weight = 0.0;
    double integer_weight = 0.0;
    if (d->mode == MOONLAB_MWPM_MODE_DEGENERACY) {
        if (mwpm_sparse_degeneracy_pass(d, s, ndef, &np, &obs,
                                        &weight) != 0)
            return -1;
    } else {
        if (moonlab_sb_engine_set_graph(s->sparse_blossom,
                                        &d->sb_graph) != 0 ||
            moonlab_sb_decode_matches(s->sparse_blossom, s->defs, ndef,
                                      &obs, &integer_weight,
                                      s->pairs, &np) != 0)
            return -1;
        for (size_t i = 0; i < np; i++) {
            const uint32_t a = s->pairs[2 * i];
            const uint32_t b = s->pairs[2 * i + 1];
            weight += b == UINT32_MAX ? d->g.bdist[a]
                : d->g.dist_to[(size_t)a * d->g.ndet + b];
        }
    }
    s->corr_shots++;
    s->corr_total_defects += ndef;

    moonlab_dem_boost_begin(&s->boost);
    for (size_t i = 0; i < np; i++) {
        const uint32_t a = d->mode == MOONLAB_MWPM_MODE_DEGENERACY
                         ? s->defs[s->pairs[2 * i]] : s->pairs[2 * i];
        const uint32_t bb = s->pairs[2 * i + 1];
        moonlab_dem_boost_mark_pair(
            &d->g, &s->boost, a,
            bb == UINT32_MAX ? UINT32_MAX
                : (d->mode == MOONLAB_MWPM_MODE_DEGENERACY
                   ? s->defs[bb] : bb));
    }
    const size_t candidates = moonlab_dem_boost_reweight(&d->g, &s->boost);
    if (!candidates) {
        s->corr_skipped++;
        *obs_out = obs;
        if (weight_out) *weight_out = weight;
        return 0;
    }
    size_t nov = 0;
    for (size_t i = 0; i < candidates; i++) {
        const uint32_t edge = s->boost.olist[i];
        uint32_t adjusted = 0;
        uint32_t original = 0;
        if (moonlab_sb_quantize_weight(&d->sb_graph, s->boost.oval[edge],
                                        &adjusted) != 0 ||
            moonlab_sb_quantize_weight(&d->sb_graph, d->g.ewt[edge],
                                        &original) != 0)
            return -1;
        if (adjusted >= original) continue;
        s->boost.olist[nov] = edge;
        s->boost.klist[nov] = adjusted;
        nov++;
    }
    if (!nov) {
        s->corr_skipped++;
        *obs_out = obs;
        if (weight_out) *weight_out = weight;
        return 0;
    }

    if (moonlab_sb_engine_set_graph(s->sparse_blossom, &d->sb_graph) != 0 ||
        moonlab_sb_overlay_begin(s->sparse_blossom, s->boost.olist,
                                 s->boost.klist, nov) != 0)
        return -1;
    s->corr_pass2++;
    s->corr_overlay_edges += nov;
    size_t np2 = 0;
    uint64_t obs2 = 0;
    const int rc = moonlab_sb_decode_matches(
        s->sparse_blossom, s->defs, ndef, &obs2, &integer_weight,
        s->pairs, &np2);
    moonlab_sb_overlay_end(s->sparse_blossom);
    if (rc != 0)
        return -1;
    np = np2;
    obs = obs2;

    weight = 0.0;
    for (size_t i = 0; i < np; i++) {
        const uint32_t a = s->pairs[2 * i];
        const uint32_t bb = s->pairs[2 * i + 1];
        if (bb == UINT32_MAX) weight += d->g.bdist[a];
        else weight += d->g.dist_to[(size_t)a * d->g.ndet + bb];
    }
    *obs_out = obs;
    if (weight_out) *weight_out = weight;
    return 0;
}

/* The default correlated objective includes terminal-pair path multiplicity,
 * which cannot be represented by physical-edge overlays.  Retain the exact
 * dense compatibility solve for that mode; explicitly plain correlated mode
 * uses the shot-local sparse overlay above. */
static int mwpm_sparse_correlated_pass(const moonlab_mwpm_decoder_t* d,
                                       mwpm_scratch* s, size_t ndef,
                                       uint64_t* obs_out,
                                       double* weight_out) {
    if (d->mode == MOONLAB_MWPM_MODE_PLAIN)
        return mwpm_sparse_correlated_overlay_pass(
            d, s, ndef, obs_out, weight_out);

    size_t np = 0;
    uint64_t obs = 0;
    struct timespec mark = {0, 0};
    if (d->accuracy_trace) clock_gettime(CLOCK_MONOTONIC, &mark);
    moonlab_dem_dctx st = {
        d->g.dist_to, d->g.obs_to, d->g.lm_to,
        d->g.bdist, d->g.bobs, d->g.lm_b, d->g.ndet
    };
    if (mwpm_ensure_drop(s, ndef) != 0 ||
        mwpm_match(&s->bl, &st, 1, s->defs, ndef,
                   s->parent, s->member, s->rows,
                   s->drop, s->drop_cap, s->pairs, &np, &obs) != 0)
        return -1;
    double weight = 0.0;
    for (size_t i = 0; i < np; i++) {
        const uint32_t a = s->defs[s->pairs[2 * i]];
        const uint32_t bb = s->pairs[2 * i + 1];
        if (bb == UINT32_MAX) weight += d->g.bdist[a];
        else weight += d->g.dist_to[(size_t)a * d->g.ndet + s->defs[bb]];
    }
    if (d->accuracy_trace)
        s->corr_pass1_ns += mwpm_trace_lap(&mark);
    s->corr_shots++;
    s->corr_total_defects += ndef;
    if (ndef > s->boost.maxt) {
        s->corr_skipped++;
        *obs_out = obs;
        if (weight_out) *weight_out = weight;
        return 0;
    }

    moonlab_dem_boost_begin(&s->boost);
    for (size_t i = 0; i < np; i++) {
        const uint32_t a = s->defs[s->pairs[2 * i]];
        const uint32_t bb = s->pairs[2 * i + 1];
        moonlab_dem_boost_mark_pair(&d->g, &s->boost, a,
                                    bb == UINT32_MAX ? UINT32_MAX
                                                     : s->defs[bb]);
    }
    const int reweighted = moonlab_dem_boost_reweight(&d->g, &s->boost);
    if (d->accuracy_trace)
        s->corr_mark_reweight_ns += mwpm_trace_lap(&mark);
    if (!reweighted) {
        s->corr_skipped++;
        *obs_out = obs;
        if (weight_out) *weight_out = weight;
        return 0;
    }
    const int built = moonlab_dem_boost_build(&d->g, &s->boost,
                                              s->defs, ndef, s->flags);
    if (d->accuracy_trace)
        s->corr_boost_build_ns += mwpm_trace_lap(&mark);
    if (!built) {
        s->corr_skipped++;
        *obs_out = obs;
        if (weight_out) *weight_out = weight;
        return 0;
    }
    size_t affected = 0;
    for (size_t i = 0; i < ndef; i++) affected += !!s->flags[i];
    s->corr_pass2++;
    s->corr_affected_defects += affected;
    moonlab_dem_dctx dy = {
        s->boost.ddist, s->boost.dobsm, s->boost.dlm,
        s->boost.dbd, s->boost.dbo, s->boost.dblm, s->boost.maxt
    };
    for (size_t i = 0; i < ndef; i++) s->ids[i] = (uint32_t)i;
    size_t np2 = 0;
    uint64_t obs2 = 0;
    const int pass2_rc = mwpm_match(&s->bl, &dy, 1, s->ids, ndef,
                                     s->parent, s->member, s->rows,
                                     s->drop, s->drop_cap, s->pairs,
                                     &np2, &obs2);
    if (d->accuracy_trace)
        s->corr_pass2_ns += mwpm_trace_lap(&mark);
    if (pass2_rc != 0)
        return -1;
    np = np2;
    obs = obs2;
    weight = 0.0;
    for (size_t i = 0; i < np; i++) {
        const uint32_t a = s->defs[s->pairs[2 * i]];
        const uint32_t bb = s->pairs[2 * i + 1];
        if (bb == UINT32_MAX) weight += d->g.bdist[a];
        else weight += d->g.dist_to[(size_t)a * d->g.ndet + s->defs[bb]];
    }
    if (d->accuracy_trace)
        s->corr_finish_ns += mwpm_trace_lap(&mark);
    *obs_out = obs;
    if (weight_out) *weight_out = weight;
    return 0;
}

static void mwpm_record_router_shot(mwpm_scratch* s, size_t ndef) {
    s->router_shots++;
    s->router_defects += ndef;
    for (size_t i = 0; i < ndef; i++) {
        size_t z = s->router.level[i];
        if (z > 15) z = 15;
        s->router_level[z]++;
    }
    memset(s->rows, 0, ndef * sizeof(uint32_t));
    for (size_t i = 0; i < ndef; i++)
        s->rows[mwpm_find(s->parent, (uint32_t)i)]++;
    int blossom = 0;
    for (size_t i = 0; i < ndef; i++) {
        const size_t k = s->rows[i];
        if (!k) continue;
        const size_t z = k == 1 ? 0 : (k == 2 ? 1 : 2);
        s->router_components[z]++;
        if (k >= 3) blossom = 1;
    }
    s->router_blossom_shots += (uint64_t)blossom;
}

/* Decode one shot.  Returns 0 on success, -1 if the matcher failed. */
static int mwpm_decode_shot(const moonlab_mwpm_decoder_t* d, mwpm_scratch* s,
                            const uint8_t* syn_row, const uint64_t* syn_bits,
                            uint64_t* obs_out,
                            double* weight_out) {
    const size_t ndet = d->g.ndet;
    const int degen = (d->mode == MOONLAB_MWPM_MODE_DEGENERACY);

    size_t ndef = 0;
    if (syn_bits) {
        for (size_t w = 0; w < s->packed_words; w++) {
            uint64_t bits = syn_bits[w];
            while (bits) {
                const unsigned b = (unsigned)__builtin_ctzll(bits);
                const size_t i = 64 * w + b;
                if (i < ndet) s->defs[ndef++] = (uint32_t)i;
                bits &= bits - 1;
            }
        }
    } else {
        for (size_t i = 0; i < ndet; i++)
            if (syn_row[i]) s->defs[ndef++] = (uint32_t)i;
    }
    *obs_out = 0;
    if (weight_out) *weight_out = 0.0;
    if (ndef == 0) {
        if (d->router_trace && d->sparse && !degen &&
            d->sparse_path == MWPM_SPARSE_ROUTER_REFERENCE)
            s->router_shots++;
        return 0;
    }

    if (d->sparse && d->correlated && d->correlated_apsp_ready &&
        d->sparse_path == MWPM_SPARSE_BLOSSOM)
        return mwpm_sparse_correlated_pass(d, s, ndef,
                                            obs_out, weight_out);

    if (d->sparse && degen && d->accuracy_apsp &&
        d->sparse_path == MWPM_SPARSE_BLOSSOM) {
        size_t np = 0;
        return mwpm_sparse_degeneracy_pass(d, s, ndef, &np,
                                           obs_out, weight_out);
    }

    if (d->sparse && !degen &&
        d->sparse_path == MWPM_SPARSE_BLOSSOM) {
        double sparse_weight = 0.0;
        const int rc = moonlab_sb_decode(s->sparse_blossom, s->defs, ndef,
                                         obs_out, &sparse_weight);
        if (weight_out) *weight_out = sparse_weight;
        return rc;
    }

    /* The four preceding sparse cores remain selectable as references. */
    if (d->sparse && !degen &&
        d->sparse_path == MWPM_SPARSE_DIRECT_REFERENCE) {
        size_t np = 0;
        return mwpm_direct_match(d, s, ndef, &np, obs_out, weight_out);
    }

    /* The metric: precomputed all-pairs tables indexed by detector, or this
     * shot's locally grown block indexed by defect. */
    moonlab_dem_dctx st;
    const uint32_t* ids;
    if (d->sparse) {
        if (!degen && d->sparse_path == MWPM_SPARSE_ROUTER_REFERENCE) {
            if (moonlab_dem_router_build(
                    &d->g, &s->router, s->defs, ndef,
                    d->direct_bd, d->direct_bo, d->direct_blm, 0) != 0)
                return -1;
            st.dist = s->router.dist_to; st.obsm = s->router.obs_to;
            st.lm = s->router.lm_to;
            st.bd = s->router.bd; st.bo = s->router.bo;
            st.blm = s->router.blm; st.stride = s->router.stride;
        } else {
            if (moonlab_dem_local_build(&d->g, &s->local, s->defs,
                                        ndef, degen) != 0)
                return -1;
            st.dist = s->local.dist_to; st.obsm = s->local.obs_to;
            st.lm = s->local.lm_to;
            st.bd = s->local.bd; st.bo = s->local.bo;
            st.blm = s->local.blm; st.stride = s->local.stride;
        }
        for (size_t i = 0; i < ndef; i++) s->ids[i] = (uint32_t)i;
        ids = s->ids;
    } else {
        st.dist = d->g.dist_to; st.obsm = d->g.obs_to; st.lm = d->g.lm_to;
        st.bd = d->g.bdist; st.bo = d->g.bobs; st.blm = d->g.lm_b;
        st.stride = ndet;
        ids = s->defs;
    }

    size_t np = 0;
    uint64_t obs = 0;
    if (mwpm_ensure_drop(s, ndef) != 0) return -1;
    if (mwpm_match(&s->bl, &st, degen, ids, ndef, s->parent, s->member,
                   s->rows, s->drop, s->drop_cap, s->pairs, &np, &obs) != 0)
        return -1;
    if (d->router_trace && d->sparse && !degen &&
        d->sparse_path == MWPM_SPARSE_ROUTER_REFERENCE)
        mwpm_record_router_shot(s, ndef);

    /* Correlated second pass: reweight the mechanism partners of every edge
     * the pass-1 matching used, rebuild exact boosted distances, and
     * re-match all defects under them.
     *
     * Rebuilding per pass-1 component instead was measured and rejected: it
     * is only cheaper when a component's boosted neighbourhood is genuinely
     * small, the per-component mini-graphs otherwise cost more in total than
     * one global one, and it would give up reroutes that merge components. */
    if (d->correlated && ndef <= s->boost.maxt) {
        moonlab_dem_boost_begin(&s->boost);
        for (size_t i = 0; i < np; i++) {
            const uint32_t a = s->defs[s->pairs[2 * i]];
            const uint32_t bb = s->pairs[2 * i + 1];
            moonlab_dem_boost_mark_pair(&d->g, &s->boost, a,
                                        bb == UINT32_MAX ? UINT32_MAX
                                                         : s->defs[bb]);
        }
        if (moonlab_dem_boost_reweight(&d->g, &s->boost) &&
            moonlab_dem_boost_build(&d->g, &s->boost, s->defs, ndef, s->flags)) {
            moonlab_dem_dctx dy;
            dy.dist = s->boost.ddist; dy.obsm = s->boost.dobsm;
            dy.lm = s->boost.dlm;
            dy.bd = s->boost.dbd; dy.bo = s->boost.dbo; dy.blm = s->boost.dblm;
            dy.stride = s->boost.maxt;
            for (size_t i = 0; i < ndef; i++) s->ids[i] = (uint32_t)i;
            size_t np2 = 0;
            uint64_t obs2 = 0;
            if (mwpm_match(&s->bl, &dy, degen, s->ids, ndef, s->parent,
                           s->member, s->rows, s->drop, s->drop_cap,
                           s->pairs, &np2, &obs2) != 0)
                return -1;
            obs = obs2;
            np = np2;
        }
    }

    /* The reported weight is always measured with the STATIC weights and
     * without the multiplicity discount, so it is comparable with any other
     * matcher's solution weight on the same graph. */
    if (weight_out) {
        double w = 0.0;
        for (size_t i = 0; i < np; i++) {
            const uint32_t a = ids[s->pairs[2 * i]];
            const uint32_t bb = s->pairs[2 * i + 1];
            if (bb == UINT32_MAX) w += st.bd[a];
            else w += st.dist[(size_t)a * st.stride + ids[bb]];
        }
        *weight_out = w;
    }
    *obs_out = obs;
    return 0;
}

/* ------------------------------------------------------------------ */
/*  Construction                                                       */
/* ------------------------------------------------------------------ */
static moonlab_mwpm_decoder_t* mwpm_build(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges,
    const double* edge_prob,
    const uint32_t* corr_a, const uint32_t* corr_b,
    const double* corr_joint_p, size_t num_corr, int sparse) {
    moonlab_mwpm_decoder_t* d =
        (moonlab_mwpm_decoder_t*)calloc(1, sizeof(*d));
    if (!d) return NULL;
    const char* boost_kernel = getenv("MOONLAB_MWPM_BOOST_KERNEL");
#if MOONLAB_BOOST_NEON_AVAILABLE
    d->boost_kernel_neon = boost_kernel &&
        strcmp(boost_kernel, "neon") == 0;
#else
    (void)boost_kernel;
#endif
    if (moonlab_dem_graph_build(&d->g, num_detectors, num_observables,
                                edge_a, edge_b, edge_weight, edge_obs,
                                num_edges, edge_prob,
                                corr_a, corr_b, corr_joint_p, num_corr) != 0) {
        moonlab_mwpm_decoder_free(d);
        return NULL;
    }
    /* The dense core's all-pairs tables ARE its matching metric, so a model
     * too large for them is not decodable that way.  The sparse core grows
     * the metric per shot and has no such limit. */
    if (!sparse && !moonlab_dem_graph_build_apsp(&d->g, num_corr > 0,
                                                 MWPM_MAX_DETECTORS)) {
        moonlab_mwpm_decoder_free(d);
        return NULL;
    }
    if (sparse) {
        if (moonlab_sb_graph_init(&d->sb_graph, &d->g) != 0) {
            moonlab_mwpm_decoder_free(d);
            return NULL;
        }
        d->have_sb_graph = 1;
        /* Reuse the graph module's verified multi-boundary Dijkstra once at
         * construction, then retain only its read-only result.  Per-shot
         * direct frontiers never rebuild boundary distances. */
        moonlab_dem_local tmp;
        if (moonlab_dem_local_init(&tmp, &d->g) != 0) {
            moonlab_mwpm_decoder_free(d);
            return NULL;
        }
        d->direct_bd = tmp.static_bd;
        d->direct_bo = tmp.static_bo;
        d->direct_blm = tmp.static_blm;
        tmp.static_bd = NULL;
        tmp.static_bo = NULL;
        tmp.static_blm = NULL;
        moonlab_dem_local_free(&tmp);

        d->sparse_path = MWPM_SPARSE_BLOSSOM;
        const char* reference = getenv("MOONLAB_MWPM_SPARSE_REFERENCE");
        if (reference && strcmp(reference, "router") == 0)
            d->sparse_path = MWPM_SPARSE_ROUTER_REFERENCE;
        else if (reference && strcmp(reference, "region") == 0)
            d->sparse_path = MWPM_SPARSE_REGION_REFERENCE;
        else if (reference && strcmp(reference, "direct") == 0)
            d->sparse_path = MWPM_SPARSE_DIRECT_REFERENCE;
        const char* trace = getenv("MOONLAB_MWPM_ROUTER_TRACE");
        d->router_trace = trace && strcmp(trace, "0") != 0;
        trace = getenv("MOONLAB_MWPM_ACCURACY_TRACE");
        d->accuracy_trace = trace && strcmp(trace, "0") != 0;
    }
    d->sparse = sparse;
    d->mode = MOONLAB_MWPM_MODE_DEGENERACY;
    d->correlated = (num_corr > 0 && d->g.corr_off) ? 1 : 0;
    return d;
}

moonlab_mwpm_decoder_t* moonlab_mwpm_decoder_new(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges) {
    return mwpm_build(num_detectors, num_observables, edge_a, edge_b,
                      edge_weight, edge_obs, num_edges,
                      NULL, NULL, NULL, NULL, 0, 0);
}

moonlab_mwpm_decoder_t* moonlab_mwpm_decoder_new_sparse(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges) {
    return mwpm_build(num_detectors, num_observables, edge_a, edge_b,
                      edge_weight, edge_obs, num_edges,
                      NULL, NULL, NULL, NULL, 0, 1);
}

moonlab_mwpm_decoder_t* moonlab_mwpm_decoder_new_correlated(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges,
    const double* edge_prob,
    const uint32_t* corr_a, const uint32_t* corr_b,
    const double* corr_joint_p, size_t num_corr) {
    return mwpm_build(num_detectors, num_observables, edge_a, edge_b,
                      edge_weight, edge_obs, num_edges,
                      edge_prob, corr_a, corr_b, corr_joint_p, num_corr, 0);
}

moonlab_mwpm_decoder_t* moonlab_mwpm_decoder_new_sparse_correlated(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges,
    const double* edge_prob,
    const uint32_t* corr_a, const uint32_t* corr_b,
    const double* corr_joint_p, size_t num_corr) {
    return mwpm_build(num_detectors, num_observables, edge_a, edge_b,
                      edge_weight, edge_obs, num_edges,
                      edge_prob, corr_a, corr_b, corr_joint_p, num_corr, 1);
}

int moonlab_mwpm_decoder_set_weight_mode(moonlab_mwpm_decoder_t* d, int mode) {
    if (!d) return -1;
    if (mode != MOONLAB_MWPM_MODE_DEGENERACY && mode != MOONLAB_MWPM_MODE_PLAIN)
        return -1;
    d->mode = mode;
    return 0;
}

int moonlab_mwpm_decoder_weight_mode(const moonlab_mwpm_decoder_t* d) {
    return d ? d->mode : -1;
}

void moonlab_mwpm_decoder_free(moonlab_mwpm_decoder_t* d) {
    if (!d) return;
    if (d->router_trace) {
        fprintf(stderr,
                "MOONLAB_ROUTER_STATS {\"shots\":%" PRIu64
                ",\"defects\":%" PRIu64 ",\"levels\":[",
                atomic_load_explicit(&d->router_shots, memory_order_relaxed),
                atomic_load_explicit(&d->router_defects, memory_order_relaxed));
        for (size_t z = 0; z < 16; z++)
            fprintf(stderr, "%s%" PRIu64, z ? "," : "",
                    atomic_load_explicit(&d->router_level[z],
                                         memory_order_relaxed));
        fprintf(stderr,
                "],\"components\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64
                "],\"blossom_shots\":%" PRIu64 "}\n",
                atomic_load_explicit(&d->router_components[0],
                                     memory_order_relaxed),
                atomic_load_explicit(&d->router_components[1],
                                     memory_order_relaxed),
                atomic_load_explicit(&d->router_components[2],
                                     memory_order_relaxed),
                atomic_load_explicit(&d->router_blossom_shots,
                                     memory_order_relaxed));
    }
    if (d->accuracy_trace) {
        fprintf(stderr,
                "MOONLAB_ACCURACY_STATS {\"degen_shots\":%" PRIu64
                ",\"degen_certified\":%" PRIu64
                ",\"degen_fallback\":%" PRIu64
                ",\"degen_arcs\":%zu,\"degen_build_ns\":%" PRIu64
                ",\"degen_match_ns\":%" PRIu64
                ",\"degen_finish_ns\":%" PRIu64
                ",\"degen_seed_ns\":%" PRIu64
                ",\"degen_separator_ns\":%" PRIu64
                ",\"degen_seed_scans\":%" PRIu64
                ",\"degen_separator_scans\":%" PRIu64
                ",\"degen_dual_queries\":%" PRIu64
                ",\"corr_shots\":%" PRIu64
                ",\"corr_skipped\":%" PRIu64
                ",\"corr_pass2\":%" PRIu64
                ",\"corr_overlay_edges\":%" PRIu64
                ",\"corr_affected_defects\":%" PRIu64
                ",\"corr_total_defects\":%" PRIu64
                ",\"corr_pass1_ns\":%" PRIu64
                ",\"corr_mark_reweight_ns\":%" PRIu64
                ",\"corr_boost_build_ns\":%" PRIu64
                ",\"corr_pass2_ns\":%" PRIu64
                ",\"corr_finish_ns\":%" PRIu64
                ",\"corr_boost_builds\":%" PRIu64
                ",\"corr_boost_candidate_screen_ns\":%" PRIu64
                ",\"corr_boost_mini_graph_ns\":%" PRIu64
                ",\"corr_boost_static_gather_ns\":%" PRIu64
                ",\"corr_boost_relaxation_ns\":%" PRIu64
                ",\"corr_boost_candidates_in\":%" PRIu64
                ",\"corr_boost_candidates_kept\":%" PRIu64
                ",\"corr_boost_mini_nodes\":%" PRIu64
                ",\"corr_boost_affected_rows\":%" PRIu64
                ",\"corr_boost_relaxation_rounds\":%" PRIu64
                ",\"corr_boost_relaxation_edge_attempts\":%" PRIu64
                ",\"corr_boost_relaxation_improvements\":%" PRIu64 "}\n",
                atomic_load_explicit(&d->degen_shots, memory_order_relaxed),
                atomic_load_explicit(&d->degen_certified,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->degen_fallback,
                                     memory_order_relaxed),
                d->degen_off ? d->degen_off[d->g.ndet] : 0,
                atomic_load_explicit(&d->degen_build_ns, memory_order_relaxed),
                atomic_load_explicit(&d->degen_match_ns, memory_order_relaxed),
                atomic_load_explicit(&d->degen_finish_ns, memory_order_relaxed),
                atomic_load_explicit(&d->degen_seed_ns, memory_order_relaxed),
                atomic_load_explicit(&d->degen_separator_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->degen_seed_scans,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->degen_separator_scans,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->degen_dual_queries,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_shots, memory_order_relaxed),
                atomic_load_explicit(&d->corr_skipped, memory_order_relaxed),
                atomic_load_explicit(&d->corr_pass2, memory_order_relaxed),
                atomic_load_explicit(&d->corr_overlay_edges,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_affected_defects,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_total_defects,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_pass1_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_mark_reweight_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_build_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_pass2_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_finish_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_builds,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_candidate_screen_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_mini_graph_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_static_gather_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_relaxation_ns,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_candidates_in,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_candidates_kept,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_mini_nodes,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_affected_rows,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_relaxation_rounds,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_relaxation_edge_attempts,
                                     memory_order_relaxed),
                atomic_load_explicit(&d->corr_boost_relaxation_improvements,
                                     memory_order_relaxed));
    }
    free(d->direct_bd);
    free(d->direct_bo);
    free(d->direct_blm);
    free(d->degen_off);
    free(d->degen_dst);
    free(d->degen_weight);
    free(d->degen_weight_plus1);
    if (d->have_sb_graph) moonlab_sb_graph_free(&d->sb_graph);
    if (d->have_degen_sb_graph)
        moonlab_sb_graph_free(&d->degen_sb_graph);
    moonlab_dem_graph_free(&d->g);
    free(d);
}

size_t moonlab_mwpm_decoder_num_edges(const moonlab_mwpm_decoder_t* d) {
    return d ? d->g.nedge : 0;
}

static int mwpm_build_degeneracy_graph(moonlab_mwpm_decoder_t* d) {
    const size_t nd = d->g.ndet;
    size_t* off = (size_t*)calloc(nd + 1, sizeof(size_t));
    if (!off) return -1;
    for (size_t i = 0; i < nd; i++) {
        const double bi = d->g.bdist[i] - d->g.lm_b[i];
        for (size_t j = i + 1; j < nd; j++) {
            const size_t q = i * nd + j;
            if (d->g.dist_to[q] >= 1e300) continue;
            const double lim = bi + d->g.bdist[j] - d->g.lm_b[j];
            const double pair = d->g.dist_to[q] - d->g.lm_to[q];
            if (pair < lim - 1e-12 * (1.0 + fabs(lim))) {
                off[i + 1]++;
                off[j + 1]++;
            }
        }
    }
    for (size_t i = 0; i < nd; i++) off[i + 1] += off[i];
    uint32_t* dst = (uint32_t*)malloc(
        (off[nd] ? off[nd] : 1) * sizeof(uint32_t));
    size_t* cursor = (size_t*)malloc(nd * sizeof(size_t));
    if (!dst || !cursor) {
        free(off); free(dst); free(cursor);
        return -1;
    }
    memcpy(cursor, off, nd * sizeof(size_t));
    for (size_t i = 0; i < nd; i++) {
        const double bi = d->g.bdist[i] - d->g.lm_b[i];
        for (size_t j = i + 1; j < nd; j++) {
            const size_t q = i * nd + j;
            if (d->g.dist_to[q] >= 1e300) continue;
            const double lim = bi + d->g.bdist[j] - d->g.lm_b[j];
            const double pair = d->g.dist_to[q] - d->g.lm_to[q];
            if (pair < lim - 1e-12 * (1.0 + fabs(lim))) {
                dst[cursor[i]++] = (uint32_t)j;
                dst[cursor[j]++] = (uint32_t)i;
            }
        }
    }
    free(cursor);
    d->degen_off = off;
    d->degen_dst = dst;
    return 0;
}

/* The correlated sparse pass reconstructs pass-1 paths through the APSP
 * predecessor tables.  Those tables are distinct from the optional
 * degeneracy terminal graph: PLAIN overlays need the former but not the
 * latter. */
static int mwpm_prepare_sparse_correlation(moonlab_mwpm_decoder_t* d) {
    if (d->correlated_apsp_attempted)
        return d->correlated_apsp_ready ? 0 : -1;
    d->correlated_apsp_attempted = 1;
    if (!moonlab_dem_graph_build_apsp(&d->g, 1, MWPM_ACCURACY_APSP_MAX))
        return -1;
    if (!d->g.have_apsp || !d->g.dist_to || !d->g.obs_to || !d->g.lm_to ||
        !d->g.bdist || !d->g.bobs || !d->g.lm_b || !d->g.pred ||
        !d->g.bpred)
        return -1;
    d->correlated_apsp_ready = 1;
    return 0;
}

static void mwpm_prepare_sparse_degeneracy(moonlab_mwpm_decoder_t* d) {
    if (d->accuracy_apsp_attempted) return;
    d->accuracy_apsp_attempted = 1;
    if (!d->g.have_apsp &&
        !moonlab_dem_graph_build_apsp(&d->g, d->correlated,
                                      MWPM_ACCURACY_APSP_MAX))
        return;
    if (d->correlated && !d->correlated_apsp_ready) return;
    if (mwpm_build_degeneracy_graph(d) != 0 ||
        moonlab_sb_graph_init_degeneracy(&d->degen_sb_graph, &d->g,
                                         d->degen_off,
                                         d->degen_dst) != 0)
        return;
    const size_t nd = d->g.ndet;
    const size_t npair = d->degen_off[nd];
    d->degen_weight = (uint32_t*)malloc((npair ? npair : 1) *
                                        sizeof(uint32_t));
    d->degen_weight_plus1 = (uint32_t*)calloc(nd * nd, sizeof(uint32_t));
    if (!d->degen_weight || !d->degen_weight_plus1) {
        free(d->degen_weight);
        free(d->degen_weight_plus1);
        d->degen_weight = NULL;
        d->degen_weight_plus1 = NULL;
        moonlab_sb_graph_free(&d->degen_sb_graph);
        return;
    }
    for (size_t u = 0; u < nd; u++) {
        size_t k = d->degen_off[u];
        for (size_t a = d->degen_sb_graph.off[u] +
                            d->degen_sb_graph.boundary_count[u];
             a < d->degen_sb_graph.off[u + 1]; a++, k++) {
            const moonlab_sb_arc* arc = &d->degen_sb_graph.arc[a];
            d->degen_dst[k] = arc->dst;
            d->degen_weight[k] = arc->weight;
            d->degen_weight_plus1[u * nd + arc->dst] = arc->weight + 1;
        }
    }
    d->have_degen_sb_graph = 1;
    d->accuracy_apsp = 1;
}

long moonlab_mwpm_decode_batch_weights(
    moonlab_mwpm_decoder_t* d, const uint8_t* det, size_t num_shots,
    int num_threads, uint8_t* obs_out, double* weight_out) {
    if (!d || !det || !obs_out || num_shots == 0) return -1;

    /* Complete every shared preparation before workers exist.  A sparse
     * correlated decoder is never allowed to quietly take the uncorrelated
     * single-pass route: the physical-edge overlay needs APSP and BOTH
     * predecessor traces, including on the 4096-detector cap boundary. */
    if (d->sparse && d->correlated &&
        (d->sparse_path != MWPM_SPARSE_BLOSSOM ||
         mwpm_prepare_sparse_correlation(d) != 0))
        return -1;

    /* The DEGENERACY terminal graph is an additional optional allocation.
     * PLAIN correlated overlays deliberately do not depend on it. */
    if (d->sparse && d->mode == MOONLAB_MWPM_MODE_DEGENERACY &&
        d->sparse_path == MWPM_SPARSE_BLOSSOM)
        mwpm_prepare_sparse_degeneracy(d);
    if (d->sparse && d->correlated &&
        d->mode == MOONLAB_MWPM_MODE_DEGENERACY && !d->accuracy_apsp)
        return -1;

    int nthreads = num_threads;
#ifdef _OPENMP
    if (nthreads <= 0) nthreads = omp_get_max_threads();
#else
    if (nthreads <= 0) nthreads = 1;
#endif
    if ((size_t)nthreads > num_shots) nthreads = (int)num_shots;
    if (nthreads < 1) nthreads = 1;

    const size_t base = num_shots / (size_t)nthreads;
    const size_t rem  = num_shots % (size_t)nthreads;
    int err = 0;

#ifdef _OPENMP
#   pragma omp parallel for num_threads(nthreads) schedule(static, 1) reduction(|:err)
#endif
    for (int tid = 0; tid < nthreads; tid++) {
        size_t bs = base + ((size_t)tid < rem ? 1 : 0);
        size_t off = (size_t)tid * base + ((size_t)tid < rem ? (size_t)tid : rem);
        if (bs == 0) continue;
        mwpm_scratch s;
        if (mwpm_scratch_init(&s, d) != 0) { err |= 1; continue; }
        const size_t ndet = d->g.ndet;
        for (size_t t0 = 0; t0 < bs; t0 += MWPM_TILE) {
            const size_t tn = (bs - t0 < MWPM_TILE) ? bs - t0 : MWPM_TILE;
            /* The public ABI is detector-major bytes.  Sparse decoding packs
             * that tile into shot-major bit planes while the source reads
             * are contiguous; defect extraction then visits set bits only.
            * The dense reference keeps its established byte transpose. */
            if (d->sparse) {
                memset(s.packed, 0,
                       tn * s.packed_words * sizeof(uint64_t));
                for (size_t i = 0; i < ndet; i++) {
                    const uint8_t* src = det + i * num_shots + off + t0;
                    const size_t w = i >> 6;
                    const uint64_t bit = UINT64_C(1) << (i & 63);
                    size_t k = 0;
#if defined(__BYTE_ORDER__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
                    for (; k + 8 <= tn; k += 8) {
                        uint64_t bytes;
                        memcpy(&bytes, src + k, sizeof(bytes));
                        bytes = ((bytes & UINT64_C(0x7f7f7f7f7f7f7f7f)) +
                                 UINT64_C(0x7f7f7f7f7f7f7f7f)) | bytes;
                        unsigned mask = (unsigned)(
                            ((bytes & UINT64_C(0x8080808080808080)) *
                             UINT64_C(0x0002040810204081)) >> 56);
                        while (mask) {
                            const unsigned b = (unsigned)__builtin_ctz(mask);
                            s.packed[(k + b) * s.packed_words + w] |= bit;
                            mask &= mask - 1;
                        }
                    }
#endif
                    for (; k < tn; k++)
                        if (src[k])
                            s.packed[k * s.packed_words + w] |= bit;
                }
            } else {
                for (size_t i = 0; i < ndet; i++) {
                    const uint8_t* src = det + i * num_shots + off + t0;
                    uint8_t* dst = s.tile + i;
                    for (size_t k = 0; k < tn; k++) dst[k * ndet] = src[k];
                }
            }
            for (size_t k = 0; k < tn; k++) {
                const size_t shot = off + t0 + k;
                uint64_t obs = 0;
                double w = 0.0;
                const uint8_t* row = d->sparse ? NULL : s.tile + k * ndet;
                const uint64_t* bits = d->sparse
                    ? s.packed + k * s.packed_words : NULL;
                if (mwpm_decode_shot(d, &s, row, bits, &obs,
                                     weight_out ? &w : NULL) != 0)
                    err |= 1;
                for (size_t o = 0; o < d->g.nobs; o++)
                    obs_out[o * num_shots + shot] = (uint8_t)((obs >> o) & 1u);
                if (weight_out) weight_out[shot] = w;
            }
        }
        if (d->router_trace) {
            atomic_fetch_add_explicit(&d->router_shots, s.router_shots,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->router_defects, s.router_defects,
                                      memory_order_relaxed);
            for (size_t z = 0; z < 16; z++)
                atomic_fetch_add_explicit(&d->router_level[z],
                                          s.router_level[z],
                                          memory_order_relaxed);
            for (size_t z = 0; z < 3; z++)
                atomic_fetch_add_explicit(&d->router_components[z],
                                          s.router_components[z],
                                          memory_order_relaxed);
            atomic_fetch_add_explicit(&d->router_blossom_shots,
                                      s.router_blossom_shots,
                                      memory_order_relaxed);
        }
        if (d->accuracy_trace) {
            atomic_fetch_add_explicit(&d->degen_shots, s.degen_shots,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_certified,
                                      s.degen_certified,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_fallback, s.degen_fallback,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_build_ns, s.degen_build_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_match_ns, s.degen_match_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_finish_ns, s.degen_finish_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_seed_ns, s.degen_seed_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_separator_ns,
                                      s.degen_separator_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_seed_scans,
                                      s.degen_seed_scans,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_separator_scans,
                                      s.degen_separator_scans,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->degen_dual_queries,
                                      s.degen_dual_queries,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_shots, s.corr_shots,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_skipped, s.corr_skipped,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_pass2, s.corr_pass2,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_overlay_edges,
                                      s.corr_overlay_edges,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_affected_defects,
                                      s.corr_affected_defects,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_total_defects,
                                      s.corr_total_defects,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_pass1_ns, s.corr_pass1_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_mark_reweight_ns,
                                      s.corr_mark_reweight_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_build_ns,
                                      s.corr_boost_build_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_pass2_ns, s.corr_pass2_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_finish_ns, s.corr_finish_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_builds,
                                      s.corr_boost_trace.builds,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_candidate_screen_ns,
                                      s.corr_boost_trace.candidate_screen_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_mini_graph_ns,
                                      s.corr_boost_trace.mini_graph_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_static_gather_ns,
                                      s.corr_boost_trace.static_gather_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_relaxation_ns,
                                      s.corr_boost_trace.relaxation_ns,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_candidates_in,
                                      s.corr_boost_trace.candidates_in,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_candidates_kept,
                                      s.corr_boost_trace.candidates_kept,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_mini_nodes,
                                      s.corr_boost_trace.mini_nodes,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_affected_rows,
                                      s.corr_boost_trace.affected_rows,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_relaxation_rounds,
                                      s.corr_boost_trace.relaxation_rounds,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_relaxation_edge_attempts,
                                      s.corr_boost_trace.relaxation_edge_attempts,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&d->corr_boost_relaxation_improvements,
                                      s.corr_boost_trace.relaxation_improvements,
                                      memory_order_relaxed);
        }
        mwpm_scratch_free(&s);
    }
    return err ? -1 : (long)num_shots;
}

long moonlab_mwpm_decode_batch(
    moonlab_mwpm_decoder_t* d, const uint8_t* det, size_t num_shots,
    int num_threads, uint8_t* obs_out) {
    return moonlab_mwpm_decode_batch_weights(d, det, num_shots, num_threads,
                                             obs_out, NULL);
}
