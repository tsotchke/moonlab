/**
 * @file dem_graph.h
 * @brief Detector-error-model graph shared by the QEC decoders (internal).
 *
 * The union-find decoder and the exact-MWPM decoder consume the same input
 * and need the same precomputed structures: an edge list over detector nodes
 * plus virtual boundary nodes, a CSR adjacency, all-pairs shortest paths
 * between detectors (distance, the observables flipped along one shortest
 * path, and the log multiplicity of minimum-weight paths), the same tables to
 * the boundary, the predecessor traces that let a pairing be resolved back
 * into the edges it used, and -- for correlated decoding -- the directed CSR
 * of conditional partner weights.  This header owns all of it once.
 *
 * It also owns the correlated second pass's distance machinery, which is
 * decoder-independent: given the edges a first-pass correction used, boost
 * their mechanism partners to conditional weights and rebuild EXACT boosted
 * pairwise and boundary distances over the shot's defects.  What each decoder
 * does with those tables (re-solve per cluster, or re-match globally) is the
 * decoder's business; deriving them is not.
 *
 * This is an internal header.  Nothing here is part of the public ABI and
 * nothing here is exported; the decoders' own headers are the API surface.
 */
#ifndef MOONLAB_DEM_GRAPH_H
#define MOONLAB_DEM_GRAPH_H

#include <stddef.h>
#include <stdint.h>

#include "../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Keep optional boost kernels inside the project-wide SIMD contract.  ARM64
 * makes NEON architectural, but QSIM_ENABLE_NEON remains the user-visible
 * build switch; `_M_ARM64` covers Windows toolchains that do not advertise
 * Clang/GCC's `__aarch64__` spelling. */
#if defined(HAS_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
#define MOONLAB_BOOST_NEON_AVAILABLE 1
#else
#define MOONLAB_BOOST_NEON_AVAILABLE 0
#endif

/** Sentinel destination marking an edge that runs to the boundary. */
#define MOONLAB_DEM_BOUNDARY UINT32_MAX

/** Shared quantisation scale for matching costs and region duals. */
#define MOONLAB_MWPM_SCALE 1048576.0

/**
 * @brief Decoding graph plus every table precomputed from it.
 *
 * Nodes below ::ndet are detectors; nodes at or past it are virtual boundary
 * nodes, one per boundary edge.  Sharing a single boundary node would make
 * the boundary a hub through which clusters on opposite sides of the code
 * merge, so each boundary edge gets its own.
 */
typedef struct {
    /* Populated only when a caller supplies this as moonlab_dem_boost::trace.
     * It is deliberately plain per-worker storage: the decoder folds it into
     * atomics after each worker completes, keeping the hot build path free of
     * synchronization. */
    uint64_t builds;
    uint64_t candidate_screen_ns;
    uint64_t mini_graph_ns;
    uint64_t static_gather_ns;
    uint64_t relaxation_ns;
    uint64_t candidates_in;
    uint64_t candidates_kept;
    uint64_t mini_nodes;
    uint64_t affected_rows;
    uint64_t relaxation_rounds;
    uint64_t relaxation_edge_attempts;
    uint64_t relaxation_improvements;
} moonlab_dem_boost_trace;

typedef struct {
    size_t    ndet;      /**< detector nodes. */
    size_t    nnode;     /**< ndet + one virtual boundary node per boundary edge. */
    size_t    nobs;      /**< logical observables, <= 64. */
    size_t    nedge;     /**< edges. */
    uint32_t* ea;        /**< first endpoint of each edge, < nnode. */
    uint32_t* eb;        /**< second endpoint of each edge, < nnode. */
    double*   ewt;       /**< edge weight used for shortest paths. */
    uint64_t* eobs;      /**< observables each edge flips. */
    size_t*   adj_off;   /**< CSR node offsets, nnode + 1. */
    uint32_t* adj_edge;  /**< CSR incident edge ids, 2 * nedge. */

    /* All-pairs shortest paths, NULL until ::moonlab_dem_graph_build_apsp. */
    double*   dist_to;   /**< ndet * ndet shortest weighted distance. */
    uint64_t* obs_to;    /**< observables flipped along the stored path. */
    double*   lm_to;     /**< ln(number of minimum-weight paths). */
    double*   bdist;     /**< ndet distance to the nearest boundary. */
    uint64_t* bobs;      /**< observables along it. */
    double*   lm_b;      /**< its log multiplicity. */
    uint32_t* pred;      /**< ndet * nnode: edge into v on the stored path. */
    uint32_t* bpred;     /**< nnode: edge into v on the path from the boundary. */
    int       have_apsp; /**< nonzero once the tables above are valid. */

    /* Correlated decoding: for trigger edge e, corr_dst[corr_off[e] ..]
     * lists the partner edges of every mechanism containing e and corr_w
     * their conditional weights ln((1-P(partner|e))/P(partner|e)).  NULL on
     * a plain decoder. */
    size_t*   corr_off;
    uint32_t* corr_dst;
    double*   corr_w;
} moonlab_dem_graph;

/**
 * @brief Distance context for a matcher: the tables a pairing is scored
 *        against, either the static APSP tables indexed by detector id or a
 *        shot's boosted tables indexed by defect slot.
 *
 * All six arrays are read-only to the matcher.  Row @c i of @c dist starts at
 * @c i*stride.
 */
typedef struct {
    const double*   dist;
    const uint64_t* obsm;
    const double*   lm;
    const double*   bd;
    const uint64_t* bo;
    const double*   blm;
    size_t          stride;
} moonlab_dem_dctx;

/**
 * @brief Build the graph, adjacency and correlation CSR from an edge list.
 *
 * Does not build the all-pairs tables; call
 * ::moonlab_dem_graph_build_apsp for those.  On failure the graph is left
 * safe to pass to ::moonlab_dem_graph_free.
 *
 * @param g            zeroed graph to fill.
 * @param edge_weight  NULL, zero or negative entries fall back to unit weight.
 * @param edge_prob    per-edge merged flip probability; required when
 *                     num_corr > 0, ignored otherwise.
 * @param corr_a,corr_b,corr_joint_p,num_corr correlation links; see
 *                     ::moonlab_uf_decoder_new_correlated for their meaning.
 * @return 0 on success, -1 on invalid input or allocation failure.
 * @stability beta
 */
MOONLAB_API int moonlab_dem_graph_build(moonlab_dem_graph* g,
                                        size_t num_detectors, size_t num_observables,
                                        const uint32_t* edge_a, const uint32_t* edge_b,
                                        const double* edge_weight, const uint64_t* edge_obs,
                                        size_t num_edges,
                                        const double* edge_prob,
                                        const uint32_t* corr_a, const uint32_t* corr_b,
                                        const double* corr_joint_p, size_t num_corr);

/**
 * @brief Precompute detector-to-detector and detector-to-boundary shortest
 *        paths, with their observable masks and log multiplicities.
 *
 * Skipped, leaving @c have_apsp zero, when the dense ndet*ndet tables would
 * exceed @c max_detectors.
 *
 * @param want_pred nonzero also allocates and fills the predecessor traces
 *                  the correlated pass needs.
 * @return 1 if the tables were built, 0 if skipped or allocation failed.
 * @stability beta
 */
MOONLAB_API int moonlab_dem_graph_build_apsp(moonlab_dem_graph* g, int want_pred,
                                             size_t max_detectors);

/** @brief Release every table the graph owns and zero it. @stability beta */
MOONLAB_API void moonlab_dem_graph_free(moonlab_dem_graph* g);

/**
 * @brief Conditional weight of a partner edge given its correlated trigger
 *        edge was decided flipped.
 *
 * Exact within the independent-mechanism model.  Split each edge's sources
 * into the joint mechanisms (probability q of firing, flipping both edges)
 * and the edge-only remainder, recovered from the merged marginals by
 * inverting the XOR combination, p = q(1-q_only) + q_only(1-q), so
 * q_only = (p - q)/(1 - 2q).  Given the trigger flipped, the flip came from a
 * joint mechanism with probability r = q(1-q_t) / (q(1-q_t) + q_t(1-q)); the
 * partner is then flipped iff an odd number of its remaining sources fired,
 * P(partner | trigger) = r(1-q_p) + (1-r)q_p.  The returned weight
 * ln((1-P)/P) is floored at a small positive value so shortest paths stay
 * well defined even when P crosses 1/2.
 * @stability beta
 */
MOONLAB_API double moonlab_dem_cond_weight(double p_trig, double p_par, double q);

/**
 * @brief Scratch for the correlated second pass's boosted distances.
 *
 * Sized once per thread against a node cap: a shot whose defects plus
 * boosted-edge endpoints exceed the cap keeps its first-pass answer.
 */
typedef struct {
    size_t    maxt;      /**< mini-graph node cap. */
    size_t    nedge;
    uint32_t* ulist;     /**< edges used by pass 1 this shot. */
    size_t    nused;
    uint32_t* estamp;    /**< per edge: shot stamp when used. */
    uint32_t* ostamp;    /**< per edge: shot stamp when boosted. */
    double*   oval;      /**< per edge: boosted weight, valid under ostamp. */
    uint32_t* olist;     /**< boosted edges this shot, all candidates. */
    size_t    nov_all;   /**< how many. */
    uint32_t* klist;     /**< of those, the ones kept for one defect subset. */
    uint32_t* ov_sa;     /**< mini-graph slot of each boosted edge's endpoints, */
    uint32_t* ov_sb;     /**<   UINT32_MAX for the boundary. */
    uint32_t  stamp;
    uint32_t* tnod;      /**< mini-graph slot -> detector id. */
    /* The static tables restricted to the mini-graph, gathered once per
     * shot.  The relaxation reads a row of these for every improving
     * crossing it finds, which is the decoder's hottest loop; indexing the
     * global ndet-wide rows through tnod[] there costs a gather per element
     * where a contiguous row costs a load. */
    double*   md;        /**< nt x nt static distance, row stride maxt. */
    uint64_t* mo;
    double*   mlm;
    double*   mbd;       /**< nt static boundary distance. */
    uint64_t* mbo;
    double*   mblm;
    double*   ddist;     /**< boosted pairwise tables, row stride maxt. */
    uint64_t* dobsm;
    double*   dlm;
    double*   dbd;       /**< boosted boundary tables, maxt entries. */
    uint64_t* dbo;
    double*   dblm;
    double*   wdist;     /**< relaxation work arrays, maxt + 1. */
    uint64_t* wobs;
    double*   wlm;
    moonlab_dem_boost_trace* trace; /**< optional per-worker trace sink. */
    int       kernel_neon; /**< construction-latched target-row kernel. */
} moonlab_dem_boost;

/**
 * @brief Allocate boost scratch for @p g with a mini-graph cap of @p maxt.
 * @return 0 on success, -1 on allocation failure (scratch left freeable).
 * @stability beta
 */
MOONLAB_API int moonlab_dem_boost_init(moonlab_dem_boost* b, const moonlab_dem_graph* g,
                                       size_t maxt);

/** Allocate only trigger/reweight scratch for sparse physical-edge overlays. @stability beta */
MOONLAB_API int moonlab_dem_boost_init_overlay(moonlab_dem_boost* b,
                                               const moonlab_dem_graph* g);

/** @brief Release boost scratch. @stability beta */
MOONLAB_API void moonlab_dem_boost_free(moonlab_dem_boost* b);

/** @brief Start a shot: bump the stamp and forget the previous shot's marks. @stability beta */
MOONLAB_API void moonlab_dem_boost_begin(moonlab_dem_boost* b);

/**
 * @brief Mark the edges one first-pass pairing's stored path runs through.
 *
 * Walks the APSP predecessor trace from @p v back to @p u, or from @p u back
 * to the boundary when @p v is UINT32_MAX.  Both are detector ids.  Requires
 * the graph's predecessor traces.  If either trace is unavailable this is a
 * no-op; decoders that require correlated decoding must reject that state
 * before starting workers.
 * @stability beta
 */
MOONLAB_API void moonlab_dem_boost_mark_pair(const moonlab_dem_graph* g,
                                             moonlab_dem_boost* b,
                                             uint32_t u, uint32_t v);

/**
 * @brief Derive the shot's exact boosted distance tables.
 *
 * Applies the precomputed conditional reweighting to every marked edge's
 * mechanism partners, discards boosts that cannot improve any pairwise or
 * boundary distance among @p defs, and rebuilds the boosted tables by
 * shortcut relaxation over the survivors.  The relaxation is exact: a boosted
 * shortest path decomposes at its last boosted crossing into a prefix, that
 * edge, and a purely static tail (virtual boundary nodes have degree one, so
 * no path passes through the boundary), and iterating to fixpoint reproduces
 * arbitrarily chained crossings.
 *
 * On success @c b->ddist / @c dobsm / @c dlm (row stride @c b->maxt, indexed
 * by defect slot) and @c b->dbd / @c dbo / @c dblm hold the boosted tables,
 * and @p flags[i] says whether defect i's rows changed at all -- an unflagged
 * defect provably kept every static distance, which callers use to skip work.
 *
 * @param defs  the shot's lit detectors.
 * @param ndef  how many; must not exceed @c b->maxt.
 * @param flags receives ndef bytes.
 * @return 1 when the tables were built, 0 when the caller should keep its
 *         first-pass answer (nothing boosted, nothing improving, or the
 *         mini-graph cap exceeded).
 */
/**
 * @brief Apply the conditional reweighting of every marked edge's mechanism
 *        partners, producing this shot's boosted-edge candidates.
 *
 * Call once per shot, after the marks and before any
 * ::moonlab_dem_boost_build.  The candidates land in @c olist / @c oval.
 *
 * @return how many candidates there are; 0 means nothing was boosted and the
 *         caller should keep its first-pass answer.
 * @stability beta
 */
MOONLAB_API size_t moonlab_dem_boost_reweight(const moonlab_dem_graph* g,
                                              moonlab_dem_boost* b);

/**
 * @brief Derive exact boosted distance tables over one set of defects.
 *
 * Discards the candidates that cannot improve any pairwise or boundary
 * distance among @p defs, then rebuilds the boosted tables by shortcut
 * relaxation over the survivors.  The relaxation is exact: a boosted
 * shortest path decomposes at its last boosted crossing into a prefix, that
 * edge, and a purely static tail (virtual boundary nodes have degree one, so
 * no path passes through the boundary), and iterating to fixpoint reproduces
 * arbitrarily chained crossings.
 *
 * Called with the whole shot's defects this is a global rebuild; called once
 * per component of a decomposed matching it costs a fraction of that, since
 * both the surviving candidate set and the mini-graph shrink to the
 * component's neighbourhood.
 *
 * On success @c b->ddist / @c dobsm / @c dlm (row stride @c b->maxt, indexed
 * by position in @p defs) and @c b->dbd / @c dbo / @c dblm hold the boosted
 * tables.  @p flags is a conservative affected-row superset: once a candidate
 * survives the early relevance proof, every row may be flagged to avoid a
 * second quadratic classification pass.  An unflagged defect nevertheless
 * provably kept every static distance.
 *
 * @param defs  the defects to build tables for.
 * @param ndef  how many; must not exceed @c b->maxt.
 * @param flags receives ndef bytes.
 * @return 1 when the tables were built, 0 when the caller should keep its
 *         first-pass answer (nothing improving, or the mini-graph cap
 *         exceeded).
 * @stability beta
 */
MOONLAB_API int moonlab_dem_boost_build(const moonlab_dem_graph* g, moonlab_dem_boost* b,
                                        const uint32_t* defs, size_t ndef, uint8_t* flags);

/* ------------------------------------------------------------------ */
/*  Certified adaptive local discovery                                */
/* ------------------------------------------------------------------ */
/**
 * @brief Per-shot scratch for the exact sparse router.
 *
 * CLOSURE CERTIFICATE.  Defect i owns a nondecreasing ball cap r_i, and its
 * Dijkstra settles the closed metric ball B(i,r_i).  For each graph edge the
 * router tests every pair of balls covering its endpoints.  If
 * d(i,j)<=r_i+r_j, a shortest i-j path has a split vertex or split edge whose
 * two sides lie in those balls, so that scan discovers (i,j) with its exact
 * distance.  Contrapositively, an undiscovered pair has
 * d(i,j)>r_i+r_j.  The router starts every
 * cap at a small graph-scaled radius and doubles the endpoints of every
 * unknown pair for which
 *
 *     r_i + r_j < bd(i) + bd(j).
 *
 * It stops only when no such pair remains.  At that point every omitted pair
 * obeys d(i,j) >= bd(i)+bd(j), so replacing it by the two boundary
 * assignments never raises matching cost.  Deleting all omitted pairs is
 * exactly the decoder's established prune theorem; its connected components
 * are independent and the existing dense blossom may solve each one.
 *
 * Termination does not rely on syndrome geometry.  Caps never exceed bd;
 * when r_i=bd(i) and r_j=bd(j), the displayed inequality is automatic.  If
 * no boundary is reachable, geometric doubling continues until Dijkstra
 * exhausts i's graph component, which discovers every reachable partner.
 * Thus adversarial shots can make this construction slow, but never wrong.
 *
 * Search state is stamped and reused; the ball arena grows geometrically to
 * the largest shot seen by one worker rather than being precomputed for all
 * detector pairs.
 */
typedef struct {
    size_t    nnode;
    size_t    cap_def;
    size_t    heap_cap;
    size_t    hn;
    uint32_t* heap_node;
    double*   heap_key;
    double*   dist;
    uint64_t* obsm;
    double*   lmv;
    uint32_t* stamp;
    uint32_t* done_stamp;
    uint32_t  cur;
    uint32_t* defect_of;  /**< detector node -> defect slot this shot. */
    double*   radius;     /**< final logical cap r_i. */
    uint8_t*  level;      /**< number of doublings applied to r_i. */
    uint8_t*  complete;   /**< source search exhausted its component. */
    uint8_t*  grow;       /**< per-round endpoints needing another doubling. */
    uint32_t* ball_off;
    uint32_t* ball_node;
    double*   ball_dist;
    uint64_t* ball_obs;
    double*   ball_lm;
    uint32_t* ball_src;
    size_t    nball;
    size_t    cap_ball;
    uint32_t* nsrc_off;
    uint32_t* nsrc_idx;
    uint32_t* nsrc_cnt;
    uint32_t* seen;
    double*   dist_to;
    uint64_t* obs_to;
    double*   lm_to;
    double*   bd;
    uint64_t* bo;
    double*   blm;
    size_t    stride;
    double    edge_quantum;
} moonlab_dem_router;

/** @brief Allocate certified-router scratch for @p g. @stability beta */
MOONLAB_API int moonlab_dem_router_init(moonlab_dem_router* r,
                                        const moonlab_dem_graph* g);

/** @brief Release certified-router scratch. @stability beta */
MOONLAB_API void moonlab_dem_router_free(moonlab_dem_router* r);

/**
 * @brief Discover the exact pruned defect metric with adaptive doubling.
 *
 * @p static_bd, @p static_bo and @p static_blm are the single
 * construction-time multi-boundary Dijkstra results shared by all threads.
 * On success the six result arrays and ::stride form a ::moonlab_dem_dctx.
 * Missing entries are certified pruneable by the proof above.
 * @stability beta
 */
MOONLAB_API int moonlab_dem_router_build(const moonlab_dem_graph* g,
                                         moonlab_dem_router* r,
                                         const uint32_t* defs, size_t ndef,
                                         const double* static_bd,
                                         const uint64_t* static_bo,
                                         const double* static_blm,
                                         int want_lm);

/* ------------------------------------------------------------------ */
/*  Region growth: the decoding metric without all-pairs tables        */
/* ------------------------------------------------------------------ */

/** How an alternating-tree region changes while the common clock moves. */
typedef enum {
    MOONLAB_DEM_REGION_SHRINK = -1,
    MOONLAB_DEM_REGION_STATIONARY = 0,
    MOONLAB_DEM_REGION_GROW = 1
} moonlab_dem_region_growth;

/** Label of a top-level region in the current alternating forest. */
typedef enum {
    MOONLAB_DEM_REGION_FREE = -1,
    MOONLAB_DEM_REGION_S = 0,
    MOONLAB_DEM_REGION_T = 1
} moonlab_dem_region_label;

/** A firing condition shared by every active region. */
typedef enum {
    MOONLAB_DEM_EVENT_COLLISION = 0,
    MOONLAB_DEM_EVENT_BOUNDARY = 1,
    MOONLAB_DEM_EVENT_DUAL_ZERO = 2
} moonlab_dem_event_kind;

/** One defect region and its alternating-forest state. */
typedef struct {
    double   dual;       /**< current region dual radius. */
    double   clock;      /**< clock value at the last state change. */
    int8_t   growth;     /**< ::moonlab_dem_region_growth. */
    int8_t   label;      /**< ::moonlab_dem_region_label. */
    uint32_t tree;       /**< alternating-tree root, or UINT32_MAX. */
    uint32_t parent;     /**< parent region in that tree. */
    uint32_t match;      /**< currently matched region. */
    uint32_t blossom;    /**< containing top-level blossom. */
    uint32_t owned_head; /**< first graph node in the owned-node list. */
    uint32_t owned_tail; /**< last graph node in the owned-node list. */
} moonlab_dem_region;

/** Heap item for collision, boundary-contact, and dual-zero events. */
typedef struct {
    double   fire;       /**< common-clock value at which the event is tight. */
    double   distance;   /**< underlying path distance represented by it. */
    uint32_t a, b;       /**< regions; b is UINT32_MAX at the boundary. */
    uint32_t edge;       /**< graph edge carrying the contact, if any. */
    uint64_t obsm;       /**< observables on the represented path. */
    uint8_t  kind;       /**< ::moonlab_dem_event_kind. */
} moonlab_dem_event;

/* Opaque reuse of the decoder's verified weighted-blossom engine.  Region
 * growth asks it for a dual certificate; the decoder still owns the final
 * matching and public behaviour. */
typedef struct moonlab_mwpm_dual_state moonlab_mwpm_dual_state;

/** @stability beta */
MOONLAB_API moonlab_mwpm_dual_state* moonlab_mwpm_dual_state_new(void);
/** @stability beta */
MOONLAB_API void moonlab_mwpm_dual_state_free(moonlab_mwpm_dual_state* s);
/** @stability beta */
MOONLAB_API int moonlab_mwpm_dual_solve(moonlab_mwpm_dual_state* s,
                                        const double* dist, const double* lm,
                                        const double* bd, const double* blm,
                                        size_t stride, size_t ndef, int degen,
                                        int64_t* two_alpha, uint64_t stats[3]);
/**
 * @brief Per-shot scratch for deriving the defect metric by alternating
 *        region growth.
 *
 * The all-pairs tables answer every pairing query in O(1) but cost
 * ndet^2 doubles to build and hold.  This core instead maintains one region
 * per defect, the graph nodes each region currently owns, and a shared queue
 * of region collision, boundary-contact, and zero-dual events.  S regions
 * grow, T regions shrink, matched regions outside a search are stationary;
 * cross-tree tight collisions augment, same-tree collisions contract an odd
 * blossom, and a shrinking T blossom expands exactly when its dual is zero.
 *
 * The correctness invariant is the matching LP invariant, not a geometric
 * radius bound.  After every event, the laminar region/blossom dual is
 * feasible for every discovered edge and every matched edge is tight.  To
 * cover the implicit metric closure, a shortest-path search from region i is
 * stopped only at its CURRENT dual threshold alpha(i)+max alpha(j).  Any
 * omitted edge violating dual feasibility has
 *
 *     d(i,j) < alpha(i) + alpha(j),
 *
 * so that search must settle j and enqueue the collision.  Conversely, when
 * a round finds none, the blossom dual is feasible for every implicit edge;
 * weak duality plus the tight primal matching certifies the current optimum.
 * Thus no tight edge needed by an optimum is missed.  A region that collided
 * earlier can resume with a new alpha after augmentation or blossom
 * expansion, which is precisely the case no static collision-stopping radius
 * can handle.
 *
 * Memory is O(ndet + ndef^2): the dense block that comes out is indexed by
 * this shot's defects, never by all detector pairs.
 */
typedef struct {
    size_t    cap_def;    /**< defects the output block is sized for. */
    size_t    nnode;
    /* Dijkstra state, stamped so a shot resets only what it touched. */
    uint32_t* heap_node;
    double*   heap_key;
    size_t    hn, heap_cap;
    double*   dist;
    uint64_t* obsm;
    double*   lmv;
    uint32_t* stamp;
    uint32_t  cur;
    uint32_t* defect_of;  /**< node -> defect index, UINT32_MAX if none. */
    /* Alternating-tree region state and the shared event queue. */
    moonlab_dem_region* region;
    moonlab_mwpm_dual_state* dual_state;
    int64_t* dual_potential; /**< twice each additive region potential. */
    uint32_t* owner;      /**< graph node -> owning top-level region. */
    uint32_t* owned_next; /**< intrusive links for each region's node set. */
    uint32_t* done_stamp; /**< settled-node stamps for local refinements. */
    moonlab_dem_event* event;
    size_t    nevent, event_cap;
    /* Boundary distances are graph-static.  The sparse decoder computes
     * them once per thread instead of rediscovering them for every shot. */
    double*   static_bd;
    uint64_t* static_bo;
    double*   static_blm;
    double    path_bound_lambda[12]; /**< exponential path-count bounds. */
    double    path_bound_const[12];  /**< -ln(1-row-sum) for each bound. */
    size_t    npath_bound;
    /* The defect metric, dense in the DEFECT count.  Same shape the matcher
     * reads through a moonlab_dem_dctx, with stride ::stride. */
    double*   dist_to;
    uint64_t* obs_to;
    double*   lm_to;
    double*   bd;
    uint64_t* bo;
    double*   blm;
    size_t    stride;
} moonlab_dem_local;

/**
 * @brief Allocate local-growth scratch for @p g.
 * @return 0 on success, -1 on allocation failure (scratch left freeable).
 * @stability beta
 */
MOONLAB_API int moonlab_dem_local_init(moonlab_dem_local* l, const moonlab_dem_graph* g);

/** @brief Release local-growth scratch. @stability beta */
MOONLAB_API void moonlab_dem_local_free(moonlab_dem_local* l);

/**
 * @brief Derive this shot's defect metric by alternating region growth.
 *
 * On success @c l->dist_to / @c obs_to / @c lm_to (row stride @c l->stride,
 * indexed by position in @p defs) hold the exact shortest distance, the
 * observables flipped along one shortest path, and the log multiplicity of
 * minimum-weight paths for every pairing worth making; pairings not worth
 * making are left at 1e300, which is what the matcher's own prune would have
 * done with them.  @c bd / @c bo / @c blm hold the same to the boundary.
 *
 * @param want_lm nonzero to accumulate path multiplicity.  Plain-weight
 *                decoding never reads it, and accumulating it costs an exp
 *                and a log1p at every tie; zero leaves the multiplicity
 *                arrays at zero, which is what the plain metric means.
 * @return 0 on success, -1 on allocation failure.
 * @stability beta
 */
MOONLAB_API int moonlab_dem_local_build(const moonlab_dem_graph* g, moonlab_dem_local* l,
                                        const uint32_t* defs, size_t ndef, int want_lm);

/**
 * @brief Build one region-event candidate metric.
 *
 * This entry point is internal validation plumbing for the staged P0 swap.
 * It has the same output contract as ::moonlab_dem_local_build.  Once the
 * alternating-tree path is the production implementation the wrapper above
 * delegates to this function.
 * @stability beta
 */
MOONLAB_API int moonlab_dem_local_build_regions(const moonlab_dem_graph* g,
                                                moonlab_dem_local* l,
                                                const uint32_t* defs, size_t ndef,
                                                int want_lm);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_DEM_GRAPH_H */
