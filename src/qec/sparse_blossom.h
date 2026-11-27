/**
 * @file sparse_blossom.h
 * @brief Integer detector graph and exact sparse-blossom engine (internal).
 *
 * Sparse blossom (Higgott & Gidney, arXiv:2303.15933).
 *
 * The implementation follows the paper's detector-graph formulation: graph
 * edges have even integer lengths, boundaries are half-edges, and all
 * per-shot state lives in a reusable engine arena.  This header is internal;
 * the public decoder API remains in mwpm_decoder.h.
 */
#ifndef MOONLAB_SPARSE_BLOSSOM_H
#define MOONLAB_SPARSE_BLOSSOM_H

#include "dem_graph.h"
#include "../applications/moonlab_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** One directed detector-graph adjacency entry. */
typedef struct {
    uint32_t dst;      /**< detector index, or MOONLAB_DEM_BOUNDARY. */
    uint32_t weight;   /**< non-negative even integer length. */
    uint64_t obs;      /**< observable parity crossed by this arc. */
} moonlab_sb_arc;

/**
 * Immutable detector graph compiled once per decoder.
 *
 * Boundary half-edges precede regular arcs in each node's CSR row.  The
 * floating-point input weights are used only here, during construction.  A
 * decoded integer path weight q represents q / weight_scale input units.
 */
typedef struct {
    size_t          nnode;
    size_t          narc;
    size_t          nedge;
    size_t*         off;
    uint32_t*       boundary_count;
    moonlab_sb_arc* arc;
    uint32_t*       edge; /**< source DEM edge per arc; NULL for terminal graphs. */
    double          weight_scale;
    int             terminal_only; /**< arcs are direct terminal pair costs. */
    int             all_nodes_active; /**< terminal view contains only live nodes. */
} moonlab_sb_graph;

/** Compile a DEM graph into the flat integer graph used by sparse blossom. @stability beta */
MOONLAB_API int moonlab_sb_graph_init(moonlab_sb_graph* out,
                                      const moonlab_dem_graph* graph);

/** Compile the exact degeneracy-adjusted useful-pair graph. @stability beta */
MOONLAB_API int moonlab_sb_graph_init_degeneracy(moonlab_sb_graph* out,
                                                 const moonlab_dem_graph* graph,
                                                 const size_t* pair_off,
                                                 const uint32_t* pair_dst);

/** Release a compiled sparse-blossom graph and zero it. @stability beta */
MOONLAB_API void moonlab_sb_graph_free(moonlab_sb_graph* graph);

/** Reusable per-worker sparse-blossom state. */
typedef struct moonlab_sb_engine moonlab_sb_engine;

/** Opt-in operation counters used by the sparse-blossom parity probes. */
typedef struct {
    uint64_t shots;
    uint64_t defects;
    uint64_t tracker_requests;
    uint64_t tracker_repeated_requests;
    uint64_t queue_pushes;
    uint64_t queue_pops;
    uint64_t accepted_pops;
    uint64_t stale_pops;
    uint64_t accepted_arrivals;
    uint64_t accepted_collisions;
    uint64_t accepted_boundaries;
    uint64_t accepted_shrinks;
    uint64_t edge_scans;
    uint64_t primal_transitions;
    uint64_t setup_alloc_calls;
    uint64_t setup_alloc_bytes;
    uint64_t alloc_calls;
    uint64_t alloc_bytes;
    uint64_t steady_alloc_calls;
    uint64_t steady_alloc_bytes;
    uint64_t steady_queue_growths;
    uint64_t steady_region_growths;
    uint64_t steady_alt_growths;
    uint64_t steady_cycle_growths;
    uint64_t steady_matcher_temp_growths;
    uint64_t steady_match_growths;
    uint64_t steady_search_growths;
    uint64_t begin_clear_nodes;
    uint64_t begin_clear_bytes;
    uint64_t shell_clear_nodes;
    uint64_t shell_clear_bytes;
    uint64_t path_searches;
    uint64_t path_heap_pops;
    uint64_t path_edge_scans;
    uint64_t region_high_water;
    uint64_t alt_high_water;
    uint64_t cycle_high_water;
    uint64_t match_high_water;
    uint64_t queue_capacity_high_water;
    uint64_t node_event_searches;
    uint64_t node_searches_growing;
    uint64_t edge_boundary_scans;
    uint64_t edge_same_owner_skips;
    uint64_t edge_other_empty;
    uint64_t edge_other_growing;
    uint64_t edge_other_frozen;
    uint64_t edge_other_shrinking;
} moonlab_sb_probe_stats;

/** Reset/read counters. Release builds return zeros unless compiled with
 * MOONLAB_SB_PROBE; the normal decoder hot path has no counter overhead. @stability beta */
MOONLAB_API void moonlab_sb_probe_reset(void);
/** @stability beta */
MOONLAB_API void moonlab_sb_probe_read(moonlab_sb_probe_stats* out);

/** Allocate one reusable engine for a compiled graph. @stability beta */
MOONLAB_API moonlab_sb_engine* moonlab_sb_engine_new(const moonlab_sb_graph* graph);

/** Release one reusable engine. @stability beta */
MOONLAB_API void moonlab_sb_engine_free(moonlab_sb_engine* engine);

/** Select another graph view backed by the engine's existing node arena. @stability beta */
MOONLAB_API int moonlab_sb_engine_set_graph(moonlab_sb_engine* engine,
                                            const moonlab_sb_graph* graph);

/** Quantize one floating-point edge weight exactly as graph construction. @stability beta */
MOONLAB_API int moonlab_sb_quantize_weight(const moonlab_sb_graph* graph,
                                           double weight, uint32_t* quantized);

/**
 * Install shot-local physical-edge weights for the next sparse solve.
 *
 * The immutable graph is never changed.  The engine owns a sparse overlay
 * indexed by source DEM edge, and duplicate entries retain the lowest
 * weight.  An active overlay cannot be nested: a second begin fails without
 * changing the existing overlay.  Edge ids must be valid and weights must be
 * even.  Call ::moonlab_sb_overlay_end after the solve.
 * @stability beta
 */
MOONLAB_API int moonlab_sb_overlay_begin(moonlab_sb_engine* engine,
                                         const uint32_t* edges,
                                         const uint32_t* weights,
                                         size_t count);

/** Revert the active shot-local overlay without scanning the graph. @stability beta */
MOONLAB_API void moonlab_sb_overlay_end(moonlab_sb_engine* engine);

/** Solve without extracting, so a caller can separate omitted dual columns. @stability beta */
MOONLAB_API int moonlab_sb_solve_begin(moonlab_sb_engine* engine,
                                       const uint32_t* defects, size_t num_defects);

/** Read terminal constraints after solve_begin and before solve_finish. @stability beta */
MOONLAB_API int64_t moonlab_sb_dual_boundary_lhs(const moonlab_sb_engine* engine,
                                                 uint32_t terminal);
/** @stability beta */
MOONLAB_API int64_t moonlab_sb_dual_pair_lhs(const moonlab_sb_engine* engine,
                                             uint32_t first, uint32_t second);

/** Extract the pending solve's primal result. @stability beta */
MOONLAB_API int moonlab_sb_solve_finish(moonlab_sb_engine* engine,
                                        const uint32_t* defects, size_t num_defects,
                                        uint64_t* observables, double* weight,
                                        uint32_t* pairs, size_t* num_pairs);

/**
 * Decode one sparse syndrome.
 *
 * The detector indices in @p defects must be distinct and smaller than the
 * graph's node count.  The engine is cleared in-place and remains reusable.
 * The returned weight is in the original floating-point input units.
 * @stability beta
 */
MOONLAB_API int moonlab_sb_decode(moonlab_sb_engine* engine,
                                  const uint32_t* defects, size_t num_defects,
                                  uint64_t* observables, double* weight);

/** Decode and also return final leaf matches as detector-id pairs. @stability beta */
MOONLAB_API int moonlab_sb_decode_matches(moonlab_sb_engine* engine,
                                          const uint32_t* defects, size_t num_defects,
                                          uint64_t* observables, double* weight,
                                          uint32_t* pairs, size_t* num_pairs);

/** Decode and export the terminal matching-dual constraint left sides.
 *
 * `dual_query` contains pairs of slots in the `defects` array and
 * `pair_dual[k]` receives the kth pair's dual left side. `boundary_dual` has
 * num_defects entries.  Values are in the graph's integer weight units and
 * are captured before primal extraction clears the regions.
 * @stability beta
 */
MOONLAB_API int moonlab_sb_decode_matches_dual(moonlab_sb_engine* engine,
                                               const uint32_t* defects,
                                               size_t num_defects,
                                               uint64_t* observables, double* weight,
                                               uint32_t* pairs, size_t* num_pairs,
                                               int64_t* pair_dual,
                                               int64_t* boundary_dual,
                                               const uint32_t* dual_query,
                                               size_t dual_query_count);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_SPARSE_BLOSSOM_H */
