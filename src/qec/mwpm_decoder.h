/**
 * @file mwpm_decoder.h
 * @brief Exact minimum-weight perfect matching decoder over a detector
 *        error model.
 *
 * Consumes exactly what ::moonlab_uf_decoder_new consumes -- a graph whose
 * nodes are detectors plus virtual boundary nodes, and whose edges are the
 * error mechanisms of a detector error model, each carrying the set of
 * logical observables it flips.  Where the union-find decoder resolves each
 * grown cluster separately, this decoder solves ONE global matching problem
 * per shot: the shot's lit detectors are paired by exact minimum-weight
 * perfect matching over the precomputed all-pairs shortest-path metric, with
 * every defect free to pair with any other defect or with the boundary.
 *
 * That distinction is the whole point.  Cluster-local matching approximates
 * global MWPM only while clusters stay small; at high defect density they
 * percolate, and a cluster boundary forbids exactly the cross pairings that
 * a global matcher would take.  This decoder has no cluster boundaries.
 *
 * MATCHING CONSTRUCTION.  For n defects the matching graph has 2n nodes:
 * one per defect, plus one virtual boundary partner per defect.  Defect i
 * connects to defect j at the shortest-path cost between them, to its OWN
 * boundary partner at its cost to the nearest boundary, and to no other
 * partner; partners connect to each other at zero cost.  A perfect matching
 * of that graph is exactly a set of defect-defect pairings plus a set of
 * defect-boundary assignments, of minimum total cost, and one always exists
 * (send every defect to its own partner).  The matcher is Galil's O(V^3)
 * blossom algorithm with dual variables and blossom shrinking, so the
 * answer is the true optimum, not a heuristic.
 *
 * WEIGHT MODES.  ::MOONLAB_MWPM_MODE_PLAIN scores a pairing by its
 * shortest-path weight alone: the same objective PyMatching's sparse blossom
 * minimises, which makes this mode an exactness oracle -- two exact matchers
 * on one objective must agree on the minimum.  ::MOONLAB_MWPM_MODE_DEGENERACY
 * (the default) scores by -ln P within the pairing approximation: the path
 * weight minus the log of the number of minimum-weight paths realising it.
 * A pairing realisable in N equally cheap ways is N times as probable, which
 * plain MWPM cannot see.
 *
 * CORRELATED TWO-PASS DECODING.  A decomposed detector error model emits
 * mechanisms like "error(p) D1 D2 ^ D3 D4": ONE physical fault whose
 * graphlike components are perfectly correlated.  A decoder built with
 * ::moonlab_mwpm_decoder_new_correlated decodes each shot twice: pass 1 as
 * usual, then, for every mechanism one of whose components lies on the
 * pass-1 matching, the partner components' probabilities are replaced by
 * their conditional probabilities given the used component, exact boosted
 * distances are recomputed, and pass 2 re-matches -- again exactly, over all
 * defects at once.  Pass 2's answer is emitted.  Correlated decoding in
 * degeneracy mode is the strongest configuration.
 *
 * SPARSE BLOSSOM.  A decoder built by
 * ::moonlab_mwpm_decoder_new_sparse and placed in
 * ::MOONLAB_MWPM_MODE_PLAIN uses the sparse blossom algorithm directly: an
 * integer-time flooder discovers only the graph events needed by one dual
 * process, and an alternating-tree matcher forms and shatters blossoms as
 * those events arrive.  The compiled detector graph is immutable and shared;
 * each batch worker owns one reusable engine.  Observable masks are recovered
 * only after augmentation, along the final matched paths.  Sparse degeneracy
 * mode retains the established multiplicity-aware reference path because
 * path degeneracy is deliberately outside the flooding engine.
 *
 * Decoding is per-shot independent, so a batch is split across threads.
 */
#ifndef MOONLAB_MWPM_DECODER_H
#define MOONLAB_MWPM_DECODER_H

#include <stddef.h>
#include <stdint.h>

#include "../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct moonlab_mwpm_decoder moonlab_mwpm_decoder_t;

/** Sentinel destination marking an edge that runs to the boundary. */
#define MOONLAB_MWPM_BOUNDARY UINT32_MAX

/** Score pairings by -ln P: path weight minus log path multiplicity. */
#define MOONLAB_MWPM_MODE_DEGENERACY 0
/** Score pairings by path weight alone, as sparse blossom does. */
#define MOONLAB_MWPM_MODE_PLAIN      1

/**
 * @brief Build a decoder from a detector error model in edge-list form.
 *
 * The edge list is interpreted exactly as ::moonlab_uf_decoder_new
 * interprets it, so the same model can be handed to both decoders.  Every
 * boundary edge gets its own virtual boundary node; the all-pairs
 * shortest-path tables (distance, path observable mask, and log path
 * multiplicity, detector-to-detector and detector-to-boundary) are
 * precomputed here, which is what makes per-shot decoding cheap.
 *
 * The decoder starts in ::MOONLAB_MWPM_MODE_DEGENERACY; switch it with
 * ::moonlab_mwpm_decoder_set_weight_mode.
 *
 * @param num_detectors   number of detector nodes.
 * @param num_observables number of logical observables (<= 64).
 * @param edge_a          first detector of each edge.
 * @param edge_b          second detector, or ::MOONLAB_MWPM_BOUNDARY.
 * @param edge_weight     edge weight; larger means less likely.  NULL, zero
 *                        and negative entries fall back to unit weight.
 * @param edge_obs        bitmask of observables this edge flips.
 * @param num_edges       number of edges.
 * @return decoder handle, or NULL on allocation failure / invalid input.
 * @stability evolving
 */
MOONLAB_API moonlab_mwpm_decoder_t* moonlab_mwpm_decoder_new(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges);

/**
 * @brief Build a decoder whose metric comes from LOCAL GROWTH rather than
 *        precomputed all-pairs tables.
 *
 * Same inputs and same optimum as ::moonlab_mwpm_decoder_new; only the sparse
 * execution differs.  Plain mode runs sparse blossom in one event-driven dual
 * process.  Degeneracy mode retains the established horizon-certified local
 * metric-builder path.
 *
 * Memory falls to O(ndet + ndef^2) and the detector cap disappears.  What it
 * gives up is the O(1) table lookup: at small distances, where the dense
 * tables sit in cache, the dense core can be faster.
 *
 * Correlated two-pass decoding is not yet layered on this core; use
 * ::moonlab_mwpm_decoder_new_correlated for that.
 *
 * @return decoder handle, or NULL on allocation failure / invalid input.
 * @stability evolving
 */
MOONLAB_API moonlab_mwpm_decoder_t* moonlab_mwpm_decoder_new_sparse(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges);

/**
 * @brief Build a CORRELATED decoder: two-pass decoding over mechanism links.
 *
 * In addition to the plain edge list, takes the per-edge merged flip
 * probability and a list of correlation links.  A link (u, v, q) states that
 * edges u and v are components of one physical mechanism (or several) whose
 * combined probability of firing is q; firing flips BOTH edges.  A mechanism
 * with C components contributes all C*(C-1)/2 pairwise links; links repeated
 * across mechanisms must be pre-combined by the caller with
 * q = q1(1-q2) + q2(1-q1).  This is the same link format
 * ::moonlab_uf_decoder_new_correlated takes.
 *
 * The conditional update applied between the passes is exact within the
 * independent-mechanism model: given pass 1 decided edge u flipped, edge v's
 * flip probability becomes P(v|u) and its pass-2 weight ln((1-P)/P).  Pass 2
 * then re-derives EXACT boosted distances between the shot's defects -- any
 * boosted shortest path decomposes into static shortest segments joined by
 * boosted edges, so relaxing over the boosted edges to fixpoint reproduces
 * the true boosted distance -- and re-runs the exact matcher over all
 * defects under them.
 *
 * @param edge_prob    merged flip probability per edge, in (0, 1).
 * @param corr_a       first edge index of each link.
 * @param corr_b       second edge index of each link.
 * @param corr_joint_p combined joint probability q per link, 0 < q < 0.5.
 * @param num_corr     number of links; 0 degrades to the plain decoder.
 * @return decoder handle, or NULL on allocation failure / invalid input.
 * @stability evolving
 */
MOONLAB_API moonlab_mwpm_decoder_t* moonlab_mwpm_decoder_new_correlated(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges,
    const double* edge_prob,
    const uint32_t* corr_a, const uint32_t* corr_b,
    const double* corr_joint_p, size_t num_corr);

/** Build the sparse-correlated decoder.
 *
 * In ::MOONLAB_MWPM_MODE_PLAIN, the physical-edge overlay is exact on this
 * sparse graph's quantised even-integer weight lattice.  Conditional weight
 * decreases that quantise to no strict decrease are ignored.  Correlated
 * sparse decoding requires APSP plus both correlation predecessor tables;
 * preparation is capped at 4096 detectors, and a batch returns a negative
 * decode error (before workers start) if that preparation is unavailable.
 * This is not an equivalence claim to unquantised or dense degeneracy
 * matching.  The default ::MOONLAB_MWPM_MODE_DEGENERACY additionally needs
 * its full degeneracy terminal tables and likewise returns a negative error
 * if they cannot be prepared.
 * @stability beta
 */
MOONLAB_API moonlab_mwpm_decoder_t* moonlab_mwpm_decoder_new_sparse_correlated(
    size_t num_detectors, size_t num_observables,
    const uint32_t* edge_a, const uint32_t* edge_b,
    const double* edge_weight, const uint64_t* edge_obs,
    size_t num_edges,
    const double* edge_prob,
    const uint32_t* corr_a, const uint32_t* corr_b,
    const double* corr_joint_p, size_t num_corr);

/**
 * @brief Select the pairing score: ::MOONLAB_MWPM_MODE_DEGENERACY (default)
 *        or ::MOONLAB_MWPM_MODE_PLAIN.
 *
 * @return 0 on success, -1 on a NULL handle or an unknown mode.
 * @stability evolving
 */
MOONLAB_API int moonlab_mwpm_decoder_set_weight_mode(
    moonlab_mwpm_decoder_t* d, int mode);

/**
 * @brief Current pairing score mode, or -1 for a NULL handle.
 * @stability evolving
 */
MOONLAB_API int moonlab_mwpm_decoder_weight_mode(
    const moonlab_mwpm_decoder_t* d);

/**
 * @brief Release a decoder built by ::moonlab_mwpm_decoder_new or
 *        ::moonlab_mwpm_decoder_new_correlated.
 *
 * Frees the edge tables, the detector adjacency, the precomputed all-pairs
 * distance / observable / multiplicity / predecessor caches and the
 * correlation adjacency, then the handle itself.
 *
 * @param d Decoder handle to release; NULL is a no-op.
 * @stability evolving
 */
MOONLAB_API void moonlab_mwpm_decoder_free(moonlab_mwpm_decoder_t* d);

/**
 * @brief Decode a batch of shots.
 *
 * @param d       decoder handle.
 * @param det     detector data, detector-major: detector i of shot s at
 *                det[i * num_shots + s], matching the layout
 *                pauli_frame_batch_sample_detectors writes.
 * @param num_shots number of shots.
 * @param num_threads <=0 selects all cores.
 * @param obs_out receives num_observables * num_shots bytes, observable-major.
 * @return num_shots on success, negative on error.
 * @stability evolving
 */
MOONLAB_API long moonlab_mwpm_decode_batch(
    moonlab_mwpm_decoder_t* d, const uint8_t* det, size_t num_shots,
    int num_threads, uint8_t* obs_out);

/**
 * @brief Decode a batch and report each shot's matching weight.
 *
 * Identical to ::moonlab_mwpm_decode_batch, but also writes, for every shot,
 * the total PLAIN weight of the matching it chose: the sum over matched
 * pairs of the shortest-path weight between them, and over boundary
 * assignments of the weight to the nearest boundary.  Multiplicity discounts
 * are never included, whatever the weight mode, so the number is directly
 * comparable with another matcher's solution weight on the same graph.  In
 * ::MOONLAB_MWPM_MODE_PLAIN it is the value the decoder minimised, which
 * makes it an exactness oracle against any other exact matcher.  Under
 * correlated decoding it is the weight of the pass-2 matching measured with
 * the STATIC weights, not the boosted ones.  In sparse-correlated PLAIN
 * mode this remains the static pass-2 matching cost, not its overlay cost.
 *
 * @param weight_out receives num_shots doubles; NULL degrades to
 *                   ::moonlab_mwpm_decode_batch.
 * @return num_shots on success, negative on error.
 * @stability evolving
 */
MOONLAB_API long moonlab_mwpm_decode_batch_weights(
    moonlab_mwpm_decoder_t* d, const uint8_t* det, size_t num_shots,
    int num_threads, uint8_t* obs_out, double* weight_out);

/**
 * @brief Number of edges the decoder was built with.
 * @stability evolving
 */
MOONLAB_API size_t moonlab_mwpm_decoder_num_edges(
    const moonlab_mwpm_decoder_t* d);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_MWPM_DECODER_H */
