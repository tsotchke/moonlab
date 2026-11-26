/**
 * @file sparse_blossom.c
 * @brief Faithful sparse-blossom implementation for the MWPM decoder.
 *
 * Sparse blossom (Higgott & Gidney, arXiv:2303.15933).
 */
#include "sparse_blossom.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__) || defined(__GNUC__)
#define SB_COLD_NOINLINE __attribute__((noinline))
#else
#define SB_COLD_NOINLINE
#endif

static moonlab_sb_probe_stats sb_probe_stats;

void moonlab_sb_probe_reset(void) {
    memset(&sb_probe_stats, 0, sizeof(sb_probe_stats));
}

void moonlab_sb_probe_read(moonlab_sb_probe_stats* out) {
    if (!out) return;
#ifdef MOONLAB_SB_PROBE
    *out = sb_probe_stats;
#else
    memset(out, 0, sizeof(*out));
#endif
}

#ifdef MOONLAB_SB_PROBE
#define SB_PROBE_INC(field) (sb_probe_stats.field++)
#define SB_PROBE_ADD(field, value) \
    (sb_probe_stats.field += (uint64_t)(value))
#define SB_PROBE_MAX(field, value) do { \
    const uint64_t sb_probe_value_ = (uint64_t)(value); \
    if (sb_probe_stats.field < sb_probe_value_) \
        sb_probe_stats.field = sb_probe_value_; \
} while (0)
#define SB_PROBE_STEADY_INC(engine, field) do { \
    if ((engine)->probe_shot_index > 1024) SB_PROBE_INC(field); \
} while (0)
#else
#define SB_PROBE_INC(field) ((void)0)
#define SB_PROBE_ADD(field, value) ((void)0)
#define SB_PROBE_MAX(field, value) ((void)0)
#define SB_PROBE_STEADY_INC(engine, field) ((void)0)
#endif

void moonlab_sb_graph_free(moonlab_sb_graph* graph) {
    if (!graph) return;
    free(graph->off);
    free(graph->boundary_count);
    free(graph->arc);
    free(graph->edge);
    memset(graph, 0, sizeof(*graph));
}

static int sb_is_detector(const moonlab_dem_graph* graph, uint32_t node) {
    return (size_t)node < graph->ndet;
}

int moonlab_sb_graph_init(moonlab_sb_graph* out,
                          const moonlab_dem_graph* graph) {
    if (!out || !graph || graph->ndet == 0 || graph->nedge == 0 ||
        !graph->ea || !graph->eb || !graph->ewt || !graph->eobs)
        return -1;
    memset(out, 0, sizeof(*out));

    out->nnode = graph->ndet;
    out->nedge = graph->nedge;
    out->off = (size_t*)calloc(out->nnode + 1, sizeof(size_t));
    out->boundary_count =
        (uint32_t*)calloc(out->nnode, sizeof(uint32_t));
    if (!out->off || !out->boundary_count) {
        moonlab_sb_graph_free(out);
        return -1;
    }

    double max_weight = 0.0;
    for (size_t e = 0; e < graph->nedge; e++) {
        const int ad = sb_is_detector(graph, graph->ea[e]);
        const int bd = sb_is_detector(graph, graph->eb[e]);
        if (ad) out->off[(size_t)graph->ea[e] + 1]++;
        if (bd) out->off[(size_t)graph->eb[e] + 1]++;
        if (ad != bd) {
            const uint32_t u = ad ? graph->ea[e] : graph->eb[e];
            out->boundary_count[u]++;
        }
        if (graph->ewt[e] > max_weight) max_weight = graph->ewt[e];
    }
    for (size_t u = 0; u < out->nnode; u++)
        out->off[u + 1] += out->off[u];
    out->narc = out->off[out->nnode];
    out->arc = (moonlab_sb_arc*)malloc(
        (out->narc ? out->narc : 1) * sizeof(moonlab_sb_arc));
    out->edge = (uint32_t*)malloc(
        (out->narc ? out->narc : 1) * sizeof(uint32_t));
    size_t* boundary_cursor =
        (size_t*)malloc(out->nnode * sizeof(size_t));
    size_t* regular_cursor =
        (size_t*)malloc(out->nnode * sizeof(size_t));
    if (!out->arc || !out->edge || !boundary_cursor || !regular_cursor) {
        free(boundary_cursor);
        free(regular_cursor);
        moonlab_sb_graph_free(out);
        return -1;
    }

    /* A cyclic 32-bit event timestamp must span any one graph edge. */
    double scale = MOONLAB_MWPM_SCALE;
    if (max_weight > 0.0) {
        const double limit = (double)INT32_MAX / (2.0 * max_weight);
        if (scale > limit) scale = floor(limit);
    }
    if (!(scale >= 1.0)) {
        free(boundary_cursor);
        free(regular_cursor);
        moonlab_sb_graph_free(out);
        return -1;
    }
    out->weight_scale = 2.0 * scale;

    for (size_t u = 0; u < out->nnode; u++) {
        boundary_cursor[u] = out->off[u];
        regular_cursor[u] = out->off[u] + out->boundary_count[u];
    }
    for (size_t e = 0; e < graph->nedge; e++) {
        const uint32_t a = graph->ea[e];
        const uint32_t b = graph->eb[e];
        const int ad = sb_is_detector(graph, a);
        const int bd = sb_is_detector(graph, b);
        const long long half = llround(graph->ewt[e] * scale);
        if (half < 0 || (unsigned long long)half > UINT32_MAX / 2u) {
            free(boundary_cursor);
            free(regular_cursor);
            moonlab_sb_graph_free(out);
            return -1;
        }
        const uint32_t weight = (uint32_t)half * 2u;
        if (ad && bd) {
            const size_t aa = regular_cursor[a]++;
            const size_t ab = regular_cursor[b]++;
            out->arc[aa] = (moonlab_sb_arc){b, weight, graph->eobs[e]};
            out->arc[ab] = (moonlab_sb_arc){a, weight, graph->eobs[e]};
            out->edge[aa] = (uint32_t)e;
            out->edge[ab] = (uint32_t)e;
        } else if (ad != bd) {
            const uint32_t u = ad ? a : b;
            const size_t aa = boundary_cursor[u]++;
            out->arc[aa] = (moonlab_sb_arc){
                MOONLAB_DEM_BOUNDARY, weight, graph->eobs[e]};
            out->edge[aa] = (uint32_t)e;
        }
    }
    free(boundary_cursor);
    free(regular_cursor);
    return 0;
}

int moonlab_sb_graph_init_degeneracy(moonlab_sb_graph* out,
                                     const moonlab_dem_graph* graph,
                                     const size_t* pair_off,
                                     const uint32_t* pair_dst) {
    if (!out || !graph || !graph->have_apsp || !pair_off || !pair_dst)
        return -1;
    memset(out, 0, sizeof(*out));
    const size_t nd = graph->ndet;
    out->nnode = nd;
    out->off = (size_t*)calloc(nd + 1, sizeof(size_t));
    out->boundary_count = (uint32_t*)malloc(nd * sizeof(uint32_t));
    if (!out->off || !out->boundary_count) {
        moonlab_sb_graph_free(out);
        return -1;
    }
    double max_weight = 0.0;
    for (size_t u = 0; u < nd; u++) {
        const double bw = graph->bdist[u] - graph->lm_b[u];
        if (bw < -1e-12) {
            moonlab_sb_graph_free(out);
            return -1;
        }
        if (bw > max_weight) max_weight = bw;
        out->boundary_count[u] = 1;
        out->off[u + 1] = 1 + pair_off[u + 1] - pair_off[u];
        for (size_t k = pair_off[u]; k < pair_off[u + 1]; k++) {
            const uint32_t v = pair_dst[k];
            const double w = graph->dist_to[u * nd + v]
                           - graph->lm_to[u * nd + v];
            if (w < -1e-12) {
                moonlab_sb_graph_free(out);
                return -1;
            }
            if (w > max_weight) max_weight = w;
        }
    }
    for (size_t u = 0; u < nd; u++) out->off[u + 1] += out->off[u];
    out->narc = out->off[nd];
    out->arc = (moonlab_sb_arc*)malloc(
        (out->narc ? out->narc : 1) * sizeof(moonlab_sb_arc));
    if (!out->arc) {
        moonlab_sb_graph_free(out);
        return -1;
    }
    double scale = MOONLAB_MWPM_SCALE;
    if (max_weight > 0.0) {
        const double limit = (double)INT32_MAX / (2.0 * max_weight);
        if (scale > limit) scale = floor(limit);
    }
    if (!(scale >= 1.0)) {
        moonlab_sb_graph_free(out);
        return -1;
    }
    out->weight_scale = 2.0 * scale;
    out->terminal_only = 1;
    for (size_t u = 0; u < nd; u++) {
        size_t cursor = out->off[u];
        double w = graph->bdist[u] - graph->lm_b[u];
        if (w < 0.0) w = 0.0;
        out->arc[cursor++] = (moonlab_sb_arc){
            MOONLAB_DEM_BOUNDARY, (uint32_t)llround(w * scale) * 2u,
            graph->bobs[u]};
        for (size_t k = pair_off[u]; k < pair_off[u + 1]; k++) {
            const uint32_t v = pair_dst[k];
            w = graph->dist_to[u * nd + v] - graph->lm_to[u * nd + v];
            if (w < 0.0) w = 0.0;
            out->arc[cursor++] = (moonlab_sb_arc){
                v, (uint32_t)llround(w * scale) * 2u,
                graph->obs_to[u * nd + v]};
        }
    }
    /* The accuracy decoder seeds each active terminal with its cheapest live
     * columns.  Preserve CSR semantics while making that a prefix scan. */
    for (size_t u = 0; u < nd; u++) {
        const size_t begin = out->off[u] + out->boundary_count[u];
        const size_t count = out->off[u + 1] - begin;
        for (size_t i = 1; i < count; i++) {
            const moonlab_sb_arc item = out->arc[begin + i];
            size_t j = i;
            while (j > 0 &&
                   out->arc[begin + j - 1].weight > item.weight) {
                out->arc[begin + j] = out->arc[begin + j - 1];
                j--;
            }
            out->arc[begin + j] = item;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Timeline, arenas, and graph-fill regions                                  */
/* ------------------------------------------------------------------------- */

#define SB_NONE UINT32_MAX
#define SB_BOUNDARY (UINT32_MAX - 1u)

typedef struct {
    int64_t intercept;
    int8_t growth;
} sb_varying;

typedef struct {
    uint32_t from;
    uint32_t to;
    uint64_t obs;
} sb_compressed_edge;

typedef struct {
    uint32_t desired;
    uint32_t queued;
    uint8_t has_desired;
    uint8_t has_queued;
} sb_tracker;

typedef struct {
    uint32_t region;
    uint32_t source;
    uint32_t shell_prev;
    int64_t radius_of_arrival;
    sb_tracker tracker;
} sb_node;

typedef struct {
    uint32_t region;
    sb_compressed_edge edge;
} sb_region_edge;

typedef struct {
    uint32_t blossom_parent;
    uint32_t top;
    uint32_t alt;
    sb_tracker shrink_tracker;
    uint32_t match;
    sb_compressed_edge match_edge;
    size_t child_off;
    uint32_t child_count;
    uint32_t shell_top;
    uint32_t shell_count;
    uint32_t free_next;
    uint8_t alive;
} sb_region;

typedef struct {
    uint32_t inner;
    uint32_t outer;
    sb_compressed_edge inner_to_outer;
    uint32_t parent;
    sb_compressed_edge parent_edge;
    uint32_t first_child;
    uint32_t prev_sibling;
    uint32_t next_sibling;
    uint32_t free_next;
    uint32_t visit_stamp;
    uint8_t alive;
} sb_alt_node;

enum {
    SB_QUEUE_NONE = 0,
    SB_QUEUE_NODE = 1,
    SB_QUEUE_SHRINK = 2
};

typedef struct {
    uint32_t time;
    uint32_t id;
    uint8_t type;
} sb_queue_event;

typedef struct {
    sb_queue_event* item;
    size_t count;
    size_t capacity;
} sb_queue_bucket;

typedef struct {
    sb_queue_bucket bucket[33];
    int64_t time;
    size_t count;
} sb_queue;

enum {
    SB_NOTICE_NONE = 0,
    SB_NOTICE_HIT_REGION = 1,
    SB_NOTICE_HIT_BOUNDARY = 2,
    SB_NOTICE_BLOSSOM_ZERO = 3
};

typedef struct {
    uint32_t region1;
    uint32_t region2;
    uint32_t in_parent_region;
    uint32_t in_child_region;
    sb_compressed_edge edge;
    uint8_t type;
} sb_notice;

struct moonlab_sb_engine {
    const moonlab_sb_graph* graph;
    size_t node_capacity;
    size_t overlay_capacity;
    sb_node* node;
    uint32_t* node_top;
    int64_t* node_wrapped_radius;
    uint64_t* node_obs;
    size_t* node_desired_arc;
    uint32_t* active_stamp;
    uint32_t active_generation;

    sb_region* region;
    sb_varying* radius;
    int64_t* dual_to_root;
    uint32_t* dual_depth;
    size_t region_count;
    size_t region_capacity;
    uint32_t free_region;

    sb_alt_node* alt;
    size_t alt_count;
    size_t alt_capacity;
    uint32_t free_alt;
    uint32_t visit_stamp;

    sb_region_edge* cycle;
    size_t cycle_count;
    size_t cycle_capacity;

    sb_region_edge* path1;
    sb_region_edge* path2;
    size_t path_capacity;
    uint32_t* orphan;
    size_t orphan_capacity;

    sb_compressed_edge* matches;
    size_t match_count;
    size_t match_capacity;

    sb_queue queue;
    uint8_t needs_full_reset;

    uint32_t* overlay_stamp;
    uint32_t* overlay_weight;
    uint32_t overlay_generation;
    size_t overlay_count;
    uint8_t overlay_active;

#ifdef MOONLAB_SB_PROBE
    uint64_t probe_shot_index;
#endif
};

static uint32_t sb_arc_weight(const moonlab_sb_engine* engine,
                              size_t arc_index,
                              const moonlab_sb_arc* arc) {
    if (engine->overlay_active && engine->graph->edge) {
        const uint32_t edge = engine->graph->edge[arc_index];
        if (engine->overlay_stamp[edge] == engine->overlay_generation)
            return engine->overlay_weight[edge];
    }
    return arc->weight;
}

static void sb_probe_shot_allocation(const moonlab_sb_engine* engine,
                                     size_t bytes) {
#ifdef MOONLAB_SB_PROBE
    SB_PROBE_INC(alloc_calls);
    SB_PROBE_ADD(alloc_bytes, bytes);
    if (engine->probe_shot_index > 1024) {
        SB_PROBE_INC(steady_alloc_calls);
        SB_PROBE_ADD(steady_alloc_bytes, bytes);
    }
#else
    (void)engine;
    (void)bytes;
#endif
}

static void sb_probe_queue_capacity(const moonlab_sb_engine* engine) {
#ifdef MOONLAB_SB_PROBE
    size_t total = 0;
    for (size_t b = 0; b < 33; b++)
        total += engine->queue.bucket[b].capacity;
    SB_PROBE_MAX(queue_capacity_high_water, total);
#else
    (void)engine;
#endif
}

static sb_compressed_edge sb_edge_reverse(sb_compressed_edge edge) {
    const uint32_t t = edge.from;
    edge.from = edge.to;
    edge.to = t;
    return edge;
}

static int64_t sb_vary_at(sb_varying value, int64_t time) {
    return value.intercept + (int64_t)value.growth * time;
}

static void sb_vary_change(sb_varying* value, int8_t growth, int64_t time) {
    const int64_t now = sb_vary_at(*value, time);
    value->growth = growth;
    value->intercept = now - (int64_t)growth * time;
}

static int sb_time_before(uint32_t a, uint32_t b) {
    return (int32_t)(a - b) < 0;
}

static size_t sb_bit_width32(uint32_t value) {
    return value ? 32u - (size_t)__builtin_clz(value) : 0u;
}

static size_t sb_queue_bucket_for(const sb_queue* queue, uint32_t time) {
    return sb_bit_width32(time ^ (uint32_t)queue->time);
}

static int sb_queue_push(moonlab_sb_engine* engine, sb_queue_event event) {
    sb_queue* queue = &engine->queue;
    sb_queue_bucket* bucket = &queue->bucket[
        sb_queue_bucket_for(queue, event.time)];
    if (bucket->count == bucket->capacity) {
        size_t capacity = bucket->capacity ? bucket->capacity * 2 : 16;
        SB_PROBE_STEADY_INC(engine, steady_queue_growths);
        sb_probe_shot_allocation(engine,
                                 capacity * sizeof(sb_queue_event));
        sb_queue_event* item = (sb_queue_event*)realloc(
            bucket->item, capacity * sizeof(sb_queue_event));
        if (!item) return -1;
        bucket->item = item;
        bucket->capacity = capacity;
        sb_probe_queue_capacity(engine);
    }
    bucket->item[bucket->count++] = event;
    queue->count++;
    return 0;
}

static sb_queue_event sb_queue_pop(moonlab_sb_engine* engine) {
    sb_queue* queue = &engine->queue;
    if (!queue->count) return (sb_queue_event){0, SB_NONE, SB_QUEUE_NONE};
    if (!queue->bucket[0].count) {
        size_t b = 1;
        while (b < 33 && !queue->bucket[b].count) b++;
        sb_queue_bucket* source = &queue->bucket[b];
        uint32_t minimum = source->item[0].time;
        for (size_t i = 1; i < source->count; i++)
            if (sb_time_before(source->item[i].time, minimum))
                minimum = source->item[i].time;
        queue->time += (int64_t)(int32_t)(minimum - (uint32_t)queue->time);
        const size_t count = source->count;
        source->count = 0;
        queue->count -= count;
        for (size_t i = 0; i < count; i++)
            if (sb_queue_push(engine, source->item[i]) != 0)
                return (sb_queue_event){0, SB_NONE, SB_QUEUE_NONE};
    }
    sb_queue_bucket* zero = &queue->bucket[0];
    sb_queue_event result = zero->item[--zero->count];
    queue->count--;
    SB_PROBE_INC(queue_pops);
    return result;
}

static void sb_queue_clear(sb_queue* queue) {
    for (size_t b = 0; b < 33; b++) queue->bucket[b].count = 0;
    queue->count = 0;
    queue->time = 0;
}

static int sb_tracker_request(moonlab_sb_engine* engine,
                              sb_tracker* tracker, uint32_t time,
                              uint32_t id, uint8_t type) {
    SB_PROBE_INC(tracker_requests);
    if (tracker->has_desired) SB_PROBE_INC(tracker_repeated_requests);
    tracker->desired = time;
    tracker->has_desired = 1;
#ifdef MOONLAB_SB_MULTI_OFFER_ABLATION
    tracker->queued = time;
    tracker->has_queued = 1;
    SB_PROBE_INC(queue_pushes);
    return sb_queue_push(engine, (sb_queue_event){time, id, type});
#else
    if (!tracker->has_queued || sb_time_before(time, tracker->queued)) {
        tracker->queued = time;
        tracker->has_queued = 1;
        SB_PROBE_INC(queue_pushes);
        return sb_queue_push(engine, (sb_queue_event){time, id, type});
    }
    return 0;
#endif
}

static int sb_tracker_accept(moonlab_sb_engine* engine,
                             sb_tracker* tracker, sb_queue_event event) {
#ifdef MOONLAB_SB_MULTI_OFFER_ABLATION
    (void)engine;
    if (!tracker->has_desired || tracker->desired != event.time) return 0;
    tracker->has_desired = 0;
    tracker->has_queued = 0;
    return 1;
#else
    if (!tracker->has_queued || tracker->queued != event.time) return 0;
    tracker->has_queued = 0;
    if (!tracker->has_desired) return 0;
    if (tracker->desired != event.time) {
        tracker->queued = tracker->desired;
        tracker->has_queued = 1;
        SB_PROBE_INC(queue_pushes);
        (void)sb_queue_push(engine, (sb_queue_event){
            tracker->desired, event.id, event.type});
        return 0;
    }
    tracker->has_desired = 0;
    return 1;
#endif
}

static int sb_ensure_regions(moonlab_sb_engine* engine, size_t need) {
    if (need <= engine->region_capacity) return 0;
    size_t capacity = engine->region_capacity ? engine->region_capacity * 2 : 32;
    while (capacity < need) capacity *= 2;
    SB_PROBE_STEADY_INC(engine, steady_region_growths);
    sb_probe_shot_allocation(engine, capacity * sizeof(sb_region));
    sb_region* region = (sb_region*)realloc(
        engine->region, capacity * sizeof(sb_region));
    if (!region) return -1;
    engine->region = region;
    sb_probe_shot_allocation(engine, capacity * sizeof(sb_varying));
    sb_varying* radius = (sb_varying*)realloc(
        engine->radius, capacity * sizeof(sb_varying));
    if (!radius) return -1;
    engine->radius = radius;
    int64_t* dual_to_root = (int64_t*)realloc(
        engine->dual_to_root, capacity * sizeof(int64_t));
    if (!dual_to_root) return -1;
    engine->dual_to_root = dual_to_root;
    uint32_t* dual_depth = (uint32_t*)realloc(
        engine->dual_depth, capacity * sizeof(uint32_t));
    if (!dual_depth) return -1;
    engine->dual_depth = dual_depth;
    engine->region_capacity = capacity;
    return 0;
}

static uint32_t sb_region_alloc(moonlab_sb_engine* engine) {
    uint32_t id;
    if (engine->free_region != SB_NONE) {
        id = engine->free_region;
        engine->free_region = engine->region[id].free_next;
    } else {
        if (sb_ensure_regions(engine, engine->region_count + 1) != 0)
            return SB_NONE;
        id = (uint32_t)engine->region_count++;
    }
    sb_region* region = &engine->region[id];
    SB_PROBE_MAX(region_high_water, engine->region_count);
    memset(region, 0, sizeof(*region));
    region->blossom_parent = SB_NONE;
    region->top = id;
    region->alt = SB_NONE;
    engine->radius[id] = (sb_varying){0, 1};
    region->match = SB_NONE;
    region->match_edge = (sb_compressed_edge){SB_NONE, SB_NONE, 0};
    region->shell_top = SB_NONE;
    region->free_next = SB_NONE;
    region->alive = 1;
    return id;
}

static void sb_region_release(moonlab_sb_engine* engine, uint32_t id) {
    sb_region* region = &engine->region[id];
    region->alive = 0;
    region->free_next = engine->free_region;
    engine->free_region = id;
}

static int sb_ensure_alts(moonlab_sb_engine* engine, size_t need) {
    if (need <= engine->alt_capacity) return 0;
    size_t capacity = engine->alt_capacity ? engine->alt_capacity * 2 : 32;
    while (capacity < need) capacity *= 2;
    SB_PROBE_STEADY_INC(engine, steady_alt_growths);
    sb_probe_shot_allocation(engine, capacity * sizeof(sb_alt_node));
    sb_alt_node* alt = (sb_alt_node*)realloc(
        engine->alt, capacity * sizeof(sb_alt_node));
    if (!alt) return -1;
    engine->alt = alt;
    engine->alt_capacity = capacity;
    return 0;
}

static uint32_t sb_alt_alloc(moonlab_sb_engine* engine) {
    uint32_t id;
    if (engine->free_alt != SB_NONE) {
        id = engine->free_alt;
        engine->free_alt = engine->alt[id].free_next;
    } else {
        if (sb_ensure_alts(engine, engine->alt_count + 1) != 0)
            return SB_NONE;
        id = (uint32_t)engine->alt_count++;
    }
    sb_alt_node* alt = &engine->alt[id];
    SB_PROBE_MAX(alt_high_water, engine->alt_count);
    memset(alt, 0, sizeof(*alt));
    alt->inner = SB_NONE;
    alt->outer = SB_NONE;
    alt->inner_to_outer = (sb_compressed_edge){SB_NONE, SB_NONE, 0};
    alt->parent = SB_NONE;
    alt->parent_edge = (sb_compressed_edge){SB_NONE, SB_NONE, 0};
    alt->first_child = SB_NONE;
    alt->prev_sibling = SB_NONE;
    alt->next_sibling = SB_NONE;
    alt->free_next = SB_NONE;
    alt->alive = 1;
    return id;
}

static void sb_alt_release(moonlab_sb_engine* engine, uint32_t id) {
    sb_alt_node* alt = &engine->alt[id];
    alt->alive = 0;
    alt->free_next = engine->free_alt;
    engine->free_alt = id;
}

static int sb_ensure_cycle(moonlab_sb_engine* engine, size_t need) {
    if (need <= engine->cycle_capacity) return 0;
    size_t capacity = engine->cycle_capacity ? engine->cycle_capacity * 2 : 64;
    while (capacity < need) capacity *= 2;
    SB_PROBE_STEADY_INC(engine, steady_cycle_growths);
    sb_probe_shot_allocation(engine, capacity * sizeof(sb_region_edge));
    sb_region_edge* cycle = (sb_region_edge*)realloc(
        engine->cycle, capacity * sizeof(sb_region_edge));
    if (!cycle) return -1;
    engine->cycle = cycle;
    engine->cycle_capacity = capacity;
    SB_PROBE_MAX(cycle_high_water, capacity);
    return 0;
}

static sb_varying sb_node_local_radius(const moonlab_sb_engine* engine,
                                       uint32_t node) {
    const uint32_t top = engine->node_top[node];
    if (top == SB_NONE) return (sb_varying){0, 0};
    sb_varying result = engine->radius[top];
    result.intercept += engine->node_wrapped_radius[node];
    return result;
}

static int64_t sb_compute_wrapped_radius(const moonlab_sb_engine* engine,
                                         uint32_t node) {
    const sb_node* state = &engine->node[node];
    if (state->source == SB_NONE) return 0;
    int64_t total = -state->radius_of_arrival;
    uint32_t region = state->region;
    while (region != engine->node_top[node]) {
        total += engine->radius[region].intercept;
        region = engine->region[region].blossom_parent;
    }
    return total;
}

static void sb_reset_node(moonlab_sb_engine* engine, uint32_t id) {
    sb_node* node = &engine->node[id];
    memset(node, 0, sizeof(*node));
    node->region = SB_NONE;
    node->source = SB_NONE;
    node->shell_prev = SB_NONE;
    engine->node_top[id] = SB_NONE;
    engine->node_wrapped_radius[id] = 0;
    engine->node_desired_arc[id] = SIZE_MAX;
}

static int sb_reschedule_node(moonlab_sb_engine* engine, uint32_t node);

static void sb_reschedule_region_nodes(moonlab_sb_engine* engine,
                                       uint32_t region) {
    const sb_region* r = &engine->region[region];
    uint32_t node = r->shell_top;
    while (node != SB_NONE) {
        const uint32_t previous = engine->node[node].shell_prev;
        (void)sb_reschedule_node(engine, node);
        node = previous;
    }
    for (size_t i = 0; i < r->child_count; i++)
        sb_reschedule_region_nodes(engine,
            engine->cycle[r->child_off + i].region);
}

static void sb_cancel_region_nodes(moonlab_sb_engine* engine,
                                   uint32_t region) {
    const sb_region* r = &engine->region[region];
    uint32_t node = r->shell_top;
    while (node != SB_NONE) {
        engine->node[node].tracker.has_desired = 0;
        node = engine->node[node].shell_prev;
    }
    for (size_t i = 0; i < r->child_count; i++)
        sb_cancel_region_nodes(engine,
            engine->cycle[r->child_off + i].region);
}

static void sb_update_top_recursive(moonlab_sb_engine* engine,
                                    uint32_t region, uint32_t top) {
    sb_region* r = &engine->region[region];
    r->top = top;
    uint32_t node = r->shell_top;
    while (node != SB_NONE) {
        engine->node_top[node] = top;
        engine->node_wrapped_radius[node] =
            sb_compute_wrapped_radius(engine, node);
        node = engine->node[node].shell_prev;
    }
    for (size_t i = 0; i < r->child_count; i++)
        sb_update_top_recursive(engine,
            engine->cycle[r->child_off + i].region, top);
}

static void sb_clear_blossom_parent(moonlab_sb_engine* engine,
                                    uint32_t region) {
    engine->region[region].blossom_parent = SB_NONE;
    sb_update_top_recursive(engine, region, region);
}

static uint32_t sb_heir_region(const moonlab_sb_engine* engine,
                               uint32_t node) {
    uint32_t region = engine->node[node].region;
    const uint32_t top = engine->node_top[node];
    while (engine->region[region].blossom_parent != top)
        region = engine->region[region].blossom_parent;
    return region;
}

static SB_COLD_NOINLINE int sb_next_node_event_overlay(
    const moonlab_sb_engine* engine, uint32_t node, size_t* best_arc,
    int64_t* best_time) {
    const moonlab_sb_graph* graph = engine->graph;
    const uint32_t top1 = engine->node_top[node];
    const sb_varying r1 = sb_node_local_radius(engine, node);
    SB_PROBE_INC(node_event_searches);
    if (r1.growth == 1) SB_PROBE_INC(node_searches_growing);
    size_t arc_result = SIZE_MAX;
    int64_t time_result = INT64_MAX;
    for (size_t a = graph->off[node]; a < graph->off[node + 1]; a++) {
        SB_PROBE_INC(edge_scans);
        const moonlab_sb_arc* arc = &graph->arc[a];
        if (arc->dst == MOONLAB_DEM_BOUNDARY) {
            SB_PROBE_INC(edge_boundary_scans);
            if (r1.growth != 1) continue;
            const int64_t time = (int64_t)sb_arc_weight(engine, a, arc)
                               - r1.intercept;
            if (time < time_result) {
                time_result = time;
                arc_result = a;
            }
            continue;
        }
        const uint32_t top2 = engine->node_top[arc->dst];
        if (graph->terminal_only &&
            engine->active_stamp[arc->dst] != engine->active_generation)
            continue;
        if (top1 != SB_NONE && top1 == top2) {
            SB_PROBE_INC(edge_same_owner_skips);
            continue;
        }
        const sb_varying r2 = sb_node_local_radius(engine, arc->dst);
        if (top2 == SB_NONE) SB_PROBE_INC(edge_other_empty);
        else if (r2.growth == 1) SB_PROBE_INC(edge_other_growing);
        else if (r2.growth == -1) SB_PROBE_INC(edge_other_shrinking);
        else SB_PROBE_INC(edge_other_frozen);
        int64_t time;
        if (r1.growth == 1) {
            if (r2.growth == -1) continue;
            time = (int64_t)sb_arc_weight(engine, a, arc)
                 - r1.intercept - r2.intercept;
            if (r2.growth == 1) time >>= 1;
        } else {
            if (r2.growth != 1) continue;
            time = (int64_t)sb_arc_weight(engine, a, arc)
                 - r1.intercept - r2.intercept;
        }
        if (time < time_result) {
            time_result = time;
            arc_result = a;
        }
    }
    *best_arc = arc_result;
    *best_time = time_result;
    return arc_result != SIZE_MAX;
}

/* The shot-compact degeneracy graph renumbers exactly the live terminals to
 * [0, nnode).  Its rows therefore need neither an active-generation lookup
 * nor boundary handling beyond the first (known) half-edge. */
static SB_COLD_NOINLINE int sb_next_node_event_all_active(
    const moonlab_sb_engine* engine, uint32_t node, size_t* best_arc,
    int64_t* best_time) {
    const moonlab_sb_graph* graph = engine->graph;
    const uint32_t top1 = engine->node_top[node];
    const sb_varying r1 = sb_node_local_radius(engine, node);
    SB_PROBE_INC(node_event_searches);
    if (r1.growth == 1) SB_PROBE_INC(node_searches_growing);
    size_t arc_result = SIZE_MAX;
    int64_t time_result = INT64_MAX;
    const size_t begin = graph->off[node];
    if (r1.growth == 1 && graph->boundary_count[node]) {
        const int64_t time = (int64_t)graph->arc[begin].weight
                           - r1.intercept;
        time_result = time;
        arc_result = begin;
        SB_PROBE_INC(edge_scans);
        SB_PROBE_INC(edge_boundary_scans);
    }
    for (size_t a = begin + graph->boundary_count[node];
         a < graph->off[node + 1]; a++) {
        SB_PROBE_INC(edge_scans);
        const moonlab_sb_arc* arc = &graph->arc[a];
        const uint32_t top2 = engine->node_top[arc->dst];
        if (top1 != SB_NONE && top1 == top2) {
            SB_PROBE_INC(edge_same_owner_skips);
            continue;
        }
        const sb_varying r2 = sb_node_local_radius(engine, arc->dst);
        if (top2 == SB_NONE) SB_PROBE_INC(edge_other_empty);
        else if (r2.growth == 1) SB_PROBE_INC(edge_other_growing);
        else if (r2.growth == -1) SB_PROBE_INC(edge_other_shrinking);
        else SB_PROBE_INC(edge_other_frozen);
        int64_t time;
        if (r1.growth == 1) {
            if (r2.growth == -1) continue;
            time = (int64_t)arc->weight - r1.intercept - r2.intercept;
            if (r2.growth == 1) time >>= 1;
        } else {
            if (r2.growth != 1) continue;
            time = (int64_t)arc->weight - r1.intercept - r2.intercept;
        }
        if (time < time_result) {
            time_result = time;
            arc_result = a;
        }
    }
    *best_arc = arc_result;
    *best_time = time_result;
    return arc_result != SIZE_MAX;
}

static int sb_next_node_event(const moonlab_sb_engine* engine, uint32_t node,
                              size_t* best_arc, int64_t* best_time) {
    if (engine->overlay_active)
        return sb_next_node_event_overlay(engine, node, best_arc, best_time);
    if (engine->graph->all_nodes_active)
        return sb_next_node_event_all_active(engine, node,
                                             best_arc, best_time);
    const moonlab_sb_graph* graph = engine->graph;
    const uint32_t top1 = engine->node_top[node];
    const sb_varying r1 = sb_node_local_radius(engine, node);
    SB_PROBE_INC(node_event_searches);
    if (r1.growth == 1) SB_PROBE_INC(node_searches_growing);
    size_t arc_result = SIZE_MAX;
    int64_t time_result = INT64_MAX;
    for (size_t a = graph->off[node]; a < graph->off[node + 1]; a++) {
        SB_PROBE_INC(edge_scans);
        const moonlab_sb_arc* arc = &graph->arc[a];
        if (arc->dst == MOONLAB_DEM_BOUNDARY) {
            SB_PROBE_INC(edge_boundary_scans);
            if (r1.growth != 1) continue;
            const int64_t time = (int64_t)arc->weight - r1.intercept;
            if (time < time_result) {
                time_result = time;
                arc_result = a;
            }
            continue;
        }
        const uint32_t top2 = engine->node_top[arc->dst];
        if (graph->terminal_only &&
            engine->active_stamp[arc->dst] != engine->active_generation)
            continue;
        if (top1 != SB_NONE && top1 == top2) {
            SB_PROBE_INC(edge_same_owner_skips);
            continue;
        }
        const sb_varying r2 = sb_node_local_radius(engine, arc->dst);
        if (top2 == SB_NONE) SB_PROBE_INC(edge_other_empty);
        else if (r2.growth == 1) SB_PROBE_INC(edge_other_growing);
        else if (r2.growth == -1) SB_PROBE_INC(edge_other_shrinking);
        else SB_PROBE_INC(edge_other_frozen);
        int64_t time;
        if (r1.growth == 1) {
            if (r2.growth == -1) continue;
            time = (int64_t)arc->weight - r1.intercept - r2.intercept;
            if (r2.growth == 1) time >>= 1;
        } else {
            if (r2.growth != 1) continue;
            time = (int64_t)arc->weight - r1.intercept - r2.intercept;
        }
        if (time < time_result) {
            time_result = time;
            arc_result = a;
        }
    }
    *best_arc = arc_result;
    *best_time = time_result;
    return arc_result != SIZE_MAX;
}

static int sb_reschedule_node(moonlab_sb_engine* engine, uint32_t node) {
    size_t arc;
    int64_t time;
    if (!sb_next_node_event(engine, node, &arc, &time)) {
        engine->node[node].tracker.has_desired = 0;
        engine->node_desired_arc[node] = SIZE_MAX;
        return 0;
    }
    if (time < engine->queue.time) time = engine->queue.time;
    engine->node_desired_arc[node] = arc;
    return sb_tracker_request(engine, &engine->node[node].tracker,
                              (uint32_t)time, node, SB_QUEUE_NODE);
}

static int sb_schedule_shrink(moonlab_sb_engine* engine, uint32_t region) {
    const sb_region* r = &engine->region[region];
    int64_t time;
    if (r->shell_top == SB_NONE)
        time = engine->radius[region].intercept;
    else
        time = sb_node_local_radius(engine, r->shell_top).intercept;
    if (time < engine->queue.time) time = engine->queue.time;
    return sb_tracker_request(engine, &engine->region[region].shrink_tracker,
                              (uint32_t)time, region, SB_QUEUE_SHRINK);
}

static int sb_set_region_growth(moonlab_sb_engine* engine,
                                uint32_t region, int8_t growth) {
    sb_region* r = &engine->region[region];
    const int8_t old_growth = engine->radius[region].growth;
    sb_vary_change(&engine->radius[region], growth, engine->queue.time);
    if (growth == -1) {
        sb_cancel_region_nodes(engine, region);
        return sb_schedule_shrink(engine, region);
    }
    r->shrink_tracker.has_desired = 0;
    if (growth == 1 || old_growth == -1)
        sb_reschedule_region_nodes(engine, region);
    return 0;
}

static int sb_seed_region(moonlab_sb_engine* engine, uint32_t region,
                          uint32_t node) {
    sb_region* r = &engine->region[region];
    sb_node* state = &engine->node[node];
    state->source = node;
    engine->node_obs[node] = 0;
    state->region = region;
    engine->node_top[node] = region;
    engine->node_wrapped_radius[node] = 0;
    state->shell_prev = r->shell_top;
    r->shell_top = node;
    r->shell_count++;
    return engine->graph->terminal_only ? 0
                                        : sb_reschedule_node(engine, node);
}

static int sb_arrive(moonlab_sb_engine* engine, uint32_t region,
                     uint32_t empty_node, uint32_t from_node,
                     uint64_t edge_obs) {
    sb_region* r = &engine->region[region];
    sb_node* dst = &engine->node[empty_node];
    dst->source = engine->node[from_node].source;
    engine->node_obs[empty_node] = engine->node_obs[from_node] ^ edge_obs;
    dst->radius_of_arrival =
        sb_vary_at(engine->radius[region], engine->queue.time);
    dst->region = region;
    engine->node_top[empty_node] = r->top;
    engine->node_wrapped_radius[empty_node] =
        sb_compute_wrapped_radius(engine, empty_node);
    dst->shell_prev = r->shell_top;
    r->shell_top = empty_node;
    r->shell_count++;
    return sb_reschedule_node(engine, empty_node);
}

static int sb_cached_arc_time(const moonlab_sb_engine* engine,
                              uint32_t node, size_t arc_index,
                              int64_t* time_out) {
    const moonlab_sb_arc* arc = &engine->graph->arc[arc_index];
    const sb_varying r1 = sb_node_local_radius(engine, node);
    SB_PROBE_INC(edge_scans);
    if (arc->dst == MOONLAB_DEM_BOUNDARY) {
        if (r1.growth != 1) return 0;
        *time_out = (int64_t)sb_arc_weight(engine, arc_index, arc)
                  - r1.intercept;
        return 1;
    }
    const uint32_t top1 = engine->node_top[node];
    const uint32_t top2 = engine->node_top[arc->dst];
    if (top1 != SB_NONE && top1 == top2) return 0;
    const sb_varying r2 = sb_node_local_radius(engine, arc->dst);
    if (r1.growth == 1) {
        if (r2.growth == -1) return 0;
        *time_out = (int64_t)sb_arc_weight(engine, arc_index, arc)
                  - r1.intercept - r2.intercept;
        if (r2.growth == 1) *time_out >>= 1;
        return 1;
    }
    if (r2.growth != 1) return 0;
    *time_out = (int64_t)sb_arc_weight(engine, arc_index, arc)
              - r1.intercept - r2.intercept;
    return 1;
}

static sb_notice sb_process_node(moonlab_sb_engine* engine, uint32_t node) {
    size_t arc_index = engine->node_desired_arc[node];
    int64_t time;
    if (arc_index == SIZE_MAX ||
        !sb_cached_arc_time(engine, node, arc_index, &time) ||
        time != engine->queue.time) {
        if (!sb_next_node_event(engine, node, &arc_index, &time))
            return (sb_notice){.type = SB_NOTICE_NONE};
        if (time < engine->queue.time) time = engine->queue.time;
        if (time != engine->queue.time) {
            engine->node_desired_arc[node] = arc_index;
            (void)sb_tracker_request(engine, &engine->node[node].tracker,
                                     (uint32_t)time, node, SB_QUEUE_NODE);
            return (sb_notice){.type = SB_NOTICE_NONE};
        }
    }
    engine->node_desired_arc[node] = arc_index;
    (void)sb_tracker_request(engine, &engine->node[node].tracker,
                             (uint32_t)engine->queue.time,
                             node, SB_QUEUE_NODE);
    const moonlab_sb_arc* arc = &engine->graph->arc[arc_index];
    if (arc->dst == MOONLAB_DEM_BOUNDARY) {
        SB_PROBE_INC(accepted_boundaries);
        return (sb_notice){
            .region1 = engine->node_top[node],
            .edge = {engine->node[node].source, MOONLAB_DEM_BOUNDARY,
                     engine->node_obs[node] ^ arc->obs},
            .type = SB_NOTICE_HIT_BOUNDARY};
    }
    const uint32_t other = arc->dst;
    const int occupied1 = engine->node_top[node] != SB_NONE;
    const int occupied2 = engine->node_top[other] != SB_NONE;
    if (occupied1 && !occupied2) {
        (void)sb_arrive(engine, engine->node_top[node], other, node,
                        arc->obs);
        SB_PROBE_INC(accepted_arrivals);
        return (sb_notice){.type = SB_NOTICE_NONE};
    }
    if (!occupied1 && occupied2) {
        (void)sb_arrive(engine, engine->node_top[other], node, other,
                        arc->obs);
        SB_PROBE_INC(accepted_arrivals);
        return (sb_notice){.type = SB_NOTICE_NONE};
    }
    SB_PROBE_INC(accepted_collisions);
    return (sb_notice){
        .region1 = engine->node_top[node],
        .region2 = engine->node_top[other],
        .edge = {engine->node[node].source, engine->node[other].source,
                 engine->node_obs[node] ^ engine->node_obs[other] ^
                 arc->obs},
        .type = SB_NOTICE_HIT_REGION};
}

static sb_notice sb_process_shrink(moonlab_sb_engine* engine,
                                   uint32_t region) {
    SB_PROBE_INC(accepted_shrinks);
    sb_region* r = &engine->region[region];
    if (r->shell_count == 0) {
        const sb_alt_node* alt = &engine->alt[r->alt];
        return (sb_notice){
            .region1 = region,
            .in_parent_region = sb_heir_region(engine,
                                               alt->parent_edge.from),
            .in_child_region = sb_heir_region(engine,
                                              alt->inner_to_outer.from),
            .type = SB_NOTICE_BLOSSOM_ZERO};
    }
    if (r->shell_count == 1 && r->child_count == 0) {
        const sb_alt_node* alt = &engine->alt[r->alt];
        const sb_alt_node* parent = &engine->alt[alt->parent];
        return (sb_notice){
            .region1 = parent->outer,
            .region2 = alt->outer,
            .edge = {alt->parent_edge.to, alt->inner_to_outer.to,
                     alt->parent_edge.obs ^ alt->inner_to_outer.obs},
            .type = SB_NOTICE_HIT_REGION};
    }
    const uint32_t node = r->shell_top;
    r->shell_top = engine->node[node].shell_prev;
    r->shell_count--;
    sb_reset_node(engine, node);
    SB_PROBE_INC(shell_clear_nodes);
    SB_PROBE_ADD(shell_clear_bytes, sizeof(sb_node));
    (void)sb_reschedule_node(engine, node);
    (void)sb_schedule_shrink(engine, region);
    return (sb_notice){.type = SB_NOTICE_NONE};
}

static sb_queue_event sb_pop_valid(moonlab_sb_engine* engine) {
    for (;;) {
        const sb_queue_event event = sb_queue_pop(engine);
        if (event.type == SB_QUEUE_NONE) return event;
        sb_tracker* tracker = event.type == SB_QUEUE_NODE
            ? &engine->node[event.id].tracker
            : &engine->region[event.id].shrink_tracker;
        if (sb_tracker_accept(engine, tracker, event)) {
            SB_PROBE_INC(accepted_pops);
            return event;
        }
        SB_PROBE_INC(stale_pops);
    }
}

static sb_notice sb_run_until_notice(moonlab_sb_engine* engine) {
    for (;;) {
        const sb_queue_event event = sb_pop_valid(engine);
        if (event.type == SB_QUEUE_NONE)
            return (sb_notice){.type = SB_NOTICE_NONE};
        const sb_notice notice = event.type == SB_QUEUE_NODE
            ? sb_process_node(engine, event.id)
            : sb_process_shrink(engine, event.id);
        if (notice.type != SB_NOTICE_NONE) return notice;
    }
}

static uint32_t sb_create_blossom(moonlab_sb_engine* engine,
                                  const sb_region_edge* children,
                                  size_t child_count) {
    if (sb_ensure_cycle(engine, engine->cycle_count + child_count) != 0)
        return SB_NONE;
    const uint32_t blossom = sb_region_alloc(engine);
    if (blossom == SB_NONE) return SB_NONE;
    sb_region* b = &engine->region[blossom];
    engine->radius[blossom].intercept = -engine->queue.time;
    engine->radius[blossom].growth = 1;
    b->child_off = engine->cycle_count;
    b->child_count = (uint32_t)child_count;
    memcpy(engine->cycle + engine->cycle_count, children,
           child_count * sizeof(sb_region_edge));
    engine->cycle_count += child_count;
    SB_PROBE_MAX(cycle_high_water, engine->cycle_count);
    for (size_t i = 0; i < child_count; i++) {
        sb_region* child = &engine->region[children[i].region];
        sb_vary_change(&engine->radius[children[i].region], 0,
                       engine->queue.time);
        child->shrink_tracker.has_desired = 0;
        child->blossom_parent = blossom;
    }
    for (size_t i = 0; i < child_count; i++)
        sb_update_top_recursive(engine, children[i].region, blossom);
    sb_reschedule_region_nodes(engine, blossom);
    return blossom;
}

moonlab_sb_engine* moonlab_sb_engine_new(const moonlab_sb_graph* graph) {
    if (!graph || !graph->off || !graph->arc) return NULL;
    moonlab_sb_engine* engine =
        (moonlab_sb_engine*)calloc(1, sizeof(*engine));
#ifdef MOONLAB_SB_PROBE
    SB_PROBE_INC(setup_alloc_calls);
    SB_PROBE_ADD(setup_alloc_bytes, sizeof(*engine));
#endif
    if (!engine) return NULL;
    engine->graph = graph;
    engine->node_capacity = graph->nnode;
    engine->overlay_capacity = graph->nedge;
    engine->free_region = SB_NONE;
    engine->free_alt = SB_NONE;
    engine->node = (sb_node*)malloc(graph->nnode * sizeof(sb_node));
    engine->node_top = (uint32_t*)malloc(graph->nnode * sizeof(uint32_t));
    engine->node_wrapped_radius =
        (int64_t*)malloc(graph->nnode * sizeof(int64_t));
    engine->node_obs = (uint64_t*)calloc(graph->nnode, sizeof(uint64_t));
    engine->node_desired_arc =
        (size_t*)malloc(graph->nnode * sizeof(size_t));
    engine->active_stamp = (uint32_t*)calloc(graph->nnode, sizeof(uint32_t));
    if (graph->nedge) {
        engine->overlay_stamp = (uint32_t*)calloc(graph->nedge,
                                                   sizeof(uint32_t));
        engine->overlay_weight = (uint32_t*)malloc(graph->nedge *
                                                    sizeof(uint32_t));
    }
#ifdef MOONLAB_SB_PROBE
    SB_PROBE_ADD(setup_alloc_calls, 5);
    SB_PROBE_ADD(setup_alloc_bytes,
                 graph->nnode * (sizeof(sb_node) + sizeof(uint32_t) +
                                 sizeof(int64_t) + sizeof(uint64_t) +
                                 sizeof(size_t)));
#endif
    if (!engine->node || !engine->node_top ||
        !engine->node_wrapped_radius || !engine->node_obs ||
        !engine->node_desired_arc || !engine->active_stamp ||
        (graph->nedge && (!engine->overlay_stamp ||
                          !engine->overlay_weight))) {
        moonlab_sb_engine_free(engine);
        return NULL;
    }
    for (size_t i = 0; i < graph->nnode; i++)
        sb_reset_node(engine, (uint32_t)i);
    return engine;
}

void moonlab_sb_engine_free(moonlab_sb_engine* engine) {
    if (!engine) return;
    free(engine->node);
    free(engine->node_top);
    free(engine->node_wrapped_radius);
    free(engine->node_obs);
    free(engine->node_desired_arc);
    free(engine->active_stamp);
    free(engine->overlay_stamp);
    free(engine->overlay_weight);
    free(engine->region);
    free(engine->radius);
    free(engine->dual_to_root);
    free(engine->dual_depth);
    free(engine->alt);
    free(engine->cycle);
    free(engine->path1);
    free(engine->path2);
    free(engine->orphan);
    free(engine->matches);
    for (size_t b = 0; b < 33; b++) free(engine->queue.bucket[b].item);
    free(engine);
}

int moonlab_sb_engine_set_graph(moonlab_sb_engine* engine,
                                const moonlab_sb_graph* graph) {
    if (!engine || !graph || !graph->off || !graph->arc ||
        graph->nnode > engine->node_capacity ||
        graph->nedge > engine->overlay_capacity || engine->overlay_active)
        return -1;
    engine->graph = graph;
    return 0;
}

int moonlab_sb_quantize_weight(const moonlab_sb_graph* graph,
                               double weight, uint32_t* quantized) {
    if (!graph || !quantized || !(weight >= 0.0) || !isfinite(weight))
        return -1;
    const double scale = graph->weight_scale * 0.5;
    const long long half = llround(weight * scale);
    if (half < 0 || (unsigned long long)half > UINT32_MAX / 2u) return -1;
    *quantized = (uint32_t)half * 2u;
    return 0;
}

int moonlab_sb_overlay_begin(moonlab_sb_engine* engine,
                             const uint32_t* edges,
                             const uint32_t* weights,
                             size_t count) {
    if (!engine || (count && (!edges || !weights)) ||
        (count && !engine->graph->nedge) || engine->overlay_active)
        return -1;
    /* Validate before changing the generation.  In particular, a failed
     * nested begin must leave the installed overlay fully intact. */
    for (size_t i = 0; i < count; i++)
        if (edges[i] >= engine->graph->nedge || (weights[i] & 1u))
            return -1;
    engine->overlay_generation++;
    if (!engine->overlay_generation) {
        memset(engine->overlay_stamp, 0,
               engine->graph->nedge * sizeof(uint32_t));
        engine->overlay_generation = 1;
    }
    engine->overlay_count = 0;
    for (size_t i = 0; i < count; i++) {
        const uint32_t edge = edges[i];
        if (engine->overlay_stamp[edge] != engine->overlay_generation) {
            engine->overlay_stamp[edge] = engine->overlay_generation;
            engine->overlay_weight[edge] = weights[i];
            engine->overlay_count++;
        } else if (weights[i] < engine->overlay_weight[edge]) {
            engine->overlay_weight[edge] = weights[i];
        }
    }
    engine->overlay_active = count != 0;
    return 0;
}

void moonlab_sb_overlay_end(moonlab_sb_engine* engine) {
    if (!engine) return;
    engine->overlay_active = 0;
    engine->overlay_count = 0;
}

/* ------------------------------------------------------------------------- */
/* Alternating trees and blossom transitions                                 */
/* ------------------------------------------------------------------------- */

static void sb_alt_unlink(moonlab_sb_engine* engine, uint32_t child) {
    sb_alt_node* c = &engine->alt[child];
    if (c->parent == SB_NONE) return;
    sb_alt_node* p = &engine->alt[c->parent];
    if (c->prev_sibling == SB_NONE)
        p->first_child = c->next_sibling;
    else
        engine->alt[c->prev_sibling].next_sibling = c->next_sibling;
    if (c->next_sibling != SB_NONE)
        engine->alt[c->next_sibling].prev_sibling = c->prev_sibling;
    c->parent = SB_NONE;
    c->prev_sibling = SB_NONE;
    c->next_sibling = SB_NONE;
}

static void sb_alt_link(moonlab_sb_engine* engine, uint32_t parent,
                        uint32_t child, sb_compressed_edge edge) {
    sb_alt_node* p = &engine->alt[parent];
    sb_alt_node* c = &engine->alt[child];
    c->parent = parent;
    c->parent_edge = sb_edge_reverse(edge);
    c->prev_sibling = SB_NONE;
    c->next_sibling = p->first_child;
    if (p->first_child != SB_NONE)
        engine->alt[p->first_child].prev_sibling = child;
    p->first_child = child;
}

static uint32_t sb_make_child(moonlab_sb_engine* engine, uint32_t parent,
                              uint32_t inner, uint32_t outer,
                              sb_compressed_edge inner_to_outer,
                              sb_compressed_edge parent_to_inner) {
    const uint32_t child = sb_alt_alloc(engine);
    if (child == SB_NONE) return SB_NONE;
    sb_alt_node* c = &engine->alt[child];
    c->inner = inner;
    c->outer = outer;
    c->inner_to_outer = inner_to_outer;
    engine->region[inner].alt = child;
    engine->region[outer].alt = child;
    sb_alt_link(engine, parent, child, parent_to_inner);
    return child;
}

static void sb_become_root(moonlab_sb_engine* engine, uint32_t node) {
    sb_alt_node* current = &engine->alt[node];
    if (current->parent == SB_NONE) return;
    const uint32_t old_parent = current->parent;
    const uint32_t old_inner = current->inner;
    const sb_compressed_edge old_parent_edge = current->parent_edge;
    const sb_compressed_edge old_inner_to_outer = current->inner_to_outer;
    sb_become_root(engine, old_parent);
    sb_alt_unlink(engine, node);
    engine->alt[old_parent].inner = old_inner;
    engine->alt[old_parent].inner_to_outer = old_parent_edge;
    if (old_inner != SB_NONE) engine->region[old_inner].alt = old_parent;
    current = &engine->alt[node];
    current->inner = SB_NONE;
    current->inner_to_outer = (sb_compressed_edge){SB_NONE, SB_NONE, 0};
    sb_alt_link(engine, node, old_parent,
                sb_edge_reverse(old_inner_to_outer));
}

static uint32_t sb_common_ancestor(moonlab_sb_engine* engine,
                                   uint32_t first, uint32_t second) {
    engine->visit_stamp++;
    if (!engine->visit_stamp) {
        for (size_t i = 0; i < engine->alt_count; i++)
            engine->alt[i].visit_stamp = 0;
        engine->visit_stamp = 1;
    }
    for (uint32_t n = first; n != SB_NONE; n = engine->alt[n].parent)
        engine->alt[n].visit_stamp = engine->visit_stamp;
    for (uint32_t n = second; n != SB_NONE; n = engine->alt[n].parent)
        if (engine->alt[n].visit_stamp == engine->visit_stamp) return n;
    return SB_NONE;
}

static void sb_match_regions(moonlab_sb_engine* engine, uint32_t first,
                             uint32_t second, sb_compressed_edge edge) {
    engine->region[first].match = second;
    engine->region[first].match_edge = edge;
    engine->region[second].match = first;
    engine->region[second].match_edge = sb_edge_reverse(edge);
}

static void sb_clear_match(moonlab_sb_engine* engine, uint32_t region) {
    engine->region[region].match = SB_NONE;
    engine->region[region].match_edge =
        (sb_compressed_edge){SB_NONE, SB_NONE, 0};
}

static void sb_shatter_tree_into_matches(moonlab_sb_engine* engine,
                                         uint32_t node) {
    while (engine->alt[node].first_child != SB_NONE) {
        const uint32_t child = engine->alt[node].first_child;
        sb_shatter_tree_into_matches(engine, child);
    }
    sb_alt_node* alt = &engine->alt[node];
    if (alt->inner != SB_NONE) {
        sb_match_regions(engine, alt->inner, alt->outer,
                         alt->inner_to_outer);
        (void)sb_set_region_growth(engine, alt->inner, 0);
        (void)sb_set_region_growth(engine, alt->outer, 0);
        engine->region[alt->inner].alt = SB_NONE;
        engine->region[alt->outer].alt = SB_NONE;
    } else if (alt->outer != SB_NONE) {
        engine->region[alt->outer].alt = SB_NONE;
    }
    sb_alt_unlink(engine, node);
    sb_alt_release(engine, node);
}

static int sb_tree_hits_boundary(moonlab_sb_engine* engine,
                                 const sb_notice* notice) {
    const uint32_t node = engine->region[notice->region1].alt;
    sb_become_root(engine, node);
    sb_shatter_tree_into_matches(engine, node);
    sb_region* region = &engine->region[notice->region1];
    region->match = SB_BOUNDARY;
    region->match_edge = notice->edge;
    return sb_set_region_growth(engine, notice->region1, 0);
}

static int sb_tree_hits_boundary_match(moonlab_sb_engine* engine,
                                       uint32_t unmatched, uint32_t matched,
                                       sb_compressed_edge edge) {
    const uint32_t node = engine->region[unmatched].alt;
    sb_match_regions(engine, unmatched, matched, edge);
    if (sb_set_region_growth(engine, unmatched, 0) != 0) return -1;
    sb_become_root(engine, node);
    sb_shatter_tree_into_matches(engine, node);
    return 0;
}

static int sb_tree_hits_match(moonlab_sb_engine* engine,
                              uint32_t unmatched, uint32_t matched,
                              sb_compressed_edge edge) {
    const uint32_t parent = engine->region[unmatched].alt;
    const uint32_t other = engine->region[matched].match;
    const sb_compressed_edge matched_edge =
        engine->region[matched].match_edge;
    if (sb_make_child(engine, parent, matched, other,
                      matched_edge, edge) == SB_NONE)
        return -1;
    sb_clear_match(engine, matched);
    sb_clear_match(engine, other);
    if (sb_set_region_growth(engine, matched, -1) != 0) return -1;
    return sb_set_region_growth(engine, other, 1);
}

static int sb_tree_hits_other_tree(moonlab_sb_engine* engine,
                                   const sb_notice* notice) {
    const uint32_t first = engine->region[notice->region1].alt;
    const uint32_t second = engine->region[notice->region2].alt;
    sb_become_root(engine, first);
    sb_become_root(engine, second);
    sb_shatter_tree_into_matches(engine, first);
    sb_shatter_tree_into_matches(engine, second);
    sb_match_regions(engine, notice->region1, notice->region2,
                     notice->edge);
    if (sb_set_region_growth(engine, notice->region1, 0) != 0) return -1;
    return sb_set_region_growth(engine, notice->region2, 0);
}

static int sb_ensure_matcher_temporaries(moonlab_sb_engine* engine,
                                         size_t need) {
    if (need <= engine->path_capacity &&
        need <= engine->orphan_capacity) return 0;
    size_t capacity = engine->path_capacity ? engine->path_capacity * 2 : 64;
    while (capacity < need) capacity *= 2;
    SB_PROBE_STEADY_INC(engine, steady_matcher_temp_growths);
    sb_probe_shot_allocation(engine,
                             capacity * sizeof(sb_region_edge));
    sb_region_edge* path1 = (sb_region_edge*)realloc(
        engine->path1, capacity * sizeof(sb_region_edge));
    if (!path1) return -1;
    engine->path1 = path1;
    sb_probe_shot_allocation(engine,
                             capacity * sizeof(sb_region_edge));
    sb_region_edge* path2 = (sb_region_edge*)realloc(
        engine->path2, capacity * sizeof(sb_region_edge));
    if (!path2) return -1;
    engine->path2 = path2;
    sb_probe_shot_allocation(engine, capacity * sizeof(uint32_t));
    uint32_t* orphan = (uint32_t*)realloc(
        engine->orphan, capacity * sizeof(uint32_t));
    if (!orphan) return -1;
    engine->orphan = orphan;
    engine->path_capacity = capacity;
    engine->orphan_capacity = capacity;
    return 0;
}

static int sb_ensure_matches(moonlab_sb_engine* engine, size_t need) {
    if (need <= engine->match_capacity) return 0;
    size_t capacity = engine->match_capacity ? engine->match_capacity * 2 : 32;
    while (capacity < need) capacity *= 2;
    SB_PROBE_STEADY_INC(engine, steady_match_growths);
    sb_probe_shot_allocation(engine,
                             capacity * sizeof(sb_compressed_edge));
    sb_compressed_edge* matches = (sb_compressed_edge*)realloc(
        engine->matches, capacity * sizeof(sb_compressed_edge));
    if (!matches) return -1;
    engine->matches = matches;
    engine->match_capacity = capacity;
    SB_PROBE_MAX(match_high_water, capacity);
    return 0;
}

static void sb_prune_path(moonlab_sb_engine* engine, uint32_t start,
                          uint32_t stop, int backward,
                          sb_region_edge* path, size_t* path_count,
                          size_t* orphan_count) {
    uint32_t current = start;
    while (current != stop) {
        sb_alt_node* node = &engine->alt[current];
        while (node->first_child != SB_NONE) {
            const uint32_t child = node->first_child;
            sb_alt_unlink(engine, child);
            engine->orphan[(*orphan_count)++] = child;
        }
        const uint32_t parent = node->parent;
        if (backward) {
            path[(*path_count)++] =
                (sb_region_edge){node->inner, node->inner_to_outer};
            path[(*path_count)++] = (sb_region_edge){
                engine->alt[parent].outer,
                sb_edge_reverse(node->parent_edge)};
        } else {
            path[(*path_count)++] = (sb_region_edge){
                node->outer, sb_edge_reverse(node->inner_to_outer)};
            path[(*path_count)++] =
                (sb_region_edge){node->inner, node->parent_edge};
        }
        engine->region[node->outer].alt = SB_NONE;
        engine->region[node->inner].alt = SB_NONE;
        sb_alt_unlink(engine, current);
        sb_alt_release(engine, current);
        current = parent;
    }
}

static int sb_tree_hits_self(moonlab_sb_engine* engine,
                             const sb_notice* notice, uint32_t common) {
    if (sb_ensure_matcher_temporaries(
            engine, 4 * (engine->alt_count + 1)) != 0)
        return -1;
    const uint32_t first = engine->region[notice->region1].alt;
    const uint32_t second = engine->region[notice->region2].alt;
    size_t path1_count = 0;
    size_t path2_count = 0;
    size_t orphan_count = 0;
    sb_prune_path(engine, first, common, 1, engine->path1,
                  &path1_count, &orphan_count);
    sb_prune_path(engine, second, common, 0, engine->path2,
                  &path2_count, &orphan_count);
    for (size_t i = 0; i < path1_count; i++)
        engine->path2[path2_count++] = engine->path1[path1_count - i - 1];
    engine->path2[path2_count++] =
        (sb_region_edge){notice->region1, notice->edge};
    engine->region[engine->alt[common].outer].alt = SB_NONE;
    const uint32_t blossom = sb_create_blossom(
        engine, engine->path2, path2_count);
    if (blossom == SB_NONE) return -1;
    engine->alt[common].outer = blossom;
    engine->region[blossom].alt = common;
    for (size_t i = 0; i < orphan_count; i++) {
        const uint32_t child = engine->orphan[i];
        sb_alt_link(engine, common, child,
                    sb_edge_reverse(engine->alt[child].parent_edge));
    }
    return 0;
}

static int sb_handle_blossom_zero(moonlab_sb_engine* engine,
                                  const sb_notice* notice) {
    const uint32_t blossom = notice->region1;
    sb_region* b = &engine->region[blossom];
    for (size_t i = 0; i < b->child_count; i++)
        sb_clear_blossom_parent(engine,
            engine->cycle[b->child_off + i].region);
    const size_t off = b->child_off;
    const size_t count = b->child_count;
    size_t parent_index = 0;
    size_t child_index = 0;
    for (size_t i = 0; i < count; i++) {
        if (engine->cycle[off + i].region == notice->in_parent_region)
            parent_index = i;
        if (engine->cycle[off + i].region == notice->in_child_region)
            child_index = i;
    }
    const size_t gap = (child_index + count - parent_index) % count;
    const uint32_t blossom_alt = b->alt;
    uint32_t current = engine->alt[blossom_alt].parent;
    sb_compressed_edge child_edge =
        sb_edge_reverse(engine->alt[blossom_alt].parent_edge);
    sb_alt_unlink(engine, blossom_alt);
    size_t even_start;
    size_t even_end;
    if ((gap & 1u) == 0) {
        even_start = child_index + 1;
        even_end = child_index + count - gap;
        for (size_t i = parent_index; i < parent_index + gap; i += 2) {
            const size_t k0 = i % count;
            const size_t k1 = (i + 1) % count;
            const uint32_t next = sb_make_child(
                engine, current, engine->cycle[off + k0].region,
                engine->cycle[off + k1].region,
                engine->cycle[off + k0].edge, child_edge);
            if (next == SB_NONE) return -1;
            current = next;
            child_edge = engine->cycle[off + k1].edge;
            if (sb_set_region_growth(engine,
                                     engine->alt[current].inner, -1) != 0 ||
                sb_set_region_growth(engine,
                                     engine->alt[current].outer, 1) != 0)
                return -1;
        }
    } else {
        even_start = parent_index + 1;
        even_end = parent_index + gap;
        for (size_t i = 0; i < count - gap; i += 2) {
            const size_t k1 = (parent_index + count - i) % count;
            const size_t k2 = (parent_index + count - i - 1) % count;
            const size_t k3 = (parent_index + count - i - 2) % count;
            const uint32_t next = sb_make_child(
                engine, current, engine->cycle[off + k1].region,
                engine->cycle[off + k2].region,
                sb_edge_reverse(engine->cycle[off + k2].edge), child_edge);
            if (next == SB_NONE) return -1;
            current = next;
            child_edge = sb_edge_reverse(engine->cycle[off + k3].edge);
            if (sb_set_region_growth(engine,
                                     engine->alt[current].inner, -1) != 0 ||
                sb_set_region_growth(engine,
                                     engine->alt[current].outer, 1) != 0)
                return -1;
        }
    }
    for (size_t i = even_start; i < even_end; i += 2) {
        const size_t k0 = i % count;
        const size_t k1 = (i + 1) % count;
        const uint32_t r0 = engine->cycle[off + k0].region;
        const uint32_t r1 = engine->cycle[off + k1].region;
        sb_match_regions(engine, r0, r1, engine->cycle[off + k0].edge);
        sb_reschedule_region_nodes(engine, r0);
        sb_reschedule_region_nodes(engine, r1);
    }
    engine->alt[blossom_alt].inner =
        engine->cycle[off + child_index].region;
    engine->region[engine->alt[blossom_alt].inner].alt = blossom_alt;
    if (sb_set_region_growth(engine,
                             engine->alt[blossom_alt].inner, -1) != 0)
        return -1;
    sb_alt_link(engine, current, blossom_alt, child_edge);
    sb_region_release(engine, blossom);
    return 0;
}

static int sb_handle_hit_region(moonlab_sb_engine* engine,
                                const sb_notice* notice) {
    const uint32_t alt1 = engine->region[notice->region1].alt;
    const uint32_t alt2 = engine->region[notice->region2].alt;
    if (alt1 != SB_NONE && alt2 != SB_NONE) {
        const uint32_t common = sb_common_ancestor(engine, alt1, alt2);
        return common == SB_NONE
            ? sb_tree_hits_other_tree(engine, notice)
            : sb_tree_hits_self(engine, notice, common);
    }
    if (alt1 != SB_NONE) {
        return engine->region[notice->region2].match == SB_BOUNDARY
            ? sb_tree_hits_boundary_match(engine, notice->region1,
                                          notice->region2, notice->edge)
            : sb_tree_hits_match(engine, notice->region1, notice->region2,
                                 notice->edge);
    }
    const sb_compressed_edge reversed = sb_edge_reverse(notice->edge);
    return engine->region[notice->region1].match == SB_BOUNDARY
        ? sb_tree_hits_boundary_match(engine, notice->region2,
                                      notice->region1, reversed)
        : sb_tree_hits_match(engine, notice->region2, notice->region1,
                             reversed);
}

static int sb_process_notice(moonlab_sb_engine* engine,
                             const sb_notice* notice) {
    if (notice->type != SB_NOTICE_NONE) SB_PROBE_INC(primal_transitions);
    if (notice->type == SB_NOTICE_HIT_REGION)
        return sb_handle_hit_region(engine, notice);
    if (notice->type == SB_NOTICE_HIT_BOUNDARY)
        return sb_tree_hits_boundary(engine, notice);
    if (notice->type == SB_NOTICE_BLOSSOM_ZERO)
        return sb_handle_blossom_zero(engine, notice);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Final blossom extraction and compressed observable accumulation           */
/* ------------------------------------------------------------------------- */

static void sb_cleanup_shell(moonlab_sb_engine* engine, uint32_t region) {
    uint32_t node = engine->region[region].shell_top;
    while (node != SB_NONE) {
        const uint32_t previous = engine->node[node].shell_prev;
        sb_reset_node(engine, node);
        SB_PROBE_INC(shell_clear_nodes);
        SB_PROBE_ADD(shell_clear_bytes, sizeof(sb_node));
        node = previous;
    }
    engine->region[region].shell_top = SB_NONE;
    engine->region[region].shell_count = 0;
}

static int sb_extract_region(moonlab_sb_engine* engine, uint32_t region,
                             int64_t* dual_weight,
                             uint64_t* observables);

static uint32_t sb_pair_subblossoms(moonlab_sb_engine* engine,
                                    uint32_t region,
                                    int64_t* dual_weight,
                                    uint64_t* observables, int* error) {
    sb_region* r = &engine->region[region];
    for (size_t i = 0; i < r->child_count; i++)
        sb_clear_blossom_parent(engine,
            engine->cycle[r->child_off + i].region);
    const uint32_t sub = engine->node_top[r->match_edge.from];
    engine->region[sub].match = r->match;
    engine->region[sub].match_edge = r->match_edge;
    if (r->match != SB_BOUNDARY)
        engine->region[r->match].match = sub;
    *dual_weight += engine->radius[region].intercept;
    size_t index = 0;
    for (size_t i = 0; i < r->child_count; i++)
        if (engine->cycle[r->child_off + i].region == sub) index = i;
    const size_t count = r->child_count;
    for (size_t i = 0; i < count - 1; i += 2) {
        const size_t k0 = (index + i + 1) % count;
        const size_t k1 = (index + i + 2) % count;
        const uint32_t first = engine->cycle[r->child_off + k0].region;
        const uint32_t second = engine->cycle[r->child_off + k1].region;
        sb_match_regions(engine, first, second,
                         engine->cycle[r->child_off + k0].edge);
        if (sb_extract_region(engine, first, dual_weight,
                              observables) != 0) {
            *error = 1;
            return SB_NONE;
        }
    }
    sb_region_release(engine, region);
    return sub;
}

static int sb_extract_region(moonlab_sb_engine* engine, uint32_t region,
                             int64_t* dual_weight,
                             uint64_t* observables) {
    sb_cleanup_shell(engine, region);
    sb_region* r = &engine->region[region];
    if (r->match != SB_BOUNDARY) {
        sb_cleanup_shell(engine, r->match);
        if (r->child_count == 0 &&
            engine->region[r->match].child_count == 0) {
            if (sb_ensure_matches(engine, engine->match_count + 1) != 0)
                return -1;
            engine->matches[engine->match_count++] = r->match_edge;
            *observables ^= r->match_edge.obs;
            *dual_weight += engine->radius[region].intercept +
                            engine->radius[r->match].intercept;
            const uint32_t other = r->match;
            sb_region_release(engine, other);
            sb_region_release(engine, region);
            return 0;
        }
    } else if (r->child_count == 0) {
        if (sb_ensure_matches(engine, engine->match_count + 1) != 0)
            return -1;
        engine->matches[engine->match_count++] = r->match_edge;
        *observables ^= r->match_edge.obs;
        *dual_weight += engine->radius[region].intercept;
        sb_region_release(engine, region);
        return 0;
    }
    int error = 0;
    if (r->child_count)
        region = sb_pair_subblossoms(engine, region, dual_weight,
                                     observables, &error);
    if (error) return -1;
    r = &engine->region[region];
    if (r->match != SB_BOUNDARY &&
        engine->region[r->match].child_count) {
        (void)sb_pair_subblossoms(engine, r->match, dual_weight,
                                  observables, &error);
        if (error) return -1;
    }
    return sb_extract_region(engine, region, dual_weight, observables);
}

static void sb_begin_shot(moonlab_sb_engine* engine) {
#ifdef MOONLAB_SB_PROBE
    engine->probe_shot_index++;
#endif
    SB_PROBE_INC(shots);
    if (engine->needs_full_reset) {
        SB_PROBE_ADD(begin_clear_nodes, engine->graph->nnode);
        SB_PROBE_ADD(begin_clear_bytes,
                     engine->graph->nnode * sizeof(sb_node));
        for (size_t i = 0; i < engine->graph->nnode; i++)
            sb_reset_node(engine, (uint32_t)i);
        engine->needs_full_reset = 0;
    }
    sb_queue_clear(&engine->queue);
    engine->region_count = 0;
    engine->free_region = SB_NONE;
    engine->alt_count = 0;
    engine->free_alt = SB_NONE;
    engine->cycle_count = 0;
    engine->match_count = 0;
    engine->active_generation++;
    if (!engine->active_generation) {
        memset(engine->active_stamp, 0,
               engine->graph->nnode * sizeof(uint32_t));
        engine->active_generation = 1;
    }
}

static int64_t sb_cache_region_dual(moonlab_sb_engine* engine,
                                    uint32_t region) {
    if (engine->dual_to_root[region] != INT64_MIN)
        return engine->dual_to_root[region];
    const uint32_t parent = engine->region[region].blossom_parent;
    const int64_t own = sb_vary_at(engine->radius[region],
                                   engine->queue.time);
    if (parent == SB_NONE) {
        engine->dual_depth[region] = 0;
        return engine->dual_to_root[region] = own;
    }
    const int64_t above = sb_cache_region_dual(engine, parent);
    engine->dual_depth[region] = engine->dual_depth[parent] + 1;
    return engine->dual_to_root[region] = own + above;
}

static int64_t sb_pair_dual_lhs(const moonlab_sb_engine* engine,
                                uint32_t first, uint32_t second) {
    uint32_t ra = engine->node[first].region;
    uint32_t rb = engine->node[second].region;
    const int64_t total = engine->dual_to_root[ra]
                        + engine->dual_to_root[rb];
    while (engine->dual_depth[ra] > engine->dual_depth[rb])
        ra = engine->region[ra].blossom_parent;
    while (engine->dual_depth[rb] > engine->dual_depth[ra])
        rb = engine->region[rb].blossom_parent;
    while (ra != rb && ra != SB_NONE && rb != SB_NONE) {
        ra = engine->region[ra].blossom_parent;
        rb = engine->region[rb].blossom_parent;
    }
    return ra == SB_NONE ? total
                         : total - 2 * engine->dual_to_root[ra];
}

int moonlab_sb_solve_begin(moonlab_sb_engine* engine,
                           const uint32_t* defects, size_t num_defects) {
    if (!engine || (!defects && num_defects)) return -1;
    sb_begin_shot(engine);
    /* Successful extraction clears every claimed node through its region
     * shell.  Only an early error can leave intrusive node state behind. */
    engine->needs_full_reset = 1;
    SB_PROBE_ADD(defects, num_defects);
    if (!num_defects) {
        engine->needs_full_reset = 0;
        return 0;
    }
    if (engine->graph->terminal_only && !engine->graph->all_nodes_active)
        for (size_t i = 0; i < num_defects; i++)
            if (defects[i] < engine->graph->nnode)
                engine->active_stamp[defects[i]] = engine->active_generation;
    for (size_t i = 0; i < num_defects; i++) {
        if (defects[i] >= engine->graph->nnode ||
            engine->node_top[defects[i]] != SB_NONE)
            return -1;
        const uint32_t region = sb_region_alloc(engine);
        const uint32_t alt = sb_alt_alloc(engine);
        if (region == SB_NONE || alt == SB_NONE) return -1;
        engine->alt[alt].outer = region;
        engine->region[region].alt = alt;
        if (sb_seed_region(engine, region, defects[i]) != 0) return -1;
    }
    if (engine->graph->terminal_only)
        for (size_t i = 0; i < num_defects; i++)
            if (sb_reschedule_node(engine, defects[i]) != 0) return -1;
    for (;;) {
        const sb_notice notice = sb_run_until_notice(engine);
        if (notice.type == SB_NOTICE_NONE) break;
        if (sb_process_notice(engine, &notice) != 0) return -1;
    }
    for (size_t i = 0; i < engine->alt_count; i++)
        if (engine->alt[i].alive) return -1;
    for (size_t r = 0; r < engine->region_count; r++)
        engine->dual_to_root[r] = INT64_MIN;
    for (size_t r = 0; r < engine->region_count; r++)
        if (engine->region[r].alive)
            (void)sb_cache_region_dual(engine, (uint32_t)r);
    return 0;
}

int64_t moonlab_sb_dual_boundary_lhs(const moonlab_sb_engine* engine,
                                     uint32_t terminal) {
    if (!engine || terminal >= engine->graph->nnode ||
        engine->node[terminal].region == SB_NONE) return INT64_MIN;
    return engine->dual_to_root[engine->node[terminal].region];
}

int64_t moonlab_sb_dual_pair_lhs(const moonlab_sb_engine* engine,
                                 uint32_t first, uint32_t second) {
    if (!engine || first >= engine->graph->nnode ||
        second >= engine->graph->nnode ||
        engine->node[first].region == SB_NONE ||
        engine->node[second].region == SB_NONE) return INT64_MIN;
    return sb_pair_dual_lhs(engine, first, second);
}

int moonlab_sb_solve_finish(moonlab_sb_engine* engine,
                            const uint32_t* defects, size_t num_defects,
                            uint64_t* observables, double* weight,
                            uint32_t* pairs, size_t* num_pairs) {
    if (!engine || (!defects && num_defects) || !observables || !weight)
        return -1;
    if ((pairs && !num_pairs) || (!pairs && num_pairs)) return -1;
    *observables = 0;
    *weight = 0;
    int64_t dual_weight = 0;
    for (size_t i = 0; i < num_defects; i++) {
        const uint32_t top = engine->node_top[defects[i]];
        if (top != SB_NONE &&
            sb_extract_region(engine, top, &dual_weight,
                              observables) != 0)
            return -1;
    }
    *weight = (double)dual_weight / engine->graph->weight_scale;
    if (pairs) {
        for (size_t i = 0; i < engine->match_count; i++) {
            pairs[2 * i] = engine->matches[i].from;
            pairs[2 * i + 1] = engine->matches[i].to;
        }
        *num_pairs = engine->match_count;
    }
    engine->needs_full_reset = 0;
    return 0;
}

int moonlab_sb_decode_matches_dual(moonlab_sb_engine* engine,
                                   const uint32_t* defects,
                                   size_t num_defects,
                                   uint64_t* observables, double* weight,
                                   uint32_t* pairs, size_t* num_pairs,
                                   int64_t* pair_dual,
                                   int64_t* boundary_dual,
                                   const uint32_t* dual_query,
                                   size_t dual_query_count) {
    if (moonlab_sb_solve_begin(engine, defects, num_defects) != 0) return -1;
    for (size_t i = 0; boundary_dual && i < num_defects; i++)
        boundary_dual[i] = moonlab_sb_dual_boundary_lhs(engine, defects[i]);
    if (pair_dual && dual_query)
        for (size_t k = 0; k < dual_query_count; k++) {
            const uint32_t i = dual_query[2 * k];
            const uint32_t j = dual_query[2 * k + 1];
            if (i >= num_defects || j >= num_defects) return -1;
            pair_dual[k] = moonlab_sb_dual_pair_lhs(
                engine, defects[i], defects[j]);
        }
    else if (pair_dual)
        for (size_t i = 0; i < num_defects; i++)
            for (size_t j = i + 1; j < num_defects; j++)
                pair_dual[i * num_defects + j] =
                    moonlab_sb_dual_pair_lhs(engine, defects[i], defects[j]);
    return moonlab_sb_solve_finish(engine, defects, num_defects,
                                   observables, weight, pairs, num_pairs);
}

int moonlab_sb_decode_matches(moonlab_sb_engine* engine,
                              const uint32_t* defects, size_t num_defects,
                              uint64_t* observables, double* weight,
                              uint32_t* pairs, size_t* num_pairs) {
    return moonlab_sb_decode_matches_dual(engine, defects, num_defects,
                                          observables, weight, pairs,
                                          num_pairs, NULL, NULL, NULL, 0);
}

int moonlab_sb_decode(moonlab_sb_engine* engine,
                      const uint32_t* defects, size_t num_defects,
                      uint64_t* observables, double* weight) {
    return moonlab_sb_decode_matches(engine, defects, num_defects,
                                     observables, weight, NULL, NULL);
}
