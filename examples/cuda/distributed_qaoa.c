/* Weighted MaxCut QAOA on one CUDA-backed state distributed over MPI ranks.
 * mpirun -n 4 distributed_qaoa [even n=26] [gamma=.7] [beta=.35] [layers=1]
 * Cost exp(-i gamma C): CX, RZ(-gamma*w), CX, up to global phase.
 * Mixer exp(-i beta sum X): RX(2*beta). Small runs emit full probabilities.
 */
#define _POSIX_C_SOURCE 200809L
#include "../../src/distributed/state_partition.h"
#include "../../src/distributed/distributed_gates.h"
#include "../../src/distributed/mpi_bridge.h"
#include <complex.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { uint32_t u, v; double w; } edge_t;
static double now_s(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return NAN;
    return (double)t.tv_sec + 1e-9*(double)t.tv_nsec;
}
/* Every rank calls this, even when its local operation failed. */
static void require_all(distributed_ctx_t *ctx, int success, const char *what) {
    uint64_t bad = success ? 0 : 1, any = 0;
    if (mpi_allreduce_max_uint64(ctx, &bad, &any, 1) != MPI_BRIDGE_SUCCESS || any) {
        mpi_abort(ctx, 5, what);
        exit(5);
    }
}
static int parse_uint(const char *text, uint32_t *value) {
    char *end = NULL;
    if (!text || text[0] < '0' || text[0] > '9') return 0;
    errno = 0;
    unsigned long raw = strtoul(text, &end, 10);
    if (errno || !end || *end || raw > UINT32_MAX) return 0;
    *value = (uint32_t)raw; return 1;
}
static int parse_angle(const char *text, double *value) {
    char *end = NULL;
    errno = 0;
    double raw = strtod(text, &end);
    if (errno || end == text || !end || *end || !isfinite(raw) || fabs(raw) > 1e6) return 0;
    *value = raw; return 1;
}
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    distributed_ctx_t *ctx = mpi_bridge_init(&argc, &argv, NULL);
    if (!ctx) return 1;
    const int rank = mpi_get_rank(ctx), ranks = mpi_get_size(ctx);
    uint32_t n = 26, layers = 1, pbits = 0;
    double gamma = .7, beta = .35;
    int valid = argc <= 5;
    if (argc > 1) valid = parse_uint(argv[1], &n) && valid;
    if (argc > 2) valid = parse_angle(argv[2], &gamma) && valid;
    if (argc > 3) valid = parse_angle(argv[3], &beta) && valid;
    if (argc > 4) valid = parse_uint(argv[4], &layers) && valid;
    valid = valid && n >= 8 && n <= 28 && !(n & 1) && layers >= 1 && layers <= 2
                  && ranks >= 2 && !(ranks & (ranks-1));
    for (int x = ranks; x > 1; x >>= 1) ++pbits;
    valid = valid && n > pbits;
    if (!valid) {
        if (!rank) fprintf(stderr, "usage: distributed_qaoa [even n=26,8..28] [finite gamma] [finite beta] [layers=1..2]; |angles|<=1e6; power-of-two MPI ranks>=2\n");
        mpi_bridge_free(ctx); mpi_bridge_finalize(); return 2;
    }
    const uint32_t edge_count = n + n/2;
    edge_t *edges = calloc(edge_count, sizeof(*edges));
    require_all(ctx, edges != NULL, "graph allocation");
    for (uint32_t i = 0; i < n; ++i)
        edges[i] = (edge_t){i, (i+1)%n, 1.0 + (double)(i%5)/4.0};
    for (uint32_t i = 0; i < n/2; ++i)
        edges[n+i] = (edge_t){i, i+n/2, 1.5 + (double)(i%3)/3.0};
    double total_weight = 0;
    for (uint32_t e = 0; e < edge_count; ++e) total_weight += edges[e].w;
    partition_config_t config = {0};
    config.use_aligned_memory = 1;
    config.comm_buffer_size = (size_t)(1ULL << (n-pbits)) * sizeof(double complex);
    partitioned_state_t *state = partition_state_create_gpu(ctx, n, &config);
    require_all(ctx, state != NULL, "CUDA partition allocation");
    require_all(ctx, state->gpu_backend == 1 && state->gpu_state != NULL, "CUDA backing required");
    require_all(ctx, partition_init_zero(state) == PARTITION_SUCCESS, "initial state");
    require_all(ctx, mpi_barrier(ctx) == MPI_BRIDGE_SUCCESS, "initial barrier");
    double started = now_s();
    require_all(ctx, isfinite(started), "monotonic clock");
    uint64_t partition_calls = 0;
    for (uint32_t q = 0; q < n; ++q) {
        require_all(ctx, dist_hadamard(state, q) == DIST_GATE_SUCCESS, "Hadamard");
        partition_calls += (uint64_t)partition_is_partition_qubit(state, q);
    }
    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t e = 0; e < edge_count; ++e) {
            const edge_t edge = edges[e];
            require_all(ctx, dist_cnot(state, edge.u, edge.v) == DIST_GATE_SUCCESS, "cost CNOT");
            require_all(ctx, dist_rz(state, edge.v, -gamma*edge.w) == DIST_GATE_SUCCESS, "cost RZ");
            require_all(ctx, dist_cnot(state, edge.u, edge.v) == DIST_GATE_SUCCESS, "cost inverse CNOT");
            partition_calls += 3*(uint64_t)partition_is_partition_qubit(state, edge.v);
        }
        for (uint32_t q = 0; q < n; ++q) {
            require_all(ctx, dist_rx(state, q, 2*beta) == DIST_GATE_SUCCESS, "mixer RX");
            partition_calls += (uint64_t)partition_is_partition_qubit(state, q);
        }
    }
    require_all(ctx, partition_sync_to_host(state) == PARTITION_SUCCESS, "observable synchronization");
    const uint64_t count = n <= 14 ? (1ULL << n) : 0;
    double *local_prob = count ? calloc((size_t)count, sizeof(double)) : NULL;
    double *prob = count ? calloc((size_t)count, sizeof(double)) : NULL;
    require_all(ctx, !count || (local_prob && prob), "reference probability allocation");
    double local_obj = 0, local_norm = 0;
    for (uint64_t i = 0; i < state->local_count; ++i) {
        uint64_t bits = partition_local_to_global(state, i);
        double re = creal(state->amplitudes[i]), im = cimag(state->amplitudes[i]);
        double pr = re*re + im*im, cut = 0;
        for (uint32_t e = 0; e < edge_count; ++e)
            if (((bits >> edges[e].u) ^ (bits >> edges[e].v)) & 1ULL) cut += edges[e].w;
        local_norm += pr; local_obj += cut*pr;
        if (local_prob) local_prob[bits] = pr;
    }
    double objective = 0, norm = 0;
    require_all(ctx, mpi_allreduce_sum_double(ctx, &local_obj, &objective, 1) == MPI_BRIDGE_SUCCESS, "objective reduction");
    require_all(ctx, mpi_allreduce_sum_double(ctx, &local_norm, &norm, 1) == MPI_BRIDGE_SUCCESS, "norm reduction");
    if (count)
        require_all(ctx, mpi_allreduce_sum_double(ctx, local_prob, prob, count) == MPI_BRIDGE_SUCCESS, "probability reduction");
    require_all(ctx, isfinite(norm) && fabs(norm-1) <= 1e-9 && isfinite(objective)
                    && objective >= -1e-9 && objective <= total_weight+1e-9, "numerical sanity");
    require_all(ctx, mpi_barrier(ctx) == MPI_BRIDGE_SUCCESS, "final barrier");
    double elapsed = now_s()-started;
    require_all(ctx, isfinite(elapsed) && elapsed >= 0, "elapsed clock");
    if (!rank) {
        printf("{\"example\":\"distributed_weighted_maxcut_qaoa\",\"n\":%u,\"ranks\":%d,\"edges\":%u,\"layers\":%u,\"gamma\":%.17g,\"beta\":%.17g,\"objective\":%.17g,\"uniform_half_weight\":%.17g,\"norm\":%.17g,\"partition_target_gate_calls\":%llu,\"elapsed_s\":%.6f,\"sanity_checks_passed\":true,\"note\":\"partition-target count describes circuit calls, not measured network messages; no optimum or quantum-advantage claim\"", n, ranks, edge_count, layers, gamma, beta, objective, total_weight/2, norm, (unsigned long long)partition_calls, elapsed);
        if (prob) {
            printf(",\"probabilities\":[");
            for (uint64_t i = 0; i < count; ++i) printf("%s%.17g", i ? "," : "", prob[i]);
            printf("]");
        }
        printf("}\n");
    }
    free(local_prob); free(prob); partition_state_free(state); free(edges);
    mpi_bridge_free(ctx); mpi_bridge_finalize(); return 0;
}
