/**
 * @file bench_tensor_matmul_eshkol.c
 * @brief End-to-end timing of tensor_matmul through the Eshkol
 *        dispatch path vs CPU Accelerate.
 *
 * `tensor_matmul` auto-dispatches to Eshkol when the problem size
 * exceeds a per-tier threshold (src/algorithms/tensor_network/tensor.c).
 * This bench sweeps a range of sizes straddling the crossover and at
 * each size reports CPU-only vs GPU-dispatched wall-clock.  We force
 * CPU by setting the threshold to ~infinity before the CPU reference
 * pass.
 */

#include "../../src/algorithms/tensor_network/tensor.h"
#include "../../src/optimization/gpu/backends/gpu_eshkol.h"
#include "../../src/utils/manifest.h"
#include "../../src/utils/bench_stats.h"

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static double now_us(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e6 + tv.tv_usec;
}

/* Scratch buffer the bench() inner loop appends metric rows to; the
 * outer main() wraps it in brackets and embeds it as the manifest
 * metrics.rows array.  NULL when the manifest is disabled. */
static char*  g_metrics_buf = NULL;
static size_t g_metrics_cap = 0;

static void randomise(double complex* buf, uint64_t n, unsigned seed) {
    srand(seed);
    for (uint64_t i = 0; i < n; i++) {
        double re = (double)rand() / RAND_MAX - 0.5;
        double im = (double)rand() / RAND_MAX - 0.5;
        buf[i] = re + im * I;
    }
}

static double l2_rel(const double complex* a, const double complex* b, uint64_t n) {
    double num = 0.0, den = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double dr = creal(a[i] - b[i]);
        double di = cimag(a[i] - b[i]);
        double ar = creal(a[i]), ai = cimag(a[i]);
        num += dr*dr + di*di;
        den += ar*ar + ai*ai;
    }
    return (den > 0) ? sqrt(num / den) : sqrt(num);
}

static void bench(uint32_t M, uint32_t K, uint32_t N) {
    tensor_t* A = tensor_create_matrix(M, K);
    tensor_t* B = tensor_create_matrix(K, N);
    if (!A || !B) { tensor_free(A); tensor_free(B); return; }
    randomise(A->data, (uint64_t)M * K, 0xA01);
    randomise(B->data, (uint64_t)K * N, 0xB02);

    const int n_runs = bench_stats_n_runs(5);
    double cpu_samples[128], gpu_samples[128];
    if (n_runs > 128) return;

    /* CPU reference: force the threshold to infinity so we never
     * dispatch to the GPU path. */
    #ifdef _WIN32
    _putenv_s("MOONLAB_TENSOR_GPU_THRESHOLD_MUL", "99999999999999999");
#else
    setenv("MOONLAB_TENSOR_GPU_THRESHOLD_MUL", "99999999999999999", 1);
#endif
    tensor_t* Cref = tensor_matmul(A, B);
    for (int r = 0; r < n_runs; r++) {
        double t0 = now_us();
        tensor_t* tmp = tensor_matmul(A, B);
        cpu_samples[r] = now_us() - t0;
        tensor_free(tmp);
    }
    bench_stats_t cpu_s = bench_stats_compute(cpu_samples, n_runs);

    /* GPU: restore the tier-aware threshold default. */
    #ifdef _WIN32
    _putenv_s("MOONLAB_TENSOR_GPU_THRESHOLD_MUL", "");
#else
    unsetenv("MOONLAB_TENSOR_GPU_THRESHOLD_MUL");
#endif
    tensor_t* Cgpu = tensor_matmul(A, B);
    for (int r = 0; r < n_runs; r++) {
        double t0 = now_us();
        tensor_t* tmp = tensor_matmul(A, B);
        gpu_samples[r] = now_us() - t0;
        tensor_free(tmp);
    }
    bench_stats_t gpu_s = bench_stats_compute(gpu_samples, n_runs);

    double err = Cref && Cgpu ? l2_rel(Cref->data, Cgpu->data, (uint64_t)M * N) : 0.0;

    const double cpu_us = cpu_s.mean_us;
    const double gpu_us = gpu_s.mean_us;
    double flops = 8.0 * (double)M * (double)K * (double)N;
    double cpu_gf = flops / (cpu_us * 1e-6) / 1e9;
    double gpu_gf = flops / (gpu_us * 1e-6) / 1e9;

    printf("  M=%-5u K=%-4u N=%-4u  CPU %9.2f+/-%-6.2f us (%6.1f GF/s)  "
           "tensor_matmul %9.2f+/-%-6.2f us (%6.1f GF/s)  %5.2fx  "
           "err=%.2e  n=%d\n",
           M, K, N,
           cpu_us, cpu_s.stddev_us, cpu_gf,
           gpu_us, gpu_s.stddev_us, gpu_gf,
           cpu_us / gpu_us, err, n_runs);

    /* Append one row to the metrics-JSON scratch buffer so the
     * final manifest sidecar records the whole sweep, including
     * the stddev / min / max of each of the two timing distributions. */
    if (g_metrics_buf && g_metrics_cap) {
        char cpu_js[256], gpu_js[256];
        bench_stats_to_json(&cpu_s, cpu_js, sizeof cpu_js);
        bench_stats_to_json(&gpu_s, gpu_js, sizeof gpu_js);
        size_t cur = strlen(g_metrics_buf);
        snprintf(g_metrics_buf + cur, g_metrics_cap - cur,
                 "%s{\"M\":%u,\"K\":%u,\"N\":%u,"
                 "\"cpu_gflops\":%.3f,\"gpu_gflops\":%.3f,"
                 "\"speedup\":%.3f,\"l2_rel\":%.6e,"
                 "\"cpu_stats\":%s,\"gpu_stats\":%s}",
                 cur == 0 ? "" : ",",
                 M, K, N, cpu_gf, gpu_gf, cpu_us / gpu_us, err,
                 cpu_js, gpu_js);
    }

    tensor_free(A); tensor_free(B);
    tensor_free(Cref); tensor_free(Cgpu);
}

int main(void) {
    printf("=== tensor_matmul: CPU-forced vs auto-dispatched ===\n");
    if (moonlab_eshkol_available()) {
        const char* tiers[] = { "EXACT", "HIGH", "FAST", "ML" };
        int t = (int)moonlab_eshkol_get_precision();
        printf("Eshkol active, precision tier: %s\n\n", tiers[t]);
    } else {
        printf("Eshkol not available; GPU pass will run the CPU path.\n\n");
    }

    /* Manifest sidecar: capture at start; if MOONLAB_MANIFEST_OUT
     * points at a writable path, emit pretty-JSON there at exit. */
    moonlab_manifest_t manifest;
    moonlab_manifest_capture(&manifest, "bench_tensor_matmul_eshkol", 0);

    /* Metrics buffer grown by each bench() invocation. */
    char metrics[4096] = "[";
    g_metrics_buf = metrics + 1;  /* leave room for the leading '[' */
    g_metrics_cap = sizeof metrics - 2; /* leave room for ']' */

    /* Sweep across the crossover for the default FAST tier (2^27). */
    bench(128,  64,  64);        /* well below */
    bench(256, 128, 128);        /* below */
    bench(512, 256, 256);        /* right at crossover */
    bench(1024, 512, 512);       /* above */
    bench(2048, 1024, 1024);     /* well above */
    bench(4096, 2048, 2048);     /* large */

    size_t mlen = strlen(metrics);
    metrics[mlen] = ']';
    metrics[mlen + 1] = '\0';

    char metrics_obj[5120];
    snprintf(metrics_obj, sizeof metrics_obj,
             "{\"rows\":%s}", metrics);
    manifest.metrics_json = metrics_obj;

    moonlab_manifest_stamp_finish(&manifest);

    const char* out_path = getenv("MOONLAB_MANIFEST_OUT");
    if (out_path && *out_path) {
        FILE* f = fopen(out_path, "w");
        if (f) {
            moonlab_manifest_write_json_pretty(&manifest, f);
            fclose(f);
            fprintf(stderr, "[manifest] written to %s\n", out_path);
        } else {
            fprintf(stderr, "[manifest] failed to open %s\n", out_path);
        }
    }

    moonlab_manifest_release(&manifest);
    return 0;
}
