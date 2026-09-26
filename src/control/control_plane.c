/**
 * @file    control_plane.c
 * @brief   POSIX-sockets implementation of the v0.8.7 control plane.
 *
 * Single-threaded blocking server.  Future TLS / HTTP/2 transports can
 * replace `send_all` / `recv_until_newline` without touching the
 * dispatch logic.
 */

#include "control_plane.h"

#include "../applications/moonlab_export.h"
#include "../applications/moonlab_qgtl_backend.h"
#include "../crypto/sha3/sha3.h"
#include "../distributed/scheduler.h"

#ifdef MOONLAB_HAVE_TLS
#  include <openssl/ssl.h>
#  include <openssl/err.h>
#endif

/* ------------------------------------------------------------------
 * Transport abstraction (since v0.8.17).
 *
 * A `moonlab_io_t` is a thin polymorphism between plain TCP and
 * TLS-wrapped fd.  When `ssl` is non-NULL the helpers go through
 * SSL_read / SSL_write; otherwise they call recv / send on the fd
 * directly.  All other code paths -- header parsing, HMAC verify,
 * body alloc, execute, response framing -- stay transport-blind.
 * ------------------------------------------------------------------ */
typedef struct {
    int   fd;
#ifdef MOONLAB_HAVE_TLS
    void *ssl;          /* SSL* when TLS-wrapped, else NULL. */
    char  peer_cn[128]; /* mTLS peer subject CN (since v0.9.0); empty if no client cert. */
#endif
} moonlab_io_t;

static int io_send(moonlab_io_t *io, const void *buf, size_t len);
static int io_recv(moonlab_io_t *io,       void *buf, size_t len);

#ifdef MOONLAB_HAVE_TLS
static int io_send_tls(SSL *ssl, const void *buf, size_t len);
static int io_recv_tls(SSL *ssl,       void *buf, size_t len);
#endif

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <arpa/inet.h>

/* ------------------------------------------------------------------
 * Request observability (since v0.8.13).
 *
 * One line per request to stderr, gated by `MOONLAB_CONTROL_LOG`:
 *   `[moonlab.control] <verb> n_qubits=<n> body=<bytes> shots=<N>
 *    wall_ms=<ms> rc=<status>`
 * ------------------------------------------------------------------ */

static int log_enabled(void)
{
    /* Atomic so the idempotent first-touch cache write from multiple worker
     * threads is not a data race.  Every thread computes the same value. */
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("MOONLAB_CONTROL_LOG");
        v = (e && *e && *e != '0') ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

/* JSON-format log mode (since v0.8.28) -- env-gated by
 * `MOONLAB_CONTROL_LOG_FORMAT=json`.  Default is the legacy
 * "k=v" plain-text format. */
static int log_format_json(void)
{
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("MOONLAB_CONTROL_LOG_FORMAT");
        v = (e && (strcmp(e, "json") == 0 || strcmp(e, "JSON") == 0)) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static double monotonic_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

/* Forward declarations for the v0.8.15 HMAC helpers (defined later
 * in the file alongside the server lifecycle handle). */
#define HMAC_BLOCK_SIZE  136
#define HMAC_DIGEST_SIZE 32
static void hmac_sha3_256(const uint8_t *key, size_t key_len,
                          const uint8_t *msg, size_t msg_len,
                          uint8_t out[HMAC_DIGEST_SIZE]);
static void hex_encode(const uint8_t *bin, size_t len, char *hex_out);
static int  ct_memcmp(const void *a, const void *b, size_t n);

/* Forward declarations for v0.8.23 metric counters (defined alongside
 * the server lifecycle struct). */
extern _Atomic uint64_t g_count_circuit;
extern _Atomic uint64_t g_count_shots;
extern _Atomic uint64_t g_count_health;
extern _Atomic uint64_t g_count_metrics;
/* Wire v1.2 QRNG verb: requests seen, bytes delivered, and draws that
 * failed closed (moonlab_qrng_bytes or the status query returned
 * non-zero, so the client got ERR and no bytes). */
extern _Atomic uint64_t g_count_qrng;
extern _Atomic uint64_t g_count_qrng_bytes;
extern _Atomic uint64_t g_count_qrng_failed;
extern _Atomic uint64_t g_count_rejected;
extern _Atomic uint64_t g_count_rate_limited;
extern _Atomic uint64_t g_count_tls_failed;
extern _Atomic uint64_t g_count_max_concurrent;
/* v1.0.3 multi-tenant counters.  admission_refused tracks the
 * subset of rejections that came from the overlay admission_hook
 * (quotas / tier gates / lockouts), distinct from auth / parser
 * rejections.  completion_hook_fires is the counter SREs watch
 * to confirm their billing pipeline is keeping up. */
extern _Atomic uint64_t g_count_admission_refused;
extern _Atomic uint64_t g_count_completion_hook_fires;

/* ------------------------------------------------------------------
 * Wire helpers.
 * ------------------------------------------------------------------ */

static int send_all(moonlab_io_t *io, const void *buf, size_t len)
{
    const char *p = (const char *)buf;
    while (len > 0) {
        int sent = io_send(io, p, len);
        if (sent < 0) return MOONLAB_CONTROL_IO_ERROR;
        if (sent == 0) return MOONLAB_CONTROL_IO_ERROR;
        p   += (size_t)sent;
        len -= (size_t)sent;
    }
    return MOONLAB_CONTROL_OK;
}

static int recv_all(moonlab_io_t *io, void *buf, size_t len)
{
    char *p = (char *)buf;
    while (len > 0) {
        int got = io_recv(io, p, len);
        if (got < 0) return MOONLAB_CONTROL_IO_ERROR;
        if (got == 0) return MOONLAB_CONTROL_PROTOCOL; /* short read */
        p   += (size_t)got;
        len -= (size_t)got;
    }
    return MOONLAB_CONTROL_OK;
}

/* Read up to `cap-1` bytes, stopping after a '\n' (which is included).
 * NUL-terminates.  Returns OK on success or an error code. */
static int recv_until_newline(moonlab_io_t *io, char *buf, size_t cap, size_t *out_len)
{
    if (cap < 2) return MOONLAB_CONTROL_BAD_ARG;
    size_t pos = 0;
    while (pos + 1 < cap) {
        char c;
        int got = io_recv(io, &c, 1);
        if (got < 0) return MOONLAB_CONTROL_IO_ERROR;
        if (got == 0) return MOONLAB_CONTROL_PROTOCOL;
        buf[pos++] = c;
        if (c == '\n') break;
    }
    buf[pos] = '\0';
    if (out_len) *out_len = pos;
    return MOONLAB_CONTROL_OK;
}

static int send_err(moonlab_io_t *io, int status, const char *msg)
{
    char hdr[128];
    int n = snprintf(hdr, sizeof(hdr), "ERR %d %s\n",
                     status, msg ? msg : "error");
    if (n < 0 || (size_t)n >= sizeof(hdr)) return MOONLAB_CONTROL_IO_ERROR;
    return send_all(io, hdr, (size_t)n);
}

/* Transport dispatch.  Plain TCP routes through recv()/send(); TLS
 * routes through SSL_read()/SSL_write() when MOONLAB_HAVE_TLS. */
static int io_send(moonlab_io_t *io, const void *buf, size_t len)
{
#ifdef MOONLAB_HAVE_TLS
    if (io->ssl) return io_send_tls((SSL *)io->ssl, buf, len);
#endif
    /* MSG_NOSIGNAL suppresses SIGPIPE on Linux when the peer has
     * closed the socket; on macOS the same effect is achieved via
     * SO_NOSIGPIPE in client_connect().  Without one of these, a
     * server hangup (cap reject, shutdown, TLS handshake fail)
     * kills the entire calling process. */
#ifdef MSG_NOSIGNAL
    const int send_flags = MSG_NOSIGNAL;
#else
    const int send_flags = 0;
#endif
    while (1) {
        ssize_t n = send(io->fd, buf, len, send_flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        return (int)n;
    }
}

static int io_recv(moonlab_io_t *io, void *buf, size_t len)
{
#ifdef MOONLAB_HAVE_TLS
    if (io->ssl) return io_recv_tls((SSL *)io->ssl, buf, len);
#endif
    while (1) {
        ssize_t n = recv(io->fd, buf, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        return (int)n;
    }
}

#ifdef MOONLAB_HAVE_TLS
static int io_send_tls(SSL *ssl, const void *buf, size_t len)
{
    int n = SSL_write(ssl, buf, (int)len);
    if (n <= 0) return -1;
    return n;
}
static int io_recv_tls(SSL *ssl, void *buf, size_t len)
{
    int n = SSL_read(ssl, buf, (int)len);
    if (n <= 0) {
        int err = SSL_get_error(ssl, n);
        if (err == SSL_ERROR_ZERO_RETURN) return 0; /* clean shutdown */
        return -1;
    }
    return n;
}
#endif

/* ------------------------------------------------------------------
 * Server: one request, one response.
 * ------------------------------------------------------------------ */

/* Maximum bytes the server accepts in a single CIRCUIT/SHOTS payload.
 * Tuned for the moonlab-circuit v1 format -- a 32-qubit dense gate list
 * (~30k gates) fits comfortably in 4 MB.  Larger payloads are likely
 * abusive; we ERR out before allocating. */
#define MOONLAB_CONTROL_MAX_BODY_BYTES (1L << 22)   /* 4 MB. */
#define MOONLAB_CONTROL_MAX_SHOTS      (1L << 20)   /* 1 M samples (8 MB). */

/* Resource-amplification DoS guard (fuzz finding oom_qubit_amplification).
 * The 4 MB body cap bounds the payload but NOT the declared qubit count: a
 * ~18-byte well-formed CIRCUIT frame can declare up to the deserialiser's
 * 32-qubit ceiling, driving a 2^n * 16 B state-vector allocation in execute
 * (2^30 = 16 GB, 2^32 = 64 GB) from one tiny request.  We reject any frame
 * whose declared qubit count exceeds this cap BEFORE executing it, so no huge
 * allocation is ever attempted.  Default 24 (2^24 * 16 B = 256 MB); operators
 * on large hosts may raise it via the MOONLAB_CONTROL_MAX_QUBITS env var
 * (clamped to a 30-qubit hard ceiling). */
#ifndef MOONLAB_CONTROL_MAX_QUBITS
#define MOONLAB_CONTROL_MAX_QUBITS 24
#endif
#define MOONLAB_CONTROL_MAX_QUBITS_CEIL 30

static int control_max_qubits(void)
{
    int cap = MOONLAB_CONTROL_MAX_QUBITS;
    const char *e = getenv("MOONLAB_CONTROL_MAX_QUBITS");
    if (e && *e) {
        int v = atoi(e);
        if (v > 0) cap = v;
    }
    if (cap > MOONLAB_CONTROL_MAX_QUBITS_CEIL) cap = MOONLAB_CONTROL_MAX_QUBITS_CEIL;
    if (cap < 1) cap = 1;
    return cap;
}

/* Parse exactly 16 hexadecimal digits.  Keeping the token fixed-width makes
 * the signed/authenticated verb line canonical and prevents permissive
 * strtoull/sscanf tails from being silently ignored. */
static int parse_seed_hex64(const char *text, uint64_t *out)
{
    if (!text || !out) return 0;
    uint64_t value = 0;
    for (size_t i = 0; i < 16; i++) {
        const unsigned char c = (unsigned char)text[i];
        unsigned digit;
        if (c >= '0' && c <= '9') digit = (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') digit = (unsigned)(c - 'a') + 10u;
        else if (c >= 'A' && c <= 'F') digit = (unsigned)(c - 'A') + 10u;
        else return 0;
        value = (value << 4) | (uint64_t)digit;
    }
    *out = value;
    return 1;
}

/* Parse the argument of `QRNG <nbytes>\n`: 1..9 decimal digits, no sign, no
 * leading zero, then exactly "\n" and end of line.  Like the seed token this
 * keeps the authenticated verb line canonical.  Range is checked by the
 * caller so an over-cap request gets BAD_ARG rather than PROTOCOL. */
static int parse_qrng_nbytes(const char *text, long *out)
{
    if (!text || !out) return 0;
    if (text[0] < '1' || text[0] > '9') return 0;
    long value = 0;
    size_t i = 0;
    while (text[i] >= '0' && text[i] <= '9') {
        if (i >= 9) return 0;
        value = value * 10 + (long)(text[i] - '0');
        i++;
    }
    if (text[i] != '\n' || text[i + 1] != '\0') return 0;
    *out = value;
    return 1;
}

/* Assign a non-zero seed before execution so the exact value can be logged
 * and returned to the client.  The counter disambiguates requests landing in
 * the same clock tick; the splitmix64 finalizer removes obvious structure.
 * This is a sampling seed, not a cryptographic key. */
static uint64_t control_assigned_seed(void)
{
    static _Atomic uint64_t sequence = 0;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    uint64_t x = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec;
    x ^= (uint64_t)(unsigned long)getpid() << 16;
    x ^= atomic_fetch_add_explicit(&sequence, 1, memory_order_relaxed)
         + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x ? x : 0x9e3779b97f4a7c15ULL;
}

static int handle_one_request(moonlab_io_t              *io,
                              const uint8_t             *secret,
                              size_t                     secret_len,
                              moonlab_admission_hook_fn  admission_hook,
                              void                      *admission_hook_ctx)
{
    const double t0 = log_enabled() ? monotonic_ms() : 0.0;
    const char  *log_verb       = "?";
    int          log_n_qubits   = -1;
    long         log_body_bytes = -1;
    long         log_shots      = 0;
    char         log_seed[17]    = "-";
    int          log_rc         = MOONLAB_CONTROL_OK;
    /* peer_cn suffix for the log line.  Pre-baked into a stack buffer
     * once so the macro doesn't need to know about TLS conditionally. */
    char         log_peer_buf[256];
    log_peer_buf[0] = '\0';
    const char  *log_peer_suffix = "";
#ifdef MOONLAB_HAVE_TLS
    if (io && io->peer_cn[0]) {
        if (log_format_json()) {
            snprintf(log_peer_buf, sizeof(log_peer_buf),
                     ",\"peer_cn\":\"%s\"", io->peer_cn);
        } else {
            snprintf(log_peer_buf, sizeof(log_peer_buf),
                     " peer_cn=\"%s\"", io->peer_cn);
        }
        log_peer_suffix = log_peer_buf;
    }
#endif
#ifdef MOONLAB_HAVE_TLS
#  define LOG_PEER_CN_TEXT     " peer_cn=\"%s\""
#  define LOG_PEER_CN_JSON     ",\"peer_cn\":\"%s\""
#  define LOG_PEER_CN_VAL      , io->peer_cn
#  define LOG_PEER_CN_EMIT(fmt) (io && io->peer_cn[0] ? fmt : "")
#else
#  define LOG_PEER_CN_TEXT     ""
#  define LOG_PEER_CN_JSON     ""
#  define LOG_PEER_CN_VAL
#  define LOG_PEER_CN_EMIT(fmt) ""
#endif

/* LOG_AND_RETURN: auto-bumps g_count_rejected for any non-OK rc.
 * Use for transport / parser / auth refusals.
 *
 * LOG_AND_RETURN_PRECOUNTED: skips the rejected bump because the
 * caller has ALREADY accounted for this refusal in a dedicated
 * counter (e.g.  g_count_admission_refused).  Prevents the same
 * refusal from being counted in BOTH counters, which would make
 * `rejected_total - admission_refused_total` meaningless. */
#define LOG_AND_RETURN_PRECOUNTED(rc_value) do {                      \
    log_rc = (rc_value);                                              \
    /* Skip g_count_rejected -- caller already bumped a dedicated     \
     * counter for this rc. */                                        \
    if (log_enabled()) {                                              \
        const double dt = monotonic_ms() - t0;                        \
        if (log_format_json()) {                                      \
            fprintf(stderr,                                           \
                "{\"event\":\"moonlab.control\",\"verb\":\"%s\","     \
                "\"n_qubits\":%d,\"body\":%ld,\"shots\":%ld,"         \
                "\"seed\":\"%s\","                                      \
                "\"wall_ms\":%.2f,\"rc\":%d%s}\n",                    \
                log_verb, log_n_qubits, log_body_bytes, log_shots,    \
                log_seed, dt, log_rc, log_peer_suffix);               \
        } else {                                                      \
            fprintf(stderr,                                           \
                "[moonlab.control] verb=%s n_qubits=%d body=%ld shots=%ld" \
                " seed=%s"                                           \
                " wall_ms=%.2f rc=%d%s\n",                            \
                log_verb, log_n_qubits, log_body_bytes, log_shots,    \
                log_seed, dt, log_rc, log_peer_suffix);               \
        }                                                             \
        fflush(stderr);                                               \
    }                                                                 \
    return log_rc;                                                    \
} while (0)

#define LOG_AND_RETURN(rc_value) do {                                 \
    log_rc = (rc_value);                                              \
    if (log_rc != MOONLAB_CONTROL_OK) {                               \
        atomic_fetch_add(&g_count_rejected, 1);                       \
    }                                                                 \
    if (log_enabled()) {                                              \
        const double dt = monotonic_ms() - t0;                        \
        if (log_format_json()) {                                      \
            fprintf(stderr,                                           \
                "{\"event\":\"moonlab.control\",\"verb\":\"%s\","     \
                "\"n_qubits\":%d,\"body\":%ld,\"shots\":%ld,"         \
                "\"seed\":\"%s\","                                      \
                "\"wall_ms\":%.2f,\"rc\":%d%s}\n",                    \
                log_verb, log_n_qubits, log_body_bytes, log_shots,    \
                log_seed, dt, log_rc, log_peer_suffix);               \
        } else {                                                      \
            fprintf(stderr,                                           \
                "[moonlab.control] verb=%s n_qubits=%d body=%ld shots=%ld" \
                " seed=%s"                                           \
                " wall_ms=%.2f rc=%d%s\n",                            \
                log_verb, log_n_qubits, log_body_bytes, log_shots,    \
                log_seed, dt, log_rc, log_peer_suffix);               \
        }                                                             \
        fflush(stderr);                                               \
    }                                                                 \
    return log_rc;                                                    \
} while (0)

    /* Optional auth prelude (v0.8.15):
     *   AUTH <64-hex-chars>\n
     * If the server has a secret configured, the AUTH line is
     * required and the token must be HMAC-SHA3-256(secret, verb_line).
     *
     * Tenant identity (v1.0.3):
     *   AUTH <tenant_id>:<64-hex-chars>\n
     * The HMAC is unchanged (single server secret keyed across the
     * verb line); the tenant_id is plumbed through to the scheduler
     * via the per-request thread-local context.  Private overlays
     * use it to attribute jobs to billing accounts.  Backward
     * compatible: legacy clients that send the bare token form get
     * a NULL tenant_id and dispatch as before.
     */
    char client_token_hex[128];
    char client_tenant_id[64] = {0};
    int  saw_auth = 0;
    char first[96];
    size_t first_len = 0;
    int rc = recv_until_newline(io, first, sizeof(first), &first_len);
    if (rc != MOONLAB_CONTROL_OK) LOG_AND_RETURN(rc);

    /* Health probe (v0.8.21).  Short-circuit before AUTH /
     * CIRCUIT parsing -- load-balancer probes are unauthenticated. */
    if (strncmp(first, "HEALTH", 6) == 0 &&
        (first_len == 6 || first[6] == '\n')) {
        log_verb = "HEALTH";
        atomic_fetch_add(&g_count_health, 1);
        const char *resp = "OK alive\n";
        (void)send_all(io, resp, strlen(resp));
        LOG_AND_RETURN(MOONLAB_CONTROL_OK);
    }

    /* Metrics scrape (v0.8.23).  Same unauth justification as HEALTH:
     * monitoring scrapers shouldn't need credentials.  Emits a
     * Prometheus text-format exposition based on the process-wide
     * atomic counters. */
    if (strncmp(first, "METRICS", 7) == 0 &&
        (first_len == 7 || first[7] == '\n')) {
        log_verb = "METRICS";
        atomic_fetch_add(&g_count_metrics, 1);

        char body[4096];
        int n = snprintf(body, sizeof(body),
            "# HELP moonlab_control_requests_total Total control-plane requests by verb.\n"
            "# TYPE moonlab_control_requests_total counter\n"
            "moonlab_control_requests_total{verb=\"CIRCUIT\"} %llu\n"
            "moonlab_control_requests_total{verb=\"SHOTS\"} %llu\n"
            "moonlab_control_requests_total{verb=\"HEALTH\"} %llu\n"
            "moonlab_control_requests_total{verb=\"METRICS\"} %llu\n"
            "moonlab_control_requests_total{verb=\"QRNG\"} %llu\n"
            "# HELP moonlab_control_qrng_bytes_total Conditioned QRNG bytes delivered by the QRNG verb.\n"
            "# TYPE moonlab_control_qrng_bytes_total counter\n"
            "moonlab_control_qrng_bytes_total %llu\n"
            "# HELP moonlab_control_qrng_failed_total QRNG requests that failed closed (draw or status error; no bytes sent).\n"
            "# TYPE moonlab_control_qrng_failed_total counter\n"
            "moonlab_control_qrng_failed_total %llu\n"
            "# HELP moonlab_control_rejected_total Requests rejected by the server (bad input, auth, execute failure).\n"
            "# TYPE moonlab_control_rejected_total counter\n"
            "moonlab_control_rejected_total %llu\n"
            "# HELP moonlab_control_rate_limited_total Requests refused at the accept-loop by the per-IP token bucket.\n"
            "# TYPE moonlab_control_rate_limited_total counter\n"
            "moonlab_control_rate_limited_total %llu\n"
            "# HELP moonlab_control_tls_handshake_failed_total TLS handshakes that failed in SSL_accept (bad cert, protocol mismatch, etc).\n"
            "# TYPE moonlab_control_tls_handshake_failed_total counter\n"
            "moonlab_control_tls_handshake_failed_total %llu\n"
            "# HELP moonlab_control_max_concurrent_rejected_total Connections refused by the bounded thread-pool ceiling.\n"
            "# TYPE moonlab_control_max_concurrent_rejected_total counter\n"
            "moonlab_control_max_concurrent_rejected_total %llu\n"
            "# HELP moonlab_control_admission_refused_total Requests refused by the v1.0.3 admission hook (over-quota, tier-blocked, lockout).\n"
            "# TYPE moonlab_control_admission_refused_total counter\n"
            "moonlab_control_admission_refused_total %llu\n"
            "# HELP moonlab_control_completion_hook_fires_total Successful runs whose completion hook executed -- watch this counter alongside CIRCUIT/SHOTS to confirm the billing pipeline keeps up.\n"
            "# TYPE moonlab_control_completion_hook_fires_total counter\n"
            "moonlab_control_completion_hook_fires_total %llu\n",
            (unsigned long long)atomic_load(&g_count_circuit),
            (unsigned long long)atomic_load(&g_count_shots),
            (unsigned long long)atomic_load(&g_count_health),
            (unsigned long long)atomic_load(&g_count_metrics),
            (unsigned long long)atomic_load(&g_count_qrng),
            (unsigned long long)atomic_load(&g_count_qrng_bytes),
            (unsigned long long)atomic_load(&g_count_qrng_failed),
            (unsigned long long)atomic_load(&g_count_rejected),
            (unsigned long long)atomic_load(&g_count_rate_limited),
            (unsigned long long)atomic_load(&g_count_tls_failed),
            (unsigned long long)atomic_load(&g_count_max_concurrent),
            (unsigned long long)atomic_load(&g_count_admission_refused),
            (unsigned long long)atomic_load(&g_count_completion_hook_fires));
        if (n < 0 || (size_t)n >= sizeof(body)) {
            LOG_AND_RETURN(MOONLAB_CONTROL_IO_ERROR);
        }
        char hdr[64];
        int hn = snprintf(hdr, sizeof(hdr), "METRICS %d\n", n);
        if (hn < 0 || (size_t)hn >= sizeof(hdr)) {
            LOG_AND_RETURN(MOONLAB_CONTROL_IO_ERROR);
        }
        int rc2 = send_all(io, hdr, (size_t)hn);
        if (rc2 == MOONLAB_CONTROL_OK) {
            rc2 = send_all(io, body, (size_t)n);
        }
        LOG_AND_RETURN(rc2);
    }

    if (strncmp(first, "AUTH ", 5) == 0) {
        /* Pull the token.  Two accepted forms:
         *
         *   AUTH <64-hex>           legacy, no tenant
         *   AUTH <tenant>:<64-hex>  v1.0.3+; tenant_id <= 63 chars,
         *                          [A-Za-z0-9_.-], no embedded colons,
         *                          captured for scheduler dispatch.
         *
         * In either form, the HMAC token is the last 64 hex chars
         * before the newline.  Walk first[5..first_len) to extract.
         */
        const char *auth_payload     = first + 5;
        size_t      auth_payload_len = (first_len > 5) ? first_len - 5 : 0;
        /* Strip a trailing newline if present.  The recv layer keeps
         * the '\n' as part of first; first_len typically includes it. */
        if (auth_payload_len > 0 && auth_payload[auth_payload_len - 1] == '\n') {
            auth_payload_len--;
        }
        /* Look for a colon: 'tenant:hextoken'.  At most one colon
         * permitted; anything else is malformed. */
        const char *colon = NULL;
        for (size_t i = 0; i < auth_payload_len; i++) {
            if (auth_payload[i] == ':') { colon = &auth_payload[i]; break; }
        }
        if (colon != NULL) {
            const size_t tid_len = (size_t)(colon - auth_payload);
            const size_t tok_len = auth_payload_len - tid_len - 1;
            if (tid_len == 0 || tid_len >= sizeof(client_tenant_id) ||
                tok_len != 64) {
                send_err(io, MOONLAB_CONTROL_PROTOCOL, "bad AUTH form");
                LOG_AND_RETURN(MOONLAB_CONTROL_PROTOCOL);
            }
            /* Validate tenant_id character set: [A-Za-z0-9_.-].
             * Reject anything else so the tenant cannot inject
             * separators / shell metachars into downstream sinks. */
            for (size_t i = 0; i < tid_len; i++) {
                const char c = auth_payload[i];
                const int ok =
                    (c >= 'A' && c <= 'Z') ||
                    (c >= 'a' && c <= 'z') ||
                    (c >= '0' && c <= '9') ||
                    c == '_' || c == '.' || c == '-';
                if (!ok) {
                    send_err(io, MOONLAB_CONTROL_PROTOCOL, "bad tenant_id");
                    LOG_AND_RETURN(MOONLAB_CONTROL_PROTOCOL);
                }
            }
            memcpy(client_tenant_id, auth_payload, tid_len);
            client_tenant_id[tid_len] = '\0';
            memcpy(client_token_hex, colon + 1, 64);
            client_token_hex[64] = '\0';
        } else {
            /* Legacy bare-token form. */
            if (auth_payload_len != 64) {
                send_err(io, MOONLAB_CONTROL_PROTOCOL, "short AUTH");
                LOG_AND_RETURN(MOONLAB_CONTROL_PROTOCOL);
            }
            memcpy(client_token_hex, auth_payload, 64);
            client_token_hex[64] = '\0';
        }
        saw_auth = 1;
    }

    /* Verb line.  When AUTH preceded, this is the second physical line.
     * When no AUTH, it's the first line we already received. */
    char hdr[96];
    size_t hdr_len = first_len;
    if (saw_auth) {
        rc = recv_until_newline(io, hdr, sizeof(hdr), &hdr_len);
        if (rc != MOONLAB_CONTROL_OK) LOG_AND_RETURN(rc);
    } else {
        memcpy(hdr, first, first_len);
        hdr[first_len] = '\0';
    }

    /* If the server requires auth, validate the token against the
     * verb line.  HMAC keyed on `secret`, message = the verb line
     * (`hdr`, including its trailing newline). */
    if (secret_len > 0) {
        if (!saw_auth) {
            send_err(io, MOONLAB_CONTROL_REJECTED, "missing AUTH");
            LOG_AND_RETURN(MOONLAB_CONTROL_REJECTED);
        }
        uint8_t expected[HMAC_DIGEST_SIZE];
        hmac_sha3_256(secret, secret_len,
                      (const uint8_t *)hdr, hdr_len, expected);
        char expected_hex[2 * HMAC_DIGEST_SIZE + 1];
        hex_encode(expected, HMAC_DIGEST_SIZE, expected_hex);
        if (ct_memcmp(expected_hex, client_token_hex, 64) != 0) {
            send_err(io, MOONLAB_CONTROL_REJECTED, "bad token");
            LOG_AND_RETURN(MOONLAB_CONTROL_REJECTED);
        }
    } else if (saw_auth) {
        /* Server doesn't require auth but client sent one.  Accept
         * gracefully -- this lets a client probe authenticated paths
         * before the server is configured with a secret. */
    }

    /* Conditioned QRNG draw (wire v1.2).  `QRNG <nbytes>\n`, no body.
     * Authenticated exactly like CIRCUIT/SHOTS (the check above has
     * already run).  Fails closed: any error from the release QRNG path
     * yields ERR and zero output bytes -- there is no fallback source. */
    if (strncmp(hdr, "QRNG ", 5) == 0) {
        log_verb = "QRNG";
        atomic_fetch_add(&g_count_qrng, 1);
        long nbytes = 0;
        if (!parse_qrng_nbytes(hdr + 5, &nbytes)) {
            send_err(io, MOONLAB_CONTROL_PROTOCOL, "expected QRNG <nbytes>");
            LOG_AND_RETURN(MOONLAB_CONTROL_PROTOCOL);
        }
        log_body_bytes = nbytes;
        if (nbytes < 1 || nbytes > MOONLAB_CONTROL_MAX_QRNG_BYTES) {
            send_err(io, MOONLAB_CONTROL_BAD_ARG, "qrng bytes out of range");
            LOG_AND_RETURN(MOONLAB_CONTROL_BAD_ARG);
        }
        if (admission_hook) {
            const char *tid =
                (client_tenant_id[0] != '\0') ? client_tenant_id : NULL;
            const int amrc = admission_hook(tid, log_verb, /*num_qubits=*/-1,
                                            (int)nbytes, admission_hook_ctx);
            if (amrc != 0) {
                atomic_fetch_add(&g_count_admission_refused, 1);
                const char *msg =
                    (amrc == MOONLAB_CONTROL_RATE_LIMITED) ? "tenant rate-limited"
                    : (amrc == MOONLAB_CONTROL_REJECTED)   ? "tenant rejected"
                                                           : "admission refused";
                send_err(io, amrc, msg);
                LOG_AND_RETURN_PRECOUNTED(amrc);
            }
        }

        uint8_t qbuf[MOONLAB_CONTROL_MAX_QRNG_BYTES];
        moonlab_qrng_status_t qst;
        memset(&qst, 0, sizeof(qst));
        qst.struct_size = (uint32_t)sizeof(qst);
        int qrc = moonlab_qrng_bytes(qbuf, (size_t)nbytes);
        if (qrc == 0) qrc = moonlab_qrng_get_status(&qst);
        if (qrc != 0) {
            /* Fail closed: never send partial or fallback bytes. */
            volatile uint8_t *vp = qbuf;
            for (long i = 0; i < nbytes; i++) vp[i] = 0;
            atomic_fetch_add(&g_count_qrng_failed, 1);
            send_err(io, MOONLAB_CONTROL_REJECTED, "qrng unavailable");
            LOG_AND_RETURN(MOONLAB_CONTROL_REJECTED);
        }
        char qhdr[320];
        int qn = snprintf(qhdr, sizeof(qhdr),
                          "QRNG %ld caps=%016llx requests=%llu"
                          " bell_passed=%llu bell_performed=%llu"
                          " min_chsh=%.6f avg_chsh=%.6f\n",
                          nbytes,
                          (unsigned long long)qst.capabilities,
                          (unsigned long long)qst.conditioned_requests,
                          (unsigned long long)qst.bell_tests_passed,
                          (unsigned long long)qst.bell_tests_performed,
                          qst.minimum_chsh, qst.average_chsh);
        if (qn < 0 || (size_t)qn >= sizeof(qhdr)) {
            volatile uint8_t *vp = qbuf;
            for (long i = 0; i < nbytes; i++) vp[i] = 0;
            atomic_fetch_add(&g_count_qrng_failed, 1);
            send_err(io, MOONLAB_CONTROL_REJECTED, "qrng unavailable");
            LOG_AND_RETURN(MOONLAB_CONTROL_REJECTED);
        }
        rc = send_all(io, qhdr, (size_t)qn);
        if (rc == MOONLAB_CONTROL_OK) {
            rc = send_all(io, qbuf, (size_t)nbytes);
        }
        {
            volatile uint8_t *vp = qbuf;
            for (long i = 0; i < nbytes; i++) vp[i] = 0;
        }
        if (rc == MOONLAB_CONTROL_OK) {
            atomic_fetch_add(&g_count_qrng_bytes, (uint64_t)nbytes);
        }
        LOG_AND_RETURN(rc);
    }


    int  mode_shots = 0;
    long num_shots  = 0;
    long body_bytes = -1;
    uint64_t requested_seed = 0;
    int      has_requested_seed = 0;

    if (strncmp(hdr, "CIRCUIT ", 8) == 0) {
        log_verb = "CIRCUIT";
        atomic_fetch_add(&g_count_circuit, 1);
        if (sscanf(hdr + 8, "%ld", &body_bytes) != 1) {
            send_err(io, MOONLAB_CONTROL_PROTOCOL,
                     "expected CIRCUIT <N>");
            LOG_AND_RETURN(MOONLAB_CONTROL_PROTOCOL);
        }
    } else if (strncmp(hdr, "SHOTS ", 6) == 0) {
        log_verb = "SHOTS";
        atomic_fetch_add(&g_count_shots, 1);
        int parsed = 0;
        if (sscanf(hdr + 6, "%ld %ld%n", &num_shots, &body_bytes,
                   &parsed) != 2) {
            send_err(io, MOONLAB_CONTROL_PROTOCOL,
                     "expected SHOTS <shots> <bytes> [seed=<hex64>]");
            LOG_AND_RETURN(MOONLAB_CONTROL_PROTOCOL);
        }
        const char *tail = hdr + 6 + parsed;
        if (strcmp(tail, "\n") == 0) {
            /* Legacy clock-seeded form. */
        } else if (strncmp(tail, " seed=", 6) == 0 &&
                   strlen(tail + 6) == 17 && tail[22] == '\n' &&
                   parse_seed_hex64(tail + 6, &requested_seed)) {
            if (requested_seed == 0) {
                send_err(io, MOONLAB_CONTROL_BAD_ARG,
                         "explicit seed must be nonzero");
                LOG_AND_RETURN(MOONLAB_CONTROL_BAD_ARG);
            }
            has_requested_seed = 1;
        } else {
            send_err(io, MOONLAB_CONTROL_PROTOCOL,
                     "expected SHOTS <shots> <bytes> [seed=<hex64>]");
            LOG_AND_RETURN(MOONLAB_CONTROL_PROTOCOL);
        }
        if (num_shots <= 0 || num_shots > MOONLAB_CONTROL_MAX_SHOTS) {
            send_err(io, MOONLAB_CONTROL_BAD_ARG,
                     "shots out of range");
            LOG_AND_RETURN(MOONLAB_CONTROL_BAD_ARG);
        }
        mode_shots = 1;
        log_shots  = num_shots;
    } else {
        send_err(io, MOONLAB_CONTROL_PROTOCOL,
                 "unknown verb");
        LOG_AND_RETURN(MOONLAB_CONTROL_PROTOCOL);
    }

    log_body_bytes = body_bytes;

    if (body_bytes <= 0 || body_bytes > MOONLAB_CONTROL_MAX_BODY_BYTES) {
        send_err(io, MOONLAB_CONTROL_BAD_ARG,
                 "body bytes out of range");
        LOG_AND_RETURN(MOONLAB_CONTROL_BAD_ARG);
    }

    /* Admission hook (v1.0.3): pre-dispatch refusal for per-tenant
     * quotas / rate limits / tier gating.  num_qubits is not known
     * yet (it comes from the circuit body); we pass -1 in that slot
     * so the hook knows it has not been parsed.  Overlays that need
     * num_qubits enforcement should pre-bound it via a circuit-size
     * cap on body_bytes, or accept that the qubit count is checked
     * post-deserialise inside execute. */
    if (admission_hook) {
        const char *tid =
            (client_tenant_id[0] != '\0') ? client_tenant_id : NULL;
        const int amrc = admission_hook(
            tid, log_verb, /*num_qubits=*/-1,
            mode_shots ? (int)num_shots : 0,
            admission_hook_ctx);
        if (amrc != 0) {
            atomic_fetch_add(&g_count_admission_refused, 1);
            const char *msg =
                (amrc == MOONLAB_CONTROL_RATE_LIMITED) ? "tenant rate-limited"
                : (amrc == MOONLAB_CONTROL_REJECTED)   ? "tenant rejected"
                                                       : "admission refused";
            send_err(io, amrc, msg);
            /* admission_refused already bumped; suppress the
             * automatic g_count_rejected bump in LOG_AND_RETURN so
             * the two counters partition the refusal space. */
            LOG_AND_RETURN_PRECOUNTED(amrc);
        }
    }

    char *body = (char *)malloc((size_t)body_bytes + 1);
    if (!body) {
        send_err(io, MOONLAB_CONTROL_OOM, "body alloc");
        LOG_AND_RETURN(MOONLAB_CONTROL_OOM);
    }
    rc = recv_all(io, body, (size_t)body_bytes);
    if (rc != MOONLAB_CONTROL_OK) {
        free(body);
        LOG_AND_RETURN(rc);
    }
    body[body_bytes] = '\0';

    int status = 0;
    moonlab_qgtl_circuit_t *c =
        moonlab_qgtl_circuit_deserialize(body, (size_t)body_bytes, &status);
    free(body);
    if (!c) {
        send_err(io, MOONLAB_CONTROL_REJECTED, "deserialize");
        LOG_AND_RETURN(MOONLAB_CONTROL_REJECTED);
    }
    log_n_qubits = moonlab_qgtl_circuit_num_qubits(c);

    /* Resource-amplification guard: reject an over-sized qubit count BEFORE
     * execute allocates a 2^n state vector.  A tiny frame declaring 30 qubits
     * would otherwise drive a 16 GB allocation (fuzz finding
     * oom_qubit_amplification). */
    if (log_n_qubits > control_max_qubits()) {
        moonlab_qgtl_circuit_free(c);
        send_err(io, MOONLAB_CONTROL_BAD_ARG,
                 "qubit count exceeds server cap");
        LOG_AND_RETURN(MOONLAB_CONTROL_BAD_ARG);
    }

    moonlab_qgtl_exec_options_t opts;
    memset(&opts, 0, sizeof(opts));
    if (mode_shots) {
        opts.num_shots = (int)num_shots;
        opts.rng_seed  = has_requested_seed
            ? requested_seed : control_assigned_seed();
        snprintf(log_seed, sizeof(log_seed), "%016llx",
                 (unsigned long long)opts.rng_seed);
    } else {
        opts.return_probabilities = 1;
    }

    moonlab_qgtl_results_t res;
    memset(&res, 0, sizeof(res));

    /* Plumb tenant identity into the scheduler thread-local so
     * registered completion hooks (billing, audit) can attribute
     * this run.  client_tenant_id is empty for legacy bare-token
     * auth or unauthenticated requests; pass NULL in that case so
     * downstream hooks see the same "no tenant" signal regardless. */
    const char *tenant_to_set =
        (client_tenant_id[0] != '\0') ? client_tenant_id : NULL;
    moonlab_scheduler_set_request_context(tenant_to_set, NULL);
    int er = moonlab_qgtl_execute(c, &opts, &res);
    moonlab_qgtl_circuit_free(c);

    if (er != 0) {
        moonlab_qgtl_results_free(&res);
        moonlab_scheduler_set_request_context(NULL, NULL);
        send_err(io, MOONLAB_CONTROL_REJECTED, "execute");
        LOG_AND_RETURN(MOONLAB_CONTROL_REJECTED);
    }

    /* Fire the scheduler completion hook so a registered billing /
     * audit overlay can attribute this run to the current tenant.
     * qgtl_execute bypasses scheduler_run, so its own hook fire
     * never happens; we synthesize a moonlab_job_results_t with the
     * fields the hook actually reads (num_qubits, total_shots) and
     * invoke explicitly.  The hook reads tenant_id via the
     * thread-local set above. */
    {
        moonlab_job_results_t hook_res = {0};
        hook_res.num_qubits  = (int)res.num_qubits;
        hook_res.total_shots = mode_shots ? (int)res.num_shots : 0;
        moonlab_scheduler_fire_completion_hook(NULL, &hook_res, "control_plane");
    }
    moonlab_scheduler_set_request_context(NULL, NULL);

    if (mode_shots) {
        if (!res.outcomes) {
            moonlab_qgtl_results_free(&res);
            send_err(io, MOONLAB_CONTROL_REJECTED, "no outcomes");
            LOG_AND_RETURN(MOONLAB_CONTROL_REJECTED);
        }
        char ok_hdr[96];
        int hn = snprintf(ok_hdr, sizeof(ok_hdr),
                          "SAMPLES %d seed=%016llx\n", res.num_shots,
                          (unsigned long long)opts.rng_seed);
        if (hn < 0 || (size_t)hn >= sizeof(ok_hdr)) {
            moonlab_qgtl_results_free(&res);
            LOG_AND_RETURN(MOONLAB_CONTROL_IO_ERROR);
        }
        rc = send_all(io, ok_hdr, (size_t)hn);
        if (rc == MOONLAB_CONTROL_OK) {
            rc = send_all(io, res.outcomes,
                          (size_t)res.num_shots * sizeof(uint64_t));
        }
        moonlab_qgtl_results_free(&res);
        LOG_AND_RETURN(rc);
    } else {
        if (!res.probabilities) {
            moonlab_qgtl_results_free(&res);
            send_err(io, MOONLAB_CONTROL_REJECTED, "no probabilities");
            LOG_AND_RETURN(MOONLAB_CONTROL_REJECTED);
        }
        const size_t dim = (size_t)1 << res.num_qubits;
        char ok_hdr[64];
        int hn = snprintf(ok_hdr, sizeof(ok_hdr), "OK %zu\n", dim);
        if (hn < 0 || (size_t)hn >= sizeof(ok_hdr)) {
            moonlab_qgtl_results_free(&res);
            LOG_AND_RETURN(MOONLAB_CONTROL_IO_ERROR);
        }
        rc = send_all(io, ok_hdr, (size_t)hn);
        if (rc == MOONLAB_CONTROL_OK) {
            rc = send_all(io, res.probabilities, dim * sizeof(double));
        }
        moonlab_qgtl_results_free(&res);
        LOG_AND_RETURN(rc);
    }
#undef LOG_AND_RETURN
}

/* Per-connection worker thread context: owns the client fd + optional
 * TLS handle. */
typedef struct {
    int            client_fd;
#ifdef MOONLAB_HAVE_TLS
    void          *ssl_ctx;  /* SSL_CTX*, owned by the server (shared). */
#endif
    uint8_t        secret[256];
    size_t         secret_len;
    int            request_timeout_secs;
    /* Pointer back to the server's active-workers counter so the worker
     * thread can decrement on exit, holding the concurrency cap.  NULL
     * when no cap is configured (max_concurrent == 0). */
    _Atomic int   *active_counter;
    /* Points at the `done` flag of this worker's registry slot (since
     * v1.1.0).  The worker sets it to 1 as its very last action so the
     * acceptor loop can reap (join) the slot.  NULL is never passed by
     * the acceptor but is guarded anyway. */
    _Atomic int   *done_flag;
    /* Admission hook (since v1.0.3); NULL when no hook is installed.
     * Copied from the server struct into each worker_ctx so the
     * handler thread can dispatch into it without touching the
     * server struct (which may be mutated by a concurrent
     * set_admission_hook from a different thread). */
    moonlab_admission_hook_fn admission_hook;
    void                     *admission_hook_ctx;
} worker_ctx_t;

#define RL_KEY_BYTES 16  /* IPv6-canonical 16-byte rate-limit key. */

static int handle_one_request(moonlab_io_t              *io,
                              const uint8_t             *secret,
                              size_t                     secret_len,
                              moonlab_admission_hook_fn  admission_hook,
                              void                      *admission_hook_ctx);
static int rl_take_token(moonlab_control_server_t *s,
                         const uint8_t key[RL_KEY_BYTES]);
static int rl_extract_key(const struct sockaddr_storage *peer,
                          uint8_t out[RL_KEY_BYTES]);
#ifdef MOONLAB_HAVE_TLS
static int tls_peer_cn(SSL *ssl, char *out, size_t cap);
#endif

#ifdef MOONLAB_HAVE_TLS
/* Defined just below.  Wraps an accepted client fd in TLS using the
 * server's SSL_CTX; returns a new SSL* on success or NULL on
 * handshake failure (caller closes the fd). */
static SSL *tls_accept_fd(SSL_CTX *ctx, int fd);
#endif

static void *worker_thread(void *arg)
{
    worker_ctx_t *ctx = (worker_ctx_t *)arg;
    int     fd   = ctx->client_fd;
    uint8_t sec[256];
    size_t  slen = ctx->secret_len;
    memcpy(sec, ctx->secret, slen);
    /* Capture the active-counter pointer before we free the heap ctx. */
    _Atomic int *ctx_active_counter = ctx->active_counter;
    /* Same for the registry slot's completion flag -- ctx is freed
     * before we return, so we must not dereference it at exit. */
    _Atomic int *ctx_done_flag = ctx->done_flag;
    /* Capture the admission hook + ctx the same way -- the heap
     * ctx is freed before handle_one_request runs, so we must not
     * dereference it inside the call. */
    moonlab_admission_hook_fn ctx_admission_hook     = ctx->admission_hook;
    void                     *ctx_admission_hook_ctx = ctx->admission_hook_ctx;

    /* Apply per-request socket timeout if configured (v0.8.26).  We set
     * SO_RCVTIMEO / SO_SNDTIMEO on the accepted fd so any recv()/send()
     * inside handle_one_request fails with EAGAIN once the timeout
     * elapses -- the helpers map that to IO_ERROR and the connection
     * is dropped cleanly.  Set BEFORE the optional TLS handshake so
     * SSL_accept itself can't hang on a misbehaving peer. */
    if (ctx->request_timeout_secs > 0) {
        struct timeval tv;
        tv.tv_sec  = ctx->request_timeout_secs;
        tv.tv_usec = 0;
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }

    moonlab_io_t io;
    io.fd = fd;
#ifdef MOONLAB_HAVE_TLS
    io.ssl = NULL;
    io.peer_cn[0] = '\0';
    if (ctx->ssl_ctx) {
        io.ssl = tls_accept_fd((SSL_CTX *)ctx->ssl_ctx, fd);
        if (!io.ssl) {
            atomic_fetch_add(&g_count_tls_failed, 1);
            memset(sec, 0, sizeof(sec));
            memset(ctx->secret, 0, sizeof(ctx->secret));
            if (ctx_active_counter) atomic_fetch_sub(ctx_active_counter, 1);
            free(ctx);
            close(fd);
            /* Signal the acceptor this slot is reapable (set last). */
            if (ctx_done_flag) atomic_store(ctx_done_flag, 1);
            return NULL;
        }
        /* mTLS audit (since v0.9.0): if the peer presented a cert,
         * stash the CN on the io struct so the log line includes it. */
        (void)tls_peer_cn((SSL *)io.ssl, io.peer_cn, sizeof(io.peer_cn));
    }
#endif
    memset(ctx->secret, 0, sizeof(ctx->secret));
    free(ctx);

    (void)handle_one_request(&io, slen > 0 ? sec : NULL, slen,
                             ctx_admission_hook,
                             ctx_admission_hook_ctx);

#ifdef MOONLAB_HAVE_TLS
    if (io.ssl) {
        SSL_shutdown((SSL *)io.ssl);
        SSL_free((SSL *)io.ssl);
    }
#endif
    memset(sec, 0, sizeof(sec));
    close(fd);
    /* Decrement the in-flight counter, balancing the increment that
     * the accept loop performed before pthread_create.  Done last so
     * the slot only frees up after the fd is actually closed. */
    if (ctx_active_counter) atomic_fetch_sub(ctx_active_counter, 1);
    /* Mark this registry slot reapable as the very last action, after
     * every resource (fd, ctx, concurrency reservation) is released,
     * so the acceptor never joins us before cleanup completes. */
    if (ctx_done_flag) atomic_store(ctx_done_flag, 1);
    return NULL;
}

/* ------------------------------------------------------------------
 * Server lifecycle handle (since v0.8.13).
 *
 * A self-pipe wakes any blocked accept() when shutdown is signalled.
 * The select() call multiplexes the listen socket and the read end of
 * the pipe; whichever fires first determines whether we accept or
 * exit the loop.  pthreads servicing in-flight requests are joined
 * before close() returns.
 * ------------------------------------------------------------------ */

/* HMAC-SHA3-256 (rate 136 bytes for SHA3-256). */
static void hmac_sha3_256(const uint8_t *key, size_t key_len,
                          const uint8_t *msg, size_t msg_len,
                          uint8_t out[HMAC_DIGEST_SIZE])
{
    uint8_t k_pad[HMAC_BLOCK_SIZE];
    if (key_len > HMAC_BLOCK_SIZE) {
        sha3_256(key, key_len, k_pad);
        memset(k_pad + HMAC_DIGEST_SIZE, 0, HMAC_BLOCK_SIZE - HMAC_DIGEST_SIZE);
    } else {
        memcpy(k_pad, key, key_len);
        memset(k_pad + key_len, 0, HMAC_BLOCK_SIZE - key_len);
    }

    uint8_t ipad[HMAC_BLOCK_SIZE], opad[HMAC_BLOCK_SIZE];
    for (size_t i = 0; i < HMAC_BLOCK_SIZE; i++) {
        ipad[i] = k_pad[i] ^ 0x36;
        opad[i] = k_pad[i] ^ 0x5C;
    }

    sha3_ctx_t inner;
    sha3_256_init(&inner);
    sha3_update(&inner, ipad, HMAC_BLOCK_SIZE);
    sha3_update(&inner, msg, msg_len);
    uint8_t inner_digest[HMAC_DIGEST_SIZE];
    sha3_final(&inner, inner_digest);

    sha3_ctx_t outer;
    sha3_256_init(&outer);
    sha3_update(&outer, opad, HMAC_BLOCK_SIZE);
    sha3_update(&outer, inner_digest, HMAC_DIGEST_SIZE);
    sha3_final(&outer, out);
}

static void hex_encode(const uint8_t *bin, size_t len, char *hex_out)
{
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        hex_out[2 * i]     = digits[(bin[i] >> 4) & 0xF];
        hex_out[2 * i + 1] = digits[ bin[i]       & 0xF];
    }
    hex_out[2 * len] = '\0';
}

/* Constant-time comparison.  Returns 0 if equal, nonzero otherwise. */
static int ct_memcmp(const void *a, const void *b, size_t n)
{
    const uint8_t *aa = (const uint8_t *)a;
    const uint8_t *bb = (const uint8_t *)b;
    uint8_t diff = 0;
    for (size_t i = 0; i < n; i++) diff |= aa[i] ^ bb[i];
    return diff;
}

/* Token bucket for per-IP rate limiting (since v0.8.21).  Indexed by
 * source address.  Since v0.10.0 the key is 16 bytes, holding either
 * an IPv6 address verbatim or an IPv4 address mapped into the
 * ::ffff:0:0/96 prefix (RFC 4291 IPv4-mapped IPv6).  ``occupied = 0``
 * marks empty slots; on collision we evict the existing entry.
 * Protected by a pthread_mutex when accessed by accept-loop + worker
 * threads. */
#define RL_TABLE_SIZE 256
typedef struct {
    uint8_t        key[RL_KEY_BYTES];
    int            occupied;      /* 0 = empty slot */
    double         tokens;
    double         last_refill_ms;
} rl_bucket_t;

/* Process-wide atomic metric counters (since v0.8.23).  Indexed by
 * verb; rejected / rate-limited are aggregate.  Atomic so worker
 * threads can increment without contending on the rate-limit mutex.
 * One shared instance: even with multiple `moonlab_control_server_t`
 * handles in-process, all requests roll up to the same counters --
 * matches Prometheus' "per-process" exposition model. */
_Atomic uint64_t g_count_circuit             = 0;
_Atomic uint64_t g_count_shots               = 0;
_Atomic uint64_t g_count_health              = 0;
_Atomic uint64_t g_count_metrics             = 0;
_Atomic uint64_t g_count_qrng                = 0;
_Atomic uint64_t g_count_qrng_bytes          = 0;
_Atomic uint64_t g_count_qrng_failed         = 0;
_Atomic uint64_t g_count_rejected            = 0;
_Atomic uint64_t g_count_rate_limited        = 0;
_Atomic uint64_t g_count_tls_failed          = 0;
_Atomic uint64_t g_count_max_concurrent      = 0;
_Atomic uint64_t g_count_admission_refused   = 0;

struct moonlab_control_server {
    int     srv_fd;
    int     wake_pipe[2];   /* [0] = read end, [1] = write end. */
    uint8_t secret[256];
    size_t  secret_len;
#ifdef MOONLAB_HAVE_TLS
    SSL_CTX *ssl_ctx;
#endif
    /* Rate limit (since v0.8.21).  rate_rps == 0 disables.  Atomic
     * because the accept loop reads it lock-free on the fast path
     * (rl_take_token) while set_rate_limit writes it under rl_lock. */
    _Atomic int     rate_rps;
    int             burst;
    pthread_mutex_t rl_lock;
    rl_bucket_t     rl_table[RL_TABLE_SIZE];
    /* Guards the live-reconfigurable server config below (since v1.2):
     * request_timeout_secs, max_concurrent, admission_hook{,_ctx}.  The
     * accept loop snapshots these under cfg_lock so a setter running on
     * another thread cannot tear the hook/ctx pair or race the int reads
     * -- the setters are documented thread-safe. */
    pthread_mutex_t cfg_lock;
    /* Per-request socket timeout in seconds (since v0.8.26).
     * 0 = no timeout (legacy default). */
    int             request_timeout_secs;
    /* Concurrent in-flight cap (since v0.9.0).  0 = no cap. */
    int             max_concurrent;
    _Atomic int     active_workers;
    /* Admission hook (since v1.0.3).  Called after the verb header
     * is parsed but before the circuit body is read; the overlay
     * uses it to refuse jobs that exceed per-tenant quotas / paid-
     * tier limits.  NULL = allow everything (default). */
    moonlab_admission_hook_fn admission_hook;
    void                     *admission_hook_ctx;
};

#ifdef MOONLAB_HAVE_TLS
/* One-time OpenSSL library init.  In OpenSSL 3 this is mostly a no-op
 * (the library auto-inits on first use), but call OPENSSL_init_ssl
 * explicitly with default-config-disabled so the test binary doesn't
 * accidentally pick up a system openssl.cnf. */
static void tls_init_once(void)
{
    static int done = 0;
    if (done) return;
    OPENSSL_init_ssl(OPENSSL_INIT_NO_LOAD_CONFIG, NULL);
    done = 1;
}

static SSL *tls_accept_fd(SSL_CTX *ctx, int fd)
{
    SSL *ssl = SSL_new(ctx);
    if (!ssl) return NULL;
    if (SSL_set_fd(ssl, fd) != 1) { SSL_free(ssl); return NULL; }
    if (SSL_accept(ssl) <= 0) {
        SSL_free(ssl);
        return NULL;
    }
    return ssl;
}

/* Extract the CN= component from the connected client cert's subject,
 * if any (since v0.9.0).  Writes up to `cap-1` bytes + NUL into `out`.
 * Returns 1 if a CN was extracted, 0 otherwise (no peer cert, or
 * the CN was empty / too long). */
static int tls_peer_cn(SSL *ssl, char *out, size_t cap)
{
    if (!ssl || !out || cap < 2) return 0;
    out[0] = '\0';
    X509 *peer = SSL_get_peer_certificate(ssl);
    if (!peer) return 0;
    X509_NAME *name = X509_get_subject_name(peer);
    int idx = X509_NAME_get_index_by_NID(name, NID_commonName, -1);
    int ok = 0;
    if (idx >= 0) {
        X509_NAME_ENTRY *e = X509_NAME_get_entry(name, idx);
        ASN1_STRING *s = X509_NAME_ENTRY_get_data(e);
        if (s) {
            const unsigned char *u = ASN1_STRING_get0_data(s);
            int len = ASN1_STRING_length(s);
            if (u && len > 0 && (size_t)len < cap) {
                memcpy(out, u, (size_t)len);
                out[len] = '\0';
                ok = 1;
            }
        }
    }
    X509_free(peer);
    return ok;
}
#endif

int moonlab_control_server_open(const char                 *host,
                                uint16_t                    port,
                                moonlab_control_server_t  **out_server,
                                uint16_t                   *out_port)
{
    if (!host || !out_server) return MOONLAB_CONTROL_BAD_ARG;
    *out_server = NULL;

    moonlab_control_server_t *s = (moonlab_control_server_t *)calloc(1, sizeof(*s));
    if (!s) return MOONLAB_CONTROL_OOM;
    s->srv_fd      = -1;
    s->wake_pipe[0] = -1;
    s->wake_pipe[1] = -1;
    pthread_mutex_init(&s->rl_lock, NULL);
    pthread_mutex_init(&s->cfg_lock, NULL);

    if (pipe(s->wake_pipe) != 0) {
        free(s);
        return MOONLAB_CONTROL_IO_ERROR;
    }
    /* Non-blocking read end so we never stall in select() processing. */
    int flags = fcntl(s->wake_pipe[0], F_GETFL, 0);
    fcntl(s->wake_pipe[0], F_SETFL, flags | O_NONBLOCK);

    /* Pick address family from the host string.  Any ":" → IPv6;
     * otherwise IPv4.  Since v0.10.0 IPv6 listeners default to
     * dual-stack (IPV6_V6ONLY=0) so a single ``::`` bind handles
     * both v4 and v6 clients. */
    int   af;
    struct sockaddr_storage bind_addr;
    socklen_t               bind_len;
    memset(&bind_addr, 0, sizeof(bind_addr));
    if (strchr(host, ':') != NULL) {
        struct sockaddr_in6 *a6 = (struct sockaddr_in6 *)&bind_addr;
        a6->sin6_family = AF_INET6;
        a6->sin6_port   = htons(port);
        if (inet_pton(AF_INET6, host, &a6->sin6_addr) != 1) {
            moonlab_control_server_close(s);
            return MOONLAB_CONTROL_BAD_ARG;
        }
        af       = AF_INET6;
        bind_len = sizeof(*a6);
    } else {
        struct sockaddr_in *a4 = (struct sockaddr_in *)&bind_addr;
        a4->sin_family = AF_INET;
        a4->sin_port   = htons(port);
        if (inet_pton(AF_INET, host, &a4->sin_addr) != 1) {
            moonlab_control_server_close(s);
            return MOONLAB_CONTROL_BAD_ARG;
        }
        af       = AF_INET;
        bind_len = sizeof(*a4);
    }

    s->srv_fd = socket(af, SOCK_STREAM, 0);
    if (s->srv_fd < 0) {
        moonlab_control_server_close(s);
        return MOONLAB_CONTROL_IO_ERROR;
    }
    int yes = 1;
    setsockopt(s->srv_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    if (af == AF_INET6) {
        /* Dual-stack: accept IPv4-mapped clients too. */
        int v6only = 0;
        setsockopt(s->srv_fd, IPPROTO_IPV6, IPV6_V6ONLY,
                   &v6only, sizeof(v6only));
    }

    if (bind(s->srv_fd, (struct sockaddr *)&bind_addr, bind_len) < 0) {
        moonlab_control_server_close(s);
        return MOONLAB_CONTROL_IO_ERROR;
    }

    if (out_port) {
        struct sockaddr_storage actual;
        socklen_t alen = sizeof(actual);
        if (getsockname(s->srv_fd, (struct sockaddr *)&actual, &alen) == 0) {
            if (actual.ss_family == AF_INET6) {
                *out_port = ntohs(((struct sockaddr_in6 *)&actual)->sin6_port);
            } else {
                *out_port = ntohs(((struct sockaddr_in *)&actual)->sin_port);
            }
        }
    }

    if (listen(s->srv_fd, 64) < 0) {
        moonlab_control_server_close(s);
        return MOONLAB_CONTROL_IO_ERROR;
    }

    *out_server = s;
    return MOONLAB_CONTROL_OK;
}

/* ------------------------------------------------------------------
 * Bounded live-worker registry (since v1.1.0).
 *
 * The accept loop used to reserve one pthread_t per iteration up front
 * -- calloc(max_iters, ...) -- which the daemon drives with
 * max_iters == INT_MAX, committing ~17 GB of virtual address space and
 * never reclaiming a handle until shutdown.  Instead we keep a fixed
 * pool of slots: each spawned worker owns a slot and sets its `done`
 * flag just before it returns, and the acceptor reaps (joins) finished
 * slots on its next pass so the pthread_t handles are reclaimed as
 * workers complete.  At shutdown a drain barrier joins every still-live
 * slot.  Live concurrency is therefore bounded by `cap`, independent
 * of max_iters.
 * ------------------------------------------------------------------ */
#define MOONLAB_CONTROL_MAX_LIVE_WORKERS 1024

typedef struct {
    pthread_t   tid;
    int         in_use;   /* slot holds a spawned, not-yet-joined worker. */
    _Atomic int done;     /* set to 1 by the worker just before it returns. */
} worker_slot_t;

/* Reap every finished worker (its `done` flag set) by joining it and
 * releasing its slot, then return the index of a free slot.  If every
 * slot is still busy, block-join the round-robin slot so exactly one
 * frees.  Only ever called from the single acceptor thread, so the
 * non-atomic `in_use`/`tid` fields need no locking. */
static size_t worker_registry_acquire(worker_slot_t *reg, size_t cap,
                                      size_t *rr_cursor)
{
    /* Pass 1: reap any worker that has finished since we last looked. */
    for (size_t i = 0; i < cap; i++) {
        if (reg[i].in_use && atomic_load(&reg[i].done)) {
            pthread_join(reg[i].tid, NULL);
            reg[i].in_use = 0;
        }
    }
    /* Pass 2: hand back the first free slot. */
    for (size_t i = 0; i < cap; i++) {
        if (!reg[i].in_use) return i;
    }
    /* Every slot is still running: block-join the round-robin slot so
     * exactly one frees, throttling accept() to worker completion. */
    size_t idx = *rr_cursor;
    *rr_cursor = (idx + 1) % cap;
    pthread_join(reg[idx].tid, NULL);
    reg[idx].in_use = 0;
    return idx;
}

int moonlab_control_server_run(moonlab_control_server_t *s, int max_iters)
{
    if (!s || s->srv_fd < 0 || max_iters < 1) return MOONLAB_CONTROL_BAD_ARG;

    /* Bounded live-worker pool.  Never proportional to max_iters (which
     * the daemon passes as INT_MAX); sized to the configured
     * concurrency cap when that exceeds the default backstop so the
     * registry never throttles below an admin-chosen ceiling. */
    pthread_mutex_lock(&s->cfg_lock);
    int mc_at_start = s->max_concurrent;
    pthread_mutex_unlock(&s->cfg_lock);
    size_t cap = MOONLAB_CONTROL_MAX_LIVE_WORKERS;
    if (mc_at_start > 0 && (size_t)mc_at_start > cap) {
        cap = (size_t)mc_at_start;
    }
    worker_slot_t *reg = (worker_slot_t *)calloc(cap, sizeof(*reg));
    if (!reg) return MOONLAB_CONTROL_OOM;
    size_t rr_cursor = 0;

    int served = 0;
    int rc = MOONLAB_CONTROL_OK;
    int shutting_down = 0;

    while (served < max_iters && !shutting_down) {
        fd_set readfds;
        FD_ZERO(&readfds);
        FD_SET(s->srv_fd, &readfds);
        FD_SET(s->wake_pipe[0], &readfds);
        int maxfd = s->srv_fd > s->wake_pipe[0] ? s->srv_fd : s->wake_pipe[0];

        int nr = select(maxfd + 1, &readfds, NULL, NULL, NULL);
        if (nr < 0) {
            if (errno == EINTR) continue;
            rc = MOONLAB_CONTROL_IO_ERROR;
            break;
        }

        if (FD_ISSET(s->wake_pipe[0], &readfds)) {
            /* Drain the pipe so a future open()->run() pair starts clean. */
            char drain[16];
            while (read(s->wake_pipe[0], drain, sizeof(drain)) > 0) { }
            shutting_down = 1;
            break;
        }

        if (!FD_ISSET(s->srv_fd, &readfds)) continue;

        struct sockaddr_storage peer;
        socklen_t               peerlen = sizeof(peer);
        int client = accept(s->srv_fd, (struct sockaddr *)&peer, &peerlen);
        if (client < 0) {
            if (errno == EINTR) continue;
            rc = MOONLAB_CONTROL_IO_ERROR;
            break;
        }

        /* Snapshot the live-reconfigurable config once per connection under
         * cfg_lock so a concurrent setter cannot tear the admission-hook /
         * ctx pair or race the plain-int reads below. */
        pthread_mutex_lock(&s->cfg_lock);
        const int                       cur_max_concurrent = s->max_concurrent;
        const int                       cur_req_timeout    = s->request_timeout_secs;
        const moonlab_admission_hook_fn cur_admission_hook = s->admission_hook;
        void                     *const cur_admission_ctx  = s->admission_hook_ctx;
        pthread_mutex_unlock(&s->cfg_lock);

        /* Rate-limit check (since v0.8.21; IPv6 added v0.10.0).  IPv4
         * peers are keyed under their ::ffff:a.b.c.d mapped address so
         * a host's v4 and v6 traffic share one bucket.  Failed
         * clients receive a single short ERR line then we close. */
        uint8_t rl_key[RL_KEY_BYTES];
        if (rl_extract_key(&peer, rl_key) != 0) {
            /* Unknown address family: deny safely. */
            atomic_fetch_add(&g_count_rate_limited, 1);
            const char *resp = "ERR -408 rate limited\n";
            (void)send(client, resp, strlen(resp), 0);
            close(client);
            served++;
            continue;
        }
        if (!rl_take_token(s, rl_key)) {
            atomic_fetch_add(&g_count_rate_limited, 1);
            const char *resp = "ERR -408 rate limited\n";
            (void)send(client, resp, strlen(resp), 0);
            close(client);
            served++;
            continue;
        }

        /* Concurrent-cap check (since v0.9.0).  Reserve a slot before
         * pthread_create; the worker decrements on exit.  If the cap
         * is hit, send ERR -409 + close + bump the metric. */
        if (cur_max_concurrent > 0) {
            int current = atomic_load(&s->active_workers);
            if (current >= cur_max_concurrent) {
                atomic_fetch_add(&g_count_max_concurrent, 1);
                const char *resp = "ERR -409 server busy\n";
                (void)send(client, resp, strlen(resp), 0);
                close(client);
                served++;
                continue;
            }
            atomic_fetch_add(&s->active_workers, 1);
        }

        worker_ctx_t *ctx = (worker_ctx_t *)malloc(sizeof(*ctx));
        if (!ctx) {
            moonlab_io_t inline_io = { 0 };
            inline_io.fd = client;
            (void)handle_one_request(&inline_io,
                                     s->secret_len > 0 ? s->secret : NULL,
                                     s->secret_len,
                                     cur_admission_hook,
                                     cur_admission_ctx);
            close(client);
            served++;
            continue;
        }
        ctx->client_fd  = client;
#ifdef MOONLAB_HAVE_TLS
        ctx->ssl_ctx    = s->ssl_ctx;
#endif
        ctx->secret_len = s->secret_len;
        if (s->secret_len > 0) memcpy(ctx->secret, s->secret, s->secret_len);
        ctx->request_timeout_secs = cur_req_timeout;
        ctx->active_counter = (cur_max_concurrent > 0) ? &s->active_workers : NULL;
        ctx->admission_hook     = cur_admission_hook;
        ctx->admission_hook_ctx = cur_admission_ctx;

        /* Reserve a live-worker slot (reaping finished ones first, and
         * block-joining the oldest if the pool is saturated) and point
         * the worker at its slot's completion flag. */
        size_t slot = worker_registry_acquire(reg, cap, &rr_cursor);
        reg[slot].in_use = 1;
        atomic_store(&reg[slot].done, 0);
        ctx->done_flag = &reg[slot].done;

        if (pthread_create(&reg[slot].tid, NULL, worker_thread, ctx) != 0) {
            /* The worker never started: release the slot we reserved. */
            reg[slot].in_use = 0;
            moonlab_io_t inline_io = { 0 };
            inline_io.fd = client;
            (void)handle_one_request(&inline_io,
                                     ctx->secret_len > 0 ? ctx->secret : NULL,
                                     ctx->secret_len,
                                     ctx->admission_hook,
                                     ctx->admission_hook_ctx);
            close(client);
            memset(ctx->secret, 0, sizeof(ctx->secret));
            /* The worker never ran; balance the active-counter
             * reservation we made above the malloc(). */
            if (ctx->active_counter) atomic_fetch_sub(ctx->active_counter, 1);
            free(ctx);
        }
        served++;
    }

    /* Drain barrier: join every still-live worker before returning so
     * no pthread_t handle leaks and every fd/ctx is fully reclaimed. */
    for (size_t i = 0; i < cap; i++) {
        if (reg[i].in_use) {
            pthread_join(reg[i].tid, NULL);
            reg[i].in_use = 0;
        }
    }
    free(reg);
    return rc;
}

void moonlab_control_server_shutdown(moonlab_control_server_t *s)
{
    if (!s || s->wake_pipe[1] < 0) return;
    const char b = 1;
    /* `write` on a pipe with a single byte is async-signal-safe.
     * Ignore the result -- a closed pipe just means we already shut
     * down, and any partial-write retry isn't useful here. */
    ssize_t ignored = write(s->wake_pipe[1], &b, 1);
    (void)ignored;
}

void moonlab_control_server_close(moonlab_control_server_t *s)
{
    if (!s) return;
    if (s->srv_fd      >= 0) { close(s->srv_fd);      s->srv_fd      = -1; }
    if (s->wake_pipe[0] >= 0) { close(s->wake_pipe[0]); s->wake_pipe[0] = -1; }
    if (s->wake_pipe[1] >= 0) { close(s->wake_pipe[1]); s->wake_pipe[1] = -1; }
    pthread_mutex_destroy(&s->rl_lock);
    pthread_mutex_destroy(&s->cfg_lock);
#ifdef MOONLAB_HAVE_TLS
    if (s->ssl_ctx) { SSL_CTX_free(s->ssl_ctx); s->ssl_ctx = NULL; }
#endif
    memset(s->secret, 0, sizeof(s->secret));
    s->secret_len = 0;
    free(s);
}

int moonlab_control_server_require_client_cert(moonlab_control_server_t *s,
                                               const char               *client_ca_path)
{
#ifdef MOONLAB_HAVE_TLS
    if (!s) return MOONLAB_CONTROL_BAD_ARG;
    if (!s->ssl_ctx) return MOONLAB_CONTROL_BAD_ARG; /* must use_tls() first */

    if (!client_ca_path) {
        /* Clear mode: stop demanding client certs. */
        SSL_CTX_set_verify(s->ssl_ctx, SSL_VERIFY_NONE, NULL);
        return MOONLAB_CONTROL_OK;
    }

    if (SSL_CTX_load_verify_locations(s->ssl_ctx, client_ca_path, NULL) <= 0) {
        return MOONLAB_CONTROL_TLS_ERROR;
    }
    /* SSL_VERIFY_FAIL_IF_NO_PEER_CERT makes accept() reject any client
     * that doesn't present a cert at all.  SSL_VERIFY_PEER alone would
     * skip the check when no cert is offered. */
    SSL_CTX_set_verify(s->ssl_ctx,
                       SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT,
                       NULL);
    return MOONLAB_CONTROL_OK;
#else
    (void)s; (void)client_ca_path;
    return MOONLAB_CONTROL_BAD_ARG;
#endif
}

int moonlab_control_server_use_tls(moonlab_control_server_t *s,
                                   const char               *cert_path,
                                   const char               *key_path)
{
#ifdef MOONLAB_HAVE_TLS
    if (!s) return MOONLAB_CONTROL_BAD_ARG;
    tls_init_once();

    /* Clearing path: cert == NULL disables TLS for future accepts. */
    if (!cert_path && !key_path) {
        if (s->ssl_ctx) { SSL_CTX_free(s->ssl_ctx); s->ssl_ctx = NULL; }
        return MOONLAB_CONTROL_OK;
    }
    if (!cert_path || !key_path) return MOONLAB_CONTROL_BAD_ARG;

    SSL_CTX *ctx = SSL_CTX_new(TLS_server_method());
    if (!ctx) return MOONLAB_CONTROL_TLS_ERROR;

    SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION);

    if (SSL_CTX_use_certificate_file(ctx, cert_path, SSL_FILETYPE_PEM) <= 0) {
        SSL_CTX_free(ctx);
        return MOONLAB_CONTROL_TLS_ERROR;
    }
    if (SSL_CTX_use_PrivateKey_file(ctx, key_path, SSL_FILETYPE_PEM) <= 0) {
        SSL_CTX_free(ctx);
        return MOONLAB_CONTROL_TLS_ERROR;
    }
    if (SSL_CTX_check_private_key(ctx) <= 0) {
        SSL_CTX_free(ctx);
        return MOONLAB_CONTROL_TLS_ERROR;
    }

    if (s->ssl_ctx) SSL_CTX_free(s->ssl_ctx);
    s->ssl_ctx = ctx;
    return MOONLAB_CONTROL_OK;
#else
    (void)s; (void)cert_path; (void)key_path;
    return MOONLAB_CONTROL_BAD_ARG;
#endif
}

/* Public wrapper around the internal HMAC -- since v0.8.16, so
 * binding-language clients (Rust binding) can construct AUTH tokens
 * without re-implementing HMAC-SHA3-256.  Python uses `hashlib +
 * hmac` directly and doesn't need this entry point. */
void moonlab_control_hmac_sha3_256(const uint8_t *secret, size_t secret_len,
                                   const uint8_t *msg,    size_t msg_len,
                                   uint8_t        out_digest[32])
{
    hmac_sha3_256(secret, secret_len, msg, msg_len, out_digest);
}

int moonlab_control_server_set_request_timeout(moonlab_control_server_t *s,
                                               int timeout_secs)
{
    if (!s || timeout_secs < 0) return MOONLAB_CONTROL_BAD_ARG;
    pthread_mutex_lock(&s->cfg_lock);
    s->request_timeout_secs = timeout_secs;
    pthread_mutex_unlock(&s->cfg_lock);
    return MOONLAB_CONTROL_OK;
}

int moonlab_control_server_set_admission_hook(moonlab_control_server_t  *s,
                                              moonlab_admission_hook_fn  hook,
                                              void                      *ctx)
{
    if (!s) return MOONLAB_CONTROL_BAD_ARG;
    /* Publish the (hook, ctx) pair under cfg_lock so the accept loop's
     * snapshot never observes a torn pair (new hook + old ctx or vice
     * versa).  This is what makes the header's "Thread-safe" promise true;
     * the hook may be toggled while the server is serving. */
    pthread_mutex_lock(&s->cfg_lock);
    s->admission_hook     = hook;
    s->admission_hook_ctx = ctx;
    pthread_mutex_unlock(&s->cfg_lock);
    return MOONLAB_CONTROL_OK;
}

int moonlab_control_server_set_max_concurrent(moonlab_control_server_t *s,
                                              int max_concurrent)
{
    if (!s || max_concurrent < 0) return MOONLAB_CONTROL_BAD_ARG;
    pthread_mutex_lock(&s->cfg_lock);
    s->max_concurrent = max_concurrent;
    pthread_mutex_unlock(&s->cfg_lock);
    return MOONLAB_CONTROL_OK;
}

int moonlab_control_server_set_rate_limit(moonlab_control_server_t *s,
                                          int rate_rps,
                                          int burst)
{
    if (!s || rate_rps < 0 || burst < 0) return MOONLAB_CONTROL_BAD_ARG;
    pthread_mutex_lock(&s->rl_lock);
    s->rate_rps = rate_rps;
    s->burst    = burst > 0 ? burst : (rate_rps > 0 ? rate_rps * 2 : 0);
    memset(s->rl_table, 0, sizeof(s->rl_table));
    pthread_mutex_unlock(&s->rl_lock);
    return MOONLAB_CONTROL_OK;
}

/* FNV-1a over the 16-byte canonical key; spreads IPv4-mapped and
 * native IPv6 addresses evenly across the small slot table. */
static uint32_t rl_hash_key(const uint8_t key[RL_KEY_BYTES]) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < RL_KEY_BYTES; i++) {
        h ^= key[i];
        h *= 16777619u;
    }
    return h;
}

/* Returns 1 if the request keyed by ``key`` is permitted; 0 if the
 * bucket is empty (rate-limited).  Refills proportional to elapsed
 * wall time.  IPv4 callers should pass the 16-byte
 * ``::ffff:a.b.c.d`` encoding so v4 and v6 traffic from the same
 * underlying host hash to the same slot. */
static int rl_take_token(moonlab_control_server_t *s,
                         const uint8_t key[RL_KEY_BYTES])
{
    if (s->rate_rps <= 0) return 1;

    const double now_ms = monotonic_ms();
    const size_t slot   = rl_hash_key(key) & (RL_TABLE_SIZE - 1);

    pthread_mutex_lock(&s->rl_lock);
    rl_bucket_t *b = &s->rl_table[slot];
    if (!b->occupied || memcmp(b->key, key, RL_KEY_BYTES) != 0) {
        /* Collision or empty slot.  Evict + reset. */
        memcpy(b->key, key, RL_KEY_BYTES);
        b->occupied       = 1;
        b->tokens         = (double)s->burst;
        b->last_refill_ms = now_ms;
    } else {
        const double dt_s = (now_ms - b->last_refill_ms) / 1000.0;
        b->tokens         = fmin((double)s->burst,
                                 b->tokens + dt_s * (double)s->rate_rps);
        b->last_refill_ms = now_ms;
    }
    int ok = 0;
    if (b->tokens >= 1.0) { b->tokens -= 1.0; ok = 1; }
    pthread_mutex_unlock(&s->rl_lock);
    return ok;
}

/* Dual-stack client connect (since v0.10.0).  Resolves @p host via
 * getaddrinfo so any v4 / v6 literal or DNS name works, and returns
 * the first connected socket.  Returns -1 on failure (with errno set
 * by the last attempt). */
static int client_connect(const char *host, uint16_t port) {
    char portbuf[8];
    snprintf(portbuf, sizeof(portbuf), "%u", (unsigned)port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_NUMERICSERV;

    struct addrinfo *res = NULL;
    if (getaddrinfo(host, portbuf, &hints, &res) != 0) return -1;

    int fd = -1;
    for (struct addrinfo *p = res; p; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);

    /* Suppress SIGPIPE on writes to a peer-closed socket.  Without
     * this, a server closing the connection (e.g. cap-reject, TLS
     * handshake failure, shutdown) terminates the entire client
     * process the next time it calls send().  macOS supports the
     * per-socket SO_NOSIGPIPE; Linux uses MSG_NOSIGNAL on each send
     * call instead, applied in io_send() below. */
#ifdef SO_NOSIGPIPE
    if (fd >= 0) {
        int yes = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
    }
#endif
    return fd;
}

/* Extract the 16-byte canonical key from a peer sockaddr.  IPv4
 * addresses are mapped into ::ffff:0:0/96.  Returns 0 on success,
 * -1 if the address family is unsupported. */
static int rl_extract_key(const struct sockaddr_storage *peer,
                          uint8_t out[RL_KEY_BYTES])
{
    memset(out, 0, RL_KEY_BYTES);
    if (peer->ss_family == AF_INET) {
        const struct sockaddr_in *p = (const struct sockaddr_in *)peer;
        out[10] = 0xff;
        out[11] = 0xff;
        memcpy(&out[12], &p->sin_addr.s_addr, 4);
        return 0;
    }
    if (peer->ss_family == AF_INET6) {
        const struct sockaddr_in6 *p = (const struct sockaddr_in6 *)peer;
        memcpy(out, p->sin6_addr.s6_addr, 16);
        return 0;
    }
    return -1;
}

int moonlab_control_server_set_secret(moonlab_control_server_t *s,
                                      const uint8_t *secret,
                                      size_t         secret_len)
{
    if (!s) return MOONLAB_CONTROL_BAD_ARG;
    if (secret_len > sizeof(s->secret)) return MOONLAB_CONTROL_BAD_ARG;

    memset(s->secret, 0, sizeof(s->secret));
    if (secret && secret_len > 0) {
        memcpy(s->secret, secret, secret_len);
        s->secret_len = secret_len;
    } else {
        s->secret_len = 0;
    }
    return MOONLAB_CONTROL_OK;
}

int moonlab_control_serve(const char *host,
                          uint16_t    port,
                          int         max_iters,
                          uint16_t   *out_port)
{
    moonlab_control_server_t *s = NULL;
    int rc = moonlab_control_server_open(host, port, &s, out_port);
    if (rc != MOONLAB_CONTROL_OK) return rc;
    rc = moonlab_control_server_run(s, max_iters);
    moonlab_control_server_close(s);
    return rc;
}

/* ------------------------------------------------------------------
 * Client.
 * ------------------------------------------------------------------ */

int moonlab_control_submit_circuit(const char *host,
                                   uint16_t    port,
                                   const char *circuit_text,
                                   size_t      text_len,
                                   double    **out_probs,
                                   size_t     *out_num)
{
    if (!host || !circuit_text || !out_probs || !out_num) {
        return MOONLAB_CONTROL_BAD_ARG;
    }
    *out_probs = NULL;
    *out_num   = 0;

    if (text_len == 0) text_len = strlen(circuit_text);
    if (text_len == 0) return MOONLAB_CONTROL_BAD_ARG;

    int fd = client_connect(host, port);
    if (fd < 0) return MOONLAB_CONTROL_IO_ERROR;
    moonlab_io_t plain_io = { 0 };
    plain_io.fd = fd;

    char hdr[64];
    int hn = snprintf(hdr, sizeof(hdr), "CIRCUIT %zu\n", text_len);
    if (hn < 0 || (size_t)hn >= sizeof(hdr)) {
        close(fd);
        return MOONLAB_CONTROL_IO_ERROR;
    }
    int rc = send_all(&plain_io, hdr, (size_t)hn);
    if (rc == MOONLAB_CONTROL_OK) {
        rc = send_all(&plain_io, circuit_text, text_len);
    }
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    char resp_hdr[128];
    size_t resp_len = 0;
    rc = recv_until_newline(&plain_io, resp_hdr, sizeof(resp_hdr), &resp_len);
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    if (strncmp(resp_hdr, "OK ", 3) == 0) {
        size_t num = 0;
        if (sscanf(resp_hdr + 3, "%zu", &num) != 1 || num == 0 || num > (1ULL << 30)) {
            close(fd);
            return MOONLAB_CONTROL_PROTOCOL;
        }
        double *probs = (double *)malloc(num * sizeof(double));
        if (!probs) { close(fd); return MOONLAB_CONTROL_OOM; }
        rc = recv_all(&plain_io, probs, num * sizeof(double));
        close(fd);
        if (rc != MOONLAB_CONTROL_OK) { free(probs); return rc; }
        *out_probs = probs;
        *out_num   = num;
        return MOONLAB_CONTROL_OK;
    } else {
        close(fd);
        return MOONLAB_CONTROL_REJECTED;
    }
}

int moonlab_control_submit_circuit_auth(const char    *host,
                                        uint16_t       port,
                                        const uint8_t *secret,
                                        size_t         secret_len,
                                        const char    *circuit_text,
                                        size_t         text_len,
                                        double       **out_probs,
                                        size_t        *out_num)
{
    if (!host || !circuit_text || !out_probs || !out_num) {
        return MOONLAB_CONTROL_BAD_ARG;
    }
    *out_probs = NULL;
    *out_num   = 0;

    if (text_len == 0) text_len = strlen(circuit_text);
    if (text_len == 0) return MOONLAB_CONTROL_BAD_ARG;

    int fd = client_connect(host, port);
    if (fd < 0) return MOONLAB_CONTROL_IO_ERROR;
    moonlab_io_t plain_io = { 0 };
    plain_io.fd = fd;

    char verb_line[64];
    int  vn = snprintf(verb_line, sizeof(verb_line),
                       "CIRCUIT %zu\n", text_len);
    if (vn < 0 || (size_t)vn >= sizeof(verb_line)) {
        close(fd);
        return MOONLAB_CONTROL_IO_ERROR;
    }

    int rc = MOONLAB_CONTROL_OK;
    if (secret && secret_len > 0) {
        uint8_t tok[HMAC_DIGEST_SIZE];
        hmac_sha3_256(secret, secret_len,
                      (const uint8_t *)verb_line, (size_t)vn, tok);
        char auth_line[5 + 2 * HMAC_DIGEST_SIZE + 2];
        memcpy(auth_line, "AUTH ", 5);
        hex_encode(tok, HMAC_DIGEST_SIZE, auth_line + 5);
        auth_line[5 + 64] = '\n';
        rc = send_all(&plain_io, auth_line, 5 + 64 + 1);
    }
    if (rc == MOONLAB_CONTROL_OK) {
        rc = send_all(&plain_io, verb_line, (size_t)vn);
    }
    if (rc == MOONLAB_CONTROL_OK) {
        rc = send_all(&plain_io, circuit_text, text_len);
    }
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    char resp_hdr[128];
    size_t resp_len = 0;
    rc = recv_until_newline(&plain_io, resp_hdr, sizeof(resp_hdr), &resp_len);
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    if (strncmp(resp_hdr, "OK ", 3) == 0) {
        size_t num = 0;
        if (sscanf(resp_hdr + 3, "%zu", &num) != 1 || num == 0 || num > (1ULL << 30)) {
            close(fd);
            return MOONLAB_CONTROL_PROTOCOL;
        }
        double *probs = (double *)malloc(num * sizeof(double));
        if (!probs) { close(fd); return MOONLAB_CONTROL_OOM; }
        rc = recv_all(&plain_io, probs, num * sizeof(double));
        close(fd);
        if (rc != MOONLAB_CONTROL_OK) { free(probs); return rc; }
        *out_probs = probs;
        *out_num   = num;
        return MOONLAB_CONTROL_OK;
    } else {
        close(fd);
        return MOONLAB_CONTROL_REJECTED;
    }
}

int moonlab_control_submit_circuit_auth_tenant(const char    *host,
                                               uint16_t       port,
                                               const char    *tenant_id,
                                               const uint8_t *secret,
                                               size_t         secret_len,
                                               const char    *circuit_text,
                                               size_t         text_len,
                                               double       **out_probs,
                                               size_t        *out_num)
{
    /* Empty / NULL tenant_id is a degenerate case -- behaves exactly
     * like the legacy helper.  Lets callers thread the tenant_id
     * conditionally without two code paths. */
    if (tenant_id == NULL || tenant_id[0] == '\0') {
        return moonlab_control_submit_circuit_auth(
            host, port, secret, secret_len, circuit_text, text_len,
            out_probs, out_num);
    }
    if (!host || !circuit_text || !out_probs || !out_num) {
        return MOONLAB_CONTROL_BAD_ARG;
    }
    const size_t tid_len = strlen(tenant_id);
    if (tid_len == 0 || tid_len >= 64) return MOONLAB_CONTROL_BAD_ARG;
    /* Validate the tenant_id character set client-side so we get a
     * clear error rather than a server-side "bad tenant_id" reject. */
    for (size_t i = 0; i < tid_len; i++) {
        const char c = tenant_id[i];
        const int ok =
            (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return MOONLAB_CONTROL_BAD_ARG;
    }
    *out_probs = NULL;
    *out_num   = 0;
    if (text_len == 0) text_len = strlen(circuit_text);
    if (text_len == 0) return MOONLAB_CONTROL_BAD_ARG;

    int fd = client_connect(host, port);
    if (fd < 0) return MOONLAB_CONTROL_IO_ERROR;
    moonlab_io_t plain_io = { 0 };
    plain_io.fd = fd;

    char verb_line[64];
    int  vn = snprintf(verb_line, sizeof(verb_line),
                       "CIRCUIT %zu\n", text_len);
    if (vn < 0 || (size_t)vn >= sizeof(verb_line)) {
        close(fd);
        return MOONLAB_CONTROL_IO_ERROR;
    }

    int rc = MOONLAB_CONTROL_OK;
    if (secret && secret_len > 0) {
        uint8_t tok[HMAC_DIGEST_SIZE];
        hmac_sha3_256(secret, secret_len,
                      (const uint8_t *)verb_line, (size_t)vn, tok);
        /* Wire: "AUTH " + tenant + ":" + 64hex + "\n" */
        char auth_line[5 + 63 + 1 + 2 * HMAC_DIGEST_SIZE + 2];
        size_t off = 0;
        memcpy(auth_line + off, "AUTH ", 5); off += 5;
        memcpy(auth_line + off, tenant_id, tid_len); off += tid_len;
        auth_line[off++] = ':';
        hex_encode(tok, HMAC_DIGEST_SIZE, auth_line + off); off += 64;
        auth_line[off++] = '\n';
        rc = send_all(&plain_io, auth_line, off);
    }
    if (rc == MOONLAB_CONTROL_OK) {
        rc = send_all(&plain_io, verb_line, (size_t)vn);
    }
    if (rc == MOONLAB_CONTROL_OK) {
        rc = send_all(&plain_io, circuit_text, text_len);
    }
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    char resp_hdr[128];
    size_t resp_len = 0;
    rc = recv_until_newline(&plain_io, resp_hdr, sizeof(resp_hdr), &resp_len);
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    if (strncmp(resp_hdr, "OK ", 3) == 0) {
        size_t num = 0;
        if (sscanf(resp_hdr + 3, "%zu", &num) != 1 || num == 0 ||
            num > (1ULL << 30)) {
            close(fd);
            return MOONLAB_CONTROL_PROTOCOL;
        }
        double *probs = (double *)malloc(num * sizeof(double));
        if (!probs) { close(fd); return MOONLAB_CONTROL_OOM; }
        rc = recv_all(&plain_io, probs, num * sizeof(double));
        close(fd);
        if (rc != MOONLAB_CONTROL_OK) { free(probs); return rc; }
        *out_probs = probs;
        *out_num   = num;
        return MOONLAB_CONTROL_OK;
    } else {
        close(fd);
        return MOONLAB_CONTROL_REJECTED;
    }
}

static int control_submit_circuit_shots_impl(const char *host,
                                             uint16_t    port,
                                             const char *circuit_text,
                                             size_t      text_len,
                                             int         num_shots,
                                             uint64_t    rng_seed,
                                             int         require_seed_reply,
                                             uint64_t  **out_outcomes,
                                             size_t     *out_num,
                                             uint64_t   *out_effective_seed)
{
    if (!host || !circuit_text || !out_outcomes || !out_num ||
        num_shots <= 0 || num_shots > MOONLAB_CONTROL_MAX_SHOTS) {
        return MOONLAB_CONTROL_BAD_ARG;
    }
    *out_outcomes = NULL;
    *out_num      = 0;
    if (out_effective_seed) *out_effective_seed = 0;

    if (text_len == 0) text_len = strlen(circuit_text);
    if (text_len == 0) return MOONLAB_CONTROL_BAD_ARG;

    int fd = client_connect(host, port);
    if (fd < 0) return MOONLAB_CONTROL_IO_ERROR;
    moonlab_io_t plain_io = { 0 };
    plain_io.fd = fd;

    char hdr[96];
    int hn;
    if (rng_seed != 0) {
        hn = snprintf(hdr, sizeof(hdr),
                      "SHOTS %d %zu seed=%016llx\n",
                      num_shots, text_len,
                      (unsigned long long)rng_seed);
    } else {
        hn = snprintf(hdr, sizeof(hdr), "SHOTS %d %zu\n",
                      num_shots, text_len);
    }
    if (hn < 0 || (size_t)hn >= sizeof(hdr)) {
        close(fd);
        return MOONLAB_CONTROL_IO_ERROR;
    }
    int rc = send_all(&plain_io, hdr, (size_t)hn);
    if (rc == MOONLAB_CONTROL_OK) {
        rc = send_all(&plain_io, circuit_text, text_len);
    }
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    char resp_hdr[128];
    size_t resp_len = 0;
    rc = recv_until_newline(&plain_io, resp_hdr, sizeof(resp_hdr), &resp_len);
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    if (strncmp(resp_hdr, "SAMPLES ", 8) == 0) {
        long shots_back = 0;
        int parsed = 0;
        if (sscanf(resp_hdr + 8, "%ld%n", &shots_back, &parsed) != 1 ||
            shots_back <= 0 || shots_back > MOONLAB_CONTROL_MAX_SHOTS) {
            close(fd);
            return MOONLAB_CONTROL_PROTOCOL;
        }
        uint64_t effective_seed = 0;
        int has_seed_reply = 0;
        const char *tail = resp_hdr + 8 + parsed;
        if (strcmp(tail, "\n") == 0) {
            /* Pre-v1.1 response; allowed only for the legacy client. */
        } else if (strncmp(tail, " seed=", 6) == 0 &&
                   strlen(tail + 6) == 17 && tail[22] == '\n' &&
                   parse_seed_hex64(tail + 6, &effective_seed) &&
                   effective_seed != 0) {
            has_seed_reply = 1;
        } else {
            close(fd);
            return MOONLAB_CONTROL_PROTOCOL;
        }
        if ((require_seed_reply && !has_seed_reply) ||
            (rng_seed != 0 && effective_seed != rng_seed)) {
            close(fd);
            return MOONLAB_CONTROL_PROTOCOL;
        }
        uint64_t *buf = (uint64_t *)malloc((size_t)shots_back * sizeof(uint64_t));
        if (!buf) { close(fd); return MOONLAB_CONTROL_OOM; }
        rc = recv_all(&plain_io, buf, (size_t)shots_back * sizeof(uint64_t));
        close(fd);
        if (rc != MOONLAB_CONTROL_OK) { free(buf); return rc; }
        *out_outcomes = buf;
        *out_num      = (size_t)shots_back;
        if (out_effective_seed) *out_effective_seed = effective_seed;
        return MOONLAB_CONTROL_OK;
    } else {
        close(fd);
        return MOONLAB_CONTROL_REJECTED;
    }
}

int moonlab_control_submit_circuit_shots(const char *host,
                                         uint16_t    port,
                                         const char *circuit_text,
                                         size_t      text_len,
                                         int         num_shots,
                                         uint64_t  **out_outcomes,
                                         size_t     *out_num)
{
    return control_submit_circuit_shots_impl(
        host, port, circuit_text, text_len, num_shots,
        0, 0, out_outcomes, out_num, NULL);
}

int moonlab_control_submit_circuit_shots_seeded(const char *host,
                                                uint16_t    port,
                                                const char *circuit_text,
                                                size_t      text_len,
                                                int         num_shots,
                                                uint64_t    rng_seed,
                                                uint64_t  **out_outcomes,
                                                size_t     *out_num,
                                                uint64_t   *out_effective_seed)
{
    return control_submit_circuit_shots_impl(
        host, port, circuit_text, text_len, num_shots,
        rng_seed, 1, out_outcomes, out_num, out_effective_seed);
}

#ifdef MOONLAB_HAVE_TLS
/* Shared TLS client core.  Both submit_circuit_tls (no client cert)
 * and submit_circuit_mtls (with client cert) delegate here. */
static int tls_client_submit_impl(const char *host, uint16_t port,
                                  const char *server_ca,
                                  const char *client_cert,
                                  const char *client_key,
                                  int insecure,
                                  const uint8_t *secret, size_t secret_len,
                                  const char *circuit_text, size_t text_len,
                                  double **out_probs, size_t *out_num)
{
    if (!host || !circuit_text || !out_probs || !out_num) {
        return MOONLAB_CONTROL_BAD_ARG;
    }
    *out_probs = NULL;
    *out_num   = 0;
    if (text_len == 0) text_len = strlen(circuit_text);
    if (text_len == 0) return MOONLAB_CONTROL_BAD_ARG;

    tls_init_once();
    SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
    if (!ctx) return MOONLAB_CONTROL_TLS_ERROR;
    SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION);

    if (insecure) {
        SSL_CTX_set_verify(ctx, SSL_VERIFY_NONE, NULL);
    } else {
        SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, NULL);
        if (server_ca) {
            if (SSL_CTX_load_verify_locations(ctx, server_ca, NULL) <= 0) {
                SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
            }
        } else if (SSL_CTX_set_default_verify_paths(ctx) <= 0) {
            SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
        }
    }

    if (client_cert) {
        if (SSL_CTX_use_certificate_file(ctx, client_cert, SSL_FILETYPE_PEM) <= 0) {
            SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
        }
        if (!client_key) {
            SSL_CTX_free(ctx); return MOONLAB_CONTROL_BAD_ARG;
        }
        if (SSL_CTX_use_PrivateKey_file(ctx, client_key, SSL_FILETYPE_PEM) <= 0) {
            SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
        }
        if (SSL_CTX_check_private_key(ctx) <= 0) {
            SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
        }
    }

    int fd = client_connect(host, port);
    if (fd < 0) { SSL_CTX_free(ctx); return MOONLAB_CONTROL_IO_ERROR; }

    SSL *ssl = SSL_new(ctx);
    if (!ssl || SSL_set_fd(ssl, fd) != 1) {
        if (ssl) SSL_free(ssl);
        close(fd); SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
    }
    if (!insecure) SSL_set_tlsext_host_name(ssl, host);
    if (SSL_connect(ssl) <= 0) {
        SSL_free(ssl); close(fd); SSL_CTX_free(ctx);
        return MOONLAB_CONTROL_TLS_ERROR;
    }

    moonlab_io_t tls_io = { 0 };
    tls_io.fd  = fd;
    tls_io.ssl = ssl;

    char verb_line[64];
    int vn = snprintf(verb_line, sizeof(verb_line), "CIRCUIT %zu\n", text_len);
    if (vn < 0 || (size_t)vn >= sizeof(verb_line)) {
        SSL_shutdown(ssl); SSL_free(ssl); close(fd); SSL_CTX_free(ctx);
        return MOONLAB_CONTROL_IO_ERROR;
    }
    int rc = MOONLAB_CONTROL_OK;
    if (secret && secret_len > 0) {
        uint8_t tok[HMAC_DIGEST_SIZE];
        hmac_sha3_256(secret, secret_len,
                      (const uint8_t *)verb_line, (size_t)vn, tok);
        char auth_line[5 + 2 * HMAC_DIGEST_SIZE + 2];
        memcpy(auth_line, "AUTH ", 5);
        hex_encode(tok, HMAC_DIGEST_SIZE, auth_line + 5);
        auth_line[5 + 64] = '\n';
        rc = send_all(&tls_io, auth_line, 5 + 64 + 1);
    }
    if (rc == MOONLAB_CONTROL_OK) rc = send_all(&tls_io, verb_line, (size_t)vn);
    if (rc == MOONLAB_CONTROL_OK) rc = send_all(&tls_io, circuit_text, text_len);
    if (rc != MOONLAB_CONTROL_OK) {
        SSL_shutdown(ssl); SSL_free(ssl); close(fd); SSL_CTX_free(ctx);
        return rc;
    }

    char resp_hdr[128];
    size_t resp_len = 0;
    rc = recv_until_newline(&tls_io, resp_hdr, sizeof(resp_hdr), &resp_len);
    int final_rc = MOONLAB_CONTROL_PROTOCOL;
    if (rc == MOONLAB_CONTROL_OK && strncmp(resp_hdr, "OK ", 3) == 0) {
        size_t num = 0;
        if (sscanf(resp_hdr + 3, "%zu", &num) == 1 && num > 0 && num <= (1ULL << 30)) {
            double *probs = (double *)malloc(num * sizeof(double));
            if (probs) {
                if (recv_all(&tls_io, probs, num * sizeof(double)) == MOONLAB_CONTROL_OK) {
                    *out_probs = probs;
                    *out_num   = num;
                    final_rc   = MOONLAB_CONTROL_OK;
                } else {
                    free(probs);
                    final_rc = MOONLAB_CONTROL_IO_ERROR;
                }
            } else {
                final_rc = MOONLAB_CONTROL_OOM;
            }
        }
    } else if (rc == MOONLAB_CONTROL_OK && strncmp(resp_hdr, "ERR ", 4) == 0) {
        final_rc = MOONLAB_CONTROL_REJECTED;
    } else if (rc != MOONLAB_CONTROL_OK) {
        final_rc = rc;
    }

    SSL_shutdown(ssl);
    SSL_free(ssl);
    close(fd);
    SSL_CTX_free(ctx);
    return final_rc;
}
#endif

int moonlab_control_submit_circuit_mtls(const char    *host,
                                        uint16_t       port,
                                        const char    *server_ca_path,
                                        const char    *client_cert_path,
                                        const char    *client_key_path,
                                        int            insecure,
                                        const uint8_t *secret,
                                        size_t         secret_len,
                                        const char    *circuit_text,
                                        size_t         text_len,
                                        double       **out_probs,
                                        size_t        *out_num)
{
#ifndef MOONLAB_HAVE_TLS
    (void)host; (void)port; (void)server_ca_path;
    (void)client_cert_path; (void)client_key_path; (void)insecure;
    (void)secret; (void)secret_len; (void)circuit_text; (void)text_len;
    (void)out_probs; (void)out_num;
    return MOONLAB_CONTROL_BAD_ARG;
#else
    return tls_client_submit_impl(host, port,
                                  server_ca_path,
                                  client_cert_path, client_key_path,
                                  insecure,
                                  secret, secret_len,
                                  circuit_text, text_len,
                                  out_probs, out_num);
#endif
}

/* ------------------------------------------------------------------
 * TLS client (since v0.8.17).
 * ------------------------------------------------------------------ */
int moonlab_control_submit_circuit_tls(const char    *host,
                                       uint16_t       port,
                                       const char    *ca_path,
                                       int            insecure,
                                       const uint8_t *secret,
                                       size_t         secret_len,
                                       const char    *circuit_text,
                                       size_t         text_len,
                                       double       **out_probs,
                                       size_t        *out_num)
{
#ifndef MOONLAB_HAVE_TLS
    (void)host; (void)port; (void)ca_path; (void)insecure;
    (void)secret; (void)secret_len; (void)circuit_text; (void)text_len;
    (void)out_probs; (void)out_num;
    return MOONLAB_CONTROL_BAD_ARG;
#else
    if (!host || !circuit_text || !out_probs || !out_num) {
        return MOONLAB_CONTROL_BAD_ARG;
    }
    *out_probs = NULL;
    *out_num   = 0;
    if (text_len == 0) text_len = strlen(circuit_text);
    if (text_len == 0) return MOONLAB_CONTROL_BAD_ARG;

    tls_init_once();
    SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
    if (!ctx) return MOONLAB_CONTROL_TLS_ERROR;
    SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION);

    if (insecure) {
        SSL_CTX_set_verify(ctx, SSL_VERIFY_NONE, NULL);
    } else {
        SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, NULL);
        if (ca_path) {
            if (SSL_CTX_load_verify_locations(ctx, ca_path, NULL) <= 0) {
                SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
            }
        } else if (SSL_CTX_set_default_verify_paths(ctx) <= 0) {
            SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
        }
    }

    int fd = client_connect(host, port);
    if (fd < 0) { SSL_CTX_free(ctx); return MOONLAB_CONTROL_IO_ERROR; }

    SSL *ssl = SSL_new(ctx);
    if (!ssl || SSL_set_fd(ssl, fd) != 1) {
        if (ssl) SSL_free(ssl);
        close(fd); SSL_CTX_free(ctx); return MOONLAB_CONTROL_TLS_ERROR;
    }
    if (!insecure) SSL_set_tlsext_host_name(ssl, host);
    if (SSL_connect(ssl) <= 0) {
        SSL_free(ssl); close(fd); SSL_CTX_free(ctx);
        return MOONLAB_CONTROL_TLS_ERROR;
    }

    moonlab_io_t tls_io = { 0 };
    tls_io.fd  = fd;
    tls_io.ssl = ssl;

    char verb_line[64];
    int vn = snprintf(verb_line, sizeof(verb_line), "CIRCUIT %zu\n", text_len);
    if (vn < 0 || (size_t)vn >= sizeof(verb_line)) {
        SSL_shutdown(ssl); SSL_free(ssl); close(fd); SSL_CTX_free(ctx);
        return MOONLAB_CONTROL_IO_ERROR;
    }
    int rc = MOONLAB_CONTROL_OK;
    if (secret && secret_len > 0) {
        uint8_t tok[HMAC_DIGEST_SIZE];
        hmac_sha3_256(secret, secret_len,
                      (const uint8_t *)verb_line, (size_t)vn, tok);
        char auth_line[5 + 2 * HMAC_DIGEST_SIZE + 2];
        memcpy(auth_line, "AUTH ", 5);
        hex_encode(tok, HMAC_DIGEST_SIZE, auth_line + 5);
        auth_line[5 + 64] = '\n';
        rc = send_all(&tls_io, auth_line, 5 + 64 + 1);
    }
    if (rc == MOONLAB_CONTROL_OK) rc = send_all(&tls_io, verb_line, (size_t)vn);
    if (rc == MOONLAB_CONTROL_OK) rc = send_all(&tls_io, circuit_text, text_len);
    if (rc != MOONLAB_CONTROL_OK) {
        SSL_shutdown(ssl); SSL_free(ssl); close(fd); SSL_CTX_free(ctx);
        return rc;
    }

    char resp_hdr[128];
    size_t resp_len = 0;
    rc = recv_until_newline(&tls_io, resp_hdr, sizeof(resp_hdr), &resp_len);
    int final_rc = MOONLAB_CONTROL_PROTOCOL;
    if (rc == MOONLAB_CONTROL_OK && strncmp(resp_hdr, "OK ", 3) == 0) {
        size_t num = 0;
        if (sscanf(resp_hdr + 3, "%zu", &num) == 1 && num > 0 && num <= (1ULL << 30)) {
            double *probs = (double *)malloc(num * sizeof(double));
            if (probs) {
                if (recv_all(&tls_io, probs, num * sizeof(double)) == MOONLAB_CONTROL_OK) {
                    *out_probs = probs;
                    *out_num   = num;
                    final_rc   = MOONLAB_CONTROL_OK;
                } else {
                    free(probs);
                    final_rc = MOONLAB_CONTROL_IO_ERROR;
                }
            } else {
                final_rc = MOONLAB_CONTROL_OOM;
            }
        }
    } else if (rc == MOONLAB_CONTROL_OK && strncmp(resp_hdr, "ERR ", 4) == 0) {
        final_rc = MOONLAB_CONTROL_REJECTED;
    } else if (rc != MOONLAB_CONTROL_OK) {
        final_rc = rc;
    }

    SSL_shutdown(ssl);
    SSL_free(ssl);
    close(fd);
    SSL_CTX_free(ctx);
    return final_rc;
#endif
}

/* ------------------------------------------------------------------
 * QRNG client (wire v1.2).  `QRNG <nbytes>\n` with the optional AUTH
 * prelude; parses the key=value status header and reads exactly
 * nbytes.  Any deviation is an error and the output buffer is zeroed.
 * ------------------------------------------------------------------ */

/* Find `key=` as a whole token in a space-separated header tail and return a
 * pointer to its value, or NULL. */
static const char *qrng_find_token(const char *tail, const char *key)
{
    const size_t klen = strlen(key);
    const char *p = tail;
    while (p && *p) {
        while (*p == ' ') p++;
        if (strncmp(p, key, klen) == 0 && p[klen] == '=') return p + klen + 1;
        p = strchr(p, ' ');
    }
    return NULL;
}

static int qrng_token_u64(const char *tail, const char *key, int base,
                          uint64_t *out)
{
    const char *v = qrng_find_token(tail, key);
    if (!v || *v == ' ' || *v == '\n' || *v == '-' || *v == '+') return 0;
    char *end = NULL;
    errno = 0;
    unsigned long long x = strtoull(v, &end, base);
    if (errno != 0 || end == v || (*end != ' ' && *end != '\n')) return 0;
    *out = (uint64_t)x;
    return 1;
}

static int qrng_token_f64(const char *tail, const char *key, double *out)
{
    const char *v = qrng_find_token(tail, key);
    if (!v || *v == ' ' || *v == '\n') return 0;
    char *end = NULL;
    errno = 0;
    double x = strtod(v, &end);
    if (errno != 0 || end == v || (*end != ' ' && *end != '\n')) return 0;
    *out = x;
    return 1;
}

int moonlab_control_request_qrng(const char                    *host,
                                 uint16_t                       port,
                                 const uint8_t                 *secret,
                                 size_t                         secret_len,
                                 uint8_t                       *out_bytes,
                                 size_t                         nbytes,
                                 moonlab_control_qrng_status_t *out_status)
{
    if (out_status) memset(out_status, 0, sizeof(*out_status));
    if (!host || !out_bytes || nbytes == 0 ||
        nbytes > MOONLAB_CONTROL_MAX_QRNG_BYTES ||
        (secret == NULL && secret_len > 0) || secret_len > 256) {
        return MOONLAB_CONTROL_BAD_ARG;
    }
    memset(out_bytes, 0, nbytes);

    int fd = client_connect(host, port);
    if (fd < 0) return MOONLAB_CONTROL_IO_ERROR;
    moonlab_io_t plain_io = { 0 };
    plain_io.fd = fd;

    char verb_line[32];
    int vn = snprintf(verb_line, sizeof(verb_line), "QRNG %zu\n", nbytes);
    if (vn < 0 || (size_t)vn >= sizeof(verb_line)) {
        close(fd);
        return MOONLAB_CONTROL_IO_ERROR;
    }

    int rc = MOONLAB_CONTROL_OK;
    if (secret && secret_len > 0) {
        uint8_t tok[HMAC_DIGEST_SIZE];
        hmac_sha3_256(secret, secret_len,
                      (const uint8_t *)verb_line, (size_t)vn, tok);
        char auth_line[5 + 2 * HMAC_DIGEST_SIZE + 2];
        memcpy(auth_line, "AUTH ", 5);
        hex_encode(tok, HMAC_DIGEST_SIZE, auth_line + 5);
        auth_line[5 + 64] = '\n';
        rc = send_all(&plain_io, auth_line, 5 + 64 + 1);
    }
    if (rc == MOONLAB_CONTROL_OK) {
        rc = send_all(&plain_io, verb_line, (size_t)vn);
    }
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    char resp_hdr[320];
    size_t resp_len = 0;
    rc = recv_until_newline(&plain_io, resp_hdr, sizeof(resp_hdr), &resp_len);
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }
    if (resp_len == 0 || resp_hdr[resp_len - 1] != '\n') {
        close(fd);
        return MOONLAB_CONTROL_PROTOCOL;
    }

    if (strncmp(resp_hdr, "ERR ", 4) == 0) {
        close(fd);
        if (strncmp(resp_hdr, "ERR -408", 8) == 0) return MOONLAB_CONTROL_RATE_LIMITED;
        if (strncmp(resp_hdr, "ERR -409", 8) == 0) return MOONLAB_CONTROL_SERVER_BUSY;
        return MOONLAB_CONTROL_REJECTED;
    }
    if (strncmp(resp_hdr, "QRNG ", 5) != 0) {
        close(fd);
        return MOONLAB_CONTROL_PROTOCOL;
    }

    size_t got_n = 0;
    int parsed = 0;
    if (sscanf(resp_hdr + 5, "%zu%n", &got_n, &parsed) != 1 ||
        got_n != nbytes ||
        (resp_hdr[5 + parsed] != ' ' && resp_hdr[5 + parsed] != '\n')) {
        close(fd);
        return MOONLAB_CONTROL_PROTOCOL;
    }
    const char *tail = resp_hdr + 5 + parsed;
    moonlab_control_qrng_status_t st;
    memset(&st, 0, sizeof(st));
    if (!qrng_token_u64(tail, "caps", 16, &st.capabilities) ||
        !qrng_token_u64(tail, "bell_passed", 10, &st.bell_tests_passed) ||
        !qrng_token_u64(tail, "bell_performed", 10, &st.bell_tests_performed) ||
        !qrng_token_f64(tail, "min_chsh", &st.minimum_chsh)) {
        close(fd);
        return MOONLAB_CONTROL_PROTOCOL;
    }
    /* Optional in v1.2 replies; absent -> 0. */
    (void)qrng_token_u64(tail, "requests", 10, &st.conditioned_requests);
    (void)qrng_token_f64(tail, "avg_chsh", &st.average_chsh);

    rc = recv_all(&plain_io, out_bytes, nbytes);
    close(fd);
    if (rc != MOONLAB_CONTROL_OK) {
        memset(out_bytes, 0, nbytes);
        return rc;
    }
    if (out_status) *out_status = st;
    return MOONLAB_CONTROL_OK;
}

/* ------------------------------------------------------------------
 * Health-check client (since v0.8.21).  Sends `HEALTH\n` over plain
 * TCP, expects `OK alive\n`.  No AUTH, no TLS -- intentionally simple
 * so a load-balancer probe can verify the listener without secrets.
 * ------------------------------------------------------------------ */
int moonlab_control_submit_metrics(const char *host, uint16_t port,
                                   char **out_text)
{
    if (!host || !out_text) return MOONLAB_CONTROL_BAD_ARG;
    *out_text = NULL;

    int fd = client_connect(host, port);
    if (fd < 0) return MOONLAB_CONTROL_IO_ERROR;

    moonlab_io_t plain_io = { 0 };
    plain_io.fd = fd;

    int rc = send_all(&plain_io, "METRICS\n", 8);
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    char resp_hdr[64];
    size_t resp_len = 0;
    rc = recv_until_newline(&plain_io, resp_hdr, sizeof(resp_hdr), &resp_len);
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }
    if (strncmp(resp_hdr, "METRICS ", 8) != 0) {
        close(fd); return MOONLAB_CONTROL_PROTOCOL;
    }

    long body_bytes = -1;
    if (sscanf(resp_hdr + 8, "%ld", &body_bytes) != 1 ||
        body_bytes <= 0 || body_bytes > (1L << 18)) {
        close(fd); return MOONLAB_CONTROL_PROTOCOL;
    }

    char *body = (char *)malloc((size_t)body_bytes + 1);
    if (!body) { close(fd); return MOONLAB_CONTROL_OOM; }
    rc = recv_all(&plain_io, body, (size_t)body_bytes);
    close(fd);
    if (rc != MOONLAB_CONTROL_OK) { free(body); return rc; }
    body[body_bytes] = '\0';
    *out_text = body;
    return MOONLAB_CONTROL_OK;
}

int moonlab_control_submit_health(const char *host, uint16_t port)
{
    if (!host) return MOONLAB_CONTROL_BAD_ARG;

    int fd = client_connect(host, port);
    if (fd < 0) return MOONLAB_CONTROL_IO_ERROR;

    moonlab_io_t plain_io = { 0 };
    plain_io.fd = fd;

    int rc = send_all(&plain_io, "HEALTH\n", 7);
    if (rc != MOONLAB_CONTROL_OK) { close(fd); return rc; }

    char resp[64];
    size_t resp_len = 0;
    rc = recv_until_newline(&plain_io, resp, sizeof(resp), &resp_len);
    close(fd);
    if (rc != MOONLAB_CONTROL_OK) return rc;
    if (strncmp(resp, "OK alive", 8) == 0) return MOONLAB_CONTROL_OK;
    if (strncmp(resp, "ERR -408", 8) == 0) return MOONLAB_CONTROL_RATE_LIMITED;
    return MOONLAB_CONTROL_REJECTED;
}
