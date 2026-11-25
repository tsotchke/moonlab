/**
 * @file  test_control_plane_qrng.c
 * @brief Wire v1.2 QRNG verb: conditioned bytes + live QRNG status.
 *
 * Paths covered:
 *   - round trip through moonlab_control_request_qrng (unauthenticated
 *     server): exact byte count, release capability bits 0..4 present,
 *     no over-claimed bits 6/7, every Bell epoch passed, CHSH > 2;
 *   - two draws differ;
 *   - bad nbytes: client-side BAD_ARG for 0 / over-cap, and raw-wire
 *     `QRNG 0`, `QRNG 4097`, `QRNG abc`, `QRNG 032`, `QRNG 32 ` refused
 *     with ERR and no bytes;
 *   - authenticated server: no secret, wrong secret and a replayed token
 *     over a different byte count are refused; the right secret draws;
 *   - admission hook sees verb "QRNG" with the byte count and can refuse;
 *   - METRICS exposes the QRNG request / byte counters.
 */

#include "../../src/control/control_plane.h"
#include "../../src/applications/moonlab_export.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static int failures = 0;
#define CHECK(cond, fmt, ...) do {                              \
    if (!(cond)) {                                              \
        fprintf(stderr, "  FAIL  " fmt "\n", ##__VA_ARGS__);    \
        failures++;                                             \
    } else {                                                    \
        fprintf(stdout, "  OK    " fmt "\n", ##__VA_ARGS__);    \
    }                                                           \
} while (0)

typedef struct {
    moonlab_control_server_t *server;
    int rc;
} ra_t;

static void *run_thread(void *arg)
{
    ra_t *a = (ra_t *)arg;
    a->rc = moonlab_control_server_run(a->server, 1 << 20);
    return NULL;
}

static void settle(void)
{
    struct timespec ts = { 0, 30 * 1000 * 1000 };
    nanosleep(&ts, NULL);
}

static long parse_count(const char *body, const char *line_prefix)
{
    const char *p = strstr(body, line_prefix);
    if (!p) return -1;
    p += strlen(line_prefix);
    long v = -1;
    if (sscanf(p, "%ld", &v) != 1) return -1;
    return v;
}

/* Send `wire` verbatim on a fresh connection; return the first response line
 * in `line` and the total number of bytes the server sent. */
static long raw_exchange(uint16_t port, const char *wire, char *line, size_t cap)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    (void)send(fd, wire, strlen(wire), 0);
    shutdown(fd, SHUT_WR);
    char buf[8192];
    long total = 0;
    for (;;) {
        ssize_t n = recv(fd, buf + total, sizeof(buf) - 1 - (size_t)total, 0);
        if (n <= 0) break;
        total += n;
        if ((size_t)total >= sizeof(buf) - 1) break;
    }
    close(fd);
    buf[total] = '\0';
    const char *nl = memchr(buf, '\n', (size_t)total);
    size_t ll = nl ? (size_t)(nl - buf) : (size_t)total;
    if (ll >= cap) ll = cap - 1;
    memcpy(line, buf, ll);
    line[ll] = '\0';
    return total;
}

static int g_hook_calls = 0;
static int g_hook_last_shots = -1;
static char g_hook_last_verb[16];

static int refuse_qrng_hook(const char *tenant_id, const char *verb,
                            int num_qubits, int num_shots, void *ctx)
{
    (void)tenant_id; (void)num_qubits; (void)ctx;
    g_hook_calls++;
    g_hook_last_shots = num_shots;
    snprintf(g_hook_last_verb, sizeof(g_hook_last_verb), "%s", verb ? verb : "");
    return (verb && strcmp(verb, "QRNG") == 0) ? MOONLAB_CONTROL_REJECTED : 0;
}

int main(void)
{
    signal(SIGPIPE, SIG_IGN);
    fprintf(stdout, "=== test_control_plane_qrng (wire v1.2) ===\n\n");

    CHECK(MOONLAB_CONTROL_PROTOCOL_VERSION_MAJOR == 1 &&
          MOONLAB_CONTROL_PROTOCOL_VERSION_MINOR >= 2,
          "wire protocol is v1.2+ (got %d.%d)",
          MOONLAB_CONTROL_PROTOCOL_VERSION_MAJOR,
          MOONLAB_CONTROL_PROTOCOL_VERSION_MINOR);

    /* ---------------- unauthenticated server ---------------- */
    moonlab_control_server_t *srv = NULL;
    uint16_t port = 0;
    int rc = moonlab_control_server_open("127.0.0.1", 0, &srv, &port);
    CHECK(rc == 0 && srv, "open plain server rc=%d", rc);
    if (!srv) return 1;
    ra_t ra = { srv, 0 };
    pthread_t tid;
    pthread_create(&tid, NULL, run_thread, &ra);
    settle();

    uint8_t a[32], b[32];
    moonlab_control_qrng_status_t st;
    rc = moonlab_control_request_qrng("127.0.0.1", port, NULL, 0, a, sizeof(a), &st);
    CHECK(rc == MOONLAB_CONTROL_OK, "QRNG 32 round trip rc=%d", rc);
    const uint64_t release = MOONLAB_QRNG_CAP_HARDWARE_OS_ENTROPY |
                             MOONLAB_QRNG_CAP_CONTINUOUS_HEALTH_TESTS |
                             MOONLAB_QRNG_CAP_SHAKE256_CONDITIONED |
                             MOONLAB_QRNG_CAP_BELL_SIMULATION_GATED |
                             MOONLAB_QRNG_CAP_THREAD_SAFE;
    CHECK((st.capabilities & release) == release,
          "release caps 0..4 present (caps=0x%llx)",
          (unsigned long long)st.capabilities);
    CHECK((st.capabilities & (MOONLAB_QRNG_CAP_DEVICE_INDEPENDENT_SOURCE |
                              MOONLAB_QRNG_CAP_FIPS140_VALIDATED)) == 0,
          "no over-claimed DI / FIPS capability bits");
    CHECK(st.bell_tests_performed >= 1 &&
          st.bell_tests_passed == st.bell_tests_performed,
          "every Bell epoch passed (%llu/%llu)",
          (unsigned long long)st.bell_tests_passed,
          (unsigned long long)st.bell_tests_performed);
    CHECK(st.minimum_chsh > 2.0, "min CHSH %.4f > 2", st.minimum_chsh);
    CHECK(st.conditioned_requests >= 1, "conditioned_requests %llu >= 1",
          (unsigned long long)st.conditioned_requests);

    rc = moonlab_control_request_qrng("127.0.0.1", port, NULL, 0, b, sizeof(b), NULL);
    CHECK(rc == MOONLAB_CONTROL_OK, "second QRNG 32 rc=%d (NULL status ok)", rc);
    CHECK(memcmp(a, b, sizeof(a)) != 0, "two draws differ");

    uint8_t big[MOONLAB_CONTROL_MAX_QRNG_BYTES];
    rc = moonlab_control_request_qrng("127.0.0.1", port, NULL, 0, big,
                                      sizeof(big), NULL);
    CHECK(rc == MOONLAB_CONTROL_OK, "QRNG at the %d-byte cap rc=%d",
          MOONLAB_CONTROL_MAX_QRNG_BYTES, rc);

    /* Client-side argument checks never touch the wire. */
    rc = moonlab_control_request_qrng("127.0.0.1", port, NULL, 0, a, 0, NULL);
    CHECK(rc == MOONLAB_CONTROL_BAD_ARG, "client nbytes=0 -> BAD_ARG (rc=%d)", rc);
    rc = moonlab_control_request_qrng("127.0.0.1", port, NULL, 0, big,
                                      MOONLAB_CONTROL_MAX_QRNG_BYTES + 1, NULL);
    CHECK(rc == MOONLAB_CONTROL_BAD_ARG, "client nbytes=cap+1 -> BAD_ARG (rc=%d)", rc);

    /* Raw wire: malformed / out-of-range byte counts are refused with ERR and
     * the reply is exactly one line (no bytes). */
    static const struct { const char *wire; const char *want; } bad[] = {
        { "QRNG 0\n",    "ERR -404" },
        { "QRNG 4097\n", "ERR -401" },
        { "QRNG 99999999\n", "ERR -401" },
        { "QRNG abc\n",  "ERR -404" },
        { "QRNG 032\n",  "ERR -404" },
        { "QRNG 32 \n",  "ERR -404" },
        { "QRNG -1\n",   "ERR -404" },
        { "QRNG 1234567890\n", "ERR -404" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        char line[160];
        long total = raw_exchange(port, bad[i].wire, line, sizeof(line));
        CHECK(strncmp(line, bad[i].want, 8) == 0 && total == (long)strlen(line) + 1,
              "raw %-18.*s -> %s (got '%s', %ld bytes)",
              (int)(strlen(bad[i].wire) - 1), bad[i].wire, bad[i].want, line, total);
    }

    /* Raw wire success framing: header line then exactly N bytes. */
    {
        char line[320];
        long total = raw_exchange(port, "QRNG 16\n", line, sizeof(line));
        CHECK(strncmp(line, "QRNG 16 caps=", 13) == 0 &&
              strstr(line, " bell_passed=") && strstr(line, " bell_performed=") &&
              strstr(line, " min_chsh=") && strstr(line, " avg_chsh=") &&
              strstr(line, " requests="),
              "raw QRNG 16 header carries status tokens ('%s')", line);
        CHECK(total == (long)strlen(line) + 1 + 16,
              "raw QRNG 16 sends header + exactly 16 bytes (%ld total)", total);
    }

    /* METRICS: QRNG counters.  Process-wide, so >=. */
    char *metrics = NULL;
    rc = moonlab_control_submit_metrics("127.0.0.1", port, &metrics);
    CHECK(rc == 0 && metrics, "METRICS scrape rc=%d", rc);
    if (metrics) {
        long c_qrng = parse_count(metrics, "moonlab_control_requests_total{verb=\"QRNG\"} ");
        long c_bytes = parse_count(metrics, "\nmoonlab_control_qrng_bytes_total ");
        long c_fail = parse_count(metrics, "\nmoonlab_control_qrng_failed_total ");
        /* 3 helper draws + 8 raw refusals + 1 raw draw. */
        CHECK(c_qrng >= 12, "QRNG request counter >= 12 (got %ld)", c_qrng);
        CHECK(c_bytes >= 32 + 32 + MOONLAB_CONTROL_MAX_QRNG_BYTES + 16,
              "qrng_bytes_total >= %d (got %ld)",
              32 + 32 + MOONLAB_CONTROL_MAX_QRNG_BYTES + 16, c_bytes);
        CHECK(c_fail == 0, "qrng_failed_total == 0 (got %ld)", c_fail);
        CHECK(strstr(metrics, "moonlab_control_requests_total{verb=\"CIRCUIT\"}") != NULL,
              "existing CIRCUIT counter still exposed");
    }
    free(metrics);

    moonlab_control_server_shutdown(srv);
    pthread_join(tid, NULL);
    moonlab_control_server_close(srv);

    /* ---------------- authenticated server ---------------- */
    static const uint8_t secret[32] = {
        0x6d, 0x6f, 0x6f, 0x6e, 0x6c, 0x61, 0x62, 0x2d, 0x71, 0x72, 0x6e, 0x67,
        0x2d, 0x74, 0x65, 0x73, 0x74, 0x2d, 0x73, 0x65, 0x63, 0x72, 0x65, 0x74,
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08 };
    static const uint8_t wrong[32] = { 0x42 };
    srv = NULL;
    rc = moonlab_control_server_open("127.0.0.1", 0, &srv, &port);
    CHECK(rc == 0 && srv, "open auth server rc=%d", rc);
    if (!srv) return 1;
    rc = moonlab_control_server_set_secret(srv, secret, sizeof(secret));
    CHECK(rc == 0, "set_secret rc=%d", rc);
    ra.server = srv;
    ra.rc = 0;
    pthread_create(&tid, NULL, run_thread, &ra);
    settle();

    memset(a, 0xAA, sizeof(a));
    rc = moonlab_control_request_qrng("127.0.0.1", port, NULL, 0, a, sizeof(a), NULL);
    uint8_t zero[32] = { 0 };
    CHECK(rc == MOONLAB_CONTROL_REJECTED, "no secret -> REJECTED (rc=%d)", rc);
    CHECK(memcmp(a, zero, sizeof(a)) == 0, "refused draw leaves output zeroed");
    rc = moonlab_control_request_qrng("127.0.0.1", port, wrong, sizeof(wrong), a, sizeof(a), NULL);
    CHECK(rc == MOONLAB_CONTROL_REJECTED, "wrong secret -> REJECTED (rc=%d)", rc);
    {
        char line[160];
        (void)raw_exchange(port, "QRNG 32\n", line, sizeof(line));
        CHECK(strncmp(line, "ERR -405 missing AUTH", 21) == 0,
              "raw unauthenticated QRNG -> '%s'", line);
        /* A token for "QRNG 32\n" does not authorise "QRNG 64\n". */
        uint8_t tok[32];
        moonlab_control_hmac_sha3_256(secret, sizeof(secret),
                                      (const uint8_t *)"QRNG 32\n", 8, tok);
        char wire[160];
        int off = snprintf(wire, sizeof(wire), "AUTH ");
        for (int i = 0; i < 32; i++) off += snprintf(wire + off, sizeof(wire) - (size_t)off, "%02x", tok[i]);
        snprintf(wire + off, sizeof(wire) - (size_t)off, "\nQRNG 64\n");
        (void)raw_exchange(port, wire, line, sizeof(line));
        CHECK(strncmp(line, "ERR -405 bad token", 18) == 0,
              "token bound to the byte count -> '%s'", line);
    }
    rc = moonlab_control_request_qrng("127.0.0.1", port, secret, sizeof(secret),
                                      a, sizeof(a), &st);
    CHECK(rc == MOONLAB_CONTROL_OK, "right secret -> OK (rc=%d)", rc);
    CHECK(memcmp(a, zero, sizeof(a)) != 0, "authenticated draw is non-zero");
    CHECK(st.bell_tests_passed == st.bell_tests_performed && st.minimum_chsh > 2.0,
          "authenticated draw carries a healthy status");

    /* Admission hook sees QRNG + byte count and can refuse it. */
    rc = moonlab_control_server_set_admission_hook(srv, refuse_qrng_hook, NULL);
    CHECK(rc == 0, "set_admission_hook rc=%d", rc);
    rc = moonlab_control_request_qrng("127.0.0.1", port, secret, sizeof(secret),
                                      a, 24, NULL);
    CHECK(rc == MOONLAB_CONTROL_REJECTED, "hook-refused QRNG -> REJECTED (rc=%d)", rc);
    CHECK(g_hook_calls == 1 && strcmp(g_hook_last_verb, "QRNG") == 0 &&
          g_hook_last_shots == 24,
          "hook saw verb=QRNG nbytes=24 (calls=%d verb=%s n=%d)",
          g_hook_calls, g_hook_last_verb, g_hook_last_shots);

    moonlab_control_server_shutdown(srv);
    pthread_join(tid, NULL);
    moonlab_control_server_close(srv);

    fprintf(stdout, "\n%s (%d failure%s)\n",
            failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
