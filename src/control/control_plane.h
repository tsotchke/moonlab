/**
 * @file    control_plane.h
 * @brief   Minimal TCP control plane for remote circuit execution.
 *
 * Built on top of the v0.8.3 moonlab-circuit v1 wire format.  POSIX
 * sockets only -- no HTTP, no protobuf, no gRPC.  One request per
 * connection, length-prefixed binary, server is single-threaded.
 *
 * Wire protocol (server side, ASCII header + binary body):
 *
 *   Request (probability mode, v0.8.7+):
 *              `CIRCUIT <bytes>\n<bytes-of-moonlab-circuit-v1-text>`
 *
 *   Request (shots mode, v0.8.11+):
 *              `SHOTS <num_shots> <bytes>\n<bytes-of-...>`
 *
 *   Response on probability success:
 *              `OK <num_probabilities>\n<num_probabilities * 8 bytes of
 *               little-endian IEEE-754 doubles>`
 *
 *   Response on shots success:
 *              `SAMPLES <num_shots>\n<num_shots * 8 bytes of
 *               little-endian uint64 bitstring outcomes>`
 *
 *   Request (health probe, v0.8.21+):
 *              `HEALTH\n`
 *
 *   Response (health):
 *              `OK alive\n`
 *
 *   Request (conditioned QRNG draw, wire v1.2+):
 *              `QRNG <nbytes>\n`            (1 <= nbytes <= 4096, no body)
 *
 *   Response (QRNG):
 *              `QRNG <nbytes> caps=<hex16> requests=<u64>
 *               bell_passed=<u64> bell_performed=<u64>
 *               min_chsh=<float> avg_chsh=<float>\n<nbytes raw bytes>`
 *              (one header line; wrapped here for width)
 *
 *   Response on failure:
 *              `ERR <status_code> <message>\n`
 *
 * Client and server live in the same TU so future swap-in transports
 * (TLS, HTTP/2) only need to replace the two send/recv helpers.
 *
 * @since v0.8.7
 */

#ifndef MOONLAB_CONTROL_PLANE_H
#define MOONLAB_CONTROL_PLANE_H

#include "../applications/moonlab_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Status codes drawn from the
 *  `MOONLAB_STATUS_ERR_MODULE_BASE - 400..` band. */
#define MOONLAB_CONTROL_OK            ( 0)
#define MOONLAB_CONTROL_BAD_ARG       (-401)
#define MOONLAB_CONTROL_OOM           (-402)
#define MOONLAB_CONTROL_IO_ERROR      (-403) /**< socket I/O failure. */
#define MOONLAB_CONTROL_PROTOCOL      (-404) /**< malformed wire frame. */
#define MOONLAB_CONTROL_REJECTED      (-405) /**< server rejected the circuit. */
#define MOONLAB_CONTROL_TIMEOUT       (-406)
#define MOONLAB_CONTROL_RATE_LIMITED  (-408) /**< client tripped per-IP rate limit. */
#define MOONLAB_CONTROL_SERVER_BUSY   (-409) /**< server at concurrent-cap; try again later. */

/** Control-plane line-protocol version.  v1.1 adds attributable SHOTS
 * requests: an optional 64-bit seed on the request and the effective seed in
 * the SAMPLES response header.  v1.2 adds the QRNG verb (conditioned bytes
 * from moonlab_qrng_bytes plus the live QRNG status). */
#define MOONLAB_CONTROL_PROTOCOL_VERSION_MAJOR 1
#define MOONLAB_CONTROL_PROTOCOL_VERSION_MINOR 2

/** Largest `nbytes` a single `QRNG <nbytes>` request may ask for (wire v1.2).
 * Larger requests are refused with `ERR -401`; draw in chunks instead. */
#define MOONLAB_CONTROL_MAX_QRNG_BYTES 4096

/**
 * @brief Run a single-shot, blocking control-plane server on
 *        `host`:`port`.  Returns after one client interaction, or
 *        after `max_iters` request/response cycles.
 *
 * @param[in]  host          Bind address, e.g. "127.0.0.1" or "0.0.0.0".
 * @param[in]  port          TCP port number.
 * @param[in]  max_iters     Number of request/response cycles to serve
 *                           before returning.  Use 1 for unit-test mode,
 *                           >=2 for soak tests, INT_MAX for daemon mode.
 * @param[out] out_port      Optional.  When `port == 0` the OS chooses a
 *                           port; on success this is filled with the
 *                           actual bound port.  Pass NULL to ignore.
 *
 * @return MOONLAB_CONTROL_OK if every cycle completed (or no client
 *         connected before SIGINT), or a negative code on bind/accept
 *         failure.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_serve(const char *host,
                      uint16_t    port,
                      int         max_iters,
                      uint16_t   *out_port);

/**
 * @brief Submit a moonlab-circuit v1 text payload to a control-plane
 *        server and collect the probability vector.
 *
 * @param[in]  host          Server hostname / IP literal.
 * @param[in]  port          TCP port.
 * @param[in]  circuit_text  NUL-terminated serialized circuit.
 * @param[in]  text_len      Bytes in `circuit_text`; pass 0 to use
 *                           `strlen`.
 * @param[out] out_probs     On success, points to a malloc'd buffer of
 *                           `2^num_qubits` doubles.  Caller frees with
 *                           `free`.
 * @param[out] out_num       On success, the length of `*out_probs`.
 *
 * @return MOONLAB_CONTROL_OK on success or a negative code.
 *         On any failure, `*out_probs` is left NULL and `*out_num` 0.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_submit_circuit(const char *host,
                               uint16_t    port,
                               const char *circuit_text,
                               size_t      text_len,
                               double    **out_probs,
                               size_t     *out_num);

/**
 * @brief Submit a circuit and request `num_shots` measurement
 *        samples rather than the full probability vector.  Returned
 *        outcomes are bitstring integers (least-significant bit =
 *        qubit 0); use bit tests against the result to score events.
 *
 * Since v0.8.11.
 *
 * @return MOONLAB_CONTROL_OK on success or a negative code.
 *         On any failure, `*out_outcomes` is left NULL.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_submit_circuit_shots(const char *host,
                                     uint16_t    port,
                                     const char *circuit_text,
                                     size_t      text_len,
                                     int         num_shots,
                                     uint64_t  **out_outcomes,
                                     size_t     *out_num);

/**
 * @brief Submit a SHOTS request with an attributable reproducibility seed.
 *
 * The v1.1 wire form is
 * `SHOTS <shots> <bytes> seed=<16 lowercase hex digits>`.  A non-zero
 * @p rng_seed requests that exact seed.  Passing zero preserves clock-based
 * assignment, but the server still returns the effective non-zero seed in
 * `SAMPLES <shots> seed=<hex64>` so the run can be replayed.
 *
 * This entry point fails with MOONLAB_CONTROL_PROTOCOL if the peer omits the
 * seed from its response (for example, a pre-v1.1 server that accepted but
 * ignored the additive request token).  The legacy
 * moonlab_control_submit_circuit_shots() remains source/ABI compatible and
 * accepts both old and new response headers.
 *
 * @param[out] out_effective_seed  Effective server seed on success.  May be
 *                                NULL when the caller already knows the seed.
 * @return MOONLAB_CONTROL_OK on success or a negative code.
 * @stability beta
 * @since 1.2.1
 */
MOONLAB_API int
moonlab_control_submit_circuit_shots_seeded(const char *host,
                                            uint16_t    port,
                                            const char *circuit_text,
                                            size_t      text_len,
                                            int         num_shots,
                                            uint64_t    rng_seed,
                                            uint64_t  **out_outcomes,
                                            size_t     *out_num,
                                            uint64_t   *out_effective_seed);

/* ------------------------------------------------------------------
 * Server lifecycle handle (since v0.8.13).
 *
 * Two-phase API for production deployment:
 *   1. `moonlab_control_server_open`  creates the listener (returns
 *      immediately; the OS-chosen port is filled into `out_port`).
 *   2. `moonlab_control_server_run`   blocks serving on the calling
 *      thread until shutdown is signalled or max_iters connections
 *      have been served.
 *   3. `moonlab_control_server_shutdown` may be called from any
 *      thread (or a signal handler) to wake the accept() in progress.
 *   4. `moonlab_control_server_close` releases the listener handle.
 *
 * The legacy `moonlab_control_serve` is still supported and is now
 * implemented atop these primitives.
 * ------------------------------------------------------------------ */

typedef struct moonlab_control_server moonlab_control_server_t;

/**
 * @brief Create + bind a control-plane listener without blocking.
 *
 * @param[in]  host       Bind address (e.g. "127.0.0.1" or "0.0.0.0").
 * @param[in]  port       TCP port; pass 0 to let the OS choose.
 * @param[out] out_server Owned handle.  Free via close().
 * @param[out] out_port   Optional.  Bound port (useful when port=0).
 *
 * @return MOONLAB_CONTROL_OK on success or a negative code.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_open(const char                 *host,
                            uint16_t                    port,
                            moonlab_control_server_t  **out_server,
                            uint16_t                   *out_port);

/**
 * @brief Block serving on this thread until shutdown is signalled or
 *        `max_iters` connections have been served, whichever comes
 *        first.  Each accepted connection is dispatched to its own
 *        pthread; the function joins every worker before returning.
 *
 * @param[in]  server     Handle from `moonlab_control_server_open`.
 * @param[in]  max_iters  Max accepted connections.  Use `INT_MAX` for
 *                        daemon mode.
 *
 * @return MOONLAB_CONTROL_OK on clean shutdown, negative on I/O error.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_run(moonlab_control_server_t *server,
                           int                       max_iters);

/**
 * @brief Signal a running server to stop after the current request.
 *        Thread-safe and safe to call from a signal handler (writes a
 *        single byte to a self-pipe; no malloc, no printf).
 * @stability evolving
 */
MOONLAB_API void
moonlab_control_server_shutdown(moonlab_control_server_t *server);

/**
 * @brief Release listener + self-pipe; idempotent on NULL.
 * @stability evolving
 */
MOONLAB_API void
moonlab_control_server_close(moonlab_control_server_t *server);

/* ------------------------------------------------------------------
 * Authentication (since v0.8.15).
 *
 * Optional HMAC-SHA3-256 shared-secret token.  When a server is
 * configured with a non-empty secret, every request must arrive with
 * an `AUTH <hex-token>` line *before* the verb line:
 *
 *   AUTH 64-hex-char-HMAC\n
 *   CIRCUIT <bytes>\n<body>
 *
 * The token is `HMAC-SHA3-256(secret, verb-line)` -- i.e. the secret
 * is keyed across the second line, which itself carries the body
 * length.  An attacker who replays the wire then mutates the body
 * length will mismatch the HMAC and be rejected.  Tokens are
 * compared in constant time.
 *
 * The default (NULL or empty `secret`) is the legacy unauthenticated
 * mode for backward compatibility with the v0.8.7..v0.8.14 wire.
 * Set the env var `MOONLAB_CONTROL_SECRET` on the server to require
 * authentication; pass the same secret to the client via
 * `moonlab_control_submit_*_auth`.
 * ------------------------------------------------------------------ */

/**
 * @brief Set / clear the HMAC shared secret for this server.
 *        Pass NULL or empty `secret` to disable authentication.
 *        Safe to call after `open()` but before `run()`.
 *
 * @return MOONLAB_CONTROL_OK or MOONLAB_CONTROL_BAD_ARG.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_set_secret(moonlab_control_server_t *server,
                                  const uint8_t            *secret,
                                  size_t                    secret_len);

/**
 * @brief Submit a circuit with an HMAC-SHA3-256 authentication token.
 *        Pass `secret = NULL` / `secret_len = 0` to fall back to the
 *        unauthenticated path (equivalent to
 *        `moonlab_control_submit_circuit`).
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_submit_circuit_auth(const char    *host,
                                    uint16_t       port,
                                    const uint8_t *secret,
                                    size_t         secret_len,
                                    const char    *circuit_text,
                                    size_t         text_len,
                                    double       **out_probs,
                                    size_t        *out_num);

/**
 * @brief Like `moonlab_control_submit_circuit_auth` but carries an
 *        optional tenant identifier in the AUTH line so the server's
 *        scheduler completion hook can attribute the run to a
 *        billing account.
 *
 *        Wire format (since v1.0.3):
 *
 *            AUTH <tenant_id>:<64-hex-HMAC>\n
 *            CIRCUIT <bytes>\n<body>
 *
 *        `tenant_id` may be at most 63 chars, drawn from
 *        `[A-Za-z0-9_.-]`.  Pass NULL or empty to use the legacy
 *        bare-token form (equivalent to
 *        `moonlab_control_submit_circuit_auth`).  The HMAC is
 *        computed over the verb line as before; the tenant_id is
 *        plumbed through to the scheduler's thread-local request
 *        context for the duration of the run.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_submit_circuit_auth_tenant(const char    *host,
                                           uint16_t       port,
                                           const char    *tenant_id,
                                           const uint8_t *secret,
                                           size_t         secret_len,
                                           const char    *circuit_text,
                                           size_t         text_len,
                                           double       **out_probs,
                                           size_t        *out_num);

/**
 * @brief Compute HMAC-SHA3-256(secret, msg).  Public so binding-language
 *        clients can construct the AUTH token themselves when they want
 *        to handle the socket directly rather than going through
 *        @ref moonlab_control_submit_circuit_auth.  Output is 32 bytes.
 * @stability evolving
 */
MOONLAB_API void
moonlab_control_hmac_sha3_256(const uint8_t *secret, size_t secret_len,
                              const uint8_t *msg,    size_t msg_len,
                              uint8_t        out_digest[32]);

/* ------------------------------------------------------------------
 * TLS transport (since v0.8.17, gated by `MOONLAB_HAVE_TLS`).
 *
 * Wraps each connection in OpenSSL TLS 1.3.  HMAC auth still applies
 * inside the encrypted channel.  Server is configured with a PEM
 * certificate + private key; client either pins a CA bundle or runs
 * with `insecure = 1` for dev / self-signed certificates.
 *
 * `moonlab_control_*` calls return `MOONLAB_CONTROL_BAD_ARG` when the
 * shared library was built without `QSIM_ENABLE_TLS=ON`.
 * ------------------------------------------------------------------ */

/** @brief Status: TLS handshake / cert load / verification failure. */
#define MOONLAB_CONTROL_TLS_ERROR     (-407)

/**
 * @brief Configure the server to wrap every accepted connection in TLS.
 *        Loads the certificate + private key from PEM files.  Pass
 *        NULL for both to disable TLS on a previously configured server.
 *
 * @return MOONLAB_CONTROL_OK or a negative code.  Returns
 *         MOONLAB_CONTROL_BAD_ARG if the library was built without TLS.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_use_tls(moonlab_control_server_t *server,
                               const char               *cert_path,
                               const char               *key_path);

/**
 * @brief Require every incoming client to present a TLS certificate
 *        signed by the CA at @p client_ca_path (since v0.8.19).
 *        Composes with @ref moonlab_control_server_use_tls -- you must
 *        configure the server cert first.  Pass NULL to disable the
 *        client-cert requirement.
 *
 * @return MOONLAB_CONTROL_OK or a negative code.
 *         MOONLAB_CONTROL_BAD_ARG if the library was built without TLS
 *         or `use_tls()` has not been called yet.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_require_client_cert(moonlab_control_server_t *server,
                                           const char               *client_ca_path);

/**
 * @brief Configure a per-source-IP rate limit (since v0.8.21).
 *        Uses a token bucket: each IP gets `burst` initial tokens and
 *        regenerates `rate_rps` tokens per second.  A request when the
 *        bucket is empty receives `ERR -408 rate limited`.
 *
 *        Pass `rate_rps = 0` to disable rate limiting (default).
 *
 * @return MOONLAB_CONTROL_OK or MOONLAB_CONTROL_BAD_ARG.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_set_rate_limit(moonlab_control_server_t *server,
                                      int rate_rps,
                                      int burst);

/**
 * @brief Set the per-request socket timeout in seconds (since v0.8.26).
 *        Applies to recv() on the body and send() on the response;
 *        also protects against a hostile client that opens a connection
 *        and never sends a verb line.  Default 0 = no timeout (legacy).
 *
 * @return MOONLAB_CONTROL_OK or MOONLAB_CONTROL_BAD_ARG.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_set_request_timeout(moonlab_control_server_t *server,
                                           int timeout_secs);

/**
 * @brief Cap the number of concurrent in-flight requests (since v0.9.0).
 *        When the worker pool is at capacity any new accepted client
 *        receives `ERR -409 server busy\n` and the connection is
 *        closed.  Pass `max_concurrent = 0` to disable the ceiling.
 *
 *        Caps coexist with the per-IP rate limiter (v0.8.21): the rate
 *        limiter bounds per-source request rate; this cap bounds total
 *        in-flight server work.  Both can be active simultaneously.
 *
 * @return MOONLAB_CONTROL_OK or MOONLAB_CONTROL_BAD_ARG.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_set_max_concurrent(moonlab_control_server_t *server,
                                          int max_concurrent);

/* ------------------------------------------------------------------
 * Admission hook (since v1.0.3)
 *
 * Private overlays use this to enforce per-tenant policy BEFORE the
 * server runs the job:
 *
 *   - daily / monthly shot quotas
 *   - per-tenant rate limits (beyond the per-IP one)
 *   - paid-tier gating ("free tier cannot run > 16 qubits")
 *   - circuit-size caps
 *   - emergency tenant lockout
 *
 * Public moonlab installs no admission hook by default; every
 * authenticated request that passes the existing HMAC + per-IP rate
 * limit dispatches.  Setting a hook makes its return value an
 * additional gate: the verb handler calls it after parsing the
 * verb header (so it knows num_qubits / num_shots) but before
 * touching the circuit body, and if the hook returns non-zero the
 * server sends `ERR <code> <msg>` and closes.
 *
 * The hook returns a status code (positive integer treated as the
 * `ERR` numeric, zero = allow):
 *
 *   0                                  allow
 *   MOONLAB_CONTROL_RATE_LIMITED       per-tenant rate limit
 *   MOONLAB_CONTROL_REJECTED           tenant rejected (policy)
 *   MOONLAB_CONTROL_BAD_ARG            tenant unknown / malformed
 *   any other negative status          custom overlay-defined code
 *
 * The hook must be thread-safe; the server may call it from
 * multiple connection-handler threads concurrently.
 * ------------------------------------------------------------------ */

/**
 * @brief Admission-hook signature.  `tenant_id` is whatever the
 *        client sent in `AUTH <tenant>:<hmac>` (NULL for legacy
 *        bare-token auth).  `verb` is `"CIRCUIT"`, `"SHOTS"` or
 *        (wire v1.2+) `"QRNG"`.
 *        `num_qubits` and `num_shots` are parsed from the verb
 *        line (`num_shots == 0` for the probabilities-mode
 *        CIRCUIT verb).  For `"QRNG"`, `num_qubits` is -1 and
 *        `num_shots` carries the requested byte count, so a quota
 *        overlay can meter entropy.  `ctx` is the value passed at
 *        register time.
 *
 * @return 0 to allow, a negative status code to refuse.
 */
typedef int (*moonlab_admission_hook_fn)(const char *tenant_id,
                                         const char *verb,
                                         int         num_qubits,
                                         int         num_shots,
                                         void       *ctx);

/**
 * @brief Install an admission hook.  Pass NULL to clear.  Only one
 *        hook is registered at a time.  Thread-safe.
 *
 * @return MOONLAB_CONTROL_OK on success, MOONLAB_CONTROL_BAD_ARG on
 *         NULL server.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_server_set_admission_hook(moonlab_control_server_t  *server,
                                          moonlab_admission_hook_fn  hook,
                                          void                      *ctx);

/**
 * @brief Health-check submit -- sends `HEALTH\n`, expects `OK alive\n`.
 *        Since v0.8.21.  Returns MOONLAB_CONTROL_OK if the server is
 *        reachable and responsive, or a negative status otherwise.
 *        Skips both AUTH and TLS-cert layers so it can be used by a
 *        load-balancer probe before secrets are configured.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_submit_health(const char *host, uint16_t port);

/**
 * @brief Submit the v0.8.23 `METRICS\n` probe and read back a
 *        Prometheus-text-format exposition.  Result is malloc'd and
 *        NUL-terminated; caller `free()`s `*out_text`.
 *
 * Lines emitted:
 *
 *   # HELP moonlab_control_requests_total ...
 *   # TYPE moonlab_control_requests_total counter
 *   moonlab_control_requests_total{verb="CIRCUIT"} 7
 *   moonlab_control_requests_total{verb="SHOTS"}   2
 *   moonlab_control_requests_total{verb="HEALTH"}  120
 *   moonlab_control_requests_total{verb="METRICS"} 1
 *   moonlab_control_requests_total{verb="QRNG"}    4   (wire v1.2+)
 *   moonlab_control_qrng_bytes_total               128 (wire v1.2+)
 *   moonlab_control_rejected_total                 3
 *   moonlab_control_rate_limited_total             7
 *
 * Bypasses AUTH and TLS-cert layers (same justification as HEALTH:
 * monitoring scrapers ought not need credentials).
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_submit_metrics(const char *host, uint16_t port,
                               char **out_text);

/* ------------------------------------------------------------------
 * QRNG entropy verb (wire v1.2, since Moonlab 1.3.0).
 *
 *   AUTH <64-hex HMAC-SHA3-256(secret, "QRNG <nbytes>\n")>\n   (if the
 *                                          server has a secret)
 *   QRNG <nbytes>\n
 *
 * The server draws `nbytes` from the release QRNG path
 * (@ref moonlab_qrng_bytes: health-tested, SHAKE256-conditioned,
 * Bell-epoch gated), then reads @ref moonlab_qrng_get_status and
 * replies
 *
 *   QRNG <nbytes> caps=<16 hex> requests=<u64> bell_passed=<u64>
 *        bell_performed=<u64> min_chsh=<float> avg_chsh=<float>\n
 *   <nbytes raw bytes>
 *
 * It fails closed: if the draw or the status query fails the reply is
 * `ERR -405 qrng unavailable` and no bytes are sent -- there is no
 * fallback generator anywhere on this path.  Status keys are
 * space-separated `key=value` tokens; clients must ignore keys they do
 * not recognise so later minors can add more.
 *
 * The bytes travel in the clear on plain TCP.  Use the TLS transport
 * (or a private link) when the draw must stay confidential.
 * ------------------------------------------------------------------ */

/** QRNG status snapshot carried in a `QRNG` reply header.  Fields mirror
 *  @ref moonlab_qrng_status_t as observed by the server just after the
 *  draw.  @stability beta */
typedef struct {
    uint64_t capabilities;          /**< MOONLAB_QRNG_CAP_* bitset. */
    uint64_t conditioned_requests;  /**< Server-process conditioned draws. */
    uint64_t bell_tests_passed;     /**< Bell epoch gates accepted. */
    uint64_t bell_tests_performed;  /**< Bell epoch gates run. */
    double   minimum_chsh;          /**< Lowest simulated CHSH value. */
    double   average_chsh;          /**< Mean simulated CHSH value. */
} moonlab_control_qrng_status_t;

/**
 * @brief Draw @p nbytes of conditioned QRNG output from a remote
 *        control-plane server over plain TCP.
 *
 * @param[in]  host        Server hostname / IP literal.
 * @param[in]  port        TCP port.
 * @param[in]  secret      HMAC secret, or NULL / @p secret_len 0 for an
 *                         unauthenticated server.
 * @param[in]  secret_len  Bytes in @p secret (at most 256).
 * @param[out] out_bytes   Caller buffer of at least @p nbytes bytes.
 * @param[in]  nbytes      1 .. MOONLAB_CONTROL_MAX_QRNG_BYTES.
 * @param[out] out_status  Optional; the server's QRNG status after the
 *                         draw.  May be NULL.
 *
 * @return MOONLAB_CONTROL_OK on success; MOONLAB_CONTROL_BAD_ARG for a
 *         bad argument; MOONLAB_CONTROL_REJECTED when the server replied
 *         ERR (auth refused, QRNG unavailable, admission refused);
 *         MOONLAB_CONTROL_RATE_LIMITED / MOONLAB_CONTROL_SERVER_BUSY for
 *         those refusals; MOONLAB_CONTROL_PROTOCOL for a malformed reply
 *         (including a byte count different from @p nbytes).  On any
 *         failure @p out_bytes is zeroed and must not be used.
 * @stability beta
 * @since 1.3.0
 */
MOONLAB_API int
moonlab_control_request_qrng(const char                     *host,
                             uint16_t                        port,
                             const uint8_t                  *secret,
                             size_t                          secret_len,
                             uint8_t                        *out_bytes,
                             size_t                          nbytes,
                             moonlab_control_qrng_status_t  *out_status);

/**
 * @brief Submit a circuit over a TLS-wrapped connection.
 *
 * @param[in]  ca_path   Optional CA bundle to pin against the server's
 *                       certificate.  Pass NULL when `insecure = 1`.
 * @param[in]  insecure  Set to 1 to skip peer verification (development /
 *                       self-signed certs).  Production deployments
 *                       should set 0 and supply `ca_path`.
 * @param[in]  secret / secret_len  Optional HMAC auth (matches the
 *                       v0.8.15 / v0.8.16 in-band AUTH prelude).
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_submit_circuit_tls(const char    *host,
                                   uint16_t       port,
                                   const char    *ca_path,
                                   int            insecure,
                                   const uint8_t *secret,
                                   size_t         secret_len,
                                   const char    *circuit_text,
                                   size_t         text_len,
                                   double       **out_probs,
                                   size_t        *out_num);

/**
 * @brief mTLS client variant -- presents a client cert + key in
 *        addition to the server-CA pin.  Required when the server
 *        was configured with @ref moonlab_control_server_require_client_cert.
 *        Since v0.8.19.
 *
 * @param[in] client_cert_path  PEM client certificate (signed by the
 *                              CA the server is configured to trust).
 * @param[in] client_key_path   PEM client private key.
 * @stability evolving
 */
MOONLAB_API int
moonlab_control_submit_circuit_mtls(const char    *host,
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
                                    size_t        *out_num);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_CONTROL_PLANE_H */
