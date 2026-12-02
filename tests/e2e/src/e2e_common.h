#ifndef MOONLAB_E2E_COMMON_H
#define MOONLAB_E2E_COMMON_H

#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    const char* id;
    int (*fn)(char* detail, size_t detail_cap);
} e2e_case_t;

static inline void e2e_set_detail(char* buf, size_t cap, const char* fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
    for (size_t i = 0; buf[i] != '\0'; ++i) {
        if (buf[i] == '\n' || buf[i] == '\r') buf[i] = ' ';
        if (buf[i] == '"') buf[i] = '\'';
    }
}

#define E2E_FAIL(detail, cap, ...) do { \
    e2e_set_detail((detail), (cap), __VA_ARGS__); \
    return 1; \
} while (0)

#define E2E_CHECK(cond, detail, cap, ...) do { \
    if (!(cond)) { \
        e2e_set_detail((detail), (cap), __VA_ARGS__); \
        return 1; \
    } \
} while (0)

/* Return code 2 signals UNSUPPORTED_PLATFORM (e.g. shared lib not built when static-only). */
#define E2E_RC_PASS 0
#define E2E_RC_FAIL 1
#define E2E_RC_UNSUPPORTED 2
#define E2E_RC_PENDING 3

static inline int e2e_run_cli(int argc, char** argv, const e2e_case_t* cases, size_t n_cases) {
    const char* target = NULL;
    int run_all = 0;
    int list_only = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--list") == 0) {
            list_only = 1;
        } else if (strcmp(argv[i], "--all") == 0) {
            run_all = 1;
        } else if (strcmp(argv[i], "--test") == 0 && i + 1 < argc) {
            target = argv[++i];
        }
    }

    if (list_only) {
        for (size_t i = 0; i < n_cases; ++i) {
            printf("%s\n", cases[i].id);
        }
        return 0;
    }

    if (!run_all && !target) {
        run_all = 1;
    }

    int any_found = 0;
    int failures = 0;
    for (size_t i = 0; i < n_cases; ++i) {
        if (target && strcmp(cases[i].id, target) != 0) continue;
        any_found = 1;
        char detail[512] = "ok";
        int rc = cases[i].fn(detail, sizeof(detail));
        const char* st = "PASS";
        if (rc == E2E_RC_UNSUPPORTED) {
            st = "UNSUPPORTED_PLATFORM";
        } else if (rc == E2E_RC_PENDING) {
            st = "PENDING_MERGE";
        } else if (rc != 0) {
            st = "FAIL";
            failures++;
        }
        printf("E2E_CASE id=%s status=%s detail=\"%s\"\n", cases[i].id, st, detail);
        fflush(stdout);
    }

    if (target && !any_found) {
        fprintf(stderr, "Unknown test id: %s\n", target);
        return 2;
    }
    return failures == 0 ? 0 : 1;
}

#endif /* MOONLAB_E2E_COMMON_H */
