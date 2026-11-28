#ifndef MOONLAB_NODE_HANDLE_LOCK_H
#define MOONLAB_NODE_HANDLE_LOCK_H

#include <node_api.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

typedef struct ml_handle_guard {
    _Atomic uint32_t active_writers;
    _Atomic uint32_t active_readers;
    bool disposed;
} ml_handle_guard_t;

static inline void ml_guard_init(ml_handle_guard_t* g) {
    atomic_init(&g->active_writers, 0u);
    atomic_init(&g->active_readers, 0u);
    g->disposed = false;
}

static inline napi_status ml_throw_coded_error(napi_env env, const char* code, const char* msg) {
    napi_value err_code = NULL;
    napi_value err_msg = NULL;
    napi_value err_obj = NULL;
    if (napi_create_string_utf8(env, code, NAPI_AUTO_LENGTH, &err_code) != napi_ok ||
        napi_create_string_utf8(env, msg, NAPI_AUTO_LENGTH, &err_msg) != napi_ok ||
        napi_create_error(env, err_code, err_msg, &err_obj) != napi_ok) {
        return napi_throw_error(env, code, msg);
    }
    return napi_throw(env, err_obj);
}

static inline napi_value ml_create_coded_error(napi_env env, const char* code, const char* msg) {
    napi_value err_code = NULL;
    napi_value err_msg = NULL;
    napi_value err_obj = NULL;
    napi_create_string_utf8(env, code, NAPI_AUTO_LENGTH, &err_code);
    napi_create_string_utf8(env, msg, NAPI_AUTO_LENGTH, &err_msg);
    napi_create_error(env, err_code, err_msg, &err_obj);
    return err_obj;
}

static inline bool ml_guard_check_sync_write(napi_env env, const ml_handle_guard_t* g) {
    if (g->disposed) {
        ml_throw_coded_error(env, "MOONLAB_ERR_DISPOSED", "MOONLAB_ERR_DISPOSED: Handle has been disposed");
        return false;
    }
    if (atomic_load(&g->active_writers) != 0u || atomic_load(&g->active_readers) != 0u) {
        ml_throw_coded_error(env, "MOONLAB_ERR_BUSY", "MOONLAB_ERR_BUSY: Handle busy: async operation in flight");
        return false;
    }
    return true;
}

static inline bool ml_guard_check_sync_read(napi_env env, const ml_handle_guard_t* g) {
    if (g->disposed) {
        ml_throw_coded_error(env, "MOONLAB_ERR_DISPOSED", "MOONLAB_ERR_DISPOSED: Handle has been disposed");
        return false;
    }
    if (atomic_load(&g->active_writers) != 0u) {
        ml_throw_coded_error(env, "MOONLAB_ERR_BUSY", "MOONLAB_ERR_BUSY: Handle busy: async operation in flight");
        return false;
    }
    return true;
}

static inline bool ml_guard_begin_async_write(
    napi_env env, ml_handle_guard_t* g, napi_value js_handle, napi_ref* out_ref, napi_value* out_rejected_promise
) {
    if (g->disposed) {
        napi_deferred def;
        napi_create_promise(env, &def, out_rejected_promise);
        napi_reject_deferred(env, def,
            ml_create_coded_error(env, "MOONLAB_ERR_DISPOSED", "MOONLAB_ERR_DISPOSED: Handle has been disposed"));
        return false;
    }
    if (atomic_load(&g->active_writers) != 0u || atomic_load(&g->active_readers) != 0u) {
        napi_deferred def;
        napi_create_promise(env, &def, out_rejected_promise);
        napi_reject_deferred(env, def,
            ml_create_coded_error(env, "MOONLAB_ERR_BUSY", "MOONLAB_ERR_BUSY: Handle busy: async operation in flight"));
        return false;
    }
    atomic_fetch_add(&g->active_writers, 1u);
    if (out_ref && js_handle) {
        napi_create_reference(env, js_handle, 1, out_ref);
    }
    return true;
}

static inline void ml_guard_end_async_write(napi_env env, ml_handle_guard_t* g, napi_ref ref) {
    atomic_fetch_sub(&g->active_writers, 1u);
    if (ref) {
        napi_delete_reference(env, ref);
    }
}

static inline bool ml_guard_begin_async_read(
    napi_env env, ml_handle_guard_t* g, napi_value js_handle, napi_ref* out_ref, napi_value* out_rejected_promise
) {
    if (g->disposed) {
        napi_deferred def;
        napi_create_promise(env, &def, out_rejected_promise);
        napi_reject_deferred(env, def,
            ml_create_coded_error(env, "MOONLAB_ERR_DISPOSED", "MOONLAB_ERR_DISPOSED: Handle has been disposed"));
        return false;
    }
    if (atomic_load(&g->active_writers) != 0u) {
        napi_deferred def;
        napi_create_promise(env, &def, out_rejected_promise);
        napi_reject_deferred(env, def,
            ml_create_coded_error(env, "MOONLAB_ERR_BUSY", "MOONLAB_ERR_BUSY: Handle busy: async operation in flight"));
        return false;
    }
    atomic_fetch_add(&g->active_readers, 1u);
    if (out_ref && js_handle) {
        napi_create_reference(env, js_handle, 1, out_ref);
    }
    return true;
}

static inline void ml_guard_end_async_read(napi_env env, ml_handle_guard_t* g, napi_ref ref) {
    atomic_fetch_sub(&g->active_readers, 1u);
    if (ref) {
        napi_delete_reference(env, ref);
    }
}

#endif /* MOONLAB_NODE_HANDLE_LOCK_H */
