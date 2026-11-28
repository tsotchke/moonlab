/* Moonlab ABI detection and shim diagnostics. Copyright (c) 2024-2026 tsotchke. MIT. */
#include "moonlab_eshkol_internal.h"

/* =========================================================================
 * 0. ABI Introspection Implementation
 * ========================================================================= */

int64_t ml_esk_abi_version_packed(void) {
    int maj = 0, min = 0, pat = 0;
    moonlab_abi_version(&maj, &min, &pat);
    return (int64_t)maj * 10000LL + (int64_t)min * 100LL + (int64_t)pat;
}

int32_t ml_esk_abi_version(int32_t* major, int32_t* minor, int32_t* patch) {
    int maj = 0, min = 0, pat = 0;
    moonlab_abi_version(&maj, &min, &pat);
    if (major) *major = (int32_t)maj;
    if (minor) *minor = (int32_t)min;
    if (patch) *patch = (int32_t)pat;
    return 0;
}

int64_t ml_esk_runtime_feature_flags(void) {
    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    if (moonlab_get_runtime_capabilities(&caps) != 0) return -1;
    return (int64_t)caps.feature_flags;
}

int32_t ml_esk_runtime_max_qubits(void) {
    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    if (moonlab_get_runtime_capabilities(&caps) != 0) return -1;
    return (int32_t)caps.max_qubits;
}

int32_t ml_esk_runtime_state_dtype(void) {
    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    if (moonlab_get_runtime_capabilities(&caps) != 0) return -1;
    return (int32_t)caps.state_dtype;
}

int32_t ml_esk_last_error(char* buf, int64_t buf_size) {
    if (!buf || buf_size <= 0) return -1;
    size_t len = strlen(ml_esk_internal_last_error);
    size_t copy = len < (size_t)(buf_size - 1) ? len : (size_t)(buf_size - 1);
    memcpy(buf, ml_esk_internal_last_error, copy);
    buf[copy] = '\0';
    return (int32_t)copy;
}

const char* ml_esk_status_string(int32_t module_id, int32_t status_code) {
    return moonlab_status_string((int)module_id, (int)status_code);
}
