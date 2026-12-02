cmake_minimum_required(VERSION 3.16)
project(moonlab_e2e LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CheckCSourceCompiles)

set(_moonlab_hints
    "$ENV{MOONLAB_LIB_DIR}"
    "${MOONLAB_LIB_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../build-e2e-lib"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../build"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../build_release")

find_library(MOONLAB_QUANTUMSIM
    NAMES quantumsim libquantumsim
    HINTS ${_moonlab_hints}
    NO_DEFAULT_PATH)
if(NOT MOONLAB_QUANTUMSIM)
    find_library(MOONLAB_QUANTUMSIM NAMES quantumsim libquantumsim)
endif()
if(NOT MOONLAB_QUANTUMSIM)
    message(FATAL_ERROR
        "libquantumsim not found. Pass -DMOONLAB_LIB_DIR=<dir> or set MOONLAB_LIB_DIR.")
endif()

get_filename_component(_moonlab_libdir "${MOONLAB_QUANTUMSIM}" DIRECTORY)
set(_moonlab_inc_root "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
set(_moonlab_gen_inc "${_moonlab_libdir}/include")

message(STATUS "[e2e] MOONLAB_QUANTUMSIM = ${MOONLAB_QUANTUMSIM}")
message(STATUS "[e2e] _moonlab_libdir    = ${_moonlab_libdir}")

# Detect shared library path for dlopen / LoadLibraryA testing
set(MOONLAB_SHARED_LIB "")
foreach(_cand
    "${_moonlab_libdir}/libquantumsim.so"
    "${_moonlab_libdir}/libquantumsim.dylib"
    "${_moonlab_libdir}/quantumsim.dll"
    "${_moonlab_libdir}/libquantumsim.dll")
    if(EXISTS "${_cand}")
        set(MOONLAB_SHARED_LIB "${_cand}")
        break()
    endif()
endforeach()

set(_is_static_lib OFF)
if(MOONLAB_QUANTUMSIM MATCHES "\\.a$" AND NOT MOONLAB_QUANTUMSIM MATCHES "\\.dll\\.a$")
    set(_is_static_lib ON)
endif()

set(_is_shared_win OFF)
if(WIN32 AND NOT _is_static_lib)
    set(_is_shared_win ON)
endif()

# Collect transitive dependencies when linking static libquantumsim.a (or always safe)
set(_e2e_link_libs "${MOONLAB_QUANTUMSIM}")
find_package(Threads QUIET)
if(Threads_FOUND)
    list(APPEND _e2e_link_libs Threads::Threads)
endif()

find_library(E2E_M_LIB m)
if(E2E_M_LIB)
    list(APPEND _e2e_link_libs "${E2E_M_LIB}")
endif()

if(_is_static_lib)
    if(APPLE)
        find_library(E2E_ACCEL Accelerate)
        if(E2E_ACCEL)
            list(APPEND _e2e_link_libs "${E2E_ACCEL}")
        endif()
    elseif(UNIX)
        foreach(_lap_name lapacke lapack openblas blas)
            find_library(E2E_${_lap_name}_LIB NAMES ${_lap_name})
            if(E2E_${_lap_name}_LIB)
                list(APPEND _e2e_link_libs "${E2E_${_lap_name}_LIB}")
            endif()
        endforeach()
    elseif(WIN32)
        list(APPEND _e2e_link_libs bcrypt)
    endif()

    find_package(OpenMP QUIET)
    if(OpenMP_C_FOUND)
        list(APPEND _e2e_link_libs OpenMP::OpenMP_C)
    endif()

    find_package(OpenSSL QUIET)
    if(OpenSSL_FOUND)
        list(APPEND _e2e_link_libs OpenSSL::SSL OpenSSL::Crypto)
    endif()
endif()

if(WIN32)
    list(APPEND _e2e_link_libs bcrypt)
endif()

# Probe whether non-MOONLAB_API frontier symbols (K1-K6 / D2-D10) link cleanly
# against MOONLAB_QUANTUMSIM (always true on Linux .so / static .a; may be
# false on Windows DLL pre-418958df merge until headers carry MOONLAB_API).
set(CMAKE_REQUIRED_INCLUDES "${_moonlab_inc_root}" "${_moonlab_gen_inc}")
set(CMAKE_REQUIRED_LIBRARIES ${_e2e_link_libs})
if(_is_shared_win)
    set(CMAKE_REQUIRED_DEFINITIONS "-DMOONLAB_USING_SHARED")
else()
    set(CMAKE_REQUIRED_DEFINITIONS "")
endif()

check_c_source_compiles("
#include \"core/pauli_sparse.h\"
#include \"ir/circuit_ir.h\"
#include \"crypto/pqc_suite.h\"
#include \"qec/qldpc_decoders.h\"
#include \"algorithms/tensor_network/tn_frontier.h\"
#include \"algorithms/dynamics/open_systems.h\"
#include \"applications/chip_fab_tcad.h\"
#include \"algorithms/materials/materials_frontier.h\"
#include \"algorithms/chemistry/chemistry_frontier.h\"
#include \"algorithms/sciml/qsp_pde_verify.h\"
#include \"applications/network_hep_bio.h\"
int main(void) {
    void *p1 = (void *)&moonlab_pauli_sum_create;
    void *p2 = (void *)&moonlab_ir_parse_qasm3;
    void *p3 = (void *)&moonlab_slhdsa_keygen;
    void *p4 = (void *)&moonlab_qldpc_decode;
    void *p5 = (void *)&moonlab_ipeps_create;
    void *p6 = (void *)&moonlab_lindblad_evolve;
    void *p7 = (void *)&moonlab_tcad_transmon_solve;
    void *p8 = (void *)&moonlab_dmft_hubbard_bethe;
    void *p9 = (void *)&moonlab_chem_sqd_solve;
    void *p10 = (void *)&moonlab_qsp_eval_wx;
    void *p11 = (void *)&moonlab_net_qkd_rates;
    return (p1 && p2 && p3 && p4 && p5 && p6 && p7 && p8 && p9 && p10 && p11) ? 0 : 1;
}
" MOONLAB_E2E_HAS_FRONTIER_SYMBOLS)

set(CMAKE_REQUIRED_INCLUDES)
set(CMAKE_REQUIRED_LIBRARIES)
set(CMAKE_REQUIRED_DEFINITIONS)

# ----------------------------------------------------------------------------
# 1. e2e_dlopen_abi -- dynamic ABI 1.0.0 loader (dlopen / LoadLibraryA)
# ----------------------------------------------------------------------------
add_executable(e2e_dlopen_abi src/e2e_dlopen_abi.c)
target_include_directories(e2e_dlopen_abi PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${_moonlab_inc_root}"
    "${_moonlab_gen_inc}")
if(MOONLAB_SHARED_LIB)
    target_compile_definitions(e2e_dlopen_abi PRIVATE
        MOONLAB_E2E_DEFAULT_SHLIB="${MOONLAB_SHARED_LIB}")
endif()
if(NOT WIN32)
    target_link_libraries(e2e_dlopen_abi PRIVATE ${CMAKE_DL_LIBS})
endif()
if(E2E_M_LIB)
    target_link_libraries(e2e_dlopen_abi PRIVATE "${E2E_M_LIB}")
endif()
set_target_properties(e2e_dlopen_abi PROPERTIES
    BUILD_RPATH "${_moonlab_libdir}"
    INSTALL_RPATH "${_moonlab_libdir}")

# ----------------------------------------------------------------------------
# 2. e2e_core_c_abi -- linked opaque-box public C API E2E suite (K0-K6, D2-D11)
# ----------------------------------------------------------------------------
add_executable(e2e_core_c_abi src/e2e_core_c_abi.c)
target_include_directories(e2e_core_c_abi PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${_moonlab_inc_root}"
    "${_moonlab_gen_inc}")
target_link_libraries(e2e_core_c_abi PRIVATE ${_e2e_link_libs})
if(_is_shared_win)
    target_compile_definitions(e2e_core_c_abi PRIVATE MOONLAB_USING_SHARED)
endif()
if(MOONLAB_E2E_HAS_FRONTIER_SYMBOLS)
    target_compile_definitions(e2e_core_c_abi PRIVATE MOONLAB_E2E_HAS_FRONTIER_SYMBOLS=1)
else()
    target_compile_definitions(e2e_core_c_abi PRIVATE MOONLAB_E2E_HAS_FRONTIER_SYMBOLS=0)
endif()
set_target_properties(e2e_core_c_abi PROPERTIES
    BUILD_RPATH "${_moonlab_libdir}"
    INSTALL_RPATH "${_moonlab_libdir}")

# ----------------------------------------------------------------------------
# 3. e2e_p0_regressions -- POST_MERGE P0 regression guards
# ----------------------------------------------------------------------------
add_executable(e2e_p0_regressions src/e2e_p0_regressions.c)
target_include_directories(e2e_p0_regressions PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${_moonlab_inc_root}"
    "${_moonlab_gen_inc}")
target_link_libraries(e2e_p0_regressions PRIVATE ${_e2e_link_libs})
if(_is_shared_win)
    target_compile_definitions(e2e_p0_regressions PRIVATE MOONLAB_USING_SHARED)
endif()
if(MOONLAB_E2E_HAS_FRONTIER_SYMBOLS)
    target_compile_definitions(e2e_p0_regressions PRIVATE MOONLAB_E2E_HAS_FRONTIER_SYMBOLS=1)
else()
    target_compile_definitions(e2e_p0_regressions PRIVATE MOONLAB_E2E_HAS_FRONTIER_SYMBOLS=0)
endif()
set_target_properties(e2e_p0_regressions PROPERTIES
    BUILD_RPATH "${_moonlab_libdir}"
    INSTALL_RPATH "${_moonlab_libdir}")

enable_testing()
add_test(NAME e2e_dlopen_abi_all COMMAND e2e_dlopen_abi --all)
add_test(NAME e2e_core_c_abi_all COMMAND e2e_core_c_abi --all)
