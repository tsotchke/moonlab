# ==============================================================================
# Moonlab Eshkol Bindings (libmoonlab_eshkol + Eshkol Agentic Libraries)
# ==============================================================================
#
# Builds:
#   - moonlab_eshkol (shared/static C shim wrapping Moonlab ABI 1.0.0 + K0-K6 + D2-D10)
#   - test_moonlab_eshkol_shim (C11 unit & gradient-verification test suite)
#   - Optional CTest integration for bindings/eshkol/tests/*.esk when eshkol-run is found
#
# Can be included via add_subdirectory(bindings/eshkol) from the top-level
# Moonlab CMakeLists.txt OR built standalone against an existing Moonlab build:
#
#   cmake -S bindings/eshkol -B build-eshkol \
#         -DMOONLAB_ROOT=/path/to/moonlab \
#         -DMOONLAB_BUILD_DIR=/path/to/moonlab/build
#   cmake --build build-eshkol
#   ctest --test-dir build-eshkol --output-on-failure
#
# Copyright (c) 2024-2026 tsotchke. Licensed under the MIT License.
# ==============================================================================

cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(moonlab_eshkol
        VERSION 1.4.0
        DESCRIPTION "Moonlab Eshkol C shim, HoTT linear quantum bindings, and agentic intelligence modules"
        LANGUAGES C
    )
    set(MOONLAB_ESHKOL_STANDALONE ON)
    include(CTest)
else()
    set(MOONLAB_ESHKOL_STANDALONE OFF)
endif()

include(GNUInstallDirs)

option(MOONLAB_ESHKOL_BUILD_SHARED "Build libmoonlab_eshkol as a shared library" ON)
option(MOONLAB_ESHKOL_BUILD_TESTS  "Build Moonlab Eshkol shim and .esk test suite" ON)

set(MOONLAB_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH
    "Path to Moonlab repository root")
set(MOONLAB_BUILD_DIR "" CACHE PATH
    "Optional path to a prebuilt Moonlab build directory (for standalone builds)")
set(ESHKOL_ROOT "$ENV{HOME}/Desktop/eshkol" CACHE PATH
    "Optional path to Eshkol checkout for discovering eshkol-run")

# ------------------------------------------------------------------------------
# Locate libquantumsim when built standalone
# ------------------------------------------------------------------------------
if(TARGET quantumsim)
    set(MOONLAB_QUANTUMSIM_TARGET quantumsim)
else()
    set(_ml_search_paths
        "${MOONLAB_BUILD_DIR}"
        "${MOONLAB_ROOT}/build_release"
        "${MOONLAB_ROOT}/build"
        "${MOONLAB_ROOT}/build/lib"
        "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}"
    )
    find_library(MOONLAB_QUANTUMSIM_LIB
        NAMES quantumsim libquantumsim
        HINTS ${_ml_search_paths}
    )
    if(NOT MOONLAB_QUANTUMSIM_LIB)
        message(FATAL_ERROR
            "Could not locate libquantumsim. Build Moonlab first or pass "
            "-DMOONLAB_BUILD_DIR=<path/to/moonlab/build>.")
    endif()
    add_library(moonlab_quantumsim_imported UNKNOWN IMPORTED)
    set_target_properties(moonlab_quantumsim_imported PROPERTIES
        IMPORTED_LOCATION "${MOONLAB_QUANTUMSIM_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${MOONLAB_ROOT}/src;${MOONLAB_ROOT}"
    )
    set(MOONLAB_QUANTUMSIM_TARGET moonlab_quantumsim_imported)
    message(STATUS "moonlab_eshkol: using prebuilt libquantumsim at ${MOONLAB_QUANTUMSIM_LIB}")
endif()

# ------------------------------------------------------------------------------
# libmoonlab_eshkol C Shim Library
# ------------------------------------------------------------------------------
if(MOONLAB_ESHKOL_BUILD_SHARED)
    add_library(moonlab_eshkol SHARED)
    set_target_properties(moonlab_eshkol PROPERTIES
        VERSION 1.0.0 SOVERSION 1 WINDOWS_EXPORT_ALL_SYMBOLS OFF)
    target_compile_definitions(moonlab_eshkol PRIVATE MOONLAB_ESHKOL_BUILDING_SHARED=1)
else()
    add_library(moonlab_eshkol STATIC)
    target_compile_definitions(moonlab_eshkol PUBLIC MOONLAB_ESHKOL_STATIC=1)
endif()

target_sources(moonlab_eshkol PRIVATE
    src/moonlab_eshkol_shim.c
    src/moonlab_eshkol_runtime.c
    src/moonlab_eshkol_state.c
    src/moonlab_eshkol_spd.c
    src/moonlab_eshkol_tensor.c
    src/moonlab_eshkol_domains.c
    src/moonlab_eshkol_ir.c
    src/moonlab_eshkol_crypto.c
    src/moonlab_eshkol_frontier.c
)

set_target_properties(moonlab_eshkol PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS ON
    C_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON
    PUBLIC_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/include/moonlab_eshkol.h"
)

target_include_directories(moonlab_eshkol
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${MOONLAB_ROOT}/src"
        "${MOONLAB_ROOT}"
)

if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(moonlab_eshkol PRIVATE -Wall -Wextra)
endif()

find_package(Threads REQUIRED)
if(WIN32)
    set(_ml_esk_math "")
else()
    set(_ml_esk_math m)
endif()

target_link_libraries(moonlab_eshkol
    PUBLIC
        ${MOONLAB_QUANTUMSIM_TARGET}
    PRIVATE
        ${_ml_esk_math}
        Threads::Threads
)

if(APPLE)
    set_target_properties(moonlab_eshkol PROPERTIES
        BUILD_RPATH "@loader_path;${MOONLAB_BUILD_DIR}"
        INSTALL_RPATH "@loader_path;@loader_path/../lib"
    )
elseif(UNIX)
    set_target_properties(moonlab_eshkol PROPERTIES
        BUILD_RPATH "$ORIGIN;${MOONLAB_BUILD_DIR}"
        INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib"
    )
endif()

# ------------------------------------------------------------------------------
# Tests (C Shim + Eshkol .esk Suites)
# ------------------------------------------------------------------------------
if(MOONLAB_ESHKOL_BUILD_TESTS)
    add_executable(test_moonlab_eshkol_shim
        tests/test_moonlab_eshkol_shim.c
    )
    set_target_properties(test_moonlab_eshkol_shim PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS ON
    )
    if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(test_moonlab_eshkol_shim PRIVATE -Wall -Wextra)
    endif()
    target_link_libraries(test_moonlab_eshkol_shim PRIVATE moonlab_eshkol ${_ml_esk_math})

    add_test(NAME moonlab_eshkol_shim_test
        COMMAND test_moonlab_eshkol_shim
    )
    set_tests_properties(moonlab_eshkol_shim_test PROPERTIES
        LABELS "eshkol;bindings;abi"
        PASS_REGULAR_EXPRESSION "PASS: test_moonlab_eshkol_shim"
    )

    if(APPLE AND MOONLAB_ESHKOL_BUILD_SHARED AND QSIM_BUILD_SHARED AND TARGET quantumsim)
        add_executable(test_moonlab_local_load tests/test_local_load.c)
        target_link_libraries(test_moonlab_local_load PRIVATE ${CMAKE_DL_LIBS})
        add_test(NAME moonlab_eshkol_local_core_first
            COMMAND test_moonlab_local_load "$<TARGET_FILE:moonlab_eshkol>" "$<TARGET_FILE:quantumsim>")
        add_test(NAME moonlab_eshkol_local_shim_first
            COMMAND test_moonlab_local_load "$<TARGET_FILE:moonlab_eshkol>")
    endif()

    # Optional Eshkol interpreter/compiler tests when eshkol-run is present
    find_program(ESHKOL_RUN_EXECUTABLE
        NAMES eshkol-run
        HINTS
            "${ESHKOL_ROOT}/build"
            "${ESHKOL_ROOT}/build-quantum"
            "$ENV{ESHKOL_BIN_DIR}"
    )
    if(ESHKOL_RUN_EXECUTABLE)
        message(STATUS "moonlab_eshkol: found eshkol-run at ${ESHKOL_RUN_EXECUTABLE}")
        set(_ml_esk_path "${CMAKE_CURRENT_SOURCE_DIR}/lib:${ESHKOL_ROOT}/lib")
        if(TARGET quantumsim)
            set(_ml_qsim_dir "$<TARGET_FILE_DIR:quantumsim>")
        else()
            set(_ml_qsim_dir "${MOONLAB_BUILD_DIR}")
        endif()
        if(QSIM_HOST_ASAN_LOADER AND NOT QSIM_HOST_ASAN_RUNTIME)
            message(FATAL_ERROR "Eshkol binding tests require the shared ASan runtime from ${CMAKE_C_COMPILER}")
        endif()
        foreach(_esk_test
            test_linear_quantum
            test_kernels_domains
            test_autodiff
            test_agentic_intelligence
        )
            add_test(NAME moonlab_eshkol_${_esk_test}
                COMMAND "${CMAKE_COMMAND}"
                        "-DESHKOL_RUN=${ESHKOL_RUN_EXECUTABLE}"
                        "-DLIB_DIR=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                        "-DTEST_SRC=${CMAKE_CURRENT_SOURCE_DIR}/tests/${_esk_test}.esk"
                        "-DSHIM_DIR=$<TARGET_FILE_DIR:moonlab_eshkol>"
                        "-DQSIM_DIR=${_ml_qsim_dir}"
                        "-DASAN_RUNTIME=${QSIM_HOST_ASAN_RUNTIME}"
                        "-DASAN_LOADER=${QSIM_HOST_ASAN_LOADER}"
                        "-DOUT_BIN=${CMAKE_CURRENT_BINARY_DIR}/esk_${_esk_test}"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_esk_test.cmake"
            )
            set_tests_properties(moonlab_eshkol_${_esk_test} PROPERTIES
                LABELS "eshkol;bindings;agentic"
                ENVIRONMENT
                    "ESHKOL_PATH=${_ml_esk_path}"
                PASS_REGULAR_EXPRESSION "PASS: ${_esk_test}"
                FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|LLVM module verification failed"
            )
        endforeach()
    else()
        message(STATUS "moonlab_eshkol: eshkol-run not found; registering C shim test only")
    endif()
endif()

# ------------------------------------------------------------------------------
# Installation
# ------------------------------------------------------------------------------
install(TARGETS moonlab_eshkol
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/moonlab
)
install(DIRECTORY lib/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/eshkol/lib
    FILES_MATCHING PATTERN "*.esk"
)
