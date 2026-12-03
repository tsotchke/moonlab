# tests/differential/CMakeLists.txt
#
# Self-contained build for the cross-backend and external-oracle differential
# C drivers (`diff_backends` and `diff_oracle_probe`).
#
# DUAL MODE:
#   1. Integrated -- the root CMakeLists adds `add_subdirectory(tests/differential)`.
#      Here the `quantumsim` target already exists, so we link it and inherit
#      its include directories / OpenMP / LAPACK / compile definitions.
#   2. Standalone -- `cmake -S tests/differential -B <dir>` configured directly by
#      scripts/run_cross_diff.sh against a prebuilt libquantumsim (.so/.dylib or
#      static .a). We locate the library (MOONLAB_LIB_DIR, then the repo build
#      trees), bake an rpath for shared builds, and resolve transitive link
#      dependencies when linking against static libquantumsim.a.
#
# The drivers include library headers via source-relative paths (`../../src/...`),
# so no extra include directories are required in either mode.

cmake_minimum_required(VERSION 3.16)

if(NOT TARGET quantumsim)
    project(moonlab_differential C)
    set(CMAKE_C_STANDARD 11)
    set(CMAKE_C_STANDARD_REQUIRED ON)

    set(_moonlab_hints
        "$ENV{MOONLAB_LIB_DIR}"
        "${MOONLAB_LIB_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../build"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../build_static"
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
            "libquantumsim not found. Build it first "
            "(cmake -S . -B build && cmake --build build) or set MOONLAB_LIB_DIR.")
    endif()
    message(STATUS "differential: linking prebuilt ${MOONLAB_QUANTUMSIM}")

    get_filename_component(_moonlab_libdir "${MOONLAB_QUANTUMSIM}" DIRECTORY)
    get_filename_component(_moonlab_ext "${MOONLAB_QUANTUMSIM}" EXT)

    set(_diff_has_cuda OFF)
    set(_diff_has_mpi OFF)
    set(_diff_has_openmp ON)
    set(_diff_has_tls ON)
    set(_diff_has_lto OFF)
    if(EXISTS "${_moonlab_libdir}/CMakeCache.txt")
        file(READ "${_moonlab_libdir}/CMakeCache.txt" _qsim_cache_txt)
        if(_qsim_cache_txt MATCHES "QSIM_ENABLE_CUDA:BOOL=ON")
            set(_diff_has_cuda ON)
        endif()
        if(_qsim_cache_txt MATCHES "QSIM_ENABLE_MPI:BOOL=ON")
            set(_diff_has_mpi ON)
        endif()
        if(_qsim_cache_txt MATCHES "QSIM_ENABLE_OPENMP:BOOL=OFF")
            set(_diff_has_openmp OFF)
        endif()
        if(_qsim_cache_txt MATCHES "QSIM_ENABLE_TLS:BOOL=OFF")
            set(_diff_has_tls OFF)
        endif()
        if(_qsim_cache_txt MATCHES "QSIM_ENABLE_LTO:BOOL=ON" OR _qsim_cache_txt MATCHES "CMAKE_INTERPROCEDURAL_OPTIMIZATION:BOOL=ON")
            set(_diff_has_lto ON)
        endif()
    endif()

    set(_diff_extra_libs "")
    if(_moonlab_ext STREQUAL ".a" OR _moonlab_ext STREQUAL ".lib")
        find_package(Threads REQUIRED)
        list(APPEND _diff_extra_libs Threads::Threads)

        if(_diff_has_openmp)
            find_package(OpenMP QUIET)
            if(OpenMP_C_FOUND)
                list(APPEND _diff_extra_libs OpenMP::OpenMP_C)
            endif()
        endif()

        if(_diff_has_tls)
            find_package(OpenSSL QUIET)
            if(OPENSSL_FOUND)
                list(APPEND _diff_extra_libs OpenSSL::SSL OpenSSL::Crypto)
            endif()
        endif()

        if(APPLE)
            find_library(DIFF_ACCELERATE_FW Accelerate)
            find_library(DIFF_SECURITY_FW Security)
            if(DIFF_ACCELERATE_FW)
                list(APPEND _diff_extra_libs ${DIFF_ACCELERATE_FW})
            endif()
            if(DIFF_SECURITY_FW)
                list(APPEND _diff_extra_libs ${DIFF_SECURITY_FW})
            endif()
            find_library(DIFF_CPP_LIB NAMES c++ stdc++)
            if(DIFF_CPP_LIB)
                list(APPEND _diff_extra_libs ${DIFF_CPP_LIB})
            else()
                list(APPEND _diff_extra_libs c++)
            endif()
        elseif(UNIX)
            find_library(DIFF_LAPACKE_LIB NAMES lapacke)
            find_library(DIFF_LAPACK_LIB NAMES lapack)
            find_library(DIFF_BLAS_LIB NAMES openblas blas)
            if(NOT DIFF_LAPACKE_LIB)
                set(DIFF_LAPACKE_LIB lapacke)
            endif()
            if(NOT DIFF_LAPACK_LIB)
                set(DIFF_LAPACK_LIB lapack)
            endif()
            if(NOT DIFF_BLAS_LIB)
                set(DIFF_BLAS_LIB blas)
            endif()
            list(APPEND _diff_extra_libs ${DIFF_LAPACKE_LIB} ${DIFF_LAPACK_LIB} ${DIFF_BLAS_LIB})

            find_library(DIFF_STDCPP_LIB NAMES stdc++)
            if(DIFF_STDCPP_LIB)
                list(APPEND _diff_extra_libs ${DIFF_STDCPP_LIB})
            else()
                list(APPEND _diff_extra_libs stdc++)
            endif()
            list(APPEND _diff_extra_libs ${CMAKE_DL_LIBS})
        endif()

        if(_diff_has_cuda)
            find_package(CUDAToolkit QUIET)
            if(CUDAToolkit_FOUND)
                list(APPEND _diff_extra_libs CUDA::cudart)
                if(TARGET CUDA::cuda_driver)
                    list(APPEND _diff_extra_libs CUDA::cuda_driver)
                endif()
            endif()
        endif()

        if(_diff_has_mpi)
            find_package(MPI QUIET)
            if(MPI_C_FOUND)
                list(APPEND _diff_extra_libs MPI::MPI_C)
            endif()
        endif()
    endif()

    add_executable(diff_backends diff_backends.c)
    target_link_libraries(diff_backends PRIVATE ${MOONLAB_QUANTUMSIM} ${_diff_extra_libs})
    set_target_properties(diff_backends PROPERTIES
        BUILD_RPATH "${_moonlab_libdir}"
        INSTALL_RPATH "${_moonlab_libdir}")

    add_executable(diff_oracle_probe diff_oracle_probe.c)
    target_link_libraries(diff_oracle_probe PRIVATE ${MOONLAB_QUANTUMSIM} ${_diff_extra_libs})
    set_target_properties(diff_oracle_probe PROPERTIES
        BUILD_RPATH "${_moonlab_libdir}"
        INSTALL_RPATH "${_moonlab_libdir}")
    if((_moonlab_ext STREQUAL ".a" OR _moonlab_ext STREQUAL ".lib") AND _diff_has_lto AND NOT MSVC)
        target_link_options(diff_backends PRIVATE -flto)
        target_link_options(diff_oracle_probe PRIVATE -flto)
    endif()
    if(_diff_has_cuda)
        target_compile_definitions(diff_oracle_probe PRIVATE QSIM_DIFF_HAS_CUDA=1)
    endif()
    if(_diff_has_mpi)
        find_package(MPI COMPONENTS C QUIET)
        if(MPI_C_FOUND)
            target_compile_definitions(diff_oracle_probe PRIVATE QSIM_DIFF_HAS_MPI=1)
            target_link_libraries(diff_oracle_probe PRIVATE MPI::MPI_C)
        endif()
    endif()
else()
    message(STATUS "differential: linking in-tree quantumsim target")
    add_executable(diff_backends diff_backends.c)
    target_link_libraries(diff_backends PRIVATE quantumsim)

    if(NOT (QSIM_HIDDEN_VISIBILITY AND QSIM_BUILD_SHARED))
        add_executable(diff_oracle_probe diff_oracle_probe.c)
        target_link_libraries(diff_oracle_probe PRIVATE quantumsim)
        if(QSIM_ENABLE_CUDA)
            target_compile_definitions(diff_oracle_probe PRIVATE QSIM_DIFF_HAS_CUDA=1)
        endif()
        if(QSIM_ENABLE_MPI AND TARGET MPI::MPI_C)
            target_compile_definitions(diff_oracle_probe PRIVATE QSIM_DIFF_HAS_MPI=1)
            target_link_libraries(diff_oracle_probe PRIVATE MPI::MPI_C)
        endif()
    endif()
endif()

# Math library (complex.h / cexp etc.) where it is a separate archive.
find_library(DIFF_M_LIB m)
if(DIFF_M_LIB)
    target_link_libraries(diff_backends PRIVATE ${DIFF_M_LIB})
    if(TARGET diff_oracle_probe)
        target_link_libraries(diff_oracle_probe PRIVATE ${DIFF_M_LIB})
    endif()
endif()

# The self-tests prove the reference oracle catches a corrupted probability and
# the JSON oracle probe binary executes cleanly; neither needs external tools.
enable_testing()
add_test(NAME differential_selftest COMMAND diff_backends --selftest)
set_tests_properties(differential_selftest PROPERTIES LABELS "differential")
if(TARGET diff_oracle_probe)
    add_test(NAME differential_probe_selftest COMMAND diff_oracle_probe --selftest)
    set_tests_properties(differential_probe_selftest PROPERTIES LABELS "differential")
endif()
