cmake_minimum_required(VERSION 3.20)
project(moonlab_node LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(MOONLAB_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." CACHE PATH "Moonlab root")
set(MOONLAB_PREBUILT_LIB "" CACHE FILEPATH "Optional prebuilt libquantumsim.a")
set(MOONLAB_BUILD_INCLUDE_DIR "" CACHE PATH "Optional generated include dir for prebuilt lib")
set(NODE_API_INCLUDE_DIR "" CACHE PATH "Path containing node_api.h")

if(NOT NODE_API_INCLUDE_DIR)
    message(FATAL_ERROR "NODE_API_INCLUDE_DIR must be set to a directory containing node_api.h")
endif()

add_library(moonlab_node MODULE
    src/addon.c
    src/dense.c
    src/k0_nondense.c
    src/k1_pauli.c
    src/k2_tn.c
    src/k3_open_systems.c
    src/k4_qec.c
    src/k5_ir.c
    src/k6_pqc.c
    src/domains.c
)

set_target_properties(moonlab_node PROPERTIES
    PREFIX ""
    SUFFIX ".node"
)
if(APPLE)
    target_link_options(moonlab_node PRIVATE -undefined dynamic_lookup)
endif()

target_compile_definitions(moonlab_node PRIVATE NAPI_VERSION=8)
target_include_directories(moonlab_node PRIVATE
    "${NODE_API_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MOONLAB_PREBUILT_LIB)
    find_package(Threads REQUIRED)
    find_package(OpenMP)
    target_include_directories(moonlab_node PRIVATE
        "${MOONLAB_ROOT}/src"
        "${MOONLAB_ROOT}"
    )
    if(MOONLAB_BUILD_INCLUDE_DIR)
        target_include_directories(moonlab_node PRIVATE "${MOONLAB_BUILD_INCLUDE_DIR}")
    endif()
    target_link_libraries(moonlab_node PRIVATE "${MOONLAB_PREBUILT_LIB}" Threads::Threads)
    if(APPLE)
        find_library(ACCEL Accelerate)
        find_library(METAL Metal)
        find_library(FOUND Foundation)
        find_library(SEC Security)
        target_link_libraries(moonlab_node PRIVATE ${ACCEL} ${METAL} ${FOUND} ${SEC})
    elseif(UNIX)
        target_link_libraries(moonlab_node PRIVATE m lapacke lapack openblas)
    elseif(WIN32)
        target_link_libraries(moonlab_node PRIVATE bcrypt)
    endif()
    if(TARGET OpenMP::OpenMP_C)
        target_link_libraries(moonlab_node PRIVATE OpenMP::OpenMP_C)
    endif()
else()
    set(QSIM_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(QSIM_BUILD_STATIC ON CACHE BOOL "" FORCE)
    set(QSIM_HIDDEN_VISIBILITY OFF CACHE BOOL "" FORCE)
    set(QSIM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(QSIM_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(QSIM_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(QSIM_ENABLE_CONTROL_PLANE OFF CACHE BOOL "" FORCE)
    set(QSIM_ENABLE_TLS OFF CACHE BOOL "" FORCE)
    set(QSIM_NATIVE_ARCH OFF CACHE BOOL "" FORCE)
    set(QSIM_ENABLE_LTO OFF CACHE BOOL "" FORCE)
    set(QSIM_WERROR OFF CACHE BOOL "" FORCE)
    add_subdirectory("${MOONLAB_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/moonlab_core" EXCLUDE_FROM_ALL)
    target_link_libraries(moonlab_node PRIVATE quantumsim)
endif()
