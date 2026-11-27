# Compiler detection, diagnostics, sanitizers, and optimization policy.

if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    set(QSIM_COMPILER_CLANG ON)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU")
    set(QSIM_COMPILER_GCC ON)
elseif(CMAKE_C_COMPILER_ID MATCHES "MSVC")
    set(QSIM_COMPILER_MSVC ON)
endif()

set(QSIM_WARNING_FLAGS)
if(QSIM_COMPILER_CLANG AND CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    # clang-cl: MSVC flag surface. GNU-style -Wall is aliased to MSVC
    # /Wall here, which clang-cl maps to -Weverything (-Wpadded,
    # -Wpre-c11-compat, -Wdocumentation, ... as errors under /WX).
    # /W4 is the clang-cl spelling of -Wall -Wextra.
    list(APPEND QSIM_WARNING_FLAGS /W4)
    if(QSIM_WERROR)
        list(APPEND QSIM_WARNING_FLAGS /WX)
        # clang-cl is clang: accept the clang-style demotions so the same
        # accumulated-legacy categories the GNU/Clang branch tolerates are not
        # hard errors here either. Without this, /WX promotes e.g. an unused
        # loop index to a build break on Windows only.
        list(APPEND QSIM_WARNING_FLAGS
             -Wno-error=unused-variable
             -Wno-error=unused-parameter
             -Wno-error=unused-function
             -Wno-error=unused-but-set-variable
             -Wno-error=unused-result
             -Wno-error=deprecated-declarations
             -Wno-error=unknown-pragmas
             -Wno-error=implicit-fallthrough
             -Wno-error=missing-braces
             -Wno-error=nan-infinity-disabled)
    endif()
    # The UCRT deprecates the POSIX spellings (strdup, strcasecmp, ...) and the
    # non-_s CRT calls in favour of Microsoft-specific names; under /WX those
    # deprecations become hard errors. The POSIX names are the portable ones we
    # build against on every other platform, so silence the CRT nags rather
    # than fork every call site to _strdup and friends.
    add_compile_definitions(_CRT_NONSTDC_NO_WARNINGS _CRT_SECURE_NO_WARNINGS)
elseif(QSIM_COMPILER_CLANG OR QSIM_COMPILER_GCC)
    list(APPEND QSIM_WARNING_FLAGS -Wall -Wextra -Wpedantic)
    if(QSIM_WERROR)
        # -Werror everywhere our code is responsible. Demotions are limited to
        # accumulated legacy categories or diagnostics unavailable on older
        # supported compilers; every optional spelling is feature-detected.
        include(CheckCCompilerFlag)
        list(APPEND QSIM_WARNING_FLAGS -Werror)

        list(APPEND QSIM_WARNING_FLAGS
             -Wno-error=pedantic
             -Wno-error=deprecated-declarations
             -Wno-error=unused-parameter
             -Wno-error=unused-variable
             -Wno-error=unused-function
             -Wno-error=unused-but-set-variable
             -Wno-error=address)

        set(_qsim_optional_wno_error
            discarded-qualifiers       # gcc: config.c const-string init
            switch-unreachable         # gcc: legacy default-case fall-through
            ignored-qualifiers         # clang spelling of discarded-qualifiers
            unused-but-set-variable    # gcc 11+: control_plane.c log_peer_buf
            format-truncation          # gcc strict snprintf truncation
            unknown-pragmas            # gcc: tensor.c #pragma STDC FP_CONTRACT
            nan-infinity-disabled      # clang+ffast-math: qaoa.c INFINITY sentinel
            strict-aliasing            # gcc: gpu_vulkan.c pointer punning
            unused-result              # gcc: gpu_vulkan.c fread return value
            overlength-strings         # gcc strict: gpu_opencl.c kernel source > 4095
            missing-braces             # gcc strict: cl_float2 initializer
            implicit-fallthrough       # preventive, in case it appears
            address                    # already in base set on some toolchains
            stringop-truncation        # gcc strict snprintf
        )
        foreach(_wname IN LISTS _qsim_optional_wno_error)
            string(MAKE_C_IDENTIFIER "HAVE_WNO_ERROR_${_wname}" _have_var)
            check_c_compiler_flag("-Wno-error=${_wname}" ${_have_var})
            if(${_have_var})
                list(APPEND QSIM_WARNING_FLAGS "-Wno-error=${_wname}")
            endif()
        endforeach()
    endif()
elseif(QSIM_COMPILER_MSVC)
    list(APPEND QSIM_WARNING_FLAGS /W4)
    if(QSIM_WERROR)
        list(APPEND QSIM_WARNING_FLAGS /WX)
    endif()
endif()

# AddressSanitizer + UndefinedBehaviorSanitizer. Opt-in for CI and development;
# keep enough optimization for usable execution without losing diagnostics.
set(QSIM_SANITIZER_FLAGS)
if(QSIM_ENABLE_SANITIZERS AND (QSIM_COMPILER_CLANG OR QSIM_COMPILER_GCC))
    list(APPEND QSIM_SANITIZER_FLAGS
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        -fno-optimize-sibling-calls
        -g
    )
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        list(APPEND QSIM_SANITIZER_FLAGS -O1)
    endif()
    # Language binding tests load an instrumented DSO into an ordinary host.
    if(UNIX)
        if(APPLE)
            set(_asan_names libclang_rt.asan_osx_dynamic.dylib)
            set(QSIM_HOST_ASAN_LOADER DYLD_INSERT_LIBRARIES)
        elseif(QSIM_COMPILER_CLANG)
            set(_asan_names "libclang_rt.asan-${CMAKE_SYSTEM_PROCESSOR}.so" libclang_rt.asan.so)
            set(QSIM_HOST_ASAN_LOADER LD_PRELOAD)
        else()
            set(_asan_names libasan.so)
            set(QSIM_HOST_ASAN_LOADER LD_PRELOAD)
        endif()
        foreach(_name IN LISTS _asan_names)
            execute_process(COMMAND "${CMAKE_C_COMPILER}" "-print-file-name=${_name}"
                OUTPUT_VARIABLE _runtime OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(IS_ABSOLUTE "${_runtime}" AND EXISTS "${_runtime}")
                set(QSIM_HOST_ASAN_RUNTIME "${_runtime}")
                break()
            endif()
        endforeach()
    endif()
    message(STATUS "Sanitizers: AddressSanitizer + UndefinedBehaviorSanitizer enabled")
endif()

set(QSIM_OPTIMIZE_FLAGS)
if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    if(QSIM_COMPILER_CLANG OR QSIM_COMPILER_GCC)
        # clang-cl is Clang with the MSVC driver: it parses cl.exe options, so
        # GNU driver spellings are either rejected outright
        # (-Wunknown-argument for -fno-math-errno, -ffp-contract, -funroll-loops)
        # or accepted and then dropped (-Wunused-command-line-argument for -O3).
        # /WX turns both into a build break.  `/clang:<arg>` is the documented
        # passthrough to the clang driver, so every one of them reaches the same
        # backend it does on the GNU driver instead of being silently lost.
        if(QSIM_COMPILER_CLANG AND CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            set(_qsim_gnu_opt "/clang:")
        else()
            set(_qsim_gnu_opt "")
        endif()

        list(APPEND QSIM_OPTIMIZE_FLAGS
            ${_qsim_gnu_opt}-O3
            ${_qsim_gnu_opt}-fno-math-errno
            ${_qsim_gnu_opt}-ffp-contract=fast
            ${_qsim_gnu_opt}-funroll-loops)
        if(QSIM_FAST_MATH)
            list(APPEND QSIM_OPTIMIZE_FLAGS ${_qsim_gnu_opt}-ffast-math)
            message(WARNING
                "QSIM_FAST_MATH=ON permits non-IEEE transformations. "
                "Release artifacts and correctness validation must leave it OFF.")
        endif()

        # Distributable artifacts use the architecture baseline. Runtime SIMD
        # dispatch remains available even when build-machine tuning is off.
        if(QSIM_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING)
            list(APPEND QSIM_OPTIMIZE_FLAGS ${_qsim_gnu_opt}-march=native)
        endif()
        unset(_qsim_gnu_opt)
    elseif(QSIM_COMPILER_MSVC)
        list(APPEND QSIM_OPTIMIZE_FLAGS /O2)
        if(QSIM_FAST_MATH)
            list(APPEND QSIM_OPTIMIZE_FLAGS /fp:fast)
            message(WARNING
                "QSIM_FAST_MATH=ON permits non-IEEE transformations. "
                "Release artifacts and correctness validation must leave it OFF.")
        else()
            list(APPEND QSIM_OPTIMIZE_FLAGS /fp:precise)
        endif()
    endif()
endif()
