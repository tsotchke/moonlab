# Compile an Eshkol .esk test AOT with eshkol-run and execute the resulting binary.
# Required variables:
#   ESHKOL_RUN  - path to eshkol-run executable
#   LIB_DIR     - bindings/eshkol/lib directory
#   TEST_SRC    - path to .esk test source file
#   SHIM_DIR    - directory containing libmoonlab_eshkol
#   QSIM_DIR    - directory containing libquantumsim
#   OUT_BIN     - output binary path

if(ASAN_RUNTIME)
    get_filename_component(_asan_dir "${ASAN_RUNTIME}" DIRECTORY)
    get_filename_component(_asan_file "${ASAN_RUNTIME}" NAME)
    string(REGEX REPLACE "^lib(.*)\\.(so|dylib)$" "\\1" _asan_name "${_asan_file}")
    set(_asan_link "-L${_asan_dir}" "-l${_asan_name}")
endif()

execute_process(
    COMMAND "${ESHKOL_RUN}"
            -I "${LIB_DIR}"
            "${TEST_SRC}"
            "-L${SHIM_DIR}"
            "-L${QSIM_DIR}"
            -lmoonlab_eshkol
            -lquantumsim
            ${_asan_link}
            -o "${OUT_BIN}"
    RESULT_VARIABLE _compile_rc
)
if(NOT _compile_rc EQUAL 0)
    message(FATAL_ERROR "eshkol-run AOT compilation failed for ${TEST_SRC} (rc=${_compile_rc})")
endif()

if(APPLE)
    set(ENV{DYLD_LIBRARY_PATH} "${SHIM_DIR}:${QSIM_DIR}:$ENV{DYLD_LIBRARY_PATH}")
elseif(UNIX)
    set(ENV{LD_LIBRARY_PATH} "${SHIM_DIR}:${QSIM_DIR}:$ENV{LD_LIBRARY_PATH}")
endif()

if(ASAN_RUNTIME)
    set(ENV{${ASAN_LOADER}} "${ASAN_RUNTIME}")
endif()
execute_process(
    COMMAND "${OUT_BIN}"
    RESULT_VARIABLE _run_rc
)
if(NOT _run_rc EQUAL 0)
    message(FATAL_ERROR "Eshkol test binary ${OUT_BIN} failed (rc=${_run_rc})")
endif()
