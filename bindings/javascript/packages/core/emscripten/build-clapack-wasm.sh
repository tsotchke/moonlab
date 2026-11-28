#!/usr/bin/env bash
set -euo pipefail

# Hashing, archive traversal, and tool diagnostics must not depend on a
# runner's unavailable/inconsistent UTF-8 locale (notably macOS C.UTF-8).
export LC_ALL=C
export LANG=C

# Build CLAPACK (C LAPACK + CBLAS + f2c) for Emscripten and stage artifacts under:
#   bindings/javascript/packages/core/emscripten/build/deps/clapack-wasm
# or (with --mt):
#   bindings/javascript/packages/core/emscripten/build/deps/clapack-wasm-mt
#
# Requirements:
#   - emcmake/emmake/emcc in PATH (emsdk activated)
#   - curl, tar
#
# Notes:
#   - This builds the C-translated LAPACK (no Fortran needed).
#   - Outputs: lib/liblapack.a, lib/libblas.a, lib/libf2c.a, include/*.h

MT_MODE=0
for arg in "$@"; do
  case "$arg" in
    --mt)
      MT_MODE=1
      ;;
    *)
      echo "Unknown option: $arg (supported: --mt)" >&2
      exit 2
      ;;
  esac
done
if [ "${CLAPACK_WASM_MT:-0}" = "1" ]; then
  MT_MODE=1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE_DIR="${SCRIPT_DIR}/build/deps/.cache"
if [ "${MT_MODE}" = "1" ]; then
  DEPS_DIR="${SCRIPT_DIR}/build/deps/clapack-wasm-mt"
  EXTRA_C_FLAGS="-pthread -msimd128"
else
  DEPS_DIR="${SCRIPT_DIR}/build/deps/clapack-wasm"
  EXTRA_C_FLAGS="-msimd128"
fi

CLAPACK_URL="${CLAPACK_URL:-https://www.netlib.org/clapack/clapack-3.2.1-CMAKE.tgz}"
CLAPACK_TGZ="${CACHE_DIR}/clapack-3.2.1-CMAKE.tgz"

# Expected sha256 of the netlib clapack-3.2.1-CMAKE.tgz tarball, pinned so
# a compromised/rewritten netlib download (or a CLAPACK_URL override
# pointing somewhere untrusted) is caught before it feeds the shipped
# WASM build rather than silently linked in. Recompute with
# `shasum -a 256 clapack-3.2.1-CMAKE.tgz` if CLAPACK_URL is intentionally
# pointed at a different, verified release and override via
# CLAPACK_SHA256.
CLAPACK_SHA256="${CLAPACK_SHA256:-0b3f782bc24845d85f36bafbff0f2f1384dc72df730fda4e7924ec1a70baca5a}"

echo "==> Preparing deps dir at ${DEPS_DIR} (MT_MODE=${MT_MODE}, CFLAGS=${EXTRA_C_FLAGS})"
rm -rf "${DEPS_DIR}"
mkdir -p "${DEPS_DIR}" "${CACHE_DIR}"

if [ -f "${CLAPACK_TGZ}" ]; then
  CACHED_SHA256=$(shasum -a 256 "${CLAPACK_TGZ}" | awk '{print $1}')
  if [ "${CACHED_SHA256}" != "${CLAPACK_SHA256}" ]; then
    echo "==> Cached CLAPACK tarball checksum mismatch; re-downloading"
    rm -f "${CLAPACK_TGZ}"
  fi
fi

if [ ! -f "${CLAPACK_TGZ}" ]; then
  echo "==> Downloading CLAPACK bundle"
  curl -fL --retry 3 "${CLAPACK_URL}" -o "${CLAPACK_TGZ}"
fi

echo "==> Verifying sha256"
ACTUAL_SHA256=$(shasum -a 256 "${CLAPACK_TGZ}" | awk '{print $1}')
if [ "${ACTUAL_SHA256}" != "${CLAPACK_SHA256}" ]; then
  echo "ERROR: sha256 mismatch for ${CLAPACK_TGZ}"
  echo "  expected: ${CLAPACK_SHA256}"
  echo "  actual:   ${ACTUAL_SHA256}"
  echo "  If CLAPACK_URL was intentionally overridden to a different," \
       "verified release, set CLAPACK_SHA256 to match it."
  rm -f "${CLAPACK_TGZ}"
  exit 1
fi

echo "==> Extracting"
tar -xzf "${CLAPACK_TGZ}" -C "${DEPS_DIR}"

SRC_DIR="$(find "${DEPS_DIR}" -maxdepth 1 -type d ! -path "${DEPS_DIR}" -iname 'clapack-*' | head -n 1)"
if [ -z "${SRC_DIR}" ]; then
  echo "ERROR: CLAPACK source directory not found after extraction."
  exit 1
fi

# Portable in-place sed: GNU `sed -i` and BSD `sed -i ''` take different
# arguments. Detect and branch so the script works on macOS as well.
if sed --version >/dev/null 2>&1; then
  SED_INPLACE=(sed -i)
else
  SED_INPLACE=(sed -i '')
fi

# Patch missing stdio include in xerbla.c (needed for emcc/clang)
XERBLA_C="${SRC_DIR}/BLAS/SRC/xerbla.c"
if [ -f "${XERBLA_C}" ] && ! grep -q "stdio.h" "${XERBLA_C}"; then
  echo "==> Patching xerbla.c to include stdio.h"
  # BSD sed lacks `1i` so insert via a small temp-file step that works
  # on both GNU and BSD implementations.
  {
    echo "#include <stdio.h>"
    cat "${XERBLA_C}"
  } > "${XERBLA_C}.tmp"
  mv "${XERBLA_C}.tmp" "${XERBLA_C}"
fi

# Disable CLAPACK test builds (they fail under wasm-ld due to duplicate symbols)
ROOT_CMAKE="${SRC_DIR}/CMakeLists.txt"
BLAS_CMAKE="${SRC_DIR}/BLAS/CMakeLists.txt"
if [ -f "${ROOT_CMAKE}" ]; then
  "${SED_INPLACE[@]}" 's/^add_subdirectory(TESTING)/# add_subdirectory(TESTING)/' "${ROOT_CMAKE}"
  "${SED_INPLACE[@]}" 's/^enable_testing()/# enable_testing()/' "${ROOT_CMAKE}"
fi
if [ -f "${BLAS_CMAKE}" ]; then
  "${SED_INPLACE[@]}" 's/^add_subdirectory(TESTING)/# add_subdirectory(TESTING)/' "${BLAS_CMAKE}"
fi

BUILD_DIR="${DEPS_DIR}/build"
echo "==> Configuring with emcmake"
# CLAPACK 3.2.1 still uses a pre-3.5 `cmake_minimum_required`; modern CMake
# refuses that outright. `CMAKE_POLICY_VERSION_MINIMUM=3.5` opts in to
# compatibility behaviour without modifying vendored sources.
emcmake cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="${EXTRA_C_FLAGS}" \
  -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTING=OFF \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5

echo "==> Building"
# macOS (BSD) does not ship `nproc`; fall back to sysctl or single-job.
if [ -n "${QSIM_WASM_JOBS:-}" ]; then
  JOBS="$QSIM_WASM_JOBS"
elif command -v nproc >/dev/null 2>&1; then
  JOBS="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then
  JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 1)"
else
  JOBS=1
fi
# Serving hosts are shared infrastructure. Cap implicit host detection at four
# workers; callers may request fewer via QSIM_WASM_JOBS.
if [ "$JOBS" -gt 4 ]; then JOBS=4; fi
case "$JOBS" in 1|2|3|4) ;; *) echo "QSIM_WASM_JOBS must be in [1,4]" >&2; exit 2 ;; esac
emmake make -C "${BUILD_DIR}" -j"${JOBS}"

echo "==> Staging libs/headers"
LIB_DIR="${DEPS_DIR}/lib"
INCLUDE_DIR="${DEPS_DIR}/include"
mkdir -p "${LIB_DIR}" "${INCLUDE_DIR}"

find "${BUILD_DIR}" -name 'libclapack.a' -o -name 'liblapack.a' -o -name 'libblas.a' -o -name 'libf2c.a' | while read -r lib; do
  cp -f "${lib}" "${LIB_DIR}/"
done

# Remove the Fortran runtime main() to avoid Emscripten NO_ENTRY conflicts,
# and the s_copy/s_cat members to avoid signature mismatches against
# moonlab's own definitions. `emar d` on a member that isn't present in
# the archive is a no-op (exits 0) on both GNU ar and llvm-ar's emar
# wrapper, so a real removal failure (corrupt archive, wrong member name
# after a CLAPACK version bump) now surfaces instead of being masked by
# `|| true`.
if [ -f "${LIB_DIR}/libf2c.a" ]; then
  echo "==> Removing f2c main() from libf2c.a"
  emar d "${LIB_DIR}/libf2c.a" main.c.o
  echo "==> Removing f2c s_copy/s_cat to avoid signature mismatches"
  emar d "${LIB_DIR}/libf2c.a" s_copy.c.o s_cat.c.o
fi

# Copy headers from common CLAPACK locations
for hdr_dir in "${SRC_DIR}/INCLUDE" "${SRC_DIR}/F2CLIBS" "${SRC_DIR}/CBLAS/include" "${SRC_DIR}/SRC"; do
  if [ -d "${hdr_dir}" ]; then
    find "${hdr_dir}" -maxdepth 1 -name '*.h' -exec cp -f {} "${INCLUDE_DIR}/" \;
  fi
done

echo "==> Done. Contents:"
ls -l "${LIB_DIR}"
ls -l "${INCLUDE_DIR}" | head -n 20

cat <<'EOF'
If the build succeeds, CMake will auto-detect CLAPACK at:
  bindings/javascript/packages/core/emscripten/build/deps/clapack-wasm

You can override with:
  export CLAPACK_WASM_ROOT=/path/to/clapack-wasm
EOF
