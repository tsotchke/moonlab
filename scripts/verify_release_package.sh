#!/usr/bin/env bash
# Verify that a release tarball works for an external CMake/pkg-config consumer.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGE=""
WORK_DIR="${MOONLAB_VERIFY_WORK_DIR:-}"
KEEP_WORK_DIR="${MOONLAB_VERIFY_KEEP_WORK_DIR:-0}"
CMAKE_LOG=""
PKG_CONFIG_LOG=""
REQUIRE_PKG_CONFIG=0

usage() {
    cat <<EOF
Usage: $0 --package <moonlab-release.tar.gz> [options]

Options:
  --work-dir <dir>          Use a specific consumer work directory
  --keep-work-dir           Preserve the consumer work directory
  --cmake-log <path>        Record the CMake consumer output
  --pkg-config-log <path>   Record the pkg-config consumer output
  --require-pkg-config      Fail instead of skipping when pkg-config is absent

Environment:
  MOONLAB_VERIFY_WORK_DIR  Explicit durable work directory to recreate. When
                            unset, the verifier uses an ephemeral directory.

Extracts a release tarball, configures a tiny external CMake project with
find_package(quantumsim CONFIG), includes the public Moonlab ABI headers, links
against quantumsim::quantumsim, and runs the resulting executable.  When
pkg-config is available, it also compiles and runs the same consumer through
<libdir>/pkgconfig/quantumsim.pc.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --package)
            PACKAGE="$2"
            shift 2
            ;;
        --work-dir)
            WORK_DIR="$2"
            shift 2
            ;;
        --keep-work-dir)
            KEEP_WORK_DIR=1
            shift
            ;;
        --cmake-log)
            [[ $# -ge 2 ]] || { echo "--cmake-log requires a value" >&2; exit 2; }
            CMAKE_LOG="$2"
            shift 2
            ;;
        --pkg-config-log)
            [[ $# -ge 2 ]] || { echo "--pkg-config-log requires a value" >&2; exit 2; }
            PKG_CONFIG_LOG="$2"
            shift 2
            ;;
        --require-pkg-config)
            REQUIRE_PKG_CONFIG=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$PACKAGE" ]]; then
    echo "--package is required" >&2
    usage >&2
    exit 2
fi

case "$PACKAGE" in
    /*) ;;
    *) PACKAGE="$ROOT/$PACKAGE" ;;
esac
if [[ ! -f "$PACKAGE" ]]; then
    echo "release package not found: $PACKAGE" >&2
    exit 2
fi

if [[ -z "$WORK_DIR" ]]; then
    WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/moonlab-release-consumer.XXXXXX")"
else
    # Only the caller-supplied directory is recreated; the default path above
    # remains ephemeral for CI and no broad workspace path is inferred.
    rm -rf "$WORK_DIR"
    mkdir -p "$WORK_DIR"
fi

if [[ "$KEEP_WORK_DIR" != "1" ]]; then
    trap 'rm -rf "$WORK_DIR"' EXIT
else
    echo "[verify-release] keeping work dir: $WORK_DIR"
fi

PREFIX="$WORK_DIR/prefix"
CONSUMER_DIR="$WORK_DIR/consumer"
CMAKE_BUILD_DIR="$WORK_DIR/cmake-build"
mkdir -p "$PREFIX" "$CONSUMER_DIR"

tar -xzf "$PACKAGE" -C "$PREFIX"

# CMAKE_INSTALL_LIBDIR is not always "lib" -- GNUInstallDirs picks lib64 on
# plenty of 64-bit hosts -- so follow the tree that was actually packaged.
qs_config="$(find "$PREFIX" -maxdepth 5 \
    -path '*/cmake/quantumsim/quantumsim-config.cmake' -print -quit)"
if [[ -z "$qs_config" ]]; then
    echo "release package has no quantumsim-config.cmake under any libdir" >&2
    exit 1
fi
libdir_abs="${qs_config%/cmake/quantumsim/quantumsim-config.cmake}"
LIBDIR="${libdir_abs#"$PREFIX"/}"
echo "[verify-release] package libdir: $LIBDIR"

verify_export_relocatability() {
    local target_file
    while IFS= read -r target_file; do
        [[ -f "$target_file" ]] || continue
        # Only interface properties affect downstream consumers. Remove the
        # supported install-prefix placeholder before scanning; target names,
        # generator expressions, and ${_IMPORT_PREFIX}-relative paths remain
        # valid, while arbitrary absolute Unix/Windows paths are forbidden.
        if python3 - "$target_file" <<'PY'
import re
import sys
text = open(sys.argv[1], encoding="utf-8").read()
for match in re.finditer(r"INTERFACE_(?:LINK_LIBRARIES|INCLUDE_DIRECTORIES)\b(.*?)\)", text, re.S):
    prop = match.group(1).replace("${_IMPORT_PREFIX}", "IMPORT_PREFIX")
    # The colon catches absolute paths nested in generator expressions such as
    # $<LINK_ONLY:/build/host/libfoo.a>; relative INSTALL_INTERFACE entries
    # remain valid because their slash is preceded by a path character.
    if re.search(r"(?:^|[\s(;\":])(?:/|[A-Za-z]:[\\/])", prop):
        raise SystemExit(0)
raise SystemExit(1)
PY
        then
            echo "[verify-release] exported CMake target retains a build-machine absolute path: $target_file" >&2
            return 1
        fi
    done < <(find "$PREFIX/$LIBDIR/cmake/quantumsim" -maxdepth 1 -name 'quantumsim-targets*.cmake' -type f -print)
}
verify_export_relocatability

required=(
    "include/moonlab/moonlab_export.h"
    "include/moonlab/moonlab_api.h"
    "include/moonlab_features.h"
    "include/moonlab_build_info.h"
    "include/quantumsim/algorithms/tensor_network/ca_mps.h"
    "$LIBDIR/cmake/quantumsim/quantumsim-config.cmake"
    "$LIBDIR/pkgconfig/quantumsim.pc"
)

for rel in "${required[@]}"; do
    if [[ ! -e "$PREFIX/$rel" ]]; then
        echo "release package missing consumer entry: $rel" >&2
        exit 1
    fi
done

# Issue #27: no absolute build-machine OpenMP path may survive into the
# shipped dylib.  A baked Homebrew/vendored directory makes a consumer that
# already carries its own OpenMP runtime map a second libomp image and abort
# with OMP Error #15.  The reference must stay @rpath-relative, every rpath
# entry must be loader-relative, and the bundled runtime must keep the
# @rpath install name that lets dyld dedup against an already-loaded copy.
verify_macos_runtime_contract() {
    local dylib rpath_line bad=0
    local server="$PREFIX/bin/moonlab-control-server"
    if [[ -f "$server" ]] && ! otool -l "$server" | grep -Fq 'path @loader_path/../lib'; then
        echo "[verify-release] macOS control-server lacks @loader_path/../lib LC_RPATH" >&2
        return 1
    fi
    for dylib in "$PREFIX"/"$LIBDIR"/lib*.dylib "$PREFIX"/bin/moonlab-control-server; do
        [[ -f "$dylib" && ! -L "$dylib" ]] || continue

        while read -r dep; do
            case "$dep" in
                /*libomp*|/*libgomp*|/*libiomp*)
                    echo "installed dylib carries an absolute OpenMP load command: $dep" >&2
                    bad=1
                    ;;
            esac
        done < <(otool -L "$dylib" | awk 'NR>1{print $1}')

        if otool -L "$dylib" | grep -Eq $'\t/(opt/homebrew|usr/local)/'; then
            echo "installed Moonlab image carries an absolute Homebrew dependency: $dylib" >&2
            bad=1
        fi

        while read -r rpath_line; do
            case "$rpath_line" in
                @loader_path|@loader_path/*|@executable_path|@executable_path/*) ;;
                *)
                    echo "installed dylib carries a non-relocatable rpath: $rpath_line" >&2
                    bad=1
                    ;;
            esac
        done < <(otool -l "$dylib" | awk '/^ *cmd LC_RPATH$/{f=1;next} f&&/^ *path /{print $2;f=0}')

        # Loader-relative rpaths can only be satisfied from inside the
        # package, so every @rpath dependency must be present here.  Say so
        # plainly instead of leaving the consumer to abort in dyld.
        while read -r dep; do
            case "$dep" in
                @rpath/*)
                    if [[ ! -e "$PREFIX/$LIBDIR/${dep#@rpath/}" ]]; then
                        echo "dylib needs $dep but $LIBDIR/${dep#@rpath/} is not in the package" >&2
                        bad=1
                    fi
                    ;;
            esac
        done < <(otool -L "$dylib" | awk 'NR>1{print $1}')
    done

    if [[ -f "$PREFIX/$LIBDIR/libomp.dylib" ]]; then
        local omp_id
        omp_id="$(otool -D "$PREFIX/$LIBDIR/libomp.dylib" | tail -n 1)"
        if [[ "$omp_id" != "@rpath/libomp.dylib" ]]; then
            echo "bundled libomp install name is '$omp_id', expected @rpath/libomp.dylib" >&2
            bad=1
        fi
        # Redistributing LLVM's runtime requires shipping its Apache-2.0
        # WITH LLVM-exception text.
        if [[ ! -s "$PREFIX/share/licenses/libomp/LICENSE.TXT" ]]; then
            echo "package bundles libomp without share/licenses/libomp/LICENSE.TXT" >&2
            bad=1
        fi
    fi

    for openssl in libssl.3.dylib libcrypto.3.dylib; do
        if [[ ! -f "$PREFIX/$LIBDIR/$openssl" ]]; then
            echo "macOS release package is missing bundled $openssl" >&2
            bad=1
            continue
        fi
        openssl_id="$(otool -D "$PREFIX/$LIBDIR/$openssl" | tail -n 1)"
        if [[ "$openssl_id" != "@rpath/$openssl" ]]; then
            echo "bundled $openssl install name is '$openssl_id', expected @rpath/$openssl" >&2
            bad=1
        fi
        if otool -L "$PREFIX/$LIBDIR/$openssl" | grep -Eq $'\t/(opt/homebrew|usr/local)/'; then
            echo "bundled $openssl retains an absolute Homebrew dependency" >&2
            bad=1
        fi
    done
    if [[ ! -s "$PREFIX/share/licenses/openssl/LICENSE.txt" ]]; then
        echo "package bundles OpenSSL without share/licenses/openssl/LICENSE.txt" >&2
        bad=1
    fi

    if [[ "$bad" -ne 0 ]]; then
        echo "[verify-release] macOS runtime dependency contract violated" >&2
        exit 1
    fi
    echo "[verify-release] macOS runtime dependency contract OK"
}

verify_linux_control_plane_runtime_contract() {
    local server="$PREFIX/bin/moonlab-control-server"
    [[ -f "$server" ]] || return 0
    command -v readelf >/dev/null || {
        echo "[verify-release] readelf is required to verify Linux control-server loader closure" >&2
        return 1
    }
    if ! readelf -d "$server" | grep -Eq '\(RUNPATH\).*\$ORIGIN/\.\./lib|\(RPATH\).*\$ORIGIN/\.\./lib'; then
        echo "[verify-release] Linux control-server lacks loader-relative ../lib RUNPATH/RPATH" >&2
        return 1
    fi
    echo "[verify-release] Linux control-plane loader contract OK"
}

if [[ "$(uname -s)" == "Darwin" ]] && command -v otool >/dev/null; then
    verify_macos_runtime_contract
fi
if [[ "$(uname -s)" == "Linux" ]]; then
    verify_linux_control_plane_runtime_contract
fi

cat >"$CONSUMER_DIR/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.20)
project(moonlab_release_consumer C)

find_package(quantumsim CONFIG REQUIRED)

if(NOT TARGET quantumsim::quantumsim)
    message(FATAL_ERROR "quantumsim::quantumsim target was not exported")
endif()

if(NOT DEFINED MOONLAB_EXPECT_PREFIX)
    message(FATAL_ERROR "MOONLAB_EXPECT_PREFIX is required")
endif()

file(REAL_PATH "${MOONLAB_EXPECT_PREFIX}/include" expected_include)
file(REAL_PATH "${QUANTUMSIM_INCLUDE_DIRS}" actual_include)
if(NOT actual_include STREQUAL expected_include)
    message(FATAL_ERROR
        "QUANTUMSIM_INCLUDE_DIRS is not relocatable: "
        "${actual_include} != ${expected_include}")
endif()

foreach(header
        moonlab/moonlab_export.h
        moonlab/moonlab_api.h
        moonlab_features.h
        moonlab_build_info.h
        quantumsim/algorithms/tensor_network/ca_mps.h)
    if(NOT EXISTS "${QUANTUMSIM_INCLUDE_DIRS}/${header}")
        message(FATAL_ERROR "missing installed header: ${header}")
    endif()
endforeach()

add_executable(moonlab_release_consumer consumer.c)
target_link_libraries(moonlab_release_consumer PRIVATE quantumsim::quantumsim)
EOF

cat >"$CONSUMER_DIR/consumer.c" <<'EOF'
#include <complex.h>
#include <stdio.h>

#include <moonlab/moonlab_export.h>
#include <moonlab_features.h>
#include <quantumsim/algorithms/tensor_network/ca_mps.h>

int main(void) {
    int major = -1;
    int minor = -1;
    int patch = -1;
    moonlab_abi_version(&major, &minor, &patch);
    if (major < 0 || minor < 0 || patch < 0) {
        fprintf(stderr, "invalid ABI version %d.%d.%d\n", major, minor, patch);
        return 1;
    }

    moonlab_ca_mps_t* state = 0;
    (void)state;
    printf("moonlab release consumer OK %d.%d.%d features=%s\n",
           major, minor, patch, MOONLAB_VERSION_STRING);
    return 0;
}
EOF

run_with_library_path() {
    local exe="$1"
    case "$(uname -s)" in
        Darwin)
            DYLD_LIBRARY_PATH="$PREFIX/$LIBDIR:${DYLD_LIBRARY_PATH:-}" "$exe"
            ;;
        Linux)
            LD_LIBRARY_PATH="$PREFIX/$LIBDIR:${LD_LIBRARY_PATH:-}" "$exe"
            ;;
        *)
            "$exe"
            ;;
    esac
}

run_cmake_consumer() {
    cmake -S "$CONSUMER_DIR" -B "$CMAKE_BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="$PREFIX" \
        -DMOONLAB_EXPECT_PREFIX="$PREFIX"
    cmake --build "$CMAKE_BUILD_DIR" -j
    run_with_library_path "$CMAKE_BUILD_DIR/moonlab_release_consumer"
    if [[ "$(uname -s)" == "Darwin" ]]; then
        # A real consumer does not set DYLD_LIBRARY_PATH.  The exported
        # target's rpath plus the dylib's own loader-relative rpath must
        # resolve every dependency, including the bundled OpenMP runtime.
        echo "[verify-release] rerunning the CMake consumer without DYLD_LIBRARY_PATH"
        env -u DYLD_LIBRARY_PATH "$CMAKE_BUILD_DIR/moonlab_release_consumer"
    fi
}

run_pkg_config_consumer() {
    export PKG_CONFIG_PATH="$PREFIX/$LIBDIR/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    # NixOS wraps pkg-config for the active target and deliberately reads the
    # target-specific path instead of PKG_CONFIG_PATH.  Export both spellings
    # so the extracted package is verified rather than silently hidden by the
    # wrapper; conventional pkg-config implementations ignore the extra one.
    export PKG_CONFIG_PATH_FOR_TARGET="$PKG_CONFIG_PATH"
    pkg-config --exists quantumsim

    read -r -a pkg_cflags <<<"$(pkg-config --cflags quantumsim)"
    read -r -a pkg_libs <<<"$(pkg-config --libs quantumsim)"
    cc "${pkg_cflags[@]}" "$CONSUMER_DIR/consumer.c" \
        -o "$WORK_DIR/pkg-config-consumer" "${pkg_libs[@]}"
    run_with_library_path "$WORK_DIR/pkg-config-consumer"
}

if [[ -n "$CMAKE_LOG" ]]; then
    mkdir -p "$(dirname "$CMAKE_LOG")"
    run_cmake_consumer 2>&1 | tee "$CMAKE_LOG"
else
    run_cmake_consumer
fi

if command -v pkg-config >/dev/null && command -v cc >/dev/null; then
    if [[ -n "$PKG_CONFIG_LOG" ]]; then
        mkdir -p "$(dirname "$PKG_CONFIG_LOG")"
        run_pkg_config_consumer 2>&1 | tee "$PKG_CONFIG_LOG"
    else
        run_pkg_config_consumer
    fi
else
    if [[ "$REQUIRE_PKG_CONFIG" -eq 1 ]]; then
        echo "[verify-release] pkg-config and cc are required for this verification" >&2
        exit 1
    fi
    echo "[verify-release] pkg-config or cc not available; skipping pkg-config consumer"
fi

echo "[verify-release] package consumer verification passed: $PACKAGE"
