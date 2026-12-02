#!/usr/bin/env bash
# Package a CMake-built Moonlab tree using the install manifest.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/build"
OUTPUT=""
KEEP_STAGING="${MOONLAB_PACKAGE_KEEP_STAGING:-0}"
STAGING_DIR="${MOONLAB_PACKAGE_STAGING_DIR:-}"

usage() {
    cat <<EOF
Usage: $0 --output <tar.gz> [--build-dir <build-dir>]

Packages an existing CMake build by running:
  cmake --install <build-dir> --prefix <staging>

The resulting archive includes the installed library, CMake package files,
all installed public headers, README.md, and LICENSE.

Environment:
  MOONLAB_PACKAGE_STAGING_DIR   Reuse this staging directory.
  MOONLAB_PACKAGE_KEEP_STAGING  Keep temporary staging directory when set to 1.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --output)
            OUTPUT="$2"
            shift 2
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

if [[ -z "$OUTPUT" ]]; then
    echo "--output is required" >&2
    usage >&2
    exit 2
fi

BUILD_DIR="$(cd "$ROOT" && cd "$BUILD_DIR" && pwd)"
case "$OUTPUT" in
    /*)
        mkdir -p "$(dirname "$OUTPUT")"
        ;;
    *)
        OUTPUT="$ROOT/$OUTPUT"
        mkdir -p "$(dirname "$OUTPUT")"
        ;;
esac

if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    echo "CMake build directory not configured: $BUILD_DIR" >&2
    exit 2
fi

if [[ -z "$STAGING_DIR" ]]; then
    STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/moonlab-package.XXXXXX")"
    if [[ "$KEEP_STAGING" != "1" ]]; then
        trap 'rm -rf "$STAGING_DIR"' EXIT
    fi
else
    rm -rf "$STAGING_DIR"
    mkdir -p "$STAGING_DIR"
fi

cmake --install "$BUILD_DIR" --prefix "$STAGING_DIR"

# The installed macOS dylib references @rpath/libomp.dylib so a consumer's
# own OpenMP runtime can satisfy it (issue #27).  A redistributable tarball
# has to resolve that reference on a machine with no Homebrew, so it also
# carries libomp beside libquantumsim.  The component is EXCLUDE_FROM_ALL so
# that only the tarball gets it -- a plain `cmake --install` into a system
# prefix must not shadow the package manager's libomp.
if [[ "$(uname -s)" == "Darwin" ]]; then
    cmake --install "$BUILD_DIR" --prefix "$STAGING_DIR" --component openmp-runtime
fi

cp "$ROOT/README.md" "$ROOT/LICENSE" "$STAGING_DIR/"

# CMAKE_INSTALL_LIBDIR is not always "lib".  GNUInstallDirs picks lib64 on
# plenty of 64-bit hosts, and every path below has to follow the tree that
# was actually installed rather than assume one.  Locate it by the package
# config file the install always emits under <libdir>/cmake/quantumsim.
qs_config="$(find "$STAGING_DIR" -maxdepth 5 \
    -path '*/cmake/quantumsim/quantumsim-config.cmake' -print -quit)"
if [[ -z "$qs_config" ]]; then
    echo "release package missing quantumsim-config.cmake under any libdir" >&2
    exit 1
fi
libdir_abs="${qs_config%/cmake/quantumsim/quantumsim-config.cmake}"
LIBDIR="${libdir_abs#"$STAGING_DIR"/}"

if [[ "$(uname -s)" == "Darwin" ]]; then
    # The release archive is a redistributable SDK, not a Homebrew build
    # tree. Bundle OpenSSL and retain plain cmake/Homebrew install behavior.
    openssl_prefix=""
    if command -v brew >/dev/null; then
        openssl_prefix="$(brew --prefix openssl@3 2>/dev/null)"
    fi
    if [[ -z "$openssl_prefix" ]]; then
        echo "macOS release packaging requires Homebrew openssl@3" >&2
        exit 1
    fi
    for dylib in libssl.3.dylib libcrypto.3.dylib; do
        if [[ ! -f "$openssl_prefix/lib/$dylib" ]]; then
            echo "missing Homebrew OpenSSL runtime: $openssl_prefix/lib/$dylib" >&2
            exit 1
        fi
        cp "$openssl_prefix/lib/$dylib" "$STAGING_DIR/$LIBDIR/$dylib"
    done
    openssl_license=""
    for candidate in \
        "$openssl_prefix/share/doc/openssl@3/LICENSE.txt" \
        "$openssl_prefix/share/doc/openssl@3/LICENSE" \
        "$openssl_prefix/LICENSE.txt"; do
        if [[ -s "$candidate" ]]; then openssl_license="$candidate"; break; fi
    done
    if [[ -z "$openssl_license" ]]; then
        echo "unable to locate the OpenSSL license under $openssl_prefix" >&2
        exit 1
    fi
    mkdir -p "$STAGING_DIR/share/licenses/openssl"
    cp "$openssl_license" "$STAGING_DIR/share/licenses/openssl/LICENSE.txt"

    # When built with QSIM_ENABLE_TENSORCORE=ON, stage the linked TensorCore
    # dylib (and tensorcore.metallib if present) beside libquantumsim so the
    # packaged archive relocates cleanly without build-tree rpaths.
    tc_needed="$(otool -L "$STAGING_DIR/$LIBDIR"/libquantumsim.*.dylib 2>/dev/null \
        | awk '/libtensorcore/{print $1; exit}')"
    if [[ -n "$tc_needed" ]]; then
        tc_cmake_dir="$(awk -F= '/^tensorcore_DIR:/{print $2; exit}' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null || true)"
        tc_lib_dir=""
        if [[ -n "$tc_cmake_dir" ]]; then
            tc_lib_dir="$(cd "$tc_cmake_dir/../.." 2>/dev/null && pwd || true)"
        fi
        tc_leaf="${tc_needed##*/}"
        if [[ -n "$tc_lib_dir" && -f "$tc_lib_dir/$tc_leaf" ]]; then
            cp -P "$tc_lib_dir"/libtensorcore*.dylib "$STAGING_DIR/$LIBDIR/"
            if [[ -f "$tc_lib_dir/tensorcore.metallib" ]]; then
                cp "$tc_lib_dir/tensorcore.metallib" "$STAGING_DIR/$LIBDIR/"
            fi
        fi
    fi
fi

required=(
    "$LIBDIR"
    "include/moonlab/moonlab_export.h"
    "include/moonlab/moonlab_api.h"
    "include/moonlab_features.h"
    "include/moonlab_build_info.h"
    "include/quantumsim/applications/moonlab_export.h"
    "include/quantumsim/applications/moonlab_api.h"
    "include/quantumsim/algorithms/tensor_network/ca_mps.h"
    "$LIBDIR/cmake/quantumsim/quantumsim-config.cmake"
    "$LIBDIR/pkgconfig/quantumsim.pc"
    "README.md"
    "LICENSE"
)

for rel in "${required[@]}"; do
    if [[ ! -e "$STAGING_DIR/$rel" ]]; then
        echo "release package missing required entry: $rel" >&2
        exit 1
    fi
done

if ! compgen -G "$STAGING_DIR/$LIBDIR/libquantumsim.*" >/dev/null; then
    echo "release package missing libquantumsim artifact under $LIBDIR" >&2
    exit 1
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
    command -v install_name_tool >/dev/null || {
        echo "macOS release packaging requires install_name_tool" >&2
        exit 1
    }
    # Rewrite both the shipped library and control server.  Also normalize
    # the bundled OpenSSL IDs and their internal SSL -> crypto dependency.
    for dylib in "$STAGING_DIR/$LIBDIR"/libquantumsim.*.dylib "$STAGING_DIR/$LIBDIR"/libssl.3.dylib "$STAGING_DIR/$LIBDIR"/libcrypto.3.dylib; do
        [[ -f "$dylib" && ! -L "$dylib" ]] || continue
        case "$(basename "$dylib")" in
            libssl.3.dylib|libcrypto.3.dylib)
                install_name_tool -id "@rpath/$(basename "$dylib")" "$dylib"
                ;;
        esac
        while read -r old; do
            [[ -n "$old" ]] || continue
            leaf="${old##*/}"
            case "$leaf" in
                libssl.3.dylib|libcrypto.3.dylib)
                    install_name_tool -change "$old" "@rpath/$leaf" "$dylib"
                    ;;
            esac
        done < <(otool -L "$dylib" | awk 'NR > 1 {print $1}')
    done
    for executable in "$STAGING_DIR/bin/moonlab-control-server"; do
        [[ -f "$executable" ]] || continue
        while read -r old; do
            [[ -n "$old" ]] || continue
            leaf="${old##*/}"
            case "$leaf" in
                libssl.3.dylib|libcrypto.3.dylib)
                    install_name_tool -change "$old" "@rpath/$leaf" "$executable"
                    ;;
            esac
        done < <(otool -L "$executable" | awk 'NR > 1 {print $1}')
    done
    if command -v codesign >/dev/null; then
        for image in "$STAGING_DIR/$LIBDIR"/lib*.dylib "$STAGING_DIR/bin/moonlab-control-server"; do
            [[ -f "$image" && ! -L "$image" ]] || continue
            codesign --force --sign - "$image"
        done
    fi
fi

# Every @rpath dependency of the shipped dylib must resolve inside the
# package: INSTALL_RPATH is loader-relative only, so nothing outside the
# package libdir can satisfy it on a clean machine.  Catch a missing bundled
# runtime here rather than in the consumer's dyld abort.
if [[ "$(uname -s)" == "Darwin" ]] && command -v otool >/dev/null; then
    # A redistributed third-party runtime ships with its license text.
    if [[ -f "$STAGING_DIR/$LIBDIR/libomp.dylib" \
          && ! -f "$STAGING_DIR/share/licenses/libomp/LICENSE.TXT" ]]; then
        echo "release package bundles libomp without share/licenses/libomp/LICENSE.TXT" >&2
        exit 1
    fi
    for required in libssl.3.dylib libcrypto.3.dylib; do
        [[ -f "$STAGING_DIR/$LIBDIR/$required" ]] || {
            echo "release package missing bundled OpenSSL runtime $required" >&2
            exit 1
        }
    done
    [[ -s "$STAGING_DIR/share/licenses/openssl/LICENSE.txt" ]] || {
        echo "release package bundles OpenSSL without its license" >&2
        exit 1
    }
    for dylib in "$STAGING_DIR"/"$LIBDIR"/lib*.dylib "$STAGING_DIR/bin/moonlab-control-server"; do
        [[ -f "$dylib" && ! -L "$dylib" ]] || continue
        while read -r dep; do
            leaf="${dep#@rpath/}"
            if [[ ! -e "$STAGING_DIR/$LIBDIR/$leaf" ]]; then
                echo "release package dylib references $dep but $LIBDIR/$leaf is absent" >&2
                exit 1
            fi
        done < <(otool -L "$dylib" | awk '/^\t@rpath\//{print $1}' \
                    | grep -v '^@rpath/libquantumsim\.')
        if otool -L "$dylib" | grep -Eq $'\t/(opt/homebrew|usr/local)/'; then
            echo "release package dylib retains an absolute Homebrew dependency: $dylib" >&2
            exit 1
        fi
    done
fi

tar -czf "$OUTPUT" -C "$STAGING_DIR" .
echo "$OUTPUT"
