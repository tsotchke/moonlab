# Moonlab JavaScript Bindings

Moonlab provides JavaScript/TypeScript bindings, a WebAssembly (WASM) build, and a Vite demonstration application in `bindings/javascript`.

## Directory Contents
- `packages/core`: WASM build and JS bindings (`@tsotchkecorp/moonlab`).
- `demo`: Vite demonstration application (Orbital Explorer and additional examples).

## Prerequisites
- Node.js 18+ (20+ recommended)
- `pnpm` (Corepack or global installation)
  - Corepack (preferred): `corepack enable`
  - Global: `npm i -g pnpm`
- Emscripten SDK (`emcc` on PATH) for WASM builds

## Dependency Installation
From the repository root:
```
cd bindings/javascript
pnpm install
```

## Demo Execution
```
cd bindings/javascript
pnpm --filter @tsotchkecorp/moonlab-demo dev
```

## GitHub Pages Build
The following command builds the demo into `/docs` at the repository root with relative asset paths:
```
cd bindings/javascript
pnpm --filter @tsotchkecorp/moonlab-demo build:gh-pages
```
The script automatically builds CLAPACK if the libraries are missing, which requires network access.
The generated demo entry point is `/docs/index.html`.

## Tensor Network and DMRG Support
- Tensor-network solver sources are compiled into the WASM build (DMRG/TDVP helpers, MPS operations).
- Additional JS bindings are exposed in `@tsotchkecorp/moonlab`:
  - `TensorNetworkState`
  - `dmrgTFIMGroundState`
- The Orbital demo uses the DMRG transverse-field Ising model (TFIM) ground-state distribution to modulate the orbital cloud.

## Emscripten Toolchain
- The WASM build is driven by CMake in `packages/core/emscripten`.
- Ensure `emcc` is on PATH (source `emsdk_env.sh`).
- The current release build is tested with Emscripten 4.0.22.

## BLAS/LAPACK Requirement (WASM)
Tensor-network solvers require BLAS/LAPACK for singular value decomposition (SVD) and matrix operations, using a C-only CLAPACK build without Fortran as a portable fallback.

### CLAPACK (Recommended)
Script: `packages/core/emscripten/build-clapack-wasm.sh`
- Downloads `clapack-3.2.1-CMAKE.tgz` from netlib.
- Builds with `emcmake`/`emmake`.
- Stages libraries and headers in:
  - `packages/core/emscripten/build/deps/clapack-wasm/lib`
  - `packages/core/emscripten/build/deps/clapack-wasm/include`

The CMake build detects this location automatically. To override the default path, set `CLAPACK_WASM_ROOT`:
```
export CLAPACK_WASM_ROOT=/path/to/clapack-wasm
```

### OpenBLAS (Optional)
To use a prebuilt WASM OpenBLAS bundle, set `OPENBLAS_WASM_ROOT`:
```
export OPENBLAS_WASM_ROOT=/path/to/openblas-wasm
```
Expected layout:
- `libopenblas.a`
- `include/` with `cblas.h` and `lapacke.h`

If `OPENBLAS_WASM_ROOT` is set and valid, it takes precedence over CLAPACK.

## Build Steps
```
cd bindings/javascript/packages/core/emscripten
bash build-clapack-wasm.sh

cd /home/cos/projects/moonlab/bindings/javascript
pnpm --filter @tsotchkecorp/moonlab build
pnpm --filter @tsotchkecorp/moonlab-demo dev
```

**Notes:**
- The WASM linker may emit warnings about `s_copy`/`s_cat` signature mismatches from `libf2c.a`; these are expected.
- A small `f2c_stub.c` is included in the WASM build to satisfy the `MAIN__` symbol required by `libf2c.a`.
