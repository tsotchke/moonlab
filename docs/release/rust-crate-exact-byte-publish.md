# Exact-byte crates.io publication

Moonlab certifies the SHA-256 digest of each Rust crate tarball in the release
certificate via `scripts/package_rust_crates.sh`, and
`scripts/publish_crate_exact_bytes.py` publishes those certified bytes directly
through the raw registry API. Running `cargo publish` instead re-invokes
`cargo package` at publish time and emits a new tarball whose SHA-256 differs
from the certified artifact because the tarball embeds `.cargo_vcs_info.json`
and a `Cargo.lock`, making its bytes dependent on the checkout and
dependency-resolver state at packaging time. Packaging each crate once,
certifying its hash, and uploading those exact bytes eliminates that
discrepancy.

The exact-byte publication pipeline consists of the following tools:

- `scripts/package_rust_crates.sh <out-dir>` packages the three crates in
  dependency order and writes `SHA256SUMS` as the certification point.
- `scripts/publish_crate_exact_bytes.py` verifies a crate tarball against its
  certified SHA-256 digest and uploads those exact bytes without re-packaging.

## Publication order

The crates form a dependency chain and publish in dependency order, waiting for
the crates.io index to update between uploads
(`scripts/package_rust_crates.sh`):

1. `moonlab-sys` (`bindings/rust/moonlab-sys/Cargo.toml`)
2. `moonlab` (`bindings/rust/moonlab/Cargo.toml`, depends on `moonlab-sys`)
3. moonlab-tui (`bindings/rust/moonlab-tui/Cargo.toml`, depends on `moonlab`)

`moonlab` (`bindings/rust/moonlab/Cargo.toml`) and moonlab-tui
(`bindings/rust/moonlab-tui/Cargo.toml`) depend on siblings that are not yet on
crates.io. Because `cargo package` cannot resolve their path+version
dependencies until each sibling is published, `scripts/package_rust_crates.sh`
injects a temporary `--config patch.crates-io.<sibling>.path=...` override.
When `scripts/package_rust_crates.sh` packages
`bindings/rust/moonlab/Cargo.toml` and `bindings/rust/moonlab-tui/Cargo.toml`,
Cargo strips the patch from the packaged manifest, leaving the rewritten
registry dependency referencing `bindings/rust/moonlab-sys/Cargo.toml` (for
example, `moonlab-sys = "1.2.0"`).

## Authentication

The registry token (`scripts/publish_crate_exact_bytes.py`) is read from
`--token` or, if omitted, from the `CARGO_REGISTRY_TOKEN` environment variable
used by `cargo publish`. Because crates.io requires the token verbatim in the
`Authorization` header without a `Bearer` or `token` prefix, the publisher
sends the raw token directly. Invocations with `--dry-run` require no token.

```bash
export CARGO_REGISTRY_TOKEN=cio...          # a crates.io API token
python3 scripts/publish_crate_exact_bytes.py publish \
    --crate dist/rust/moonlab-sys-1.2.0.crate \
    --sha256 2660d0fab0f47aaa5e9758a729030b93089e1078eb87441b96a5fa082823596f
```

## Request body format

The endpoint and framing follow the upstream Cargo Registry Web API Publish
format (from the crates-io crate in rust-lang/cargo), implemented in
`scripts/publish_crate_exact_bytes.py`:

```
PUT {registry}/api/v1/crates/new
  Authorization: <token>                 # raw token, no scheme prefix
  Content-Type:  application/octet-stream
  Accept:        application/json
  User-Agent:    moonlab-exact-byte-publisher/1.0

body =
    u32_le(len(metadata_json))    # 4 bytes, little-endian
    metadata_json                 # JSON object: the crate metadata
    u32_le(len(crate_tarball))    # 4 bytes, little-endian
    crate_tarball                 # the .crate bytes, verbatim
```

The trailing segment (`scripts/publish_crate_exact_bytes.py`) is the crate file
read byte for byte from disk without regeneration. The publisher sends a
`User-Agent` header because crates.io rejects requests that omit it.

The metadata JSON object (`scripts/publish_crate_exact_bytes.py`) matches
Cargo's `NewCrate` structure (`name`, `vers`, `deps`, `features`, `authors`,
`description`, `documentation`, `homepage`, `readme`, `readme_file`, `keywords`,
`categories`, `license`, `license_file`, `repository`, `badges`, `links`,
`rust_version`). By default, the publisher derives this object from the crate's
embedded, Cargo-normalized `bindings/rust/moonlab-sys/Cargo.toml` or crate
manifest, which matches the manifest Cargo itself uploads with path dependencies
rewritten to registry dependencies. Passing `--metadata FILE` to
`scripts/publish_crate_exact_bytes.py` supplies an explicit metadata object
instead. Inspect the derived metadata with the following command:

```bash
python3 scripts/publish_crate_exact_bytes.py metadata --crate <path>.crate
```

## Testing against a local registry

`--registry-url` (or `$MOONLAB_REGISTRY_URL`) in
`scripts/publish_crate_exact_bytes.py` directs the uploader to any base URL so
that the full wire path can be exercised without contacting crates.io. Passing
`--dry-run` validates and prints the request without sending it, whereas
`--emit-body` writes the exact request body to a file for inspection.

```bash
python3 scripts/publish_crate_exact_bytes.py publish \
    --crate <path>.crate --sha256 <hex> \
    --registry-url http://127.0.0.1:8099 --dry-run --emit-body /tmp/body.bin
```

`scripts/test_publish_crate_exact_bytes.py` packages the three crates, asserts
that the emitted body ends with the exact crate bytes, asserts that the
publisher fails closed on a mismatched hash, and uploads to an in-process
registry to confirm that the bytes arrive unchanged over the wire with the
documented headers.

## Failure modes

Every error condition in `scripts/publish_crate_exact_bytes.py` fails closed
with a non-zero exit status and uploads nothing:

- The crate file is missing or unreadable.
- The computed SHA-256 does not equal the expected SHA-256. Checked in
  `scripts/publish_crate_exact_bytes.py` (`verify_hash`) before the request
  body is built and before the network is touched, so mismatched bytes are
  never sent and `--emit-body` writes no body file.
- The expected hash is not a 64-character hex digest.
- The metadata or the tarball is larger than the 32-bit unsigned length prefix
  allows.
- The metadata lacks a `name` or `vers` field.
- No token is available for a real (non-`--dry-run`) upload.
- The registry cannot be reached, or it responds with a non-2xx status or a
  JSON `errors` array. The publisher surfaces the registry's error detail. A
  409/duplicate response from crates.io indicates that the version is already
  published; re-running is safe only after confirming that the certified hash
  matches the published artifact.

## Determinism and residual risk

`cargo package` (`scripts/package_rust_crates.sh`) is byte-reproducible for a
**fixed** commit, toolchain, and dependency-index state, producing identical
tarballs across repeated runs from the same checkout. It is **not**
reproducible across changes to those inputs because the tarball embeds the
following files:

- `.cargo_vcs_info.json`, which records the git commit SHA; and
- `Cargo.lock`, which pins exact dependency versions resolved from the index at
  packaging time.

The exact-byte path (`scripts/package_rust_crates.sh`,
`scripts/publish_crate_exact_bytes.py`, and the GitHub Actions release
workflow) prevents hash drift by packaging each crate once and both certifying
and publishing that single artifact. The release workflow runs packaging and
certification in one job (`rust-crates`, which uploads the crate files and
`SHA256SUMS` as a workflow artifact) and consumes that same artifact downstream
in `publish-rust`, which downloads and uploads the exact bytes. Re-running
`cargo package` between `scripts/package_rust_crates.sh` certification and
`scripts/publish_crate_exact_bytes.py` publication can resolve a newer
transitive dependency and alter the tarball hash.
