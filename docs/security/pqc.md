# Moonlab PQC Security Posture

Moonlab's post-quantum cryptography (PQC) subsystem, introduced in v0.2.0, operates under the threat model, guarantees, and explicit non-guarantees specified below. Review these boundaries before integrating Moonlab PQC into systems that protect sensitive assets.

## Summary

- Moonlab provides Tier-1 **reference implementations** of FIPS 202 (SHA-3,
  SHAKE in `src/crypto/sha3/sha3.h`) and FIPS 203 (ML-KEM-512, ML-KEM-768,
  ML-KEM-1024 in `src/crypto/mlkem/mlkem.h`).
- The Tier-1 arithmetic is **byte-for-byte correct** against NIST and
  pq-crystals vectors. FIPS 202 passes every NIST known-answer test (KAT)
  included in `tests/unit/test_sha3.c`, and FIPS 203 is anchored via
  SHA3-256 fingerprints of `(ek, dk, ct, ss)` derived from the
  official NIST count=0 seed through the SP 800-90A CTR_DRBG (`src/crypto/drbg/ctr_drbg.h`).
- **Tier-2 Warning (`src/crypto/pqc_suite.h` / `src/crypto/pqc_suite.c`):**
  The v1.4.0 experimental K6 pqc_suite module (ML-DSA, SLH-DSA, FN-DSA,
  and HQC prototypes) consists of **non-KAT-verified, non-FIPS-compliant**
  experimental prototypes. They are **NOT** compliant with FIPS 204, FIPS 205,
  FIPS 206, or NIST HQC and **must not be used in security-sensitive or
  production paths**; only `src/crypto/mlkem/mlkem.h` is Tier-1 reference ML-KEM.
- Moonlab PQC is **not FIPS-140-certified**, **not CAVP-validated**,
  and **not hardened against side-channel adversaries**.
- Appropriate uses for the Tier-1 ML-KEM path include learning, research,
  integration testing, conditioned-hybrid-RNG PQC workflows, proof-of-concept
  protocols, and interoperability experiments.
- Do not use Moonlab PQC to store sensitive keys on adversarial hardware,
  satisfy FIPS certification requirements, or protect high-stakes production
  deployments where a side-channel leak carries financial consequences.
  For those deployments, place the explicit-seed API (`src/crypto/mlkem/mlkem.h`,
  `src/applications/moonlab_export.h`) behind a validated BoringSSL or OpenSSL
  EVP provider and its approved entropy path.

## Reference implementation scope

Moonlab PQC provides the following engineering properties:

1. **Algorithmically correct.** Every primitive is validated
   against NIST or pq-crystals vectors (see "Validation" below).
2. **Auditable.** The code is straight-line and readable, mirroring the
   pseudocode in FIPS 202, FIPS 203, and the pq-crystals reference without
   hand-unrolled inner loops, inline assembly, or architecture-specific
   vectorization. The trade-off is throughput; production PQC
   implementations such as BoringSSL and liboqs AVX2 are typically ~5-10x
   faster.
3. **Portable.** Written in C99 with standard `stdint.h`
   (`src/crypto/mlkem/mlkem.h`), the implementation requires no special
   compiler flags and maintains identical binary semantics across Linux,
   macOS, and Windows on the x86-64 and ARM64 release architectures.
4. **Deterministic in entropy.** Every KeyGen and Encaps function
   accepts explicit seed bytes so tests are reproducible. The
   QRNG convenience wrappers (`moonlab_mlkem512_keygen_qrng`,
   `moonlab_mlkem768_keygen_qrng`, `moonlab_mlkem1024_keygen_qrng` in
   `src/applications/moonlab_export.h`) draw those seeds from the continuously
   health-tested, Bell-gated, SHAKE256-conditioned `moonlab_qrng_bytes` path.

## Explicit non-guarantees

1. **Not constant-time against power, cache, or branch-prediction
   side channels.** The implementation (`src/crypto/mlkem/mlkem.c`) avoids
   obvious secret-dependent branches (for example, rejection sampling
   rejects based on public values only, and Decaps uses a byte-wise
   constant-time comparison for the Fujisaki-Okamoto equality check), but it
   has not been audited at the gate level. Running Moonlab PQC on hardware
   that an adversary physically controls, or in a co-tenant cloud VM subject
   to cache timing attacks, is out of scope.
2. **Not FIPS 140-2 / 140-3 certified.** Certification is a
   laboratory process applied to a specific built artifact on a specific
   platform rather than a property of source code. Moonlab's PQC code is
   structured so that a certification effort is not blocked by
   architectural choices (documented entropy source, deterministic
   seeds, self-tests runnable on initialization), while the certification
   effort itself remains external. The Cryptographic Module Validation
   Program (CMVP) is jointly run by NIST and the Canadian Centre for Cyber
   Security; contact an accredited CMVP-recognized laboratory (or NVLAP for
   the underlying lab-accreditation program) to pursue certification.
3. **Not protected against fault injection or electromagnetic
   analysis.** If the deployment threat model includes an adversary
   with physical access who can glitch a CPU or measure electromagnetic
   emissions, use a certified hardware security module (`src/crypto/mlkem/mlkem.h`
   is software only).
4. **Not side-effect-free.** Memory allocations in `src/crypto/mlkem/mlkem.c` and
   `src/crypto/drbg/ctr_drbg.c` use standard heap allocation (`malloc`), the
   DRBG context resides in process memory, and intermediate values are not
   explicitly scrubbed via `memset_s` on release. Because forensic memory
   extraction is feasible for an attacker with memory access, treat
   long-lived Moonlab PQC keys as recoverable from a core dump.

## Validation

### FIPS 202 (SHA-3, SHAKE)

Every NIST CAVP short-message KAT included in `tests/unit/test_sha3.c`
passes against the implementation in `src/crypto/sha3/sha3.c`:

```text
SHA3-256("")         = a7ffc6f8...80f8434a
SHA3-256("abc")      = 3a985da7...11431532
SHA3-256(200 * 0xa3) = 79f38ade...9de31787
SHA3-512("")         = a69f73cc...281dcd26
SHA3-512("abc")      = b751850b...274eec53f0
SHAKE128("", 32)     = 7f9c2ba4...fa66ef26
SHAKE256("", 32)     = 46b9dd2b...46ed5762f
```

The suite also includes a SHAKE squeeze-continuity test verifying that
`SHAKE128("abc")` split across two `shake_squeeze` calls matches the
one-shot output.

### FIPS 197 (AES-256)

Verified in `tests/unit/test_aes_drbg.c` against `src/crypto/aes/aes.c`:

```text
Appendix C.3 known vector: K = 000102...1e1f, P = 001122...ddff -> C = 8ea2b7ca516745bfeafc49904b496089
AES-256(K=0, P=0) = dc95c078a2408989ad48a21492842087
```

### SP 800-90A CTR_DRBG

Four self-consistency tests in `tests/unit/test_aes_drbg.c` verify
seed-determinism, state advancement, and seed-distinguishability in
`src/crypto/drbg/ctr_drbg.c`. The bit-exact correspondence between
`ctr_drbg_init` / `ctr_drbg_generate` (`src/crypto/drbg/ctr_drbg.h`)
and the pq-crystals reference `randombytes` implementation underpins
NIST KAT conformance.

### FIPS 203 (ML-KEM)

ML-KEM conformance is verified through self-regression and NIST-seeded KATs:

1. **Self-regression KAT** (`tests/unit/test_mlkem.c`): fixed
   `(d, z, m)` inputs produce fingerprinted `(ek, dk, ct, K)` outputs for
   all three parameter sets, failing immediately on any drift in the
   cryptographic layer.
2. **NIST-seeded KAT** (`tests/unit/test_mlkem_nist_kat.c`): the
   published NIST count=0 seed drives the DRBG through `(d, z, m)`,
   and the resulting `(ek, dk, ct, K)` fingerprints are pinned.

A FIPS 203 reviewer with the official NIST PQCkemKAT response files can
validate Moonlab conformance (`src/crypto/mlkem/mlkem.h`) by running:

```
sha3_256 < ml-kem-512-count-0-pk.bin
sha3_256 < ml-kem-512-count-0-sk.bin
sha3_256 < ml-kem-512-count-0-ct.bin
sha3_256 < ml-kem-512-count-0-ss.bin
```

and comparing the digests to the fingerprints pinned in
`tests/unit/test_mlkem_nist_kat.c`. Matching digests establish conformance.

The pinned KAT vectors are being upgraded from the legacy PQCkemKAT response
files to the official NIST ACVP (Automated Cryptographic Validation Program)
test vectors in a separate, in-progress workstream. That upgrade widens
*test-vector* coverage; it is not a certification and does not alter any
claim in this document, because Moonlab PQC remains uncertified regardless
of which vector set it is checked against.

## Quantum-RNG Entropy

The QRNG convenience wrappers (`moonlab_mlkem512_keygen_qrng`,
`moonlab_mlkem768_keygen_qrng`, `moonlab_mlkem1024_keygen_qrng` in
`src/applications/moonlab_export.h`) draw their randomness from
`moonlab_qrng_bytes`, Moonlab's conditioned hybrid random-byte engine.
Its release contract specifies the following properties:

- A hardware entropy seed is drawn from RDSEED, urandom, or
  SecRandomCopyBytes depending on platform (`src/applications/hardware_entropy.c`).
  Because this is the root entropy source, compromise of the platform RNG
  breaks Moonlab QRNG transitively.
- The stable delivery path (`src/applications/qrng.c`) enforces
  `BELL_VERIFIED` mode and executes a 4,000-sample CHSH check against a
  separate simulated Bell pair state before releasing the first byte of
  each epoch. A failed epoch zeroizes output and resets the process context.
- Fresh continuously health-tested entropy and the v3 stream are absorbed
  into a domain-separated SHAKE256 conditioner for every public request.
- `moonlab_qrng_get_status` reports the active protections, request and byte
  counters, Bell pass counts, and observed CHSH range. It also exposes
  explicit capability bits that remain clear unless an independent physical
  source or FIPS-validated module is present.
- The certified-min-entropy-per-bit lower bound from
  `qrng_di_min_entropy_from_chsh` (`src/applications/qrng_di.h`) is
  available as a primitive but **not currently applied** to the output
  stream. A full device-independent QRNG (DI-QRNG) protocol loop (epoch
  acceptance and privacy amplification via Toeplitz extraction) remains
  future work.

Although this hybrid delivery path applies continuous conditioning and health
checks, the simulated Bell check does not constitute device-independent
evidence because Moonlab controls both simulated devices. A device-independent
claim requires an independent physical Bell provider and transcript
verification. Deployments that require FIPS validation should use the
explicit-seed APIs at their approved cryptographic-module boundary.

## Planned PQC development and experimental Tier-2 prototypes

- **Experimental pqc_suite warning (`src/crypto/pqc_suite.h`, `src/crypto/pqc_suite.c`):**
  v1.4.0 added experimental Tier-2 prototypes for ML-DSA, SLH-DSA, FN-DSA, and HQC
  in `src/crypto/pqc_suite.h` / `src/crypto/pqc_suite.c`. These prototypes are
  **not KAT-verified, not constant-time, and NOT compliant with FIPS 204, FIPS 205,
  FIPS 206, or NIST HQC**. Do not use `src/crypto/pqc_suite.h` in security-sensitive
  or production code until replaced by NIST ACVP/KAT-verified implementations.
- ML-DSA (FIPS 204) and SLH-DSA (FIPS 205) standards-compliant replacement (`src/crypto/pqc_suite.h`).
- Full DI-QRNG protocol (Pironio epoch acceptance and privacy
  amplification, `src/applications/qrng_di.h`).
- Constant-time audit of the Tier-1 critical paths in `src/crypto/mlkem/mlkem.c`
  (Decaps selector, CBD sampler, compress/decompress).
- Optional integration shim for BoringSSL EVP.

## Vulnerability reporting

Security issues in the Moonlab PQC code (`src/crypto/mlkem/mlkem.h`,
`src/crypto/pqc_suite.h`) should be reported privately
to tsotchkele@gmail.com with the subject line "[Moonlab PQC]".
Include the following information:

- The Moonlab version or commit hash.
- The specific primitive and entry point.
- A proof-of-concept (source preferred, binary as a fallback).

Reports receive a response within 72 hours. A CVE will be requested for any
issue that affects correctness of the Tier-1 KEM in `src/crypto/mlkem/mlkem.h`
(Decaps failure mode, IND-CCA2 break, FO-transform bypass) or exposes an
attack surface not covered in this document.
