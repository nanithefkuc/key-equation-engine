# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [0.1.2] - 2026-12-24

### Added

- Always-available `reconstruct::reconstruct_proper` and
  `reconstruct::reconstruct_proper_into` solving `ω ≡ σ·S (mod M)` with monic
  `σ ≠ 0`, `deg σ ≤ t`, `deg ω < deg σ`, and `2t ≤ deg M` (supporting
  zero-shift Alternant/Goppa/Wild-Goppa/Srivastava decoding including
  full-field supports where `σ(0) = 0`).
- Additive `DecodeError::Ambiguous` and `ReconstructionError::Ambiguous`
  variants on the existing `#[non_exhaustive]` error enums.
- Optional `coupled` feature (direct dependency `polymat = "1.1.1"`,
  `default-features = false`, weak forwarding of `std`/`simd`/`simd512`)
  providing, inside the existing facade modules:
  - `params`: `CoupledParams`, `CoupledLimits`.
  - `keyeq`: `CoupledKeyEquation`, `CoupledKeyEqScratch`,
    `CoupledKeyEquationSolver` (sealed), `MultiSequenceBm` (Beckermann–Labahn
    multi-sequence LFSR synthesis), `SimultaneousPade`
    (`polymat` shifted weak Popov reduction with uniqueness certificate),
    `CoupledAdaptive`, and `CoupledReport`.
  - `reconstruct`: `SimultaneousReconstruction`, `SimultaneousScratch`,
    `reconstruct_simultaneous`, and `reconstruct_simultaneous_into` supporting
    heterogeneous moduli/dimensions and weak-Popov uniqueness verification.
  - `decoder`: `CoupledDecoder`, `CoupledDecodeScratch`, and
    `CoupledDecodeOutcome` for collaborative cyclic `l`-interleaved
    errors-and-erasures decoding with shared Chien search, batched `l`-row
    Forney magnitudes (single Montgomery batch inversion), and transactional
    all-row syndrome verification.
- Criterion benchmark target `coupled` (`required-features = ["coupled"]`).

### Changed

- Clarified `reconstruct` / `reconstruct_into` documentation for non-square-free
  moduli `M(x) = Π(x − α_i)^s` used in multiplicity-code unique decoding, with
  matching integration tests.
- Clarified `keyeq` / `KeyEquationSolver` documentation to distinguish the
  single-sequence contract from `CoupledKeyEquationSolver`.
- Updated `scripts/common.sh` (`API_STABLE_FEATURES` includes `coupled`,
  `ECOSYSTEM` allowlist expanded) and `justfile` feature/lint/cross matrices to
  cover `coupled`.

## [0.1.1] - 2026-12-21

### Added

- Additive `reconstruct::reconstruct_into` for allocation-free steady-state
  evaluation-domain rational reconstruction reusing caller-owned `Reconstruction`
  and `KeyEqScratch` (`#9`).
- Optional `curve` feature exposing `key_equation_engine::curve` (`Decoder`,
  `Workspace`, `Limits`, `Certificate`, `DecodeOutcome`, `DecodeReport`,
  `Error`): unified direct-kernel Error-Correcting Pairs (ECP) and
  Skorobogatov–Vlăduţ bounded-distance decoding for arbitrary primal `C_L(D, G)`
  and dual `C_Ω(D, G)` algebraic-geometry codes with mixed errors, erasures,
  local trivialization when `A = P_0 ∈ D`, precomputed syndrome product tensors,
  and zero steady-state heap allocations across binary and odd-characteristic
  fields.
- Criterion benchmark target `curve` (`required-features = ["curve"]`).

### Changed

- Power-of-two `SolveLadder` over active-submatrix `gfm::dense::Ple::redecompose_rect`
  and `Ple::right_kernel_column_into` in `curve`, packed `gamma` contraction
  buffers, contiguous row-wise locator assembly, zero-locus evaluation, and
  parity-check verification (`#8`).
- Pre-packed evaluation-point domain reuse across `syndrome`/`locate`/`forney`,
  packed reversed-syndrome Berlekamp–Massey discrepancies with ping-pong register
  swaps, right-cofactor-only truncated EEA (`poly-ring 2.5.0`) in `Euclidean`
  and `reconstruct`/`reconstruct_into`, and refreshed `BENCHMARKS.md` (`#9`).
- Switched `funcfield` (optional `curve`), `order-domain`, and `fengrao-engine`
  (dev-dependencies) from git tags to published crates.io `0.1.1`, bumped `gfm`
  to `"2.3.0"` and `poly-ring` to `"2.5.0"`, and added
  `PYTHONDONTWRITEBYTECODE: "1"` in `.github/workflows/publish.yml`.
- Replaced exact `=` dependency pins on `fgf` and `poly-ring` with published
  SemVer caret floors (`fgf = "4.5.0"`, `poly-ring = "2.4.0"`), and forwarded
  `std`/`simd`/`simd512` cleanly across optional `curve` dependencies (`gfm`,
  `funcfield`).

## [0.1.0] - 2026-12-10

### Added

- Evaluation-domain bounded-degree rational reconstruction for arbitrary support,
  including zero locators and odd-characteristic fields.

### Changed

- Renamed the package to `key-equation-engine` and migrated to the public
  `fgf = "=4.4.0"` and `poly-ring = "=2.2.0"` APIs. Consumers with direct
  dependencies on `fgf` or `poly-ring` must match those pins.
- Corrected signed erasure/Forney/correction formulas for odd characteristic.
- Stage and validate corrections before committing, preserving input on failure.
- Geometry and coordinate misuse now panic with context; unsuccessful decoding
  and resource failures remain typed outcomes. Parameter construction is infallible.
- Removed the placeholder parallel feature and duplicated batch-inversion code.

## 0.0.0 (2026-08-17)

Initial implementation of the bounded-distance error-decoding engine.

- `RsParams<F>`: frozen code geometry and syndrome index convention
  (`n`, `k`, offset `b` over `fgf`'s binary fields), with typed geometry
  validation.
- Syndrome computation `S_j = R(α^{b+j})` as one `univariate` multipoint
  evaluation of the packed received word; public `syndromes` convenience
  and the scratch-backed `Decoder::syndromes_into`.
- Key equation `Λ·S ≡ Ω (mod x^{n-k})` behind one `KeyEquationSolver`
  trait with two Dornstetter-equivalent backends: `BerlekampMassey`
  (engine-native LFSR synthesis, allocation-free steady state) and
  `Euclidean` (Sugiyama, composing `univariate`'s truncated EEA);
  `Adaptive` selects by the measured crossover in `cost`
  (`BM_EUCLIDEAN_CROSSOVER`, see `BENCHMARKS.md`).
- Chien position search: the locator evaluated at the frozen inverse
  locators `α^{-p}` of all `n` code positions through `univariate`
  multipoint evaluation, ascending position order.
- Forney magnitudes `e_p = X_p^{1-b}·Ω(X_p^{-1})/Λ'(X_p^{-1})` with
  pointwise Hasse derivatives and Montgomery batch inversion of the
  denominators.
- Errors-and-erasures: erasure locator `Γ`, Forney (modified) syndromes,
  suffix key equation, product locator `Λ·Γ` driving Chien and Forney for
  flagged and unflagged corruption in one pass, `2ν + ρ ≤ n - k`.
- `Decoder<F, S>` with `DecodeScratch`: sized once, geometry-checked,
  every steady-state decode `*_into` and allocation-free on the
  Berlekamp–Massey path (proven by a counting global allocator); two
  miscorrection guards (root count vs degree, re-encode to zero
  syndromes) and typed failures with the input left untouched.
- Test oracles: textbook Peterson–Gorenstein–Zierler locator,
  brute-force Vandermonde magnitudes, per-point Horner syndromes, the
  BM↔Euclidean cross-check on every fixture, frozen interop fixtures
  pinning the wire convention, and a `galois` differential (field-level:
  Berlekamp–Massey, locator roots, syndromes, generator polynomials over
  the matching GF(2^8)/0x11B) running under `python3` or `uv`, skipping
  loudly when neither is present.
- Hand-rolled `ConfigError` / `DecodeError` enums, one per failure domain,
  every variant carrying the offending value and the limit.
- Runtime dependency set frozen to `{fgf, univariate}` (rev-pinned,
  `univariate` without default features), asserted by CI.
