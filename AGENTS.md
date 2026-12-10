# key-equation-engine

## Scope

Own decoding problems: scalar syndrome key equations (BM and Euclidean), classical RS/BCH position/magnitude orchestration, and evaluation-domain rational reconstruction. Code families, message bases, GRS multipliers, projective-point handling, shard ownership and soft reliability processing belong to consumers. No polynomial arithmetic loop may be rehosted: compose poly-ring. Field/buffer arithmetic comes from fgf. Forbid unsafe code.

## Workflow

Follow the ecosystem root's remote-only build/test rules. Edition 2024, MSRV 1.93. Direct runtime dependencies are exact-pinned fgf 4.4.0 and poly-ring 2.2.0 with default features disabled; fgf alloc enables shared batch helpers. The polynomial owner may depend transitively on gfm. This crate must not directly acquire matrix/FFT solving or enable upstream internals. `Cargo.lock` is committed.

Tooling is the standalone `justfile` over `scripts/` (constants in `scripts/common.sh`): `just doctor` checks tools, `just test` / `just test tiers` (every `SIMD_BACKEND` tier), `just validate` (PR gate; single checks: lint, doc, deps, features, msrv, api, cross, coverage, release), and `just api-update` regenerates `api/` only inside an authorized public-API change. `tests/backend.rs` fails closed on `KEY_EQUATION_ENGINE_REQUIRE_TIER`. Focused tests: syndrome, keyeq, decode, erasure, interop, oracles, reconstruct and zero_alloc. Run only affected files/callers during development; use the full validation gate for release readiness. Tests use fixed seeds and bounded inputs, no runtime rand. Do not run Rust tools on the control-plane host.

## Public surface

Closed facade modules (`A1`, no root re-exports): `params` (`RsParams`), `decoder` (`Decoder`, `DecodeScratch`, `DecodeOutcome`), `keyeq` (`KeyEquation`, `KeyEqScratch`, sealed `KeyEquationSolver`, `BerlekampMassey`, `Euclidean`, `Adaptive`), `syndrome` (`syndromes`), `reconstruct` (`reconstruct`, `Reconstruction`), and `error` (`ConfigError`, `DecodeError`, `ReconstructionError`). Visibility-only `internals` (`src/internals.rs`, `K5`) is the sole unstable facade, holding crossover/selector helpers and internal stage functions. No aliases retaining the retired package name.

## Mathematical guarantees

- Position convention: X_p=generator^p, first root b, ascending polynomial coefficients. Keep interoperability fixtures.
- BM and Euclidean remain cross-checked; field signs must work outside characteristic two.
- In-radius recovery obeys 2e+s<=n-k. Outside the radius failure or miscorrection is possible; verify candidates rather than claiming universal error detection.
- Corrections are channel-added values and are subtracted. Stage correction before every fallible final verification; failure leaves the caller's word unchanged.
- Reconstruction solves N=ER mod M with E nonzero/monic, degree(E)<=t, degree(N)<k+degree(E). Normalize at the leading coefficient, never E(0). Caller owns square-free split support validity and codec-level exact division/distance checks.
- Zero denominators are checked explicitly: fgf totalizes inv(0), which is not an invertibility proof.
- Batch inversion belongs to fgf, not a second private implementation here.

## Error classification

| Condition | Outcome |
| --- | --- |
| Invalid parameter/word/syndrome/index/workspace geometry or repeated erasure position | Contextual panic before caller-output mutation |
| Too many valid erasures, unsatisfied key equation, mismatched position roots or invalid correction | DecodeError data outcome |
| Non-admissible rational reconstruction at valid geometry | ReconstructionError::Undecodable |
| A fallible upstream/scratch reservation fails | ConfigError, DecodeError or ReconstructionError resource outcome |

Warmed BM and allocating Euclidean/reconstruction paths have distinct allocation policies. Do not advertise a blanket allocation-free decoder or recoverable-OOM guarantee. Existing crossover choices are preserved; performance claims require fresh measurements under the benchmark skill. No benchmark runs are part of correctness migration.
