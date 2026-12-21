# key-equation-engine

## Scope

Own bounded-distance algebraic decoding problems: scalar syndrome key equations (BM and Euclidean), classical RS/BCH position/magnitude orchestration, evaluation-domain rational reconstruction, and (behind the optional `curve` feature) general algebraic-geometry Error-Correcting Pairs (ECP) / Skorobogatov–Vlăduţ curve decoding over `C_L(D, G)` and `C_Ω(D, G)`. Code framing, message bases, GRS multipliers, projective-point handling, shard ownership, and soft reliability processing belong to consumers. No polynomial arithmetic loop may be rehosted: compose `poly-ring`. Field/buffer arithmetic comes from `fgf`. Forbid unsafe code.

## Workflow

Follow the ecosystem root's remote-only build/test rules. Edition 2024, MSRV 1.93. Default and `--no-default-features` runtime dependencies are strictly `fgf` and `poly-ring` declared with three-component SemVer caret floors (`default-features = false`; `fgf` enables `alloc` for shared batch helpers). The genus-0 scalar engine remains matrix- and FFT-free (`poly-ring`'s transitive `gfm` is upstream's business). Optional feature `curve` narrowly authorizes direct runtime dependencies on published `funcfield` (`0.1.1`) and `gfm` (`2.3.0`) solely for dense ECP locator-kernel extraction (`Ple::redecompose_rect`, `Ple::right_kernel_column_into`) and full-rank error-value solving (`Ple::solve_into`). Dev-dependencies `order-domain` and `fengrao-engine` resolve from crates.io (`0.1.1`). Do not add `parallel` or enable upstream `internals`. `Cargo.lock` is committed with zero `[[patch.unused]]`.

Tooling is the standalone `justfile` over `scripts/` (constants in `scripts/common.sh`): `just doctor` checks tools, `just test` / `just test tiers` (every `SIMD_BACKEND` tier), `just validate` (PR gate; single checks: lint, doc, doc-stable, deps, features, msrv, api, cross, coverage, release), and `just api-update` regenerates `api/` only inside an authorized public-API change. `tests/backend.rs` fails closed on `KEY_EQUATION_ENGINE_REQUIRE_TIER`. Focused tests: syndrome, keyeq, decode, erasure, interop, oracles, reconstruct, curve (under `curve`), and zero_alloc. Run only affected files/callers during development; use the full validation gate for release readiness. Tests use fixed seeds and bounded inputs, no runtime `rand`. Do not run Rust tools on the control-plane host.

## Public surface

Closed facade modules (`A1`, no root re-exports): `params` (`RsParams`), `decoder` (`Decoder`, `DecodeScratch`, `DecodeOutcome`), `keyeq` (`KeyEquation`, `KeyEqScratch`, `KeyEquationSolver`, `BerlekampMassey`, `Euclidean`, `Adaptive`), `syndrome` (`syndromes`), `reconstruct` (`reconstruct`, `reconstruct_into`, `Reconstruction`), `error` (`ConfigError`, `DecodeError`, `ReconstructionError`), and feature-gated `curve` (`#[cfg(feature = "curve")]`: `Decoder`, `Workspace`, `Limits`, `Certificate`, `DecodeOutcome`, `DecodeReport`, `Error`). Visibility-only `internals` (`src/internals.rs`, `K5`) is the sole unstable facade, holding crossover/selector helpers and internal stage functions. No aliases retaining the retired package name.

## Mathematical guarantees

- Genus-0 position convention: `X_p = generator^p`, first root `b`, ascending polynomial coefficients. Keep interoperability fixtures.
- BM and Euclidean remain cross-checked; field signs must work outside characteristic two.
- Genus-0 in-radius recovery obeys `2e + s <= n - k`. Outside the radius failure or miscorrection is possible; verify candidates rather than claiming universal error detection.
- Corrections are channel-added values and are subtracted. Stage and verify corrections before committing; failure leaves the caller's word byte-for-byte untouched.
- Reconstruction solves `N = E*R mod M` with `E` nonzero/monic, `degree(E) <= t`, `degree(N) < k + degree(E)`. Normalize at the leading coefficient, never `E(0)`. Caller owns square-free split support validity and codec-level exact division/distance checks.
- Zero denominators are checked explicitly: `fgf` totalizes `inv(0)`, which is not an invertibility proof. Batch inversion belongs to `fgf`.
- `curve` constructs primal `C_L(D, G)` (`H_C = ev_D(L(G))^\perp`, `d* = n - deg(G) >= 1`) and dual `C_Ω(D, G)` (`H_C = ev_D(L(G))`, `d* = deg(G) - (2g - 2) >= 1`) without `SimplePoleDifferential`. Automatic SV filtration selects a degree-1 rational anchor (in `supp(G)`, outside `D`, or `places[0] ∈ D` with exact local trivialization), uses a single nested dual-basis complement when `A ∉ D`, precomputes product tensors `γ` so word and syndrome modes are identical, intersects zero loci of the full locator kernel basis, verifies full column rank, `2τ + ρ < d*`, and `H_C e = σ`, and canonicalizes all erased lanes on `Ok`. One-point order-domain users needing up to `⌊(d_FR - 1)/2⌋` should prefer `fengrao-engine`.

## Error classification

| Condition | Outcome |
| --- | --- |
| Invalid parameter/word/syndrome/index/workspace geometry or repeated erasure position | Contextual panic before caller-output mutation |
| Genus-0 too many valid erasures, unsatisfied key equation, mismatched roots, or invalid correction | `DecodeError` data outcome |
| Genus-0 non-admissible rational reconstruction at valid geometry | `ReconstructionError::Undecodable` |
| Genus-0 fallible upstream/scratch reservation failure | `ConfigError`, `DecodeError`, or `ReconstructionError` resource outcome |
| Invalid curve geometry, non-injective `L(G)`, `supp(D) ∩ supp(G) != ∅`, `d* < 1`, or invalid locators | `curve::Error::InvalidCurveGeometry` |
| Curve erasures `> d* - 1` or unrecoverable/unverified pattern | `curve::Error::TooManyErasures` or `curve::Error::DecodingFailed` |
| Curve limits, overflow, or reservation failure | `curve::Error::ResourceLimit`, `GeometryOverflow`, or `ReserveFailed` |

Warmed BM, warmed `reconstruct_into`, and warmed `curve::Workspace` paths are allocation-free across steady-state decodes (proven in `tests/zero_alloc.rs`, including odd characteristic for `curve`); allocating Euclidean and `reconstruct` convenience paths make no allocation-free promise. Performance claims require fresh measurements under the benchmark skill.
