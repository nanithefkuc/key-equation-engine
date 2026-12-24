# key-equation-engine

## Scope

Own bounded-distance algebraic decoding problems: scalar syndrome key equations (BM and Euclidean), classical RS/BCH position/magnitude orchestration, evaluation-domain and proper syndrome rational reconstruction, optional coupled/interleaved decoding behind `coupled`, and (behind the optional `curve` feature) general algebraic-geometry Error-Correcting Pairs (ECP) / Skorobogatov–Vlăduţ curve decoding over `C_L(D, G)` and `C_Ω(D, G)`. Code framing, message bases, GRS multipliers, projective-point handling, shard ownership, and soft reliability processing belong to consumers. No polynomial arithmetic loop may be rehosted: compose `poly-ring`. Field/buffer arithmetic comes from `fgf`. Forbid unsafe code.

## Workflow

Follow the ecosystem root's remote-only build/test rules. Edition 2024, MSRV 1.93. Default and `--no-default-features` runtime dependencies are strictly `fgf` and `poly-ring` declared with three-component SemVer caret floors (`default-features = false`; `fgf` enables `alloc` for shared batch helpers). The genus-0 scalar engine remains matrix- and FFT-free (`poly-ring`'s transitive `gfm` is upstream's business). Optional feature `coupled` authorizes direct runtime dependency on published `polymat` (`1.1.1`) for shifted weak Popov reduction in `SimultaneousPade` and `reconstruct_simultaneous`. Optional feature `curve` narrowly authorizes direct runtime dependencies on published `funcfield` (`0.1.1`) and `gfm` (`2.3.0`) solely for dense ECP locator-kernel extraction (`Ple::redecompose_rect`, `Ple::right_kernel_column_into`) and full-rank error-value solving (`Ple::solve_into`). Dev-dependencies `order-domain` and `fengrao-engine` resolve from crates.io (`0.1.1`). Do not add `parallel` or enable upstream `internals`. `Cargo.lock` is committed with zero `[[patch.unused]]`.

Tooling is the standalone `justfile` over `scripts/` (constants in `scripts/common.sh`): `just doctor` checks tools, `just test` / `just test tiers` (every `SIMD_BACKEND` tier), `just validate` (PR gate; single checks: lint, doc, doc-stable, deps, features, msrv, api, cross, coverage, release), and `just api-update` regenerates `api/` only inside an authorized public-API change. `tests/backend.rs` fails closed on `KEY_EQUATION_ENGINE_REQUIRE_TIER`. Focused tests: syndrome, keyeq, decode, erasure, interop, oracles, reconstruct, coupled (under `coupled`), curve (under `curve`), and zero_alloc. Run only affected files/callers during development; use the full validation gate for release readiness. Tests use fixed seeds and bounded inputs, no runtime `rand`. Do not run Rust tools on the control-plane host.

## Public surface

Closed facade modules (`A1`, no root re-exports): `params` (`RsParams`; under `coupled`: `CoupledParams`, `CoupledLimits`), `decoder` (`Decoder`, `DecodeScratch`, `DecodeOutcome`; under `coupled`: `CoupledDecoder`, `CoupledDecodeScratch`, `CoupledDecodeOutcome`), `keyeq` (`KeyEquation`, `KeyEqScratch`, `KeyEquationSolver`, `BerlekampMassey`, `Euclidean`, `Adaptive`; under `coupled`: `CoupledKeyEquation`, `CoupledKeyEqScratch`, `CoupledKeyEquationSolver`, `MultiSequenceBm`, `SimultaneousPade`, `CoupledAdaptive`, `CoupledReport`), `syndrome` (`syndromes`), `reconstruct` (`reconstruct`, `reconstruct_into`, `reconstruct_proper`, `reconstruct_proper_into`, `Reconstruction`; under `coupled`: `SimultaneousReconstruction`, `SimultaneousScratch`, `reconstruct_simultaneous`, `reconstruct_simultaneous_into`), `error` (`ConfigError`, `DecodeError`, `ReconstructionError`), and feature-gated `curve` (`#[cfg(feature = "curve")]`: `Decoder`, `Workspace`, `Limits`, `Certificate`, `DecodeOutcome`, `DecodeReport`, `Error`). Visibility-only `internals` (`src/internals.rs`, `K5`) is the sole unstable facade, holding crossover/selector helpers and internal stage functions. No aliases retaining the retired package name.

## Mathematical guarantees

- Genus-0 position convention: `X_p = generator^p`, first root `b`, ascending polynomial coefficients. Keep interoperability fixtures.
- BM and Euclidean remain cross-checked; field signs must work outside characteristic two.
- Genus-0 in-radius recovery obeys `2e + s <= n - k`. Outside the radius failure or miscorrection is possible; verify candidates rather than claiming universal error detection.
- Corrections are channel-added values and are subtracted. Stage and verify corrections before committing; failure leaves the caller's word byte-for-byte untouched.
- Reconstruction solves `N = E*R mod M` with `E` nonzero/monic, `degree(E) <= t`, `degree(N) < k + degree(E)` (for square-free or non-square-free moduli `M = Π(x - α_i)^s`). Proper reconstruction solves `ω = σ*S mod M` with monic `σ != 0`, `degree(σ) <= t`, `degree(ω) < degree(σ)`, `2t <= deg(M)`. Normalize at the leading coefficient, never `E(0)`/`σ(0)`. Caller owns support validity and codec-level exact division/distance checks.
- Coupled reconstruction (`reconstruct_simultaneous`) reduces `[1, R_0..R_{l-1}; 0, diag(M_r)]` under shifts `s_0 = K_max`, `s_{r+1} = K_max - k_r` with `(l + 1) * t <= Σ_r (deg(M_r) - k_r)`. Under `polymat` tie-breaking (greater column wins), leading position `0` enforces strict `deg(N_r) < k_r + deg(E)`; `sdeg(v^(j)) < sdeg(v^(0))` for any `j != 0` returns `ReconstructionError::Ambiguous`. Coupled cyclic decoding verifies all `l` syndromes vanish before mutating any caller buffer.
- Zero denominators are checked explicitly: `fgf` totalizes `inv(0)`, which is not an invertibility proof. Batch inversion belongs to `fgf`.
- `curve` constructs primal `C_L(D, G)` (`H_C = ev_D(L(G))^\perp`, `d* = n - deg(G) >= 1`) and dual `C_Ω(D, G)` (`H_C = ev_D(L(G))`, `d* = deg(G) - (2g - 2) >= 1`) without `SimplePoleDifferential`. Automatic SV filtration selects a degree-1 rational anchor (in `supp(G)`, outside `D`, or `places[0] ∈ D` with exact local trivialization), uses a single nested dual-basis complement when `A ∉ D`, precomputes product tensors `γ` so word and syndrome modes are identical, intersects zero loci of the full locator kernel basis, verifies full column rank, `2τ + ρ < d*`, and `H_C e = σ`, and canonicalizes all erased lanes on `Ok`. One-point order-domain users needing up to `⌊(d_FR - 1)/2⌋` should prefer `fengrao-engine`.

## Error classification

| Condition | Outcome |
| --- | --- |
| Invalid parameter/word/syndrome/index/workspace geometry or repeated erasure position | Contextual panic before caller-output mutation |
| Genus-0 too many valid erasures, unsatisfied key equation, mismatched roots, or invalid correction | `DecodeError` data outcome |
| Genus-0 non-admissible rational reconstruction at valid geometry | `ReconstructionError::Undecodable` or `ReconstructionError::Ambiguous` |
| Coupled tied/rank-deficient non-unique solution | `DecodeError::Ambiguous` or `ReconstructionError::Ambiguous` |
| Genus-0 fallible upstream/scratch reservation failure | `ConfigError`, `DecodeError`, or `ReconstructionError` resource outcome |
| Invalid curve geometry, non-injective `L(G)`, `supp(D) ∩ supp(G) != ∅`, `d* < 1`, or invalid locators | `curve::Error::InvalidCurveGeometry` |
| Curve erasures `> d* - 1` or unrecoverable/unverified pattern | `curve::Error::TooManyErasures` or `curve::Error::DecodingFailed` |
| Curve limits, overflow, or reservation failure | `curve::Error::ResourceLimit`, `GeometryOverflow`, or `ReserveFailed` |

Warmed BM, warmed `reconstruct_into` / `reconstruct_proper_into`, warmed coupled BM / Padé / `reconstruct_simultaneous_into`, and warmed `curve::Workspace` paths are allocation-free across steady-state calls (proven in `tests/zero_alloc.rs`, including odd characteristic); allocating Euclidean, `reconstruct`, and `reconstruct_simultaneous` convenience paths make no allocation-free promise. Performance claims require fresh measurements under the benchmark skill.
