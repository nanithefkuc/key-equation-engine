> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things can break. Audit the code yourself, or with
> your own agent before using.

# key-equation-engine

Bounded-distance decoding problems over finite fields: Berlekamp–Massey and Euclidean key equations, the classical RS/BCH syndrome/position/magnitude pipeline, and evaluation-domain rational reconstruction for arbitrary distinct support.

This is an engine, not a code-family constructor. Code parameters, GRS multipliers, projective infinity reductions, erasure-only fast paths, message maps and shard ownership belong to consumers. Polynomial algebra comes from `poly-ring`, field arithmetic and buffer kernels from `fgf`. The crate forbids unsafe code.

## Classical pipeline

```rust
use fgf::{binary::{Polynomial, RS}, FiniteField};
use key_equation_engine::{
    decoder::Decoder,
    keyeq::BerlekampMassey,
    params::RsParams,
};
type F = FiniteField<2, 8, Polynomial<RS>>;
let params = RsParams::<F>::new(15, 9, 1);
let decoder = Decoder::new(params, BerlekampMassey);
let mut scratch = decoder.scratch()?;
let mut received = vec![0u8; 15];
received[3] = 7;
let outcome = decoder.decode_into(&mut received, &mut scratch)?;
assert_eq!(outcome.positions(), &[3]);
assert_eq!(received, vec![0u8; 15]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

The position convention is `X_p = generator^p`, syndromes are evaluations at `generator^(b+j)`, and packed coefficients are low-degree-first. Reported magnitudes are what the channel added; correction subtracts them. The signed formulas work in characteristic two and odd characteristic. The assembled cyclic-style pipeline requires `FieldBuffer + HasGenerator` and distinct nonzero position powers; it does not directly represent arbitrary GRS points or an error at zero.

`decode_with_erasures_into` accepts unordered erasure positions. Under `2e+s <= n-k`, it recovers the unique transmitted codeword. Outside the bound it may fail or miscorrect. A returned correction must pass the position-root and zero-syndrome guards. Corrections are staged and validated before committing, so a returned error leaves the received word unchanged. Reports borrow the scratch; consume their position/magnitude slices before reusing it. `decode_syndromes_into` skips word evaluation when the consumer already has syndromes.

## Arbitrary-evaluation reconstruction

`reconstruct(M, R, k, t)` solves

```text
N = E*R (mod M), E != 0, degree(E) <= t, degree(N) < k + degree(E).
```

The caller supplies a degree-m modulus polynomial M (square-free `Π(x - α_i)` or non-square-free `Π(x - α_i)^s` for multiplicity-code unique decoding) and a degree-<m received interpolant R, with `1 <= k <= m` and `2t <= m-k`. Support validity belongs to the caller's immutable plan; the engine does not factor M. The returned owned numerator/denominator pair is normalized with monic E. A zero constant term of E is allowed, so support and errors at zero work without reciprocal-locator tricks. The engine composes the polynomial crate's stopped EEA and checks its degree bounds. If a degree-<k polynomial differs modulo M up to a divisor E of degree `<= t`, the ratio recovers it. Exact division, GRS scaling and final original-word distance checks remain consumer responsibilities. The denominator is not promised to be the minimal error locator.

For syndrome-form Alternant, Goppa, Wild-Goppa, and Srivastava codes (including full-field supports where `σ(0) = 0`), `reconstruct_proper(M, S, t)` and `reconstruct_proper_into` solve `ω ≡ σ·S (mod M)` with monic `σ ≠ 0`, `deg σ ≤ t`, `deg ω < deg σ`, and `2t ≤ deg M`.

## Coupled / interleaved decoding (`coupled` feature)

Enabling the optional `coupled` feature adds multi-sequence synthesis, simultaneous rational reconstruction, and collaborative cyclic `l`-interleaved RS decoding inside the existing facade modules over `polymat`:

- `params`: `CoupledParams`, `CoupledLimits`.
- `keyeq`: `CoupledKeyEquation`, `CoupledKeyEqScratch`, `CoupledKeyEquationSolver`, `MultiSequenceBm`, `SimultaneousPade`, `CoupledAdaptive`, `CoupledReport`.
- `reconstruct`: `SimultaneousReconstruction`, `SimultaneousScratch`, `reconstruct_simultaneous`, `reconstruct_simultaneous_into` (supporting heterogeneous moduli `M_r` and dimensions `k_r` with shifted weak Popov uniqueness checking).
- `decoder`: `CoupledDecoder`, `CoupledDecodeScratch`, `CoupledDecodeOutcome` (shared Chien search, batched `l`-row Forney magnitudes, transactional all-row syndrome verification).

## Algebraic-geometry curve decoding (`curve` feature)

Enabling the optional `curve` feature exposes [`key_equation_engine::curve`], a
unified direct-kernel Error-Correcting Pairs (ECP) and Skorobogatov–Vlăduţ
bounded-distance decoder for arbitrary primal evaluation codes `C_L(D, G)` and
dual differential codes `C_Ω(D, G)` across `funcfield`'s `RationalField`,
`SimpleExtension`, and `RecursiveTower` presentations in every characteristic.

- **Constructors:** `curve::Decoder::evaluation`, `curve::Decoder::differential`,
  and explicit-locator variants `evaluation_with_locators` /
  `differential_with_locators` (zero differentials constructed on construction
  or decode; automatic local trivialization when all rational places lie in `D`).
- **Guarantees:** Recovers pure erasures up to `d* - 1`, guarantees 100%
  recovery inside `certified_radius(erasures)` at the optimal prepared level,
  and runs a bounded deterministic sweep accepting verified unique Goppa-ball
  solutions (`2τ + ρ < d*` and `H_C e = σ`). Warmed `curve::Workspace` paths
  perform zero steady-state heap allocations across binary and odd-characteristic
  fields.
- **When to choose `fengrao-engine`:** For one-point order-domain AG codes where
  maximum bounded-distance decoding up to `⌊(d_FR - 1) / 2⌋` via majority voting
  is desired, prefer `fengrao-engine`; `curve` targets arbitrary multipoint and
  recursive-tower codes and serves as an independent algebraic oracle.

## Failure and allocation policy

Parameter, length, index and workspace-geometry misuse panic with context. Undecodable valid-shaped data and fallible reservation failures return typed errors. `RsParams::new` returns the validated parameter value directly. Warmed BM and warmed `curve::Workspace` paths have dedicated allocation tests in `tests/zero_alloc.rs`; Euclidean and arbitrary-evaluation reconstruction use allocating polynomial primitives and make no allocation-free promise.

## Features and dependencies

Default `std` and `simd` forward to the lower owners (`simd512` opts into AVX-512 kernels). No-default-features provides `no_std` plus allocation and scalar arithmetic. Default and `--no-default-features` direct runtime dependencies are strictly `fgf` and `poly-ring` with SemVer caret floors; the genus-0 scalar engine remains matrix- and FFT-free. Enabling `coupled` adds optional `polymat` for shifted weak Popov reduction in `SimultaneousPade` and `reconstruct_simultaneous`. Enabling `curve` adds optional `funcfield` and `gfm` solely for AG curve ECP decoding. `internals` is visibility-only, not a compatibility promise. There is no placeholder parallel feature.

Edition 2024, MSRV 1.93, MIT. Curve Welch–Berlekamp reconstruction remains outside this release.
