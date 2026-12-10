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

The caller supplies a degree-m square-free support polynomial M and a degree-<m received interpolant R, with `1 <= k <= m` and `2t <= m-k`. Support validity belongs to the caller's immutable plan; the engine does not factor M. The returned owned numerator/denominator pair is normalized with monic E. A zero constant term of E is allowed, so support and errors at zero work without reciprocal-locator tricks. The engine composes the polynomial crate's stopped EEA and checks its degree bounds. If a degree-<k polynomial differs at at most t support points, the ratio recovers it. Exact division, GRS scaling and final original-word distance checks remain consumer responsibilities. The denominator is not promised to be the minimal error locator.

## Failure and allocation policy

Parameter, length, index and workspace-geometry misuse panic with context. Undecodable valid-shaped data and fallible reservation failures return typed errors. `RsParams::new` returns the validated parameter value directly. The warmed BM pipeline has dedicated allocation tests; Euclidean and arbitrary-evaluation reconstruction use allocating polynomial primitives and make no allocation-free promise.

## Features and dependencies

Default `std` and `simd` forward to the lower owners. No-default-features provides `no_std` plus allocation and scalar arithmetic. `internals` is visibility-only, not a compatibility promise. There is no placeholder parallel feature. Direct runtime dependencies are exactly `fgf =4.4.0` and `poly-ring =2.2.0`; the polynomial crate owns its legitimate transitive matrix dependency. The engine neither reimplements matrix solving nor directly depends on matrix or FFT crates.

Edition 2024, MSRV 1.93, MIT. Coupled/interleaved, curve and error-correcting-pair engines remain outside this initial implementation.
