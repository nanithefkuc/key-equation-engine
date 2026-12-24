//! Bounded-distance RS / BCH decoding via the key equation.
//!
//! > `key-equation-engine` is a decoder, not a codec and not a polynomial
//! > ring. Field arithmetic and byte-buffer vector primitives come from
//! > `fgf` — never re-implement them here. Polynomial evaluation, division,
//! > gcd, extended-Euclid, formal derivative, and root-finding come from
//! > `poly-ring` — never re-host them here. Pure-erasure decoding, wire
//! > formats, shard ownership, code-parameter selection, and soft-decision
//! > reliability processing belong to consumers. This crate receives a
//! > corrupted word and returns the corrections.
//!
//! # The pipeline
//!
//! Given a received word `R` of a Reed–Solomon-style code with `n - k`
//! consecutive roots `α^{b}, …, α^{b+n-k-1}` (primitive element `α =
//! Elem::GENERATOR`, first consecutive root offset `b`), the engine runs the
//! classical bounded-distance pipeline:
//!
//! 1. **Syndromes** `S_j = R(α^{b+j})` — one multipoint evaluation of the
//!    received word through `poly-ring`.
//! 2. **Key equation** `Λ(x)·S(x) ≡ Ω(x) (mod x^{n-k})` solved for the
//!    error-locator `Λ` and error-evaluator `Ω` — by Berlekamp–Massey
//!    (engine-native LFSR synthesis over the syndrome sequence) or by the
//!    Euclidean/Sugiyama backend composing `poly-ring`'s truncated EEA. The
//!    two are Dornstetter-equivalent and cross-checked on every fixture.
//! 3. **Chien search** — the locator is evaluated at the inverse error
//!    locators `α^{-p}` of every code position `p`; the vanishing positions
//!    are the errors.
//! 4. **Forney** — each magnitude is one evaluation-and-division:
//!    `e_p = −X_p^{1-b}·Ω(X_p^{-1}) / Λ'(X_p^{-1})` with a Montgomery batch
//!    inversion of the denominators. The leading minus is exact in every
//!    characteristic; in characteristic two it is the identity, and the
//!    reported magnitude is the value the channel added.
//!
//! Every field pass is `fgf`'s and every polynomial pass is `poly-ring`'s.
//! The single exception is Berlekamp–Massey, which synthesizes an LFSR over
//! a scalar *syndrome sequence* — a decoder concept, not a polynomial.
//!
//! # Rational reconstruction
//!
//! [`reconstruct::reconstruct`] is the evaluation-domain key equation for arbitrary
//! (non-cyclic) codes: given a modulus `M` whose support is a distinct point
//! set, an interpolant `R`, and the dimension `k`, it returns the error
//! locator `E` and evaluator `N` of the rational form `N/E ≡ R` that a
//! bounded-distance word admits, as an owned [`reconstruct::Reconstruction`] pair. The
//! exact division to the message polynomial and the GRS scaling belong to
//! the codec that supplies the plan.
//!
//! # Module map
//!
//! Each stable exported item has one canonical path through its facade module;
//! there are no root re-exports.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`params`] | [`params::RsParams`] code geometry and syndrome convention (plus `CoupledParams`, `CoupledLimits` under `coupled`) |
//! | [`decoder`] | [`decoder::Decoder`], [`decoder::DecodeScratch`], [`decoder::DecodeOutcome`] (plus `CoupledDecoder`, `CoupledDecodeScratch`, `CoupledDecodeOutcome` under `coupled`) |
//! | [`keyeq`] | [`keyeq::KeyEquation`], [`keyeq::KeyEqScratch`], [`keyeq::KeyEquationSolver`], [`keyeq::Adaptive`], [`keyeq::BerlekampMassey`], [`keyeq::Euclidean`] (plus coupled solvers under `coupled`) |
//! | [`syndrome`] | [`syndrome::syndromes`] convenience evaluation |
//! | [`reconstruct`] | [`reconstruct::reconstruct`], [`reconstruct::reconstruct_into`], [`reconstruct::reconstruct_proper`], [`reconstruct::reconstruct_proper_into`], [`reconstruct::Reconstruction`] (plus simultaneous variants under `coupled`) |
//! | [`error`] | [`error::ConfigError`], [`error::DecodeError`], [`error::ReconstructionError`] |
//! | `curve` *(feature `curve`)* | Algebraic-geometry ECP/SV curve decoder (`Decoder`, `Workspace`, `Limits`, `Certificate`, `DecodeOutcome`, `DecodeReport`, `Error`) |
//!
//! # Determinism
//!
//! The syndrome index convention (offset `b`, primitive element, low-degree
//! first coefficient order) and the root→position map (position `p`
//! corresponds to the locator root `α^{-p}`, reported in ascending position
//! order) are a frozen wire property shared with any matching encoder;
//! `tests/interop.rs` pins them against fixed known-answer vectors.
//!
//! # Features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | default (`std`, `simd`) | full genus-0 engine over `fgf`'s dispatched kernels |
//! | `--no-default-features` | `no_std` core engine, scalar field arithmetic |
//! | `curve` | algebraic-geometry curve ECP/SV bounded-distance decoder over `funcfield` and `gfm` |
//! | `coupled` | coupled multi-sequence key-equation solving, simultaneous rational reconstruction, and collaborative RS decoding over `polymat` |
//! | `internals` | unstable benchmarking surface, no compatibility promise |

#![cfg_attr(doctest, doc = include_str!("../README.md"))]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]

extern crate alloc;

mod cost;
mod erasure;
mod forney;
mod locate;

#[cfg(feature = "curve")]
#[cfg_attr(docsrs, doc(cfg(feature = "curve")))]
pub mod curve;
pub mod decoder;
pub mod error;
pub mod keyeq;
pub mod params;
pub mod reconstruct;
pub mod syndrome;

#[cfg(feature = "internals")]
pub mod internals;
