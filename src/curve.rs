//! Bounded-distance algebraic-geometry (AG) curve decoding via unified
//! Error-Correcting Pairs (ECP) and Skorobogatov–Vlăduţ (SV) filtration.
//!
//! This module supports arbitrary primal evaluation codes `C_L(D, G)` and dual
//! differential codes `C_Ω(D, G)` across all `funcfield::field::FunctionField`
//! presentations (`RationalField`, `SimpleExtension`, and `RecursiveTower`) and
//! every finite-field characteristic, with mixed errors and erasures, without
//! constructing differentials on the construction or decode path.
//!
//! # When to use `curve` vs `fengrao-engine`
//!
//! For one-point order-domain AG codes (such as one-point Hermitian codes)
//! where maximum bounded-distance decoding up to `⌊(d_FR - 1) / 2⌋` is
//! desired, prefer `fengrao-engine`'s missing-syndrome completion and majority
//! voting. `key_equation_engine::curve` is designed for arbitrary multipoint
//! and recursive-tower AG codes without majority voting, certifies exact
//! Skorobogatov–Vlăduţ / ECP radii, recovers pure erasures up to `d* - 1`,
//! accepts verified unique Goppa-ball solutions (`2τ + ρ < d*`) via a bounded
//! deterministic sweep, and serves as an independent algebraic oracle.
//!
//! # Execution guarantees
//!
//! - **Transactional safety:** On any returned [`Error`], the caller's word
//!   buffer is left byte-for-byte untouched.
//! - **Canonicalization:** On `Ok`, every erased lane is canonicalized through
//!   `F::decode` and `F::encode` even when its recovered error magnitude is
//!   zero.
//! - **Zero steady-state heap allocations:** Every `*_into` decode path runs
//!   against a pre-warmed fixed-shape [`Workspace`] with zero steady-state
//!   allocations across both binary and odd-characteristic fields.

mod build;
mod decoder;
mod error;
mod outcome;
mod params;
mod solve;

pub use decoder::{Decoder, Workspace};
pub use error::Error;
pub use outcome::{Certificate, DecodeOutcome, DecodeReport};
pub use params::Limits;
