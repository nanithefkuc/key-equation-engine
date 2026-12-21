//! Key-equation solvers: one contract, two Dornstetter-equivalent backends.
//!
//! The key equation is `Λ(x)·S(x) ≡ Ω(x) (mod x^{N})` for a length-`N`
//! syndrome sequence `S_0, …, S_{N-1}`, solved for the error locator `Λ`
//! (normalized to `Λ(0) = 1`) and the error evaluator `Ω` with
//! `deg Ω < deg Λ ≤ N/2`. Berlekamp–Massey (engine-native LFSR synthesis)
//! and Euclidean/Sugiyama (`poly-ring`'s truncated EEA) compute the same
//! pair on every decodable input; mutual cross-checking is the crate's
//! strongest oracle.
//!
//! The trait takes one slice of syndrome slices so the deferred
//! multi-sequence generalization (a common locator synthesized from several
//! interleaved syndrome rows) is another implementation behind the same
//! contract, not a new interface.
mod berlekamp;
mod equation;
mod euclidean;

pub use crate::cost::Adaptive;
pub use berlekamp::BerlekampMassey;
#[cfg(feature = "curve")]
pub(crate) use berlekamp::dot_product_fast;
pub use equation::{KeyEqScratch, KeyEquation};
pub use euclidean::Euclidean;

use fgf::{Elem, FieldBuffer};

use crate::error::DecodeError;

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// Solve the key equation for the error-locator `Λ` and error-evaluator `Ω`.
///
/// Backends: [`Euclidean`] (truncated EEA over the polynomial ring),
/// [`BerlekampMassey`] (LFSR synthesis over the scalar sequence), and
/// [`Adaptive`] (default cost-selected solver). This trait is sealed.
///
/// # Errors
///
/// Returns [`DecodeError::TooManyErrors`] when the synthesized locator
/// degree exceeds `N/2`, and [`DecodeError::Inconsistent`] when the pair
/// admits no normalized solution with `deg Ω < deg Λ`.
pub trait KeyEquationSolver<F: FieldBuffer>: sealed::Sealed {
    /// Solve for `(Λ, Ω)` given the syndrome sequences.
    ///
    /// `sequences[0]` holds `S_0..S_{N-1}` (after any Forney-syndrome
    /// modification for erasures). `out` receives the normalized pair;
    /// `scratch` is caller-owned and sized for the decoder's geometry.
    ///
    /// # Errors
    ///
    /// Panics unless exactly one sequence is supplied. Data-dependent
    /// failures are the errors named on the trait.
    fn solve(
        &self,
        sequences: &[&[Elem<F>]],
        out: &mut KeyEquation<F>,
        scratch: &mut KeyEqScratch<F>,
    ) -> Result<(), DecodeError>;
}
