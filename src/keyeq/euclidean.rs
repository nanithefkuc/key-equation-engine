//! The Sugiyama/Euclidean key-equation backend, composing `poly-ring`'s
//! truncated EEA.
//!
//! The extended Euclidean algorithm on `(x^{N}, S(x))`, stopped at the first
//! remainder of degree below `ceil(N/2)`, yields the Bézout cofactor of
//! `S` — the error locator up to its constant factor — and the stopped
//! remainder — the error evaluator under the same factor. Normalizing the
//! cofactor to `Λ(0) = 1` gives the canonical pair; on decodable inputs the
//! result is Dornstetter-equivalent to Berlekamp–Massey on the same
//! sequence. The EEA's recurrence subtracts through `poly-ring`'s
//! characteristic-aware negation, so the backend is exact in every
//! characteristic.
//!
//! No polynomial-division or cofactor loop lives here (S1): the engine
//! supplies the operands and the stopping rule, `poly-ring` supplies the
//! arithmetic.

use fgf::{Elem, FieldBuffer, FieldElem as _};
use poly_ring::poly::truncated_eea_into;

use crate::error::DecodeError;
use crate::keyeq::{KeyEqScratch, KeyEquation, KeyEquationSolver};

/// The Euclidean/Sugiyama key-equation backend.
///
/// Composes [`poly_ring::poly::truncated_eea`] and therefore allocates through
/// its internal buffers; it is the permanent cross-check against
/// [`crate::keyeq::BerlekampMassey`] (allocation-free in its steady state) rather
/// than the hot path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Euclidean;

impl crate::keyeq::sealed::Sealed for Euclidean {}

impl<F: FieldBuffer> KeyEquationSolver<F> for Euclidean {
    fn solve(
        &self,
        sequences: &[&[Elem<F>]],
        out: &mut KeyEquation<F>,
        scratch: &mut KeyEqScratch<F>,
    ) -> Result<(), DecodeError> {
        assert_eq!(sequences.len(), 1, "Euclidean::solve: sequence count");
        let sequence = sequences[0];
        let count = sequence.len();
        let stop = count.div_ceil(2);

        // x^N from the pre-reserved operand buffer: zero it, set the one
        // coefficient, and normalization keeps the canonical form.
        scratch.x_pow.set_zero();
        scratch.x_pow.set_coefficient(count, Elem::<F>::ONE)?;
        scratch.series.assign_coefficients(sequence)?;

        truncated_eea_into(
            &scratch.x_pow,
            &scratch.series,
            stop,
            &mut scratch.eea,
            &mut scratch.eea_out,
        )?;

        // The stopped cofactor is the locator up to its constant factor; a
        // zero constant term means the recurrence admits no normalized
        // synthesis (explicit zero test, never inferred from a division).
        let constant = scratch.eea_out.b_cofactor.coefficient(0);
        if constant.is_zero() {
            return Err(DecodeError::Inconsistent);
        }
        out.locator.assign_from(&scratch.eea_out.b_cofactor);
        out.locator.scale_assign(constant.inv());
        out.evaluator.assign_from(&scratch.eea_out.remainder);
        out.evaluator.scale_assign(constant.inv());

        validate(out, count)
    }
}

/// Enforce the key-equation contract on a solved pair: `deg Λ ≤ N/2` and
/// `deg Ω < deg Λ`.
pub(crate) fn validate<F: FieldBuffer>(
    out: &KeyEquation<F>,
    count: usize,
) -> Result<(), DecodeError> {
    let budget = count / 2;
    let degree = out.locator_degree();
    if degree > budget {
        return Err(DecodeError::TooManyErrors {
            errors: degree,
            erasures: 0,
            limit: budget,
        });
    }
    if !out.evaluator.is_zero()
        && out.evaluator.coefficient_count() >= out.locator.coefficient_count()
    {
        return Err(DecodeError::Inconsistent);
    }
    Ok(())
}
