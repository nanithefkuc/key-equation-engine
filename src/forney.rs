//! Forney's algorithm: the error magnitudes.
//!
//! With the locators `X_p = α^{p}` known from the Chien search, each
//! magnitude is one evaluation-and-division:
//!
//! `e_p = −X_p^{1-b} · Ω(X_p^{-1}) / Λ'(X_p^{-1})`
//!
//! in the characteristic-agnostic form, computed here as
//! `e_p = −X_p · Ω(y_p) / (X_p^{b} · Λ'(y_p))` with `y_p = X_p^{-1}`, so the
//! exponent `b` folds into the batch-inverted denominators and no modular
//! exponent arithmetic is left. The leading minus is exact: with the
//! evaluator `Ω ≡ Λ·S (mod x^{n-k})` and locator roots at the inverse
//! locators, the formal-derivative identity gives
//! `X_p^{1-b}·Ω(y_p)/Λ'(y_p) = −e_p` in every characteristic; in
//! characteristic two the negation is the identity and the binary
//! convention is unchanged. The formal derivative is evaluated pointwise
//! through `poly-ring`'s order-1 Hasse derivative — its binomial factors
//! are taken in the field's characteristic, so order one is the formal
//! derivative everywhere.
//!
//! Denominators are inverted together by `fgf::ops`' public Montgomery
//! batch helper: one field inversion plus `3(ν-1)` multiplications.
//! Composing it is the settled replacement for this crate's former private
//! batch loop; the helper is zero-tolerant lane by lane, and the engine
//! still rejects a zero denominator explicitly before the call — a
//! repeated locator root, outside the decoding sphere (S7) — never a value
//! inferred from a division.

use alloc::vec::Vec;

use fgf::ops::batch_invert_assign_scratch;
use fgf::{Elem, FieldBuffer, FieldElem as _, HasGenerator};
use poly_ring::eval::{MultipointScratch, evaluate_multipoint_into};
use poly_ring::poly::Polynomial;

use crate::error::DecodeError;

/// Compute the error magnitudes for the located positions against the total
/// locator `Λ·Γ` and total evaluator `Ω = Λ·Γ·S mod x^{n-k}`.
///
/// `out` receives one magnitude per position, in the given position order.
/// Each magnitude is the value the channel added at its position; the
/// correction writes `received − magnitude` back.
///
/// # Errors
///
/// Returns [`DecodeError::Inconsistent`] when any denominator
/// `X_p^{b}·Λ'(X_p^{-1})` is zero — a repeated locator root, which places
/// the word outside the decoding sphere.
/// Precomputed position-point tables borrowed from `DecodeScratch`.
pub(crate) struct ForneyTables<'a, F: FieldBuffer> {
    pub(crate) locators: &'a [Elem<F>],
    pub(crate) position_points: &'a [Elem<F>],
    pub(crate) position_points_sq: &'a [Elem<F>],
    pub(crate) offset_locators: &'a [Elem<F>],
}

pub(crate) fn magnitudes_into<F: FieldBuffer + HasGenerator>(
    tables: &ForneyTables<'_, F>,
    total_locator: &Polynomial<F>,
    total_evaluator: &Polynomial<F>,
    positions: &[usize],
    eval_scratch: &mut MultipointScratch<F>,
    scratch: &mut ForneyScratch<F>,
    out: &mut Vec<Elem<F>>,
) -> Result<(), DecodeError> {
    out.clear();
    if positions.is_empty() {
        return Ok(());
    }
    prepare_denominators_into(tables, total_locator, positions, eval_scratch, scratch)?;
    evaluate_row_into(
        tables,
        total_evaluator,
        positions,
        eval_scratch,
        scratch,
        out,
    )
}

#[cfg(feature = "coupled")]
pub(crate) fn magnitudes_batch_into<F: FieldBuffer + HasGenerator>(
    tables: &ForneyTables<'_, F>,
    total_locator: &Polynomial<F>,
    total_evaluators: &[Polynomial<F>],
    positions: &[usize],
    eval_scratch: &mut MultipointScratch<F>,
    scratch: &mut ForneyScratch<F>,
    out: &mut Vec<Elem<F>>,
) -> Result<(), DecodeError> {
    out.clear();
    if positions.is_empty() {
        return Ok(());
    }
    prepare_denominators_into(tables, total_locator, positions, eval_scratch, scratch)?;
    for evaluator in total_evaluators {
        evaluate_row_into(tables, evaluator, positions, eval_scratch, scratch, out)?;
    }
    Ok(())
}

fn prepare_denominators_into<F: FieldBuffer + HasGenerator>(
    tables: &ForneyTables<'_, F>,
    total_locator: &Polynomial<F>,
    positions: &[usize],
    eval_scratch: &mut MultipointScratch<F>,
    scratch: &mut ForneyScratch<F>,
) -> Result<(), DecodeError> {
    scratch.points.clear();
    for &position in positions {
        scratch.points.push(tables.position_points[position]);
    }

    scratch.derivative_coeffs.clear();
    let coeff_count = total_locator.coefficient_count();
    let is_char_two = Elem::<F>::ONE.add(Elem::<F>::ONE).is_zero();
    if is_char_two {
        // In characteristic 2, Λ'(y) = Σ c_{2j+1} · (y²)^j, halving the
        // degree evaluated across all located positions.
        let mut deg = 1;
        while deg < coeff_count {
            scratch
                .derivative_coeffs
                .push(total_locator.coefficient(deg));
            deg += 2;
        }
        scratch
            .derivative_poly
            .assign_coefficients(&scratch.derivative_coeffs)?;
        scratch.batch.clear();
        for &position in positions {
            scratch.batch.push(tables.position_points_sq[position]);
        }
        evaluate_multipoint_into(
            &mut scratch.denominators,
            &scratch.derivative_poly,
            &scratch.batch,
            eval_scratch,
        )?;
    } else {
        let mut mult = Elem::<F>::ZERO;
        for deg in 1..coeff_count {
            mult = mult.add(Elem::<F>::ONE);
            let coeff = if mult.is_zero() {
                Elem::<F>::ZERO
            } else {
                total_locator.coefficient(deg).mul(mult)
            };
            scratch.derivative_coeffs.push(coeff);
        }
        scratch
            .derivative_poly
            .assign_coefficients(&scratch.derivative_coeffs)?;
        evaluate_multipoint_into(
            &mut scratch.denominators,
            &scratch.derivative_poly,
            &scratch.points,
            eval_scratch,
        )?;
    }

    // Denominator folded with X^{b}: e_p = −X_p·Ω(y)·(X_p^b·Λ'(y))^{-1};
    // `offset_locators[position]` holds `X_p^b` precomputed once per scratch.
    for (index, &position) in positions.iter().enumerate() {
        let scaled = scratch.denominators[index].mul(tables.offset_locators[position]);
        if scaled.is_zero() {
            return Err(DecodeError::Inconsistent);
        }
        scratch.denominators[index] = scaled;
    }
    scratch
        .batch
        .resize(scratch.denominators.len(), Elem::<F>::ZERO);
    batch_invert_assign_scratch(&mut scratch.denominators, &mut scratch.batch);
    Ok(())
}

fn evaluate_row_into<F: FieldBuffer + HasGenerator>(
    tables: &ForneyTables<'_, F>,
    total_evaluator: &Polynomial<F>,
    positions: &[usize],
    eval_scratch: &mut MultipointScratch<F>,
    scratch: &mut ForneyScratch<F>,
    out: &mut Vec<Elem<F>>,
) -> Result<(), DecodeError> {
    evaluate_multipoint_into(
        &mut scratch.numerators,
        total_evaluator,
        &scratch.points,
        eval_scratch,
    )?;
    for (index, &position) in positions.iter().enumerate() {
        out.push(
            scratch.numerators[index]
                .mul(tables.locators[position])
                .mul(scratch.denominators[index])
                .neg(),
        );
    }
    Ok(())
}

/// Scratch for the Forney stage: the numerators, the batch-inversion
/// denominators, the batch-inversion workspace, and derivative evaluation
/// buffers.
#[derive(Debug)]
pub(crate) struct ForneyScratch<F: FieldBuffer> {
    points: Vec<Elem<F>>,
    derivative_coeffs: Vec<Elem<F>>,
    derivative_poly: Polynomial<F>,
    numerators: Vec<Elem<F>>,
    denominators: Vec<Elem<F>>,
    batch: Vec<Elem<F>>,
}

impl<F: FieldBuffer> ForneyScratch<F> {
    pub(crate) fn with_capacity(capacity: usize) -> Result<Self, crate::error::ConfigError> {
        Ok(Self {
            points: crate::decoder::reserved_elements::<F>(capacity, "forney points")?,
            derivative_coeffs: crate::decoder::reserved_elements::<F>(
                capacity,
                "forney derivative coefficients",
            )?,
            derivative_poly: crate::decoder::reserved_polynomial::<F>(
                capacity,
                "forney derivative polynomial",
            )?,
            numerators: crate::decoder::reserved_elements::<F>(capacity, "forney numerators")?,
            denominators: crate::decoder::reserved_elements::<F>(capacity, "forney denominators")?,
            batch: crate::decoder::reserved_elements::<F>(capacity, "forney batch workspace")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;
    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use poly_ring::eval::MultipointScratch;

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    #[test]
    fn empty_positions_and_repeated_root_derivative_zero() {
        let pts = [Elem::<Gf8>::ONE, Elem::<Gf8>::from_raw(2)];
        let locs = [Elem::<Gf8>::ONE, Elem::<Gf8>::from_raw(4)];
        let sq = [Elem::<Gf8>::ONE, Elem::<Gf8>::from_raw(4)];
        let tables = ForneyTables {
            position_points: &pts,
            position_points_sq: &sq,
            locators: &locs,
            offset_locators: &locs,
        };
        let mut eval_sc = MultipointScratch::<Gf8>::new();
        let mut f_sc = ForneyScratch::<Gf8>::with_capacity(2).unwrap();
        let mut out = Vec::new();
        let one = Polynomial::<Gf8>::one().unwrap();
        magnitudes_into(&tables, &one, &one, &[], &mut eval_sc, &mut f_sc, &mut out).unwrap();
        assert_eq!(out.len(), 0);

        // Lambda(X) = (1 - X)^2 has double root at X = 1 => Lambda'(1) = 0 -> Inconsistent.
        let lin = Polynomial::<Gf8>::from_coefficients(&[Elem::<Gf8>::ONE, Elem::<Gf8>::ONE.neg()])
            .unwrap();
        let sq_loc = lin.multiply(&lin).unwrap();
        assert_eq!(
            magnitudes_into(
                &tables,
                &sq_loc,
                &one,
                &[0],
                &mut eval_sc,
                &mut f_sc,
                &mut out
            ),
            Err(DecodeError::Inconsistent)
        );
    }
}
