//! The Chien search over the code's position set.
//!
//! The decoder's Chien search is classical: the (total) locator is
//! evaluated at the inverse error locators `α^{-p}` of every code position
//! `p = 0..n-1`, and the vanishing positions are the errors. The
//! root→position map — position `p` corresponds to the root `α^{-p}` — is
//! the frozen half of the wire convention (S6): positions are reported in
//! ascending order.
//!
//! The arithmetic is `poly-ring`'s multipoint evaluation over the frozen
//! position-point set. A whole-field scan through `poly_ring::roots`
//! would visit `|F|` elements — neither the decoder's `n`-position domain
//! nor an affordable pass at `GF(2^32)`/`GF(2^64)` — so the position scan
//! composes the same primitive the syndrome pass uses.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem as _, HasGenerator};
#[cfg(feature = "internals")]
use poly_ring::eval::MultipointScratch;
#[cfg(feature = "internals")]
use poly_ring::eval::evaluate_multipoint_into;
use poly_ring::eval::{DomainScratch, EvaluationDomain};
use poly_ring::poly::Polynomial;

use crate::error::DecodeError;
use crate::params::RsParams;

/// Write the position points `α^{-0}, α^{-1}, …, α^{-(n-1)}` into `points`,
/// stepping by `α^{-1}` from one.
pub fn position_points_into<F: FieldBuffer + HasGenerator>(
    params: &RsParams<F>,
    points: &mut Vec<Elem<F>>,
) {
    points.clear();
    let step = Elem::<F>::GENERATOR.inv();
    let mut point = Elem::<F>::ONE;
    for _ in 0..params.n() {
        points.push(point);
        point = point.mul(step);
    }
}

/// Write the positions whose locator value vanishes into `positions` using a
/// pre-packed [`EvaluationDomain`], in ascending position order.
///
/// # Errors
///
/// Returns [`DecodeError::AllocationFailed`] when the evaluation cannot
/// reserve a buffer.
pub(crate) fn locate_in_domain_into<F: FieldBuffer + HasGenerator>(
    locator: &Polynomial<F>,
    domain: &EvaluationDomain<F>,
    eval: &mut DomainScratch<F>,
    values: &mut Vec<Elem<F>>,
    positions: &mut Vec<usize>,
) -> Result<(), DecodeError> {
    positions.clear();
    domain.evaluate_into(locator, eval, values)?;
    positions.extend(
        values
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_zero())
            .map(|(position, _)| position),
    );
    Ok(())
}

/// Write the positions whose locator value vanishes into `positions`, in
/// ascending position order.
///
/// # Errors
///
/// Returns [`DecodeError::AllocationFailed`] when the evaluation cannot
/// reserve a buffer.
#[cfg(feature = "internals")]
pub fn locate_into<F: FieldBuffer + HasGenerator>(
    locator: &Polynomial<F>,
    position_points: &[Elem<F>],
    eval: &mut MultipointScratch<F>,
    values: &mut Vec<Elem<F>>,
    positions: &mut Vec<usize>,
) -> Result<(), DecodeError> {
    positions.clear();
    evaluate_multipoint_into(values, locator, position_points, eval)?;
    positions.extend(
        values
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_zero())
            .map(|(position, _)| position),
    );
    Ok(())
}
