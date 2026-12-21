//! Syndrome computation: the decoder's entry point.
//!
//! The syndromes of a received word `R(x) = Σ_p r_p x^p` (coefficient `r_p`
//! at degree `p`) are the `n - k` point evaluations
//! `S_j = R(α^{b+j})` at the code's consecutive roots. The engine owns the
//! index convention (offset `b`, primitive element `α = Elem::GENERATOR`,
//! low-degree-first coefficient order); the arithmetic is `poly-ring`'s
//! multipoint evaluation — never a private Horner loop.
//!
//! The defining property: an uncorrupted codeword vanishes at every
//! consecutive root, so its syndromes are identically zero and the syndrome
//! vector depends only on the error pattern.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem as _, HasGenerator};
use poly_ring::eval::{
    DomainScratch, EvaluationDomain, MultipointScratch, evaluate_multipoint_into,
};
use poly_ring::poly::Polynomial;

use crate::error::DecodeError;
use crate::params::RsParams;

/// Write the syndrome evaluation points `α^{b}, α^{b+1}, …, α^{b+n-k-1}`
/// into `points`, stepping one field multiplication per index.
pub(crate) fn points_into<F: FieldBuffer + HasGenerator>(
    params: &RsParams<F>,
    points: &mut Vec<Elem<F>>,
) {
    points.clear();
    let alpha = Elem::<F>::GENERATOR;
    let mut point = alpha.pow(params.b() as u128);
    for _ in 0..params.syndrome_count() {
        points.push(point);
        point = point.mul(alpha);
    }
}

/// Compute the syndromes of a packed received word into `values` using a
/// pre-packed [`EvaluationDomain`], avoiding per-call point packing.
///
/// # Errors
///
/// Returns [`DecodeError::AllocationFailed`] for a reservation failure.
///
/// # Panics
///
/// Wrong word geometry panics before mutation.
pub(crate) fn compute_in_domain_into<F: FieldBuffer + HasGenerator>(
    params: &RsParams<F>,
    received: &[u8],
    domain: Option<&EvaluationDomain<F>>,
    word: &mut Polynomial<F>,
    eval: &mut DomainScratch<F>,
    values: &mut Vec<Elem<F>>,
) -> Result<(), DecodeError> {
    let expected_bytes = params.n() * F::BYTES;
    assert_eq!(
        received.len(),
        expected_bytes,
        "syndromes: word byte length"
    );
    let Some(domain) = domain else {
        values.clear();
        return Ok(());
    };
    word.assign_packed(received)?;
    domain.evaluate_into(word, eval, values)?;
    Ok(())
}

/// Compute the syndromes of a packed received word into `values`.
///
/// `word` holds the received word as a scratch polynomial, `points` the
/// evaluation points (from `points_into`), and `eval` the reusable
/// multipoint machinery; all three are caller-owned so the steady state
/// allocates nothing.
///
/// # Errors
///
/// Returns [`DecodeError::AllocationFailed`] for a reservation failure.
///
/// # Panics
///
/// Wrong word geometry panics before mutation.
pub(crate) fn compute_into<F: FieldBuffer + HasGenerator>(
    params: &RsParams<F>,
    received: &[u8],
    points: &[Elem<F>],
    word: &mut Polynomial<F>,
    eval: &mut MultipointScratch<F>,
    values: &mut Vec<Elem<F>>,
) -> Result<(), DecodeError> {
    let expected_bytes = params.n() * F::BYTES;
    assert_eq!(
        received.len(),
        expected_bytes,
        "syndromes: word byte length"
    );
    if params.syndrome_count() == 0 {
        values.clear();
        return Ok(());
    }
    word.assign_packed(received)?;
    evaluate_multipoint_into(values, word, points, eval)?;
    Ok(())
}

/// Compute the `n - k` syndromes of a packed received word.
///
/// Allocating convenience form of the internal scratch path, for diagnostics
/// and for consumers seeding the syndromes-only decode entry
/// ([`crate::decoder::Decoder::decode_syndromes_into`]).
///
/// # Errors
///
/// Returns [`DecodeError::AllocationFailed`] for a reservation failure.
///
/// # Panics
///
/// Wrong word geometry panics before mutation.
pub fn syndromes<F: FieldBuffer + HasGenerator>(
    params: &RsParams<F>,
    received: &[u8],
) -> Result<Vec<Elem<F>>, DecodeError> {
    let mut points = Vec::new();
    points_into(params, &mut points);
    let mut word = Polynomial::zero();
    let mut eval = MultipointScratch::new();
    let mut values = Vec::new();
    compute_into(params, received, &points, &mut word, &mut eval, &mut values)?;
    Ok(values)
}
