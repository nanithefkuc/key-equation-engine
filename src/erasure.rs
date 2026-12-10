//! Errors-and-erasures: the erasure locator and the Forney (modified)
//! syndrome transform.
//!
//! Erasures are positions the channel already flagged. The engine forms
//! the erasure locator `Γ(x) = Π_f (1 − X_f x)` over those positions, the
//! modified syndromes `T(x) = Γ(x)·S(x) (mod x^{n-k})`, and solves the key
//! equation on the suffix `T_ρ, …, T_{n-k-1}`: for `j ≥ ρ` each erased
//! position's pole `X_f^{-1}` is cancelled by its own factor, so the
//! erasure contributions have dropped out exactly and the suffix is a
//! clean errors-only syndrome sequence — Berlekamp–Massey / Euclid recover
//! the *error* locator `Λ` from it. The product locator `Λ·Γ` then drives
//! the Chien search and Forney for both errors and erasures at once — the
//! evaluator identity `Ω = Λ·Γ·S (mod x^{n-k})` yields
//! `e_p = −X_p^{1-b}·Ω(X_p^{-1}) / (ΛΓ)'(X_p^{-1})` at every corrupted
//! position, flagged or not. The correction guarantee is the standard
//! `2ν + ρ ≤ d - 1`.
//!
//! The `1 − X_f x` sign is exact in every characteristic: only that factor
//! cancels the erased position's pole in the modified syndromes, and only
//! that factor puts `Γ`'s roots at the inverse locators `α^{-p}` the Chien
//! scan visits. In characteristic two it is the additive form the binary
//! fixtures pin.
//!
//! This crate does *not* implement pure-erasure fast paths; that is a
//! consumer's object (see the charter's scope boundary).

use alloc::vec::Vec;

#[cfg(feature = "internals")]
use fgf::HasGenerator;
use fgf::{Elem, FieldBuffer, FieldElem as _};
use poly_ring::poly::Polynomial;

use crate::error::DecodeError;
#[cfg(feature = "internals")]
use crate::params::RsParams;

/// Build the erasure locator `Γ(x) = Π (1 − X_f x)` over the erased
/// positions into `locator`, using `swap` as the product scratch. Both
/// buffers are caller-owned and reused; nothing allocates.
///
/// # Errors
///
/// Returns [`DecodeError::AllocationFailed`] when a buffer cannot be
/// reserved.
#[cfg(feature = "internals")]
pub fn locator_into<F: FieldBuffer + HasGenerator>(
    _params: &RsParams<F>,
    positions: &[usize],
    locator: &mut Polynomial<F>,
    swap: &mut Polynomial<F>,
) -> Result<(), DecodeError> {
    locator.assign_coefficients(&[Elem::<F>::ONE])?;
    for &position in positions {
        let erasure_locator = Elem::<F>::GENERATOR.pow(position as u128).neg();
        swap.assign_from(locator);
        swap.add_scaled_shifted_assign(erasure_locator, locator, 1)?;
        locator.assign_from(swap);
    }
    Ok(())
}

/// Table-backed erasure locator `Γ(x) = Π (1 − X_f x)` using precomputed
/// `locators[p] = α^p`.
pub(crate) fn locator_with_table_into<F: FieldBuffer>(
    locators: &[Elem<F>],
    positions: &[usize],
    locator: &mut Polynomial<F>,
    swap: &mut Polynomial<F>,
) -> Result<(), DecodeError> {
    locator.assign_coefficients(&[Elem::<F>::ONE])?;
    for &position in positions {
        let erasure_locator = locators[position].neg();
        swap.assign_from(locator);
        swap.add_scaled_shifted_assign(erasure_locator, locator, 1)?;
        locator.assign_from(swap);
    }
    Ok(())
}

/// Write the modified-syndrome suffix `T_ρ, …, T_{count-1}` into `out`:
/// the errors-only sequence the key equation solves. Coefficients beyond
/// the stored product degree are zero, so the output length is exactly
/// `count - ρ`.
pub fn modified_into<F: FieldBuffer>(
    count: usize,
    erasure_count: usize,
    product: &Polynomial<F>,
    out: &mut Vec<Elem<F>>,
) {
    out.clear();
    for degree in erasure_count..count {
        out.push(product.coefficient(degree));
    }
}
