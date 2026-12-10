//! Evaluation-domain rational reconstruction: the key equation for
//! arbitrary (non-cyclic) Reed–Solomon decoding.
//!
//! The cyclic pipeline solves `Λ·S ≡ Ω (mod x^{n-k})` against the power
//! modulus `x^{n-k}`. A generalized-RS codec instead interpolates the
//! received word over an arbitrary distinct point set and reconciles it
//! against the message through a general modulus: solve
//!
//! ```text
//! N ≡ E·R (mod M),   E ≠ 0,  deg E ≤ t,  deg N < k + deg E,  E monic,
//! ```
//!
//! where `M` is the codec's plan modulus (degree `m`, square-free with
//! distinct support — a property of the caller's plan, never factored or
//! root-checked here), `R` the interpolant, `k` the dimension, and `t` the
//! error budget. When a message polynomial `f` of degree `< k` disagrees
//! with `R` on at most `t` support points, the stopped extended Euclid on
//! `(M, R)` lands on an admissible pair whose ratio `N/E` is that `f`; the
//! exact division `N/E → f` and the GRS multipliers stay in the codec. `E`
//! is not promised minimal: any locator covering the disagreement set
//! within the budget is admissible, and the codec re-evaluates for the
//! actual error positions.
//!
//! The engine owns the decision and the bounds: it composes
//! `poly_ring::poly::truncated_eea(M, R, k + t)`, uses its cofactor identity
//! and validates the admissibility bounds, normalizes
//! `E` to monic by its *leading* coefficient (so `E(0) = 0` is a legal
//! locator), and scales `N` identically. Mis-shaped geometry is a
//! precondition panic; undecodable data is [`ReconstructionError`].

use fgf::{FieldBuffer, FieldElem as _};
use poly_ring::poly::{Polynomial, truncated_eea};

use crate::error::ReconstructionError;

/// The solved reconstruction: numerator `N` and denominator `E` of the
/// rational form the key equation admits.
///
/// Both are owned `poly-ring` polynomials in the crate-wide low-degree-first
/// coefficient order. `N ≡ E·R (mod M)`, `E` is monic by its leading
/// coefficient (possibly with `E(0) = 0`), `deg E ≤ max_errors`, and
/// `deg N < dimension + deg E`. The rational value `N/E` is the message the
/// codec recovers by exact division — the pair itself is not promised a
/// minimal locator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reconstruction<F: FieldBuffer> {
    /// The numerator `N` of the reconstructed rational form.
    pub numerator: Polynomial<F>,
    /// The monic denominator `E` of the reconstructed rational form.
    pub denominator: Polynomial<F>,
}

/// Solve `N ≡ E·R (mod M)` within the bounded-degree constraints.
///
/// Inputs, all borrowed and left untouched: `modulus` `M` of degree
/// `m > 0` (the codec's plan modulus — square-free with distinct support by
/// the caller's plan, never validated here beyond its degree),
/// `interpolant` `R` of degree `< m`, the message `dimension` `k` with
/// `1 ≤ k ≤ m`, and the error budget `max_errors` `t` with `2t ≤ m − k`.
///
/// Returns the admissible pair: `N ≡ E·R (mod M)` with `E ≠ 0`, `deg E ≤ t`,
/// `deg N < k + deg E`, and `E` monic by its leading coefficient. `R = 0`
/// returns the zero numerator over the unit denominator; `t = 0` returns
/// `(R, 1)` exactly when `deg R < k` and fails otherwise. Success is
/// guaranteed whenever a polynomial of degree `< k` disagrees with `R` on
/// at most `t` support points of `M`; the ratio is then unique, and its
/// exact division into the message polynomial happens in the codec.
///
/// # Panics
///
/// Panics on mis-shaped geometry — the operation and the offending operand
/// are named: a zero or constant modulus, an interpolant whose degree is
/// not below the modulus degree, a zero dimension or one above the modulus
/// degree, or a `max_errors` violating `2·max_errors ≤ m − k`.
///
/// # Errors
///
/// Returns [`ReconstructionError::Undecodable`] for valid-geometry data the
/// key equation cannot reconcile within the bounds, and
/// [`ReconstructionError::AllocationFailed`] when an upstream polynomial buffer
/// cannot be reserved.
pub fn reconstruct<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    interpolant: &Polynomial<F>,
    dimension: usize,
    max_errors: usize,
) -> Result<Reconstruction<F>, ReconstructionError> {
    let Some(m) = modulus.degree() else {
        panic!("reconstruct: modulus must have positive degree, got the zero polynomial");
    };
    assert!(
        m != 0,
        "reconstruct: modulus degree must be positive, got {m}"
    );
    assert!(
        dimension != 0,
        "reconstruct: dimension must be at least 1, got {dimension}"
    );
    assert!(
        dimension <= m,
        "reconstruct: dimension {dimension} exceeds the modulus degree {m}"
    );
    // `2·max_errors ≤ m − dimension` without overflow on either side: the
    // budget halves the checked difference `m − dimension`.
    let budget = m - dimension;
    assert!(
        max_errors <= budget / 2,
        "reconstruct: max_errors {max_errors} violates 2·max_errors ≤ {budget} \
         (modulus degree {m}, dimension {dimension})"
    );

    // `R = 0`: the zero message over the unit locator.
    if interpolant.is_zero() {
        return Ok(Reconstruction {
            numerator: Polynomial::zero(),
            denominator: Polynomial::one()?,
        });
    }
    let degree_r = interpolant
        .degree()
        .expect("nonzero interpolant has a degree");
    assert!(
        degree_r < m,
        "reconstruct: interpolant degree {degree_r} is not below the modulus degree {m}"
    );

    // `t = 0`: the locator is forced to the unit, so the pair exists
    // exactly when the interpolant is already below the dimension.
    if max_errors == 0 {
        if degree_r < dimension {
            return Ok(Reconstruction {
                numerator: interpolant.clone(),
                denominator: Polynomial::one()?,
            });
        }
        return Err(ReconstructionError::Undecodable);
    }

    // The stopped Euclid on `(M, R)`: its `remainder ≡ b_cofactor·R
    // (mod M)` is the key-equation shape, so the candidate pair is the
    // stopped remainder over the second operand's cofactor. The stop bound
    // `k + t` is the largest numerator degree an admissible pair can need.
    let stopped = truncated_eea(modulus, interpolant, dimension + max_errors)?;
    let locator = stopped.b_cofactor;
    let numerator = stopped.remainder;

    // `E ≠ 0` names the contract and guards the normalization; the stopped
    // cofactor of a nonzero divisor is provably nonzero, so this reject is
    // the data-shaped reading of an unusable triple.
    if locator.is_zero() {
        return Err(ReconstructionError::Undecodable);
    }
    let locator_degree = locator
        .degree()
        .expect("nonzero locator has a leading degree");
    if locator_degree > max_errors {
        return Err(ReconstructionError::Undecodable);
    }
    if !numerator.is_zero() {
        let numerator_degree = numerator
            .degree()
            .expect("nonzero numerator has a leading degree");
        if numerator_degree >= dimension + locator_degree {
            return Err(ReconstructionError::Undecodable);
        }
    }

    // Monic by the leading coefficient — never the constant term, so
    // `E(0) = 0` stays a legal locator — with `N` scaled identically.
    let scale = locator
        .leading_coefficient()
        .expect("nonzero locator has a leading coefficient")
        .inv();
    Ok(Reconstruction {
        numerator: numerator.scaled(scale),
        denominator: locator.scaled(scale),
    })
}
