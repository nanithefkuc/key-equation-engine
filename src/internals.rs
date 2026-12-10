//! Unstable internal surface for benchmarks and experimentation, gated on
//! the `internals` feature (`K5`). Nothing here carries a compatibility
//! promise.

use alloc::vec::Vec;
use fgf::{Elem, FieldBuffer, HasGenerator};
use poly_ring::eval::MultipointScratch;
use poly_ring::poly::Polynomial;

use crate::error::DecodeError;
use crate::params::RsParams;

pub use crate::cost::{BM_EUCLIDEAN_CROSSOVER, SolverBackend, SolverCostKey, select_solver};
pub use crate::erasure::{locator_into, modified_into};
pub use crate::locate::{locate_into, position_points_into};

/// Compute the syndromes of a packed received word into `values` using
/// caller-owned scratch.
///
/// # Errors
///
/// Returns [`DecodeError::AllocationFailed`] for a reservation failure.
///
/// # Panics
///
/// Wrong word geometry panics before mutation.
pub fn compute_into<F: FieldBuffer + HasGenerator>(
    params: &RsParams<F>,
    received: &[u8],
    points: &[Elem<F>],
    word: &mut Polynomial<F>,
    eval: &mut MultipointScratch<F>,
    values: &mut Vec<Elem<F>>,
) -> Result<(), DecodeError> {
    crate::syndrome::compute_into(params, received, points, word, eval, values)
}
