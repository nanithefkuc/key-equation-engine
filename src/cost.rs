//! Measured crossover selectors.
//!
//! A selector is a pure function of a small cost key; it performs no CPU
//! detection and reads no environment variable. The crossover constants
//! and the exact measurement commands and hardware that set them are
//! recorded in `BENCHMARKS.md`; source carries only a one-line pointer (a
//! crossover changed without a re-measurement is a regression with a green
//! test suite).

use fgf::{Elem, FieldBuffer};

use crate::error::DecodeError;
use crate::keyeq::{BerlekampMassey, Euclidean, KeyEqScratch, KeyEquation, KeyEquationSolver};

/// Legacy syndrome-count crossover retained during the API migration.
/// See `BENCHMARKS.md` for its original measurement record; this migration
/// introduces no new performance claim for either field family.
pub const BM_EUCLIDEAN_CROSSOVER: usize = 48;

/// Key-equation backend choice for one solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverBackend {
    /// Berlekamp–Massey LFSR synthesis over the sequence.
    BerlekampMassey,
    /// Euclidean/Sugiyama through `poly-ring`'s truncated EEA.
    Euclidean,
}

/// Cost key for choosing a key-equation backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolverCostKey {
    /// Syndrome-sequence length `N`.
    pub syndromes: usize,
    /// Number of elements in the field.
    pub field_order: u128,
}

/// Choose the key-equation backend. Pure. See `BENCHMARKS.md`.
#[must_use]
pub fn select_solver(key: SolverCostKey) -> SolverBackend {
    if key.syndromes > BM_EUCLIDEAN_CROSSOVER {
        SolverBackend::Euclidean
    } else {
        SolverBackend::BerlekampMassey
    }
}

/// The cost-selected key-equation solver: Berlekamp–Massey on the hot
/// path, the Euclidean backend past the measured crossover. The default
/// decoder solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Adaptive;

impl crate::keyeq::sealed::Sealed for Adaptive {}

impl<F: FieldBuffer> KeyEquationSolver<F> for Adaptive {
    fn solve(
        &self,
        sequences: &[&[Elem<F>]],
        out: &mut KeyEquation<F>,
        scratch: &mut KeyEqScratch<F>,
    ) -> Result<(), DecodeError> {
        let count = sequences
            .first()
            .map_or(0, |sequence: &&[Elem<F>]| sequence.len());
        match select_solver(SolverCostKey {
            syndromes: count,
            field_order: F::ORDER,
        }) {
            SolverBackend::BerlekampMassey => BerlekampMassey.solve(sequences, out, scratch),
            SolverBackend::Euclidean => Euclidean.solve(sequences, out, scratch),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::{FiniteField, binary::AES, binary::Polynomial};

    /// The AES `0x11B` GF(2^8) row, the test suite's small binary field.
    type Gf8B = FiniteField<2, 8, Polynomial<AES>>;

    #[test]
    fn selector_picks_bm_on_the_measured_range() {
        for syndromes in [0_usize, 2, 10, 32, 40, 48] {
            assert_eq!(
                select_solver(SolverCostKey {
                    syndromes,
                    field_order: 256,
                }),
                SolverBackend::BerlekampMassey
            );
        }
        assert_eq!(
            select_solver(SolverCostKey {
                syndromes: BM_EUCLIDEAN_CROSSOVER + 1,
                field_order: 256,
            }),
            SolverBackend::Euclidean
        );
    }

    #[test]
    fn adaptive_dispatches_by_sequence_length() {
        // A synthetic sequence over GF(2^8): check totality + the key
        // equation identity under Adaptive.
        let sequence = [
            Elem::<Gf8B>::from_raw(1),
            Elem::<Gf8B>::from_raw(2),
            Elem::<Gf8B>::from_raw(4),
            Elem::<Gf8B>::from_raw(8),
            Elem::<Gf8B>::from_raw(16),
            Elem::<Gf8B>::from_raw(32),
        ];
        let mut out = KeyEquation::<Gf8B>::with_capacity(8).expect("out");
        let mut scratch = KeyEqScratch::with_capacity(sequence.len()).expect("scratch");
        Adaptive
            .solve(&[&sequence], &mut out, &mut scratch)
            .expect("adaptive solve");
        let series = poly_ring::poly::Polynomial::from_coefficients(&sequence).expect("series");
        let product = out
            .locator()
            .multiply_truncated(&series, sequence.len())
            .expect("product");
        assert_eq!(&product, out.evaluator());
        assert_eq!(out.locator().coefficient(0), Elem::<Gf8B>::from_raw(1));
    }
}
