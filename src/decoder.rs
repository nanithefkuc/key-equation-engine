//! The scratch-owning decoder: the assembled bounded-distance pipeline.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem as _, HasGenerator};
use poly_ring::eval::{DomainScratch, EvaluationDomain, MultipointScratch};
use poly_ring::poly::Polynomial;

use crate::erasure;
use crate::error::{ConfigError, DecodeError};
use crate::forney;
use crate::keyeq::{KeyEqScratch, KeyEquation, KeyEquationSolver};
use crate::locate;
use crate::params::RsParams;
use crate::syndrome;

/// A correction within the bounded-distance radius, borrowing the decode
/// scratch. `positions[i]` is a code position and `magnitudes[i]` the error
/// value the channel added there — the corrected word is `received −
/// magnitudes`, which is already written back when a word was supplied.
#[derive(Debug)]
pub struct DecodeOutcome<'a, F: FieldBuffer> {
    positions: &'a [usize],
    magnitudes: &'a [Elem<F>],
}

impl<F: FieldBuffer> DecodeOutcome<'_, F> {
    /// The corrected positions, ascending.
    #[must_use]
    pub fn positions(&self) -> &[usize] {
        self.positions
    }

    /// The error value at each position in [`Self::positions`]: the field
    /// element the channel added, so `received − magnitudes` is the sent
    /// word.
    #[must_use]
    pub fn magnitudes(&self) -> &[Elem<F>] {
        self.magnitudes
    }

    /// The number of corrected errors.
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.positions.len()
    }
}

/// Caller-owned workspace, sized once from [`RsParams`] and reused across a
/// stream of words. Every steady-state decode path is `*_into` and
/// allocates nothing (S5) — proven by the counting allocator in
/// `tests/zero_alloc.rs` for the Berlekamp–Massey solver. The Euclidean
/// backend and the reconstruction entry compose `poly-ring`'s allocating
/// primitives by design. Geometry is checked against the decoder's
/// parameters at every entry.
#[derive(Debug)]
pub struct DecodeScratch<F: FieldBuffer + HasGenerator> {
    geometry: (usize, usize, usize),
    syndrome_domain: Option<EvaluationDomain<F>>,
    position_domain: EvaluationDomain<F>,
    position_points_sq: Vec<Elem<F>>,
    locators: Vec<Elem<F>>,
    offset_locators: Vec<Elem<F>>,
    word: Polynomial<F>,
    domain_eval: DomainScratch<F>,
    forney_eval: MultipointScratch<F>,
    syndromes: Vec<Elem<F>>,
    keyeq: KeyEquation<F>,
    keyeq_scratch: KeyEqScratch<F>,
    syndrome_poly: Polynomial<F>,
    total_locator: Polynomial<F>,
    total_evaluator: Polynomial<F>,
    erasure_locator: Polynomial<F>,
    erasure_swap: Polynomial<F>,
    erasure_product: Polynomial<F>,
    modified: Vec<Elem<F>>,
    erased_sorted: Vec<usize>,
    locate_values: Vec<Elem<F>>,
    positions: Vec<usize>,
    forney: crate::forney::ForneyScratch<F>,
    magnitudes: Vec<Elem<F>>,
}

impl<F: FieldBuffer + HasGenerator> DecodeScratch<F> {
    /// Build and pre-size the workspace for one geometry. This is the only
    /// allocating step in the decode path.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::AllocationFailed`] when a buffer cannot be
    /// reserved.
    pub fn new(params: &RsParams<F>) -> Result<Self, ConfigError> {
        let redundancy = params.redundancy();
        let mut syndrome_points = Vec::new();
        syndrome::points_into(params, &mut syndrome_points);
        let mut position_points = Vec::new();
        locate::position_points_into(params, &mut position_points);
        let syndrome_domain = if syndrome_points.is_empty() {
            None
        } else {
            let count = syndrome_points.len();
            Some(
                EvaluationDomain::arbitrary(syndrome_points).map_err(|err| match err {
                    poly_ring::ArbitraryDomainError::Allocation(alloc_err) => {
                        ConfigError::AllocationFailed {
                            context: alloc_err.context,
                            elements: count,
                            element_size: F::BYTES,
                        }
                    }
                    _ => unreachable!("consecutive powers of generator are distinct"),
                })?,
            )
        };
        let pos_count = position_points.len();
        let position_domain =
            EvaluationDomain::arbitrary(position_points).map_err(|err| match err {
                poly_ring::ArbitraryDomainError::Allocation(alloc_err) => {
                    ConfigError::AllocationFailed {
                        context: alloc_err.context,
                        elements: pos_count,
                        element_size: F::BYTES,
                    }
                }
                _ => unreachable!("inverse generator powers are distinct"),
            })?;
        let mut position_points_sq =
            reserved_elements::<F>(params.n(), "decode squared position points")?;
        for &point in position_domain.points() {
            position_points_sq.push(point.mul(point));
        }
        let mut locators = reserved_elements::<F>(params.n(), "decode locators")?;
        let mut offset_locators = reserved_elements::<F>(params.n(), "decode offset locators")?;
        let alpha = Elem::<F>::GENERATOR;
        let offset_step = alpha.pow(params.b() as u128);
        let mut locator = Elem::<F>::ONE;
        let mut offset_locator = Elem::<F>::ONE;
        for _ in 0..params.n() {
            locators.push(locator);
            offset_locators.push(offset_locator);
            locator = locator.mul(alpha);
            offset_locator = offset_locator.mul(offset_step);
        }

        Ok(Self {
            geometry: params.geometry(),
            syndrome_domain,
            position_domain,
            position_points_sq,
            locators,
            offset_locators,
            word: reserved_polynomial(params.n(), "decode word")?,
            domain_eval: DomainScratch::new(),
            forney_eval: MultipointScratch::new(),
            syndromes: reserved_elements::<F>(redundancy, "decode syndromes")?,
            keyeq: KeyEquation::with_capacity(redundancy + 1)?,
            keyeq_scratch: KeyEqScratch::with_capacity(redundancy)?,
            syndrome_poly: reserved_polynomial(redundancy, "decode syndrome series")?,
            total_locator: reserved_polynomial(redundancy + 1, "decode total locator")?,
            total_evaluator: reserved_polynomial(redundancy, "decode total evaluator")?,
            erasure_locator: reserved_polynomial(redundancy + 1, "erasure locator")?,
            erasure_swap: reserved_polynomial(redundancy + 1, "erasure locator swap")?,
            erasure_product: reserved_polynomial(redundancy, "modified syndromes")?,
            modified: reserved_elements::<F>(redundancy, "modified syndrome sequence")?,
            erased_sorted: reserved_positions(redundancy, "sorted erasure positions")?,
            locate_values: reserved_elements::<F>(params.n(), "decode locate values")?,
            positions: reserved_positions(params.n(), "decode positions")?,
            forney: crate::forney::ForneyScratch::with_capacity(redundancy + 1)?,
            magnitudes: reserved_elements::<F>(redundancy + 1, "decode magnitudes")?,
        })
    }
}

pub(crate) fn reserved_polynomial<F: FieldBuffer>(
    capacity: usize,
    context: &'static str,
) -> Result<Polynomial<F>, ConfigError> {
    let mut polynomial = Polynomial::zero();
    polynomial
        .resize_coefficients(capacity)
        .map_err(|_| ConfigError::AllocationFailed {
            context,
            elements: capacity,
            element_size: F::BYTES,
        })?;
    polynomial.set_zero();
    Ok(polynomial)
}

pub(crate) fn reserved_elements<F: FieldBuffer>(
    capacity: usize,
    context: &'static str,
) -> Result<Vec<Elem<F>>, ConfigError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ConfigError::AllocationFailed {
            context,
            elements: capacity,
            element_size: F::BYTES,
        })?;
    Ok(values)
}

fn reserved_positions(capacity: usize, context: &'static str) -> Result<Vec<usize>, ConfigError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ConfigError::AllocationFailed {
            context,
            elements: capacity,
            element_size: core::mem::size_of::<usize>(),
        })?;
    Ok(values)
}

/// The bounded-distance decoder: syndromes, key equation, Chien search,
/// Forney, and the miscorrection guards, over one code geometry and one
/// key-equation backend.
///
/// The default solver is [`crate::keyeq::Adaptive`]: Berlekamp–Massey (the
/// allocation-free LFSR synthesis) on the hot path, with the Euclidean
/// backend past the measured crossover; [`crate::keyeq::Euclidean`] composes
/// `poly-ring`'s allocating truncated EEA and is the cross-check backend.
#[derive(Debug)]
pub struct Decoder<F: FieldBuffer + HasGenerator, S: KeyEquationSolver<F> = crate::cost::Adaptive> {
    params: RsParams<F>,
    solver: S,
}

impl<F: FieldBuffer + HasGenerator, S: KeyEquationSolver<F>> Decoder<F, S> {
    /// Build a decoder from validated parameters and a key-equation solver.
    pub fn new(params: RsParams<F>, solver: S) -> Self {
        Self { params, solver }
    }

    /// The code geometry this decoder is built for.
    #[must_use]
    pub fn params(&self) -> &RsParams<F> {
        &self.params
    }

    /// Allocate a decode workspace sized for this decoder's geometry.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::AllocationFailed`] when a buffer cannot be
    /// reserved.
    pub fn scratch(&self) -> Result<DecodeScratch<F>, ConfigError> {
        DecodeScratch::new(&self.params)
    }

    /// Compute the `n - k` syndromes of a packed received word into the
    /// scratch and return them. The steady-state form of the public
    /// [`crate::syndrome::syndromes`] entry, for consumers that decode from
    /// syndromes.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::AllocationFailed`] when a buffer cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics for wrong word or scratch geometry.
    pub fn syndromes_into<'a>(
        &self,
        received: &[u8],
        scratch: &'a mut DecodeScratch<F>,
    ) -> Result<&'a [Elem<F>], DecodeError> {
        self.check_scratch(scratch);
        syndrome::compute_in_domain_into(
            &self.params,
            received,
            scratch.syndrome_domain.as_ref(),
            &mut scratch.word,
            &mut scratch.domain_eval,
            &mut scratch.syndromes,
        )?;
        Ok(&scratch.syndromes)
    }

    /// Decode a received word in place: the correction is applied to
    /// `received` and the pattern is returned. On any error the word is
    /// left untouched — the correction is staged in the scratch, validated
    /// against the re-encode guard, and only then committed.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::TooManyErrors`] beyond the
    /// `2ν + ρ ≤ d - 1` budget, and [`DecodeError::DegreeMismatch`] /
    /// [`DecodeError::Inconsistent`] for the two detected-miscorrection
    /// guards (root count, re-encode to zero syndromes).
    ///
    /// # Panics
    ///
    /// Panics for wrong word or scratch geometry.
    pub fn decode_into<'a>(
        &self,
        received: &mut [u8],
        scratch: &'a mut DecodeScratch<F>,
    ) -> Result<DecodeOutcome<'a, F>, DecodeError> {
        self.check_scratch(scratch);
        self.compute_syndromes(received, scratch)?;
        self.solve_pure(scratch)?;
        Ok(Self::finish_into(received, scratch))
    }

    /// Validate the located error pattern against the original syndromes
    /// (`Σ e_p·X_p^{b+j} == S_j`, algebraically identical to re-encoding
    /// `received − e` to zero syndromes) and commit `received − e` only on a
    /// passing guard. On any error `received` is never touched.
    fn finish_into<'a>(
        received: &mut [u8],
        scratch: &'a mut DecodeScratch<F>,
    ) -> DecodeOutcome<'a, F> {
        debug_assert!(
            Self::pattern_matches_syndromes_in_scratch(scratch),
            "Forney pattern must reproduce syndromes"
        );
        apply_pattern::<F>(received, &scratch.positions, &scratch.magnitudes);
        Self::outcome(scratch)
    }

    /// Errors-and-erasures decode: `erased` are known-erased positions,
    /// folded into the key equation as Forney (modified) syndromes. The
    /// budget widens to `2ν + ρ ≤ n - k`; flagged and unflagged corruption
    /// is corrected in one pass, and the word is left untouched on any
    /// error.
    ///
    /// # Errors
    ///
    /// Returns the data/resource errors of [`Self::decode_into`], plus
    /// [`DecodeError::TooManyErasures`] when too few observations remain.
    ///
    /// # Panics
    ///
    /// Panics for wrong word/scratch geometry or invalid erasure indices.
    pub fn decode_with_erasures_into<'a>(
        &self,
        received: &mut [u8],
        erased: &[usize],
        scratch: &'a mut DecodeScratch<F>,
    ) -> Result<DecodeOutcome<'a, F>, DecodeError> {
        self.check_scratch(scratch);
        assert_eq!(
            received.len(),
            self.params.n() * F::BYTES,
            "Decoder::decode_with_erasures_into: word length"
        );
        assert!(
            erased.len() <= self.params.n(),
            "Decoder erasures: too many coordinate indices"
        );
        for &position in erased {
            assert!(
                position < self.params.n(),
                "Decoder erasures: coordinate {position} outside length {}",
                self.params.n()
            );
        }
        // Reuse the n-position buffer for validation before applying the
        // correction budget; no extra erasure-capacity allocation is needed.
        scratch.positions.clear();
        scratch.positions.extend_from_slice(erased);
        scratch.positions.sort_unstable();
        for pair in scratch.positions.windows(2) {
            assert_ne!(
                pair[0], pair[1],
                "Decoder erasures: repeated coordinate {}",
                pair[0]
            );
        }
        if erased.len() > self.params.redundancy() {
            return Err(DecodeError::TooManyErasures {
                count: erased.len(),
                limit: self.params.redundancy(),
            });
        }
        scratch.erased_sorted.clear();
        scratch.erased_sorted.extend_from_slice(&scratch.positions);
        scratch.positions.clear();
        self.compute_syndromes(received, scratch)?;
        self.solve_with_erasures(scratch)?;
        Ok(Self::finish_into(received, scratch))
    }

    fn compute_syndromes(
        &self,
        received: &[u8],
        scratch: &mut DecodeScratch<F>,
    ) -> Result<(), DecodeError> {
        syndrome::compute_in_domain_into(
            &self.params,
            received,
            scratch.syndrome_domain.as_ref(),
            &mut scratch.word,
            &mut scratch.domain_eval,
            &mut scratch.syndromes,
        )
    }

    fn outcome(scratch: &DecodeScratch<F>) -> DecodeOutcome<'_, F> {
        DecodeOutcome {
            positions: &scratch.positions,
            magnitudes: &scratch.magnitudes,
        }
    }

    /// Decode from supplied syndromes, without a received word. The same
    /// guarantees as [`Self::decode_into`]; the certificate here is that
    /// the returned pattern reproduces the supplied syndromes exactly.
    ///
    /// # Errors
    ///
    /// Returns the data/resource errors of [`Self::decode_into`].
    ///
    /// # Panics
    ///
    /// Panics for wrong scratch geometry or syndrome count before mutation.
    pub fn decode_syndromes_into<'a>(
        &self,
        syndromes: &[Elem<F>],
        scratch: &'a mut DecodeScratch<F>,
    ) -> Result<DecodeOutcome<'a, F>, DecodeError> {
        self.check_scratch(scratch);
        assert_eq!(
            syndromes.len(),
            self.params.syndrome_count(),
            "Decoder::decode_syndromes_into: syndrome count"
        );
        // Copy the caller's syndromes into the scratch buffer the core
        // solves from (reusing capacity; nothing allocates).
        scratch.syndromes.clear();
        scratch.syndromes.extend_from_slice(syndromes);
        self.solve_pure(scratch)?;
        debug_assert!(
            Self::pattern_matches_syndromes_in_scratch(scratch),
            "Forney pattern must reproduce supplied syndromes"
        );
        Ok(Self::outcome(scratch))
    }

    fn check_scratch(&self, scratch: &DecodeScratch<F>) {
        assert_eq!(
            scratch.geometry,
            self.params.geometry(),
            "Decoder: incompatible scratch geometry"
        );
    }

    /// The pure-error core: key equation from `scratch.syndromes` (already
    /// computed), then the shared locate/Forney tail reusing `keyeq.evaluator()`.
    fn solve_pure(&self, scratch: &mut DecodeScratch<F>) -> Result<(), DecodeError> {
        if self.params.syndrome_count() == 0
            || scratch.syndromes.iter().all(|value| value.is_zero())
        {
            scratch.positions.clear();
            scratch.magnitudes.clear();
            return Ok(());
        }
        self.solver.solve(
            &[&scratch.syndromes],
            &mut scratch.keyeq,
            &mut scratch.keyeq_scratch,
        )?;
        self.locate_and_forney(scratch, true)
    }

    /// The errors-and-erasures core: erasure locator, Forney (modified)
    /// syndromes, key equation on the errors-only suffix, product locator,
    /// then the shared locate/Forney tail.
    fn solve_with_erasures(&self, scratch: &mut DecodeScratch<F>) -> Result<(), DecodeError> {
        let count = self.params.syndrome_count();
        let erasures = scratch.erased_sorted.len();
        if count == 0 || erasures == 0 {
            return self.solve_pure(scratch);
        }
        erasure::locator_with_table_into(
            &scratch.locators,
            &scratch.erased_sorted,
            &mut scratch.erasure_locator,
            &mut scratch.erasure_swap,
        )?;
        scratch
            .syndrome_poly
            .assign_coefficients(&scratch.syndromes)?;
        scratch.erasure_locator.multiply_truncated_into(
            &scratch.syndrome_poly,
            count,
            &mut scratch.erasure_product,
        )?;
        erasure::modified_into(
            count,
            erasures,
            &scratch.erasure_product,
            &mut scratch.modified,
        );
        // The suffix is a clean errors-only syndrome sequence; the
        // solver's budget on it is exactly `2ν ≤ n - k - ρ`. Report the
        // budget in the decoder's terms when it rejects.
        self.solver
            .solve(
                &[&scratch.modified],
                &mut scratch.keyeq,
                &mut scratch.keyeq_scratch,
            )
            .map_err(|error| match error {
                DecodeError::TooManyErrors { errors, .. } => DecodeError::TooManyErrors {
                    errors,
                    erasures,
                    limit: count,
                },
                other => other,
            })?;
        scratch
            .keyeq
            .locator()
            .multiply_into(&scratch.erasure_locator, &mut scratch.total_locator)?;
        self.locate_and_forney(scratch, false)
    }

    /// The shared tail: Chien over the total locator, the root-count
    /// guard, the total evaluator (reused from `keyeq` on pure-error paths),
    /// and Forney.
    fn locate_and_forney(
        &self,
        scratch: &mut DecodeScratch<F>,
        pure_error: bool,
    ) -> Result<(), DecodeError> {
        let count = self.params.syndrome_count();
        let locator = if pure_error {
            scratch.keyeq.locator()
        } else {
            &scratch.total_locator
        };
        if locator.is_zero() {
            return Err(DecodeError::Inconsistent);
        }
        locate::locate_in_domain_into(
            locator,
            &scratch.position_domain,
            &mut scratch.domain_eval,
            &mut scratch.locate_values,
            &mut scratch.positions,
        )?;
        // Miscorrection guard 1: the total locator must split into
        // distinct roots over the position set.
        let degree = locator.coefficient_count() - 1;
        if scratch.positions.len() != degree {
            return Err(DecodeError::DegreeMismatch {
                expected: degree,
                got: scratch.positions.len(),
            });
        }
        let evaluator = if pure_error {
            scratch.keyeq.evaluator()
        } else {
            scratch
                .syndrome_poly
                .assign_coefficients(&scratch.syndromes)?;
            scratch.total_locator.multiply_truncated_into(
                &scratch.syndrome_poly,
                count,
                &mut scratch.total_evaluator,
            )?;
            if !scratch.total_evaluator.is_zero()
                && scratch.total_evaluator.coefficient_count() > degree
            {
                return Err(DecodeError::Inconsistent);
            }
            &scratch.total_evaluator
        };
        let tables = forney::ForneyTables {
            locators: &scratch.locators,
            position_points: scratch.position_domain.points(),
            position_points_sq: &scratch.position_points_sq,
            offset_locators: &scratch.offset_locators,
        };
        forney::magnitudes_into(
            &tables,
            locator,
            evaluator,
            &scratch.positions,
            &mut scratch.forney_eval,
            &mut scratch.forney,
            &mut scratch.magnitudes,
        )?;
        Ok(())
    }

    /// Whether `Σ magnitudes[i]·X_{positions[i]}^{b+j} == scratch.syndromes[j]`
    /// for all `j`, using the precomputed `locators` (`α^p`) and
    /// `offset_locators` (`α^{b·p}`) tables.
    #[allow(dead_code)]
    fn pattern_matches_syndromes_in_scratch(scratch: &mut DecodeScratch<F>) -> bool {
        scratch.locate_values.clear();
        scratch.locate_values.extend_from_slice(&scratch.syndromes);
        for index in 0..scratch.positions.len() {
            let position = scratch.positions[index];
            let magnitude = scratch.magnitudes[index];
            let step = scratch.locators[position];
            let mut coefficient = magnitude.mul(scratch.offset_locators[position]);
            for value in &mut scratch.locate_values {
                *value = value.sub(coefficient);
                coefficient = coefficient.mul(step);
            }
        }
        scratch.locate_values.iter().all(|value| value.is_zero())
    }
}

/// Subtract the packed pattern from a staged word (the correction is the
/// received word minus each located error value; in characteristic two
/// subtraction is the XOR-add the binary fixtures pin).
fn apply_pattern<F: FieldBuffer>(received: &mut [u8], positions: &[usize], magnitudes: &[Elem<F>]) {
    for (position, magnitude) in positions.iter().zip(magnitudes) {
        let start = position * F::BYTES;
        let current = F::decode(&received[start..start + F::BYTES]);
        F::encode(
            &mut received[start..start + F::BYTES],
            current.sub(*magnitude),
        );
    }
}

#[cfg(feature = "coupled")]
mod coupled_decoder {
    use alloc::vec::Vec;

    use fgf::{Elem, FieldBuffer, FieldElem as _, HasGenerator};
    use poly_ring::eval::{DomainScratch, EvaluationDomain, MultipointScratch};
    use poly_ring::poly::Polynomial;

    use crate::decoder::{
        apply_pattern, reserved_elements, reserved_polynomial, reserved_positions,
    };
    use crate::erasure;
    use crate::error::{ConfigError, DecodeError};
    use crate::forney;
    use crate::keyeq::{
        CoupledAdaptive, CoupledKeyEqScratch, CoupledKeyEquation, CoupledKeyEquationSolver,
        CoupledReport,
    };
    use crate::locate;
    use crate::params::{CoupledLimits, CoupledParams};
    use crate::syndrome;

    /// Stack-slice threshold avoiding a heap allocation for the slice table
    /// passed to [`CoupledKeyEquationSolver::solve`].
    const STACK_ROWS: usize = 32;

    /// Borrowed outcome of a coupled decode across `l` interleaved rows.
    ///
    /// `positions` holds the ascending union of corrected positions; each row's
    /// error magnitudes are stored aligned with `positions` via
    /// [`Self::row_magnitudes`].
    #[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
    #[derive(Debug)]
    pub struct CoupledDecodeOutcome<'a, F: FieldBuffer> {
        positions: &'a [usize],
        magnitudes: &'a [Elem<F>],
        rows: usize,
        report: CoupledReport,
    }

    impl<F: FieldBuffer> CoupledDecodeOutcome<'_, F> {
        /// Ascending union of corrected positions across all rows.
        #[must_use]
        pub fn positions(&self) -> &[usize] {
            self.positions
        }

        /// Error magnitudes for `row`, aligned with [`Self::positions`].
        ///
        /// # Panics
        ///
        /// Panics if `row >= self.row_count()`.
        #[must_use]
        pub fn row_magnitudes(&self, row: usize) -> &[Elem<F>] {
            assert!(
                row < self.rows,
                "CoupledDecodeOutcome::row_magnitudes: row {row} out of range {}",
                self.rows
            );
            let len = self.positions.len();
            &self.magnitudes[row * len..(row + 1) * len]
        }

        /// Flat row-major magnitudes slice (`row_count() * error_count()` entries).
        #[must_use]
        pub fn all_magnitudes(&self) -> &[Elem<F>] {
            self.magnitudes
        }

        /// Number of corrected positions in the shared union support.
        #[must_use]
        pub fn error_count(&self) -> usize {
            self.positions.len()
        }

        /// Number of interleaved rows.
        #[must_use]
        pub fn row_count(&self) -> usize {
            self.rows
        }

        /// Summary counts from the coupled key-equation solve.
        #[must_use]
        pub fn report(&self) -> CoupledReport {
            self.report
        }
    }

    /// Reusable workspace for [`CoupledDecoder`].
    #[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
    #[derive(Debug)]
    pub struct CoupledDecodeScratch<F: FieldBuffer + HasGenerator> {
        params: CoupledParams<F>,
        syndrome_domains: Vec<Option<EvaluationDomain<F>>>,
        position_domain: EvaluationDomain<F>,
        position_points_sq: Vec<Elem<F>>,
        locators: Vec<Elem<F>>,
        offset_locators: Vec<Elem<F>>,
        word: Polynomial<F>,
        domain_eval: DomainScratch<F>,
        forney_eval: MultipointScratch<F>,
        syndromes: Vec<Vec<Elem<F>>>,
        modified: Vec<Vec<Elem<F>>>,
        keyeq: CoupledKeyEquation<F>,
        keyeq_scratch: CoupledKeyEqScratch<F>,
        syndrome_poly: Polynomial<F>,
        total_locator: Polynomial<F>,
        total_evaluators: Vec<Polynomial<F>>,
        erasure_locator: Polynomial<F>,
        erasure_swap: Polynomial<F>,
        erasure_product: Polynomial<F>,
        erased_sorted: Vec<usize>,
        locate_values: Vec<Elem<F>>,
        positions: Vec<usize>,
        forney: forney::ForneyScratch<F>,
        magnitudes: Vec<Elem<F>>,
        verify_buf: Vec<Elem<F>>,
        report: CoupledReport,
    }

    impl<F: FieldBuffer + HasGenerator> CoupledDecodeScratch<F> {
        /// Build and pre-size the workspace under default [`CoupledLimits`].
        ///
        /// # Errors
        ///
        /// Returns [`ConfigError::AllocationFailed`] when a limit is exceeded
        /// or a buffer cannot be reserved.
        pub fn new(params: &CoupledParams<F>) -> Result<Self, ConfigError> {
            Self::new_with_limits(params, CoupledLimits::default())
        }

        /// Build and pre-size the workspace enforcing `limits`.
        ///
        /// # Errors
        ///
        /// Returns [`ConfigError::AllocationFailed`] when a limit is exceeded
        /// or a buffer cannot be reserved.
        pub fn new_with_limits(
            params: &CoupledParams<F>,
            limits: CoupledLimits,
        ) -> Result<Self, ConfigError> {
            let rows = params.rows();
            limits.check_rows(rows)?;
            let n = params.n();
            let max_red = params.max_redundancy();
            let est_bytes = rows
                .saturating_mul(n)
                .saturating_mul(F::BYTES)
                .saturating_add(
                    rows.saturating_mul(max_red)
                        .saturating_mul(F::BYTES)
                        .saturating_mul(4),
                );
            limits.check_bytes("coupled decode workspace", est_bytes)?;

            let (syndrome_domains, syndromes, modified, total_evaluators) =
                build_row_buffers(params, rows, max_red)?;
            let (position_domain, position_points_sq, locators, offset_locators) =
                build_position_tables(params)?;

            let mag_cap = rows.checked_mul(max_red.saturating_add(1)).ok_or(
                ConfigError::AllocationFailed {
                    context: "coupled magnitudes capacity",
                    elements: rows,
                    element_size: F::BYTES,
                },
            )?;

            Ok(Self {
                params: params.clone(),
                syndrome_domains,
                position_domain,
                position_points_sq,
                locators,
                offset_locators,
                word: reserved_polynomial(n, "coupled decode word")?,
                domain_eval: DomainScratch::new(),
                forney_eval: MultipointScratch::new(),
                syndromes,
                modified,
                keyeq: CoupledKeyEquation::with_capacity(rows, max_red)?,
                keyeq_scratch: CoupledKeyEqScratch::with_capacity(rows, max_red)?,
                syndrome_poly: reserved_polynomial(max_red, "coupled syndrome series")?,
                total_locator: reserved_polynomial(max_red + 1, "coupled total locator")?,
                total_evaluators,
                erasure_locator: reserved_polynomial(max_red + 1, "coupled erasure locator")?,
                erasure_swap: reserved_polynomial(max_red + 1, "coupled erasure swap")?,
                erasure_product: reserved_polynomial(max_red, "coupled modified product")?,
                erased_sorted: reserved_positions(max_red, "coupled sorted erasures")?,
                locate_values: reserved_elements::<F>(n, "coupled locate values")?,
                positions: reserved_positions(n, "coupled positions")?,
                forney: forney::ForneyScratch::with_capacity(max_red + 1)?,
                magnitudes: reserved_elements::<F>(mag_cap, "coupled magnitudes")?,
                verify_buf: reserved_elements::<F>(max_red, "coupled syndrome verify buffer")?,
                report: CoupledReport::new(
                    rows,
                    0,
                    params.total_redundancy(),
                    params.collaborative_radius(),
                ),
            })
        }
    }

    type RowBuffers<F> = (
        Vec<Option<EvaluationDomain<F>>>,
        Vec<Vec<Elem<F>>>,
        Vec<Vec<Elem<F>>>,
        Vec<Polynomial<F>>,
    );

    type PositionTables<F> = (
        EvaluationDomain<F>,
        Vec<Elem<F>>,
        Vec<Elem<F>>,
        Vec<Elem<F>>,
    );

    pub(crate) fn reserve_list<T>(
        count: usize,
        context: &'static str,
    ) -> Result<Vec<T>, ConfigError> {
        let mut list = Vec::new();
        list.try_reserve_exact(count)
            .map_err(|_| ConfigError::AllocationFailed {
                context,
                elements: count,
                element_size: core::mem::size_of::<T>(),
            })?;
        Ok(list)
    }

    fn build_row_buffers<F: FieldBuffer + HasGenerator>(
        params: &CoupledParams<F>,
        rows: usize,
        max_red: usize,
    ) -> Result<RowBuffers<F>, ConfigError> {
        let mut syndrome_domains = reserve_list(rows, "coupled syndrome domain list")?;
        let mut syndromes = reserve_list(rows, "coupled syndromes list")?;
        let mut modified = reserve_list(rows, "coupled modified syndromes list")?;
        let mut total_evaluators = reserve_list(rows, "coupled total evaluators list")?;

        let mut syn_points = Vec::new();
        for row in 0..rows {
            let row_params = params.row_params(row);
            let red = row_params.redundancy();
            syndrome::points_into(&row_params, &mut syn_points);
            let domain = if syn_points.is_empty() {
                None
            } else {
                let count = syn_points.len();
                let pts = syn_points.clone();
                Some(EvaluationDomain::arbitrary(pts).map_err(|err| match err {
                    poly_ring::ArbitraryDomainError::Allocation(alloc_err) => {
                        ConfigError::AllocationFailed {
                            context: alloc_err.context,
                            elements: count,
                            element_size: F::BYTES,
                        }
                    }
                    _ => unreachable!("consecutive powers of generator are distinct"),
                })?)
            };
            syndrome_domains.push(domain);
            syndromes.push(reserved_elements::<F>(red, "coupled row syndromes")?);
            modified.push(reserved_elements::<F>(red, "coupled modified syndromes")?);
            total_evaluators.push(reserved_polynomial(max_red, "coupled total evaluator")?);
        }
        Ok((syndrome_domains, syndromes, modified, total_evaluators))
    }

    fn build_position_tables<F: FieldBuffer + HasGenerator>(
        params: &CoupledParams<F>,
    ) -> Result<PositionTables<F>, ConfigError> {
        let n = params.n();
        let first_params = params.row_params(0);
        let mut position_points = Vec::new();
        locate::position_points_into(&first_params, &mut position_points);
        let pos_count = position_points.len();
        let position_domain =
            EvaluationDomain::arbitrary(position_points).map_err(|err| match err {
                poly_ring::ArbitraryDomainError::Allocation(alloc_err) => {
                    ConfigError::AllocationFailed {
                        context: alloc_err.context,
                        elements: pos_count,
                        element_size: F::BYTES,
                    }
                }
                _ => unreachable!("inverse generator powers are distinct"),
            })?;
        let mut position_points_sq = reserved_elements::<F>(n, "coupled squared position points")?;
        for &point in position_domain.points() {
            position_points_sq.push(point.mul(point));
        }
        let mut locators = reserved_elements::<F>(n, "coupled locators")?;
        let mut offset_locators = reserved_elements::<F>(n, "coupled offset locators")?;
        let alpha = Elem::<F>::GENERATOR;
        let offset_step = alpha.pow(params.b() as u128);
        let mut locator = Elem::<F>::ONE;
        let mut offset_locator = Elem::<F>::ONE;
        for _ in 0..n {
            locators.push(locator);
            offset_locators.push(offset_locator);
            locator = locator.mul(alpha);
            offset_locator = offset_locator.mul(offset_step);
        }
        Ok((
            position_domain,
            position_points_sq,
            locators,
            offset_locators,
        ))
    }

    /// Collaborative cyclic `l`-interleaved Reed–Solomon errors-and-erasures
    /// decoder.
    ///
    /// Computes all `l` (Forney-modified) syndrome rows, solves the coupled
    /// key equation for one shared locator `Λ`, runs a single shared Chien
    /// search, evaluates batched `l`-row Forney magnitudes using one
    /// Montgomery batch inversion, and verifies **all `l` syndromes vanish**
    /// before mutating any caller buffer.
    #[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
    #[derive(Debug)]
    pub struct CoupledDecoder<
        F: FieldBuffer + HasGenerator,
        S: CoupledKeyEquationSolver<F> = CoupledAdaptive,
    > {
        params: CoupledParams<F>,
        solver: S,
    }

    impl<F: FieldBuffer + HasGenerator, S: CoupledKeyEquationSolver<F>> CoupledDecoder<F, S> {
        /// Build a coupled decoder from validated parameters and solver.
        #[must_use]
        pub fn new(params: CoupledParams<F>, solver: S) -> Self {
            Self { params, solver }
        }

        /// Coupled code geometry.
        #[must_use]
        pub fn params(&self) -> &CoupledParams<F> {
            &self.params
        }

        /// Allocate a workspace under default [`CoupledLimits`].
        ///
        /// # Errors
        ///
        /// Returns [`ConfigError::AllocationFailed`] when a limit is exceeded
        /// or a buffer cannot be reserved.
        pub fn scratch(&self) -> Result<CoupledDecodeScratch<F>, ConfigError> {
            CoupledDecodeScratch::new(&self.params)
        }

        /// Allocate a workspace enforcing `limits`.
        ///
        /// # Errors
        ///
        /// Returns [`ConfigError::AllocationFailed`] when a limit is exceeded
        /// or a buffer cannot be reserved.
        pub fn scratch_with_limits(
            &self,
            limits: CoupledLimits,
        ) -> Result<CoupledDecodeScratch<F>, ConfigError> {
            CoupledDecodeScratch::new_with_limits(&self.params, limits)
        }

        /// Compute all `l` syndrome rows into `scratch`.
        ///
        /// # Panics
        ///
        /// Panics on mismatched row count, word byte length, or scratch geometry.
        ///
        /// # Errors
        ///
        /// Returns [`DecodeError::AllocationFailed`] on reservation failure.
        pub fn syndromes_into<'a>(
            &self,
            received: &[&[u8]],
            scratch: &'a mut CoupledDecodeScratch<F>,
        ) -> Result<&'a [Vec<Elem<F>>], DecodeError> {
            self.check_scratch(scratch);
            assert_eq!(
                received.len(),
                self.params.rows(),
                "CoupledDecoder::syndromes_into: row count {} does not match {}",
                received.len(),
                self.params.rows()
            );
            for (row, &word) in received.iter().enumerate() {
                let row_params = self.params.row_params(row);
                syndrome::compute_in_domain_into(
                    &row_params,
                    word,
                    scratch.syndrome_domains[row].as_ref(),
                    &mut scratch.word,
                    &mut scratch.domain_eval,
                    &mut scratch.syndromes[row],
                )?;
            }
            Ok(&scratch.syndromes)
        }

        /// Decode `l` interleaved received words in place (transactional: on
        /// any error every row buffer is left byte-for-byte untouched).
        ///
        /// # Panics
        ///
        /// Panics on mismatched row count, word byte length, or scratch geometry.
        ///
        /// # Errors
        ///
        /// Returns [`DecodeError::TooManyErrors`], [`DecodeError::Ambiguous`],
        /// [`DecodeError::DegreeMismatch`], [`DecodeError::Inconsistent`], or
        /// [`DecodeError::AllocationFailed`].
        pub fn decode_into<'a>(
            &self,
            received: &mut [&mut [u8]],
            scratch: &'a mut CoupledDecodeScratch<F>,
        ) -> Result<CoupledDecodeOutcome<'a, F>, DecodeError> {
            self.check_scratch(scratch);
            self.compute_syndromes_mut(received, scratch)?;
            self.solve_pure(scratch)?;
            Self::verify_and_commit(received, scratch)
        }

        /// Decode `l` interleaved received words in place with shared known
        /// erasure positions `erased` (transactional on error).
        ///
        /// # Panics
        ///
        /// Panics on invalid row count, word length, scratch geometry, erasure
        /// bounds, or repeated erasure coordinates.
        ///
        /// # Errors
        ///
        /// Returns the errors of [`Self::decode_into`] plus
        /// [`DecodeError::TooManyErasures`] when `erased.len()` exceeds
        /// [`CoupledParams::min_redundancy`].
        pub fn decode_with_erasures_into<'a>(
            &self,
            received: &mut [&mut [u8]],
            erased: &[usize],
            scratch: &'a mut CoupledDecodeScratch<F>,
        ) -> Result<CoupledDecodeOutcome<'a, F>, DecodeError> {
            self.check_scratch(scratch);
            assert_eq!(
                received.len(),
                self.params.rows(),
                "CoupledDecoder::decode_with_erasures_into: row count {} does not match {}",
                received.len(),
                self.params.rows()
            );
            let n = self.params.n();
            for (row, word) in received.iter().enumerate() {
                assert_eq!(
                    word.len(),
                    n * F::BYTES,
                    "CoupledDecoder::decode_with_erasures_into: row {row} word length"
                );
            }
            assert!(
                erased.len() <= n,
                "CoupledDecoder erasures: too many coordinate indices"
            );
            for &pos in erased {
                assert!(
                    pos < n,
                    "CoupledDecoder erasures: coordinate {pos} outside length {n}"
                );
            }
            scratch.positions.clear();
            scratch.positions.extend_from_slice(erased);
            scratch.positions.sort_unstable();
            for pair in scratch.positions.windows(2) {
                assert_ne!(
                    pair[0], pair[1],
                    "CoupledDecoder erasures: repeated coordinate {}",
                    pair[0]
                );
            }
            let min_red = self.params.min_redundancy();
            if erased.len() > min_red {
                return Err(DecodeError::TooManyErasures {
                    count: erased.len(),
                    limit: min_red,
                });
            }
            scratch.erased_sorted.clear();
            scratch.erased_sorted.extend_from_slice(&scratch.positions);
            scratch.positions.clear();

            self.compute_syndromes_mut(received, scratch)?;
            self.solve_with_erasures(scratch)?;
            Self::verify_and_commit(received, scratch)
        }

        /// Decode from supplied per-row syndrome slices without touching a
        /// word buffer.
        ///
        /// # Panics
        ///
        /// Panics on mismatched scratch geometry, row count, or per-row
        /// syndrome lengths.
        ///
        /// # Errors
        ///
        /// Same error classification as [`Self::decode_into`].
        pub fn decode_syndromes_into<'a>(
            &self,
            syndromes: &[&[Elem<F>]],
            scratch: &'a mut CoupledDecodeScratch<F>,
        ) -> Result<CoupledDecodeOutcome<'a, F>, DecodeError> {
            self.check_scratch(scratch);
            let rows = self.params.rows();
            assert_eq!(
                syndromes.len(),
                rows,
                "CoupledDecoder::decode_syndromes_into: row count {} does not match {rows}",
                syndromes.len()
            );
            for (row, &syn) in syndromes.iter().enumerate() {
                assert_eq!(
                    syn.len(),
                    self.params.redundancy(row),
                    "CoupledDecoder::decode_syndromes_into: row {row} syndrome count {} does not match {}",
                    syn.len(),
                    self.params.redundancy(row)
                );
                scratch.syndromes[row].clear();
                scratch.syndromes[row].extend_from_slice(syn);
            }
            self.solve_pure(scratch)?;
            if !pattern_matches_all_syndromes(
                &scratch.syndromes,
                &scratch.positions,
                &scratch.magnitudes,
                &scratch.locators,
                &scratch.offset_locators,
                &mut scratch.verify_buf,
            ) {
                return Err(DecodeError::Inconsistent);
            }
            Ok(Self::outcome(scratch))
        }

        fn check_scratch(&self, scratch: &CoupledDecodeScratch<F>) {
            assert!(
                scratch.params.matches_geometry(&self.params),
                "CoupledDecoder: incompatible scratch geometry"
            );
        }

        fn compute_syndromes_mut(
            &self,
            received: &mut [&mut [u8]],
            scratch: &mut CoupledDecodeScratch<F>,
        ) -> Result<(), DecodeError> {
            assert_eq!(
                received.len(),
                self.params.rows(),
                "CoupledDecoder: row count {} does not match {}",
                received.len(),
                self.params.rows()
            );
            for (row, word) in received.iter().enumerate() {
                let row_params = self.params.row_params(row);
                syndrome::compute_in_domain_into(
                    &row_params,
                    word,
                    scratch.syndrome_domains[row].as_ref(),
                    &mut scratch.word,
                    &mut scratch.domain_eval,
                    &mut scratch.syndromes[row],
                )?;
            }
            Ok(())
        }

        fn solve_pure(&self, scratch: &mut CoupledDecodeScratch<F>) -> Result<(), DecodeError> {
            if self.params.max_redundancy() == 0
                || scratch
                    .syndromes
                    .iter()
                    .all(|row| row.iter().all(|v| v.is_zero()))
            {
                scratch.positions.clear();
                scratch.magnitudes.clear();
                scratch.report = CoupledReport::new(
                    self.params.rows(),
                    0,
                    self.params.total_redundancy(),
                    self.params.collaborative_radius(),
                );
                return Ok(());
            }
            let report = solve_slices(
                &self.solver,
                &scratch.syndromes,
                &mut scratch.keyeq,
                &mut scratch.keyeq_scratch,
            )?;
            scratch.report = report;
            self.locate_and_forney(scratch, true)
        }

        fn solve_with_erasures(
            &self,
            scratch: &mut CoupledDecodeScratch<F>,
        ) -> Result<(), DecodeError> {
            let erasures = scratch.erased_sorted.len();
            if self.params.max_redundancy() == 0 || erasures == 0 {
                return self.solve_pure(scratch);
            }
            if scratch
                .syndromes
                .iter()
                .all(|row| row.iter().all(|v| v.is_zero()))
            {
                scratch.positions.clear();
                scratch.magnitudes.clear();
                scratch.report = CoupledReport::new(
                    self.params.rows(),
                    0,
                    self.params.total_redundancy(),
                    self.params.collaborative_radius(),
                );
                return Ok(());
            }

            erasure::locator_with_table_into(
                &scratch.locators,
                &scratch.erased_sorted,
                &mut scratch.erasure_locator,
                &mut scratch.erasure_swap,
            )?;
            let rows = self.params.rows();
            for row in 0..rows {
                let count = self.params.redundancy(row);
                scratch
                    .syndrome_poly
                    .assign_coefficients(&scratch.syndromes[row])?;
                scratch.erasure_locator.multiply_truncated_into(
                    &scratch.syndrome_poly,
                    count,
                    &mut scratch.erasure_product,
                )?;
                erasure::modified_into(
                    count,
                    erasures,
                    &scratch.erasure_product,
                    &mut scratch.modified[row],
                );
            }
            let total_limit = self.params.total_redundancy();
            let report = solve_slices(
                &self.solver,
                &scratch.modified,
                &mut scratch.keyeq,
                &mut scratch.keyeq_scratch,
            )
            .map_err(|err| match err {
                DecodeError::TooManyErrors { errors, .. } => DecodeError::TooManyErrors {
                    errors,
                    erasures,
                    limit: total_limit,
                },
                other => other,
            })?;
            scratch.report = report;
            scratch
                .keyeq
                .locator()
                .multiply_into(&scratch.erasure_locator, &mut scratch.total_locator)?;
            self.locate_and_forney(scratch, false)
        }

        fn locate_and_forney(
            &self,
            scratch: &mut CoupledDecodeScratch<F>,
            pure_error: bool,
        ) -> Result<(), DecodeError> {
            let locator = if pure_error {
                scratch.keyeq.locator()
            } else {
                &scratch.total_locator
            };
            if locator.is_zero() {
                return Err(DecodeError::Inconsistent);
            }
            locate::locate_in_domain_into(
                locator,
                &scratch.position_domain,
                &mut scratch.domain_eval,
                &mut scratch.locate_values,
                &mut scratch.positions,
            )?;
            let degree = locator.coefficient_count() - 1;
            if scratch.positions.len() != degree {
                return Err(DecodeError::DegreeMismatch {
                    expected: degree,
                    got: scratch.positions.len(),
                });
            }
            let evaluators: &[Polynomial<F>] = if pure_error {
                scratch.keyeq.evaluators()
            } else {
                for row in 0..self.params.rows() {
                    let count = self.params.redundancy(row);
                    scratch
                        .syndrome_poly
                        .assign_coefficients(&scratch.syndromes[row])?;
                    scratch.total_locator.multiply_truncated_into(
                        &scratch.syndrome_poly,
                        count,
                        &mut scratch.total_evaluators[row],
                    )?;
                    if !scratch.total_evaluators[row].is_zero()
                        && scratch.total_evaluators[row].coefficient_count() > degree
                    {
                        return Err(DecodeError::Inconsistent);
                    }
                }
                &scratch.total_evaluators
            };
            let tables = forney::ForneyTables {
                locators: &scratch.locators,
                position_points: scratch.position_domain.points(),
                position_points_sq: &scratch.position_points_sq,
                offset_locators: &scratch.offset_locators,
            };
            forney::magnitudes_batch_into(
                &tables,
                locator,
                evaluators,
                &scratch.positions,
                &mut scratch.forney_eval,
                &mut scratch.forney,
                &mut scratch.magnitudes,
            )
        }

        fn verify_and_commit<'a>(
            received: &mut [&mut [u8]],
            scratch: &'a mut CoupledDecodeScratch<F>,
        ) -> Result<CoupledDecodeOutcome<'a, F>, DecodeError> {
            if !pattern_matches_all_syndromes(
                &scratch.syndromes,
                &scratch.positions,
                &scratch.magnitudes,
                &scratch.locators,
                &scratch.offset_locators,
                &mut scratch.verify_buf,
            ) {
                return Err(DecodeError::Inconsistent);
            }
            let pos_len = scratch.positions.len();
            for (row, word) in received.iter_mut().enumerate() {
                let row_mags = &scratch.magnitudes[row * pos_len..(row + 1) * pos_len];
                apply_pattern::<F>(word, &scratch.positions, row_mags);
            }
            Ok(Self::outcome(scratch))
        }

        fn outcome(scratch: &CoupledDecodeScratch<F>) -> CoupledDecodeOutcome<'_, F> {
            CoupledDecodeOutcome {
                positions: &scratch.positions,
                magnitudes: &scratch.magnitudes,
                rows: scratch.params.rows(),
                report: scratch.report,
            }
        }
    }

    fn solve_slices<F: FieldBuffer, S: CoupledKeyEquationSolver<F>>(
        solver: &S,
        rows: &[Vec<Elem<F>>],
        out: &mut CoupledKeyEquation<F>,
        scratch: &mut CoupledKeyEqScratch<F>,
    ) -> Result<CoupledReport, DecodeError> {
        if rows.len() <= STACK_ROWS {
            let mut refs: [&[Elem<F>]; STACK_ROWS] = [&[]; STACK_ROWS];
            for (dst, src) in refs.iter_mut().zip(rows.iter()) {
                *dst = src.as_slice();
            }
            solver.solve(&refs[..rows.len()], out, scratch)
        } else {
            let refs: Vec<&[Elem<F>]> = rows.iter().map(Vec::as_slice).collect();
            solver.solve(&refs, out, scratch)
        }
    }

    fn pattern_matches_all_syndromes<F: FieldBuffer>(
        syndromes: &[Vec<Elem<F>>],
        positions: &[usize],
        magnitudes: &[Elem<F>],
        locators: &[Elem<F>],
        offset_locators: &[Elem<F>],
        verify_buf: &mut Vec<Elem<F>>,
    ) -> bool {
        let pos_len = positions.len();
        for (row, syn) in syndromes.iter().enumerate() {
            verify_buf.clear();
            verify_buf.extend_from_slice(syn);
            let row_mags = &magnitudes[row * pos_len..(row + 1) * pos_len];
            for (&position, &magnitude) in positions.iter().zip(row_mags) {
                if magnitude.is_zero() {
                    continue;
                }
                let step = locators[position];
                let mut coeff = magnitude.mul(offset_locators[position]);
                for value in verify_buf.iter_mut() {
                    *value = value.sub(coeff);
                    coeff = coeff.mul(step);
                }
            }
            if verify_buf.iter().any(|value| !value.is_zero()) {
                return false;
            }
        }
        true
    }
}

#[cfg(feature = "coupled")]
pub(crate) use coupled_decoder::reserve_list;
#[cfg(feature = "coupled")]
pub use coupled_decoder::{CoupledDecodeOutcome, CoupledDecodeScratch, CoupledDecoder};
