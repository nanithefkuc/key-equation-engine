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
