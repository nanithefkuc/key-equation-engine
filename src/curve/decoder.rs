//! Public [`Decoder`] and [`Workspace`] facade for [`crate::curve`].

use alloc::sync::Arc;
use core::fmt;

use fgf::{Elem, FieldBuffer};
use funcfield::divisor::Divisor;
use funcfield::field::FunctionField;
use funcfield::place::RationalPlace;

use crate::curve::build::{CodeKind, DecoderInner, build_auto, build_with_locators};
use crate::curve::error::Error;
use crate::curve::outcome::{Certificate, DecodeOutcome, DecodeReport};
use crate::curve::params::Limits;
use crate::curve::solve::{
    WorkspaceInner, apply_correction_and_canonicalize, decode_syndromes_core, extract_syndromes,
    validate_erasures_panic,
};

/// Pre-allocated, fixed-shape decode workspace for [`Decoder`].
///
/// Build once via [`Decoder::workspace`] and reuse across frames. Every
/// `*_into` decoding method runs with zero steady-state heap allocations across
/// both binary and odd-characteristic fields.
pub struct Workspace<F: FieldBuffer> {
    inner: WorkspaceInner<F>,
}

impl<F: FieldBuffer> fmt::Debug for Workspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("code_length", &self.inner.code_length)
            .field("check_count", &self.inner.check_count)
            .field("designed_distance", &self.inner.designed_distance)
            .finish_non_exhaustive()
    }
}

/// Bounded-distance algebraic-geometry curve decoder built over unified
/// Error-Correcting Pairs (ECP) and Skorobogatov–Vlăduţ filtration.
///
/// Supports both primal evaluation codes `C_L(D, G)` ([`Self::evaluation`],
/// [`Self::evaluation_with_locators`]) and dual differential codes `C_Ω(D, G)`
/// ([`Self::differential`], [`Self::differential_with_locators`]) without
/// constructing differentials on construction or decoding.
///
/// For one-point order-domain AG codes where decoding up to
/// `⌊(d_FR - 1) / 2⌋` via majority voting is desired, prefer `fengrao-engine`;
/// `key_equation_engine::curve::Decoder` targets arbitrary multipoint and
/// recursive-tower codes and serves as an independent algebraic oracle.
///
/// # Example
///
/// ```
/// # #[cfg(feature = "curve")]
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use fgf::{binary::{Polynomial, AES}, FieldBuffer, FieldElem as _, FiniteField};
/// use funcfield::divisor::Divisor;
/// use funcfield::field::RationalField;
/// use key_equation_engine::curve::{Decoder, Limits};
///
/// type F = FiniteField<2, 8, Polynomial<AES>>;
/// let rf = RationalField::<F>::new()?;
/// let ff = rf.as_function_field();
/// let inf = rf.infinite_place();
/// let places: Vec<_> = (0u128..12)
///     .map(|i| rf.finite_place(fgf::Elem::<F>::from_index(i).unwrap()))
///     .collect::<Result<_, _>>()?;
/// let g = Divisor::from_place(inf.into_place(), 5);
///
/// let decoder = Decoder::evaluation(&ff, &places, &g, Limits::default())?;
/// assert_eq!(decoder.designed_distance(), 7);
/// assert_eq!(decoder.certified_radius(0), Some(3));
///
/// let mut ws = decoder.workspace()?;
/// let mut word = vec![0u8; 12 * F::BYTES];
/// word[2] = 0x5A;
/// word[9] = 0xA5;
/// let outcome = decoder.decode_into(&mut word, &mut ws)?;
/// assert_eq!(outcome.positions(), &[2, 9]);
/// assert_eq!(word, vec![0u8; 12 * F::BYTES]);
/// # Ok(())
/// # }
/// ```
pub struct Decoder<F: FieldBuffer> {
    inner: Arc<DecoderInner<F>>,
}

impl<F: FieldBuffer> Clone for Decoder<F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for Decoder<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("code_length", &self.inner.code_length)
            .field("check_count", &self.inner.check_count)
            .field("designed_distance", &self.inner.designed_distance)
            .field("prepared_levels", &self.inner.levels.len())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Decoder<F> {
    /// Construct a decoder for the primal evaluation code `C_L(D, G)` using an
    /// automatic Skorobogatov–Vlăduţ filtration `A_s = s A`.
    ///
    /// Designed distance is `d* = n - deg(G) >= 1` and parity-check matrix is
    /// `H_C = ev_D(L(G))^\perp`. When every rational place of `field` lies in
    /// `places`, the anchor automatically falls back to `places[0]` with exact
    /// local trivialization.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveGeometry`] if `places` is empty or contains
    /// duplicates, if `places` or `divisor` do not belong to `field`, if
    /// `supp(D) ∩ supp(G) != ∅`, if `dim L(G) == 0`, if evaluation on `L(G)` is
    /// not injective, or if `d* < 1`. Returns [`Error::ResourceLimit`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`] on resource
    /// exhaustion.
    pub fn evaluation(
        field: &FunctionField<F>,
        places: &[RationalPlace<F>],
        divisor: &Divisor<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let inner = build_auto(CodeKind::Evaluation, field, places, divisor, limits)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Construct a decoder for the dual differential code `C_Ω(D, G)` using an
    /// automatic Skorobogatov–Vlăduţ filtration `A_s = s A`.
    ///
    /// Designed distance is `d* = deg(G) - (2g - 2) >= 1` and parity-check
    /// space is `ev_D(L(G))` (no differentials are constructed). When every
    /// rational place of `field` lies in `places`, the anchor automatically
    /// falls back to `places[0]` with exact local trivialization.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveGeometry`] if `places` is empty or contains
    /// duplicates, if `places` or `divisor` do not belong to `field`, if
    /// `supp(D) ∩ supp(G) != ∅`, if `d* < 1`, or if `C_Ω(D, G)` has dimension
    /// zero. Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] on resource exhaustion.
    pub fn differential(
        field: &FunctionField<F>,
        places: &[RationalPlace<F>],
        divisor: &Divisor<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let inner = build_auto(CodeKind::Differential, field, places, divisor, limits)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Construct a decoder for the primal evaluation code `C_L(D, G)` using
    /// caller-supplied auxiliary locator divisor(s).
    ///
    /// Each divisor `A` in `locators` must belong to `field` and satisfy
    /// `0 <= deg(A) < d*`. Divisors whose support meets `D` are handled via
    /// exact local trivialization at every meeting place.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveGeometry`] if `locators` is empty, if any
    /// geometry precondition of [`Self::evaluation`] fails, or if any locator
    /// divisor fails ownership or degree validation.
    pub fn evaluation_with_locators(
        field: &FunctionField<F>,
        places: &[RationalPlace<F>],
        divisor: &Divisor<F>,
        locators: &[Divisor<F>],
        limits: Limits,
    ) -> Result<Self, Error> {
        let inner = build_with_locators(
            CodeKind::Evaluation,
            field,
            places,
            divisor,
            locators,
            limits,
        )?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Construct a decoder for the dual differential code `C_Ω(D, G)` using
    /// caller-supplied auxiliary locator divisor(s).
    ///
    /// Each divisor `A` in `locators` must belong to `field` and satisfy
    /// `0 <= deg(A) < d*`. Divisors whose support meets `D` are handled via
    /// exact local trivialization at every meeting place.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveGeometry`] if `locators` is empty, if any
    /// geometry precondition of [`Self::differential`] fails, or if any locator
    /// divisor fails ownership or degree validation.
    pub fn differential_with_locators(
        field: &FunctionField<F>,
        places: &[RationalPlace<F>],
        divisor: &Divisor<F>,
        locators: &[Divisor<F>],
        limits: Limits,
    ) -> Result<Self, Error> {
        let inner = build_with_locators(
            CodeKind::Differential,
            field,
            places,
            divisor,
            locators,
            limits,
        )?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Code length `n = |D|`.
    #[inline]
    #[must_use]
    pub fn code_length(&self) -> usize {
        self.inner.code_length
    }

    /// Number of independent parity-check rows `m = dim(C^\perp)`.
    #[inline]
    #[must_use]
    pub fn check_count(&self) -> usize {
        self.inner.check_count
    }

    /// Designed minimum distance `d*`.
    #[inline]
    #[must_use]
    pub fn designed_distance(&self) -> usize {
        self.inner.designed_distance
    }

    /// Maximum recoverable erasure count `d* - 1`.
    #[inline]
    #[must_use]
    pub fn max_erasures(&self) -> usize {
        self.inner.designed_distance - 1
    }

    /// Configured resource limits.
    #[inline]
    #[must_use]
    pub fn limits(&self) -> Limits {
        self.inner.limits
    }

    /// Certified unflagged error radius `t_cert(erasures)` guaranteed 100%
    /// recoverable for `erasures` known erased coordinates, or `None` when
    /// `erasures >= designed_distance()`.
    #[must_use]
    pub fn certified_radius(&self, erasures: usize) -> Option<usize> {
        self.certificate(erasures).map(|c| c.certified_radius())
    }

    /// Full bounded-distance [`Certificate`] for `erasures` known erased
    /// coordinates, or `None` when `erasures >= designed_distance()`.
    #[must_use]
    pub fn certificate(&self, erasures: usize) -> Option<Certificate> {
        let d_star = self.inner.designed_distance;
        if erasures >= d_star {
            return None;
        }
        let unique_ball_radius = (d_star - 1 - erasures) / 2;
        let (t_cert, opt_idx) = self.inner.select_optimal_level(erasures);
        let (loc_deg, loc_dim) = if t_cert > 0
            && let Some(idx) = opt_idx
        {
            let meta = self.inner.levels.meta(idx);
            (Some(meta.deg_a), Some(meta.dim_u))
        } else {
            (None, None)
        };
        Some(Certificate::new(
            d_star,
            erasures,
            t_cert,
            unique_ball_radius,
            loc_deg,
            loc_dim,
        ))
    }

    /// Allocate and pre-warm a reusable decode [`Workspace`] sized for this
    /// decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] if workspace allocation exceeds [`Limits`] or
    /// memory reservation fails.
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        Ok(Workspace {
            inner: WorkspaceInner::new(&self.inner)?,
        })
    }

    /// Compute the `check_count()` syndromes `σ = H_C · word` into `workspace`
    /// with zero heap allocations.
    ///
    /// # Panics
    ///
    /// Panics if `word.len() != self.code_length() * F::BYTES` or if
    /// `workspace` was not built for this decoder.
    #[track_caller]
    pub fn syndromes_into<'w>(
        &self,
        word: &[u8],
        workspace: &'w mut Workspace<F>,
    ) -> &'w [Elem<F>] {
        self.check_workspace(workspace);
        self.check_word_len(word);
        extract_syndromes(&self.inner, word, &mut workspace.inner);
        &workspace.inner.syndromes
    }

    /// Decode a packed received word in place (zero erasures).
    ///
    /// On `Ok`, `word` is updated by subtracting the verified error pattern.
    /// On `Err`, `word` is left byte-for-byte untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if no verified correction satisfying
    /// `2τ < d*` and `H_C e = σ` is recovered.
    ///
    /// # Panics
    ///
    /// Panics if `word.len() != self.code_length() * F::BYTES` or if
    /// `workspace` was not built for this decoder.
    #[track_caller]
    pub fn decode_into<'w>(
        &self,
        word: &mut [u8],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        self.decode_with_erasures_into(word, &[], workspace)
    }

    /// Decode a packed received word in place with known erased coordinates.
    ///
    /// `erased` may be in any order but must contain distinct indices strictly
    /// below [`Self::code_length`]. On `Ok`, verified nonzero error magnitudes
    /// are subtracted and every erased lane is canonicalized (even when its
    /// recovered error magnitude is zero). On `Err`, `word` is left
    /// byte-for-byte untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooManyErasures`] if `erased.len() > self.max_erasures()`,
    /// or [`Error::DecodingFailed`] if no verified correction satisfying
    /// `2τ + ρ < d*` and `H_C e = σ` is recovered.
    ///
    /// # Panics
    ///
    /// Panics before mutating `word` if `word.len() != self.code_length() * F::BYTES`,
    /// `workspace` is incompatible, or `erased` contains out-of-range or
    /// duplicate positions.
    #[track_caller]
    pub fn decode_with_erasures_into<'w>(
        &self,
        word: &mut [u8],
        erased: &[usize],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        self.check_workspace(workspace);
        self.check_word_len(word);
        validate_erasures_panic(&self.inner, erased, &mut workspace.inner);
        if erased.len() > self.max_erasures() {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: self.max_erasures(),
            });
        }
        workspace.inner.erased_sorted.clear();
        workspace.inner.erased_sorted.extend_from_slice(erased);
        workspace.inner.erased_sorted.sort_unstable();

        extract_syndromes(&self.inner, word, &mut workspace.inner);
        let report = decode_syndromes_core(&self.inner, &mut workspace.inner)?;

        apply_correction_and_canonicalize::<F>(
            word,
            &workspace.inner.out_positions,
            &workspace.inner.out_magnitudes,
            &workspace.inner.erased_sorted,
        );
        Ok(DecodeOutcome::new(
            &workspace.inner.out_positions,
            &workspace.inner.out_magnitudes,
            report,
        ))
    }

    /// Decode directly from a caller-supplied syndrome vector (zero erasures).
    ///
    /// Produces the exact same error positions, magnitudes, and pass/fail
    /// decision as [`Self::decode_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`] if no verified correction satisfying
    /// `2τ < d*` and `H_C e = syndromes` is recovered.
    ///
    /// # Panics
    ///
    /// Panics if `syndromes.len() != self.check_count()` or if `workspace` is
    /// incompatible.
    #[track_caller]
    pub fn decode_syndromes_into<'w>(
        &self,
        syndromes: &[Elem<F>],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        self.decode_syndromes_with_erasures_into(syndromes, &[], workspace)
    }

    /// Decode directly from a caller-supplied syndrome vector with known erased
    /// coordinates.
    ///
    /// Produces the exact same error positions, magnitudes, and pass/fail
    /// decision as [`Self::decode_with_erasures_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooManyErasures`] if `erased.len() > self.max_erasures()`,
    /// or [`Error::DecodingFailed`] if no verified correction satisfying
    /// `2τ + ρ < d*` and `H_C e = syndromes` is recovered.
    ///
    /// # Panics
    ///
    /// Panics if `syndromes.len() != self.check_count()`, `workspace` is
    /// incompatible, or `erased` contains out-of-range or duplicate positions.
    #[track_caller]
    pub fn decode_syndromes_with_erasures_into<'w>(
        &self,
        syndromes: &[Elem<F>],
        erased: &[usize],
        workspace: &'w mut Workspace<F>,
    ) -> Result<DecodeOutcome<'w, F>, Error> {
        self.check_workspace(workspace);
        assert_eq!(
            syndromes.len(),
            self.inner.check_count,
            "curve::Decoder: syndrome length ({}) != check_count ({})",
            syndromes.len(),
            self.inner.check_count
        );
        validate_erasures_panic(&self.inner, erased, &mut workspace.inner);
        if erased.len() > self.max_erasures() {
            return Err(Error::TooManyErasures {
                count: erased.len(),
                max_erasures: self.max_erasures(),
            });
        }
        workspace.inner.erased_sorted.clear();
        workspace.inner.erased_sorted.extend_from_slice(erased);
        workspace.inner.erased_sorted.sort_unstable();

        workspace.inner.syndromes.clear();
        workspace.inner.syndromes.extend_from_slice(syndromes);
        let report = decode_syndromes_core(&self.inner, &mut workspace.inner)?;

        Ok(DecodeOutcome::new(
            &workspace.inner.out_positions,
            &workspace.inner.out_magnitudes,
            report,
        ))
    }

    /// Decode a batch of packed received words sequentially in place, writing
    /// each per-frame `Result<DecodeReport, Error>` into `outcomes`.
    ///
    /// # Panics
    ///
    /// Panics before mutating any word or outcome if `words.len() != outcomes.len()`,
    /// if `workspace` is incompatible, or if any word length disagrees with
    /// `self.code_length() * F::BYTES`.
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        words: &mut [&mut [u8]],
        workspace: &mut Workspace<F>,
        outcomes: &mut [Result<DecodeReport, Error>],
    ) {
        self.check_workspace(workspace);
        assert_eq!(
            words.len(),
            outcomes.len(),
            "curve::Decoder::decode_batch_into: words.len() ({}) != outcomes.len() ({})",
            words.len(),
            outcomes.len()
        );
        for word in words.iter() {
            self.check_word_len(word);
        }
        for (word, slot) in words.iter_mut().zip(outcomes.iter_mut()) {
            *slot = self
                .decode_into(word, workspace)
                .map(|outcome| outcome.report());
        }
    }

    /// Decode a batch of packed received words sequentially in place with
    /// per-frame erasure lists, writing each per-frame result into `outcomes`.
    ///
    /// # Panics
    ///
    /// Panics before mutating any word or outcome if slice lengths disagree,
    /// `workspace` is incompatible, any word has invalid length, or any erasure
    /// list contains out-of-range or duplicate positions.
    #[track_caller]
    pub fn decode_batch_with_erasures_into(
        &self,
        words: &mut [&mut [u8]],
        erased: &[&[usize]],
        workspace: &mut Workspace<F>,
        outcomes: &mut [Result<DecodeReport, Error>],
    ) {
        self.check_workspace(workspace);
        assert_eq!(
            words.len(),
            outcomes.len(),
            "curve::Decoder::decode_batch_with_erasures_into: words.len() ({}) != outcomes.len() ({})",
            words.len(),
            outcomes.len()
        );
        assert_eq!(
            words.len(),
            erased.len(),
            "curve::Decoder::decode_batch_with_erasures_into: words.len() ({}) != erased.len() ({})",
            words.len(),
            erased.len()
        );
        for word in words.iter() {
            self.check_word_len(word);
        }
        for &er in erased {
            validate_erasures_panic(&self.inner, er, &mut workspace.inner);
        }
        for ((word, &er), slot) in words.iter_mut().zip(erased.iter()).zip(outcomes.iter_mut()) {
            *slot = self
                .decode_with_erasures_into(word, er, workspace)
                .map(|outcome| outcome.report());
        }
    }

    #[track_caller]
    fn check_workspace(&self, workspace: &Workspace<F>) {
        assert!(
            workspace.inner.matches(&self.inner),
            "curve::Decoder: workspace does not match this decoder"
        );
    }

    #[track_caller]
    fn check_word_len(&self, word: &[u8]) {
        let expected = self.inner.code_length * F::BYTES;
        assert_eq!(
            word.len(),
            expected,
            "curve::Decoder: word byte length ({}) != expected ({expected})",
            word.len()
        );
    }
}
