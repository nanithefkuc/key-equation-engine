//! Decoding certificates, summary reports, and borrowed outcomes for
//! [`crate::curve`].

use core::fmt;

use fgf::{Elem, FieldBuffer};

/// Certified bounded-distance decoding guarantee for a specific erasure count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Certificate {
    designed_distance: usize,
    erasures: usize,
    certified_radius: usize,
    unique_ball_radius: usize,
    locator_degree: Option<usize>,
    locator_dimension: Option<usize>,
}

impl Certificate {
    #[inline]
    pub(crate) const fn new(
        designed_distance: usize,
        erasures: usize,
        certified_radius: usize,
        unique_ball_radius: usize,
        locator_degree: Option<usize>,
        locator_dimension: Option<usize>,
    ) -> Self {
        Self {
            designed_distance,
            erasures,
            certified_radius,
            unique_ball_radius,
            locator_degree,
            locator_dimension,
        }
    }

    /// Designed minimum distance `d*` of the algebraic-geometry code.
    #[inline]
    #[must_use]
    pub const fn designed_distance(&self) -> usize {
        self.designed_distance
    }

    /// Number of erased coordinates `ρ` for which this certificate applies.
    #[inline]
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.erasures
    }

    /// Maximum unflagged error count `t_cert(ρ)` guaranteed 100% recoverable
    /// by the optimal prepared ECP level (or `0` when only pure erasures are
    /// guaranteed).
    #[inline]
    #[must_use]
    pub const fn certified_radius(&self) -> usize {
        self.certified_radius
    }

    /// Unique Goppa-sphere unflagged error radius `⌊(d* - 1 - ρ) / 2⌋`.
    ///
    /// Any correction accepted by the decoder is strictly verified to lie
    /// inside this unique-decoding ball (`2τ + ρ < d*`) and satisfy every
    /// parity check.
    #[inline]
    #[must_use]
    pub const fn unique_ball_radius(&self) -> usize {
        self.unique_ball_radius
    }

    /// Degree `deg(A)` of the optimal certifying locator divisor when
    /// `certified_radius() > 0`, or `None` when only pure-erasure recovery is
    /// certified.
    #[inline]
    #[must_use]
    pub const fn locator_degree(&self) -> Option<usize> {
        self.locator_degree
    }

    /// Dimension `dim(U)` of the optimal certifying locator space when
    /// `certified_radius() > 0`, or `None` when only pure-erasure recovery is
    /// certified.
    #[inline]
    #[must_use]
    pub const fn locator_dimension(&self) -> Option<usize> {
        self.locator_dimension
    }
}

/// Owned summary counts returned by single-frame and batch curve decoding APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeReport {
    error_count: usize,
    unflagged_errors: usize,
    erasures: usize,
}

impl DecodeReport {
    #[inline]
    pub(crate) const fn new(error_count: usize, unflagged_errors: usize, erasures: usize) -> Self {
        Self {
            error_count,
            unflagged_errors,
            erasures,
        }
    }

    /// Total number of strictly nonzero coordinate corrections `|supp(e)|`.
    #[inline]
    #[must_use]
    pub const fn error_count(&self) -> usize {
        self.error_count
    }

    /// Number of strictly nonzero corrections outside the erased coordinate
    /// set `|supp(e) \ E|`.
    #[inline]
    #[must_use]
    pub const fn unflagged_errors(&self) -> usize {
        self.unflagged_errors
    }

    /// Number of supplied erased coordinates `|E|`.
    #[inline]
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.erasures
    }
}

/// Borrowed sparse correction vector and summary counts produced by
/// [`crate::curve::Decoder`].
///
/// Only strictly nonzero corrections (`e_i = word_before[i] - codeword[i] != 0`)
/// are emitted in [`Self::positions`] and [`Self::magnitudes`]. An erased
/// coordinate whose recovered error magnitude is zero is still canonicalized
/// in word-decoding methods, counted in [`Self::erasures`], and omitted from
/// [`Self::positions`].
pub struct DecodeOutcome<'a, F: FieldBuffer> {
    positions: &'a [usize],
    magnitudes: &'a [Elem<F>],
    report: DecodeReport,
}

#[allow(clippy::expl_impl_clone_on_copy)]
impl<F: FieldBuffer> Clone for DecodeOutcome<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: FieldBuffer> Copy for DecodeOutcome<'_, F> {}

impl<F: FieldBuffer> PartialEq for DecodeOutcome<'_, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.positions == other.positions
            && self.magnitudes == other.magnitudes
            && self.report == other.report
    }
}

impl<F: FieldBuffer> Eq for DecodeOutcome<'_, F> {}

impl<F: FieldBuffer> fmt::Debug for DecodeOutcome<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodeOutcome")
            .field("positions", &self.positions)
            .field("magnitudes_len", &self.magnitudes.len())
            .field("report", &self.report)
            .finish()
    }
}

impl<'a, F: FieldBuffer> DecodeOutcome<'a, F> {
    #[inline]
    pub(crate) const fn new(
        positions: &'a [usize],
        magnitudes: &'a [Elem<F>],
        report: DecodeReport,
    ) -> Self {
        Self {
            positions,
            magnitudes,
            report,
        }
    }

    /// Strictly ascending coordinate indices with nonzero correction `e_i != 0`.
    #[inline]
    #[must_use]
    pub const fn positions(&self) -> &'a [usize] {
        self.positions
    }

    /// Nonzero error magnitudes `e_i = received_i - codeword_i` parallel to
    /// [`Self::positions`].
    #[inline]
    #[must_use]
    pub const fn magnitudes(&self) -> &'a [Elem<F>] {
        self.magnitudes
    }

    /// Total number of nonzero coordinate corrections (`self.positions().len()`).
    #[inline]
    #[must_use]
    pub const fn error_count(&self) -> usize {
        self.report.error_count
    }

    /// Number of nonzero corrections outside the erased coordinate set.
    #[inline]
    #[must_use]
    pub const fn unflagged_errors(&self) -> usize {
        self.report.unflagged_errors
    }

    /// Number of supplied erased coordinates `|E|`.
    #[inline]
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.report.erasures
    }

    /// Owned summary counts for batch reporting.
    #[inline]
    #[must_use]
    pub const fn report(&self) -> DecodeReport {
        self.report
    }
}
