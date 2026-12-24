//! Recoverable resource and decoding outcomes. Caller geometry violations
//! panic at the operation boundary; they are not decoding failures.
use core::fmt;

/// Storage preparation could not reserve a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// A scratch buffer could not be reserved.
    AllocationFailed {
        /// Buffer name.
        context: &'static str,
        /// Requested element count.
        elements: usize,
        /// Element width in bytes.
        element_size: usize,
    },
}
impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllocationFailed {
                context,
                elements,
                element_size,
            } => write!(
                f,
                "could not reserve {elements} {element_size}-byte elements for {context}"
            ),
        }
    }
}
impl core::error::Error for ConfigError {}

/// Valid-shaped data could not be decoded, or a resource reservation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// Located errors exceed the declared correction budget.
    TooManyErrors {
        /// Located error count.
        errors: usize,
        /// Known erasure count.
        erasures: usize,
        /// Error-plus-erasure budget n-k.
        limit: usize,
    },
    /// The equation, roots or corrected-word checks disagree.
    Inconsistent,
    /// The locator does not split into the expected number of position roots.
    DegreeMismatch {
        /// Locator degree.
        expected: usize,
        /// Position-root count.
        got: usize,
    },
    /// Too few non-erased observations remain.
    TooManyErasures {
        /// Supplied erasure count.
        count: usize,
        /// Maximum recoverable erasure count.
        limit: usize,
    },
    /// Coupled decoding found a tied or rank-deficient solution that is not unique.
    Ambiguous,
    /// An upstream polynomial buffer could not be reserved.
    AllocationFailed {
        /// Operation name.
        context: &'static str,
    },
}
impl From<poly_ring::AllocationError> for DecodeError {
    fn from(error: poly_ring::AllocationError) -> Self {
        Self::AllocationFailed {
            context: error.context,
        }
    }
}
impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyErrors {
                errors,
                erasures,
                limit,
            } => write!(
                f,
                "{errors} errors and {erasures} erasures exceed budget {limit}"
            ),
            Self::Inconsistent => f.write_str("no consistent bounded-distance correction"),
            Self::DegreeMismatch { expected, got } => {
                write!(f, "locator degree {expected} but {got} position roots")
            }
            Self::TooManyErasures { count, limit } => {
                write!(f, "{count} erasures exceed budget {limit}")
            }
            Self::Ambiguous => f.write_str("ambiguous coupled decoding solution"),
            Self::AllocationFailed { context } => {
                write!(f, "could not reserve a buffer for {context}")
            }
        }
    }
}
impl core::error::Error for DecodeError {}

/// Evaluation-domain reconstruction failed on valid-shaped data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReconstructionError {
    /// No admissible numerator/denominator pair was found within the bounds.
    Undecodable,
    /// Shifted weak Popov reduction found a tie, so no unique solution is certified.
    Ambiguous,
    /// An upstream polynomial reservation failed.
    AllocationFailed {
        /// Operation name.
        context: &'static str,
    },
}
impl From<poly_ring::AllocationError> for ReconstructionError {
    fn from(error: poly_ring::AllocationError) -> Self {
        Self::AllocationFailed {
            context: error.context,
        }
    }
}
impl fmt::Display for ReconstructionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undecodable => {
                f.write_str("data admits no ratio within the reconstruction bounds")
            }
            Self::Ambiguous => f.write_str("simultaneous reconstruction solution is not unique"),
            Self::AllocationFailed { context } => {
                write!(
                    f,
                    "reconstruction: could not reserve a buffer for {context}"
                )
            }
        }
    }
}
impl core::error::Error for ReconstructionError {}
