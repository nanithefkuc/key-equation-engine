//! Error types and fallible arithmetic/reservation helpers for [`crate::curve`].

use alloc::vec::Vec;
use core::fmt;
use core::mem::size_of;

use fgf::FieldBuffer;
use gfm::dense::Matrix;

use crate::curve::params::Limits;

/// Recoverable errors returned by [`crate::curve`] construction and decoding.
///
/// Caller misuse of slice lengths, erasure indices, duplicate erasures, or
/// mismatched workspaces panics at the API boundary before mutating caller
/// outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A size, degree, or index calculation overflowed machine integer bounds.
    GeometryOverflow {
        /// Name of the overflowing resource or quantity.
        resource: &'static str,
    },
    /// A fallible memory reservation failed.
    ReserveFailed {
        /// Requested reservation size in bytes.
        bytes: usize,
    },
    /// A configured ceiling in [`Limits`] was exceeded.
    ResourceLimit {
        /// Name of the bounded resource.
        resource: &'static str,
        /// Amount required by the operation.
        required: usize,
        /// Configured ceiling.
        limit: usize,
    },
    /// The supplied function field, places, divisor, or locator divisors do not
    /// form a valid algebraic-geometry code geometry.
    InvalidCurveGeometry {
        /// Concise reason explaining why the geometry was rejected.
        reason: &'static str,
    },
    /// More erased coordinates were supplied than the code can guarantee to
    /// recover (`count > designed_distance() - 1`).
    TooManyErasures {
        /// Number of supplied erased coordinates.
        count: usize,
        /// Maximum permitted erasure count (`designed_distance() - 1`).
        max_erasures: usize,
    },
    /// No verified bounded-distance correction satisfying
    /// `2 * unflagged_errors + erasures < designed_distance` and all parity
    /// checks could be recovered.
    DecodingFailed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GeometryOverflow { resource } => {
                write!(f, "geometry overflow while sizing {resource}")
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes")
            }
            Self::ResourceLimit {
                resource,
                required,
                limit,
            } => write!(
                f,
                "resource limit exceeded for {resource}: required {required}, limit {limit}"
            ),
            Self::InvalidCurveGeometry { reason } => {
                write!(f, "invalid curve code geometry: {reason}")
            }
            Self::TooManyErasures {
                count,
                max_erasures,
            } => write!(
                f,
                "too many erasures: supplied {count}, maximum is {max_erasures}"
            ),
            Self::DecodingFailed => {
                f.write_str("no verified bounded-distance curve correction found")
            }
        }
    }
}

impl core::error::Error for Error {}

/// Map an upstream `funcfield::Error` into [`Error`] without leaking upstream
/// error payloads across the public boundary.
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_funcfield_error(err: funcfield::error::Error) -> Error {
    match err {
        funcfield::error::Error::GeometryOverflow { resource } => {
            Error::GeometryOverflow { resource }
        }
        funcfield::error::Error::ReserveFailed { bytes } => Error::ReserveFailed { bytes },
        funcfield::error::Error::ResourceLimit {
            resource,
            required,
            limit,
        } => Error::ResourceLimit {
            resource,
            required,
            limit,
        },
        _ => Error::InvalidCurveGeometry {
            reason: "function-field construction or evaluation failed",
        },
    }
}

/// Checked `usize` multiplication reporting [`Error::GeometryOverflow`].
#[inline]
pub(crate) fn checked_mul(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked `usize` addition reporting [`Error::GeometryOverflow`].
#[inline]
pub(crate) fn checked_add(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::GeometryOverflow { resource })
}

/// Byte footprint of a `Vec<T>` with `len` elements.
#[inline]
pub(crate) fn vec_bytes<T>(len: usize, resource: &'static str) -> Result<usize, Error> {
    checked_mul(len, size_of::<T>(), resource)
}

/// Charge `bytes` against a running memory `budget`, enforcing
/// `limits.max_workspace_bytes()`.
#[inline]
pub(crate) fn charge_bytes(
    budget: &mut usize,
    bytes: usize,
    resource: &'static str,
    limits: Limits,
) -> Result<(), Error> {
    let total = checked_add(*budget, bytes, resource)?;
    limits.check_workspace_bytes(resource, total)?;
    *budget = total;
    Ok(())
}

/// Allocate an empty `Vec<T>` with exact fallible reservation for `capacity`.
pub(crate) fn try_reserve_vec<T>(capacity: usize, resource: &'static str) -> Result<Vec<T>, Error> {
    let bytes = vec_bytes::<T>(capacity, resource)?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(capacity)
        .map_err(|_| Error::ReserveFailed { bytes })?;
    Ok(vec)
}

/// Estimate the byte size of a `gfm::dense::Matrix<F>` of shape `rows x cols`.
pub(crate) fn estimate_matrix_bytes<F: FieldBuffer>(
    rows: usize,
    cols: usize,
    resource: &'static str,
) -> Result<usize, Error> {
    let row_bytes = checked_mul(cols, F::BYTES, resource)?;
    let aligned = row_bytes
        .checked_add(31)
        .map(|x| x & !31usize)
        .ok_or(Error::GeometryOverflow { resource })?;
    let stride = aligned.max(32);
    let data = checked_mul(rows, stride, resource)?;
    let meta = vec_bytes::<usize>(rows, resource)?;
    checked_add(data, meta, resource)
}

/// Allocate a zeroed `Matrix<F>`, mapping capacity overflow to [`Error::GeometryOverflow`].
#[inline]
pub(crate) fn zeros_matrix<F: FieldBuffer>(
    rows: usize,
    cols: usize,
    resource: &'static str,
) -> Result<Matrix<F>, Error> {
    Matrix::zeros(rows, cols).map_err(|_| Error::GeometryOverflow { resource })
}

/// Checked conversion `usize -> i64`.
#[inline]
pub(crate) fn usize_to_i64(value: usize, resource: &'static str) -> Result<i64, Error> {
    i64::try_from(value).map_err(|_| Error::GeometryOverflow { resource })
}

/// Checked conversion `i64 -> usize`.
#[inline]
pub(crate) fn i64_to_usize(value: i64, resource: &'static str) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| Error::GeometryOverflow { resource })
}

/// Checked `i64` addition.
#[inline]
pub(crate) fn checked_add_i64(a: i64, b: i64, resource: &'static str) -> Result<i64, Error> {
    a.checked_add(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked `i64` subtraction.
#[inline]
pub(crate) fn checked_sub_i64(a: i64, b: i64, resource: &'static str) -> Result<i64, Error> {
    a.checked_sub(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked `i64` negation.
#[inline]
pub(crate) fn checked_neg_i64(a: i64, resource: &'static str) -> Result<i64, Error> {
    a.checked_neg().ok_or(Error::GeometryOverflow { resource })
}

#[cfg(test)]
mod tests {
    use fgf::FiniteField;
    use fgf::binary::{AES, Polynomial as BinaryPoly};

    use super::*;

    type F8 = FiniteField<2, 8, BinaryPoly<AES>>;

    #[test]
    fn map_funcfield_error_covers_all_categories() {
        assert_eq!(
            map_funcfield_error(funcfield::error::Error::GeometryOverflow { resource: "r" }),
            Error::GeometryOverflow { resource: "r" }
        );
        assert_eq!(
            map_funcfield_error(funcfield::error::Error::ReserveFailed { bytes: 42 }),
            Error::ReserveFailed { bytes: 42 }
        );
        assert_eq!(
            map_funcfield_error(funcfield::error::Error::ResourceLimit {
                resource: "lim",
                required: 9,
                limit: 4,
            }),
            Error::ResourceLimit {
                resource: "lim",
                required: 9,
                limit: 4,
            }
        );
        assert!(matches!(
            map_funcfield_error(funcfield::error::Error::DivisionByZero),
            Error::InvalidCurveGeometry { .. }
        ));
    }

    #[test]
    fn checked_helpers_report_overflow_and_limits() {
        assert_eq!(
            checked_mul(usize::MAX, 2, "mul"),
            Err(Error::GeometryOverflow { resource: "mul" })
        );
        assert_eq!(
            checked_add(usize::MAX, 1, "add"),
            Err(Error::GeometryOverflow { resource: "add" })
        );
        assert_eq!(
            estimate_matrix_bytes::<F8>(1, usize::MAX, "mat"),
            Err(Error::GeometryOverflow { resource: "mat" })
        );
        assert!(zeros_matrix::<F8>(usize::MAX, 2, "zm").is_err());
        assert!(usize_to_i64(usize::MAX, "u2i").is_err());
        assert!(i64_to_usize(-1, "i2u").is_err());
        assert!(checked_add_i64(i64::MAX, 1, "ai").is_err());
        assert!(checked_sub_i64(i64::MIN, 1, "si").is_err());
        assert!(checked_neg_i64(i64::MIN, "ni").is_err());
        assert!(try_reserve_vec::<u8>(usize::MAX, "rv").is_err());
    }
}
