//! Code geometry and the frozen syndrome index convention.

use core::marker::PhantomData;

use fgf::FieldBuffer;

/// Code geometry and syndrome convention. Immutable after construction; a
/// decoder is built once from it and sizes its scratch from it.
///
/// The two halves of the index convention are the primitive element
/// `Elem::<F>::GENERATOR` and the offset `b`: the syndromes of a received
/// word
/// `R(x) = Σ_p r_p x^p` (coefficient `r_p` at degree `p`, low degree first)
/// are `S_j = R(α^{b+j})` for `j = 0..n-k`, and a position `p` is in error
/// exactly when the error locator vanishes at `α^{-p}`. A decoder built with
/// one `(b, F)` pair cannot read a word encoded against another; this
/// struct is the only place the convention is stated.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RsParams<F: FieldBuffer> {
    n: usize,
    k: usize,
    b: usize,
    field: PhantomData<F>,
}

impl<F: FieldBuffer> core::fmt::Debug for RsParams<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("RsParams")
            .field("n", &self.n)
            .field("k", &self.k)
            .field("b", &self.b)
            .field("field", &F::NAME)
            .finish()
    }
}

impl<F: FieldBuffer> RsParams<F> {
    /// Validate the geometry and construct the parameters.
    ///
    /// The code is the `n`-length code over `F` whose parity checks are the
    /// `n - k` consecutive powers `α^{b}, …, α^{b+n-k-1}`; the correction
    /// radius is `t = (n - k) / 2` and the error-plus-erasure budget is
    /// `2ν + ρ ≤ n - k`.
    ///
    /// # Panics
    ///
    /// Panics for a zero/oversized dimension, a length beyond the distinct
    /// nonzero positions, an invalid root offset, or overflowing byte geometry.
    #[must_use]
    pub fn new(n: usize, k: usize, b: usize) -> Self {
        let order = F::ORDER - 1;
        assert!(
            (n as u128) <= order,
            "RsParams::new: length {n} exceeds order {order}"
        );
        assert!(
            k > 0 && k <= n,
            "RsParams::new: dimension {k} outside 1..={n}"
        );
        assert!(
            (b as u128) < order,
            "RsParams::new: offset {b} exceeds order {order}"
        );
        n.checked_mul(F::BYTES)
            .expect("RsParams::new: byte geometry overflows");
        Self {
            n,
            k,
            b,
            field: PhantomData,
        }
    }

    /// Block length.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Dimension.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// First consecutive root offset of the syndrome convention.
    #[must_use]
    pub fn b(&self) -> usize {
        self.b
    }

    /// Redundancy `n - k`: the number of parity checks and syndromes, and
    /// the error-plus-erasure budget `d - 1`.
    #[must_use]
    pub fn redundancy(&self) -> usize {
        self.n - self.k
    }

    /// Bounded-distance correction radius `t = (n - k) / 2`.
    #[must_use]
    pub fn correction_radius(&self) -> usize {
        self.redundancy() / 2
    }

    /// Syndrome count, equal to [`Self::redundancy`]: every consecutive root
    /// of the code is evaluated, so the errors-and-erasures boundary
    /// `2ν + ρ = n - k` is reachable even when the redundancy is odd.
    #[must_use]
    pub fn syndrome_count(&self) -> usize {
        self.redundancy()
    }

    /// The `(n, k, b)` triple identifying the geometry a scratch buffer was
    /// sized for.
    #[must_use]
    pub fn geometry(&self) -> (usize, usize, usize) {
        (self.n, self.k, self.b)
    }
}

#[cfg(feature = "coupled")]
mod coupled_params {
    use alloc::vec::Vec;
    use core::marker::PhantomData;

    use fgf::FieldBuffer;

    use crate::error::ConfigError;
    use crate::params::RsParams;

    /// Default maximum number of interleaved rows accepted by [`CoupledLimits`].
    const DEFAULT_MAX_ROWS: usize = 64;
    /// Default workspace byte budget (`64 MiB`).
    const DEFAULT_MAX_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

    /// Caller-configurable resource ceilings for coupled decoding workspaces.
    #[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct CoupledLimits {
        max_rows: usize,
        max_workspace_bytes: usize,
    }

    impl Default for CoupledLimits {
        #[inline]
        fn default() -> Self {
            Self::new()
        }
    }

    impl CoupledLimits {
        /// Create coupled resource limits initialized to crate defaults.
        #[inline]
        #[must_use]
        pub const fn new() -> Self {
            Self {
                max_rows: DEFAULT_MAX_ROWS,
                max_workspace_bytes: DEFAULT_MAX_WORKSPACE_BYTES,
            }
        }

        /// Maximum number of interleaved rows permitted.
        #[inline]
        #[must_use]
        pub const fn max_rows(&self) -> usize {
            self.max_rows
        }

        /// Maximum workspace byte budget permitted.
        #[inline]
        #[must_use]
        pub const fn max_workspace_bytes(&self) -> usize {
            self.max_workspace_bytes
        }

        /// Return a copy of `self` with an updated `max_rows` ceiling.
        #[inline]
        #[must_use]
        pub const fn with_max_rows(mut self, max_rows: usize) -> Self {
            self.max_rows = max_rows;
            self
        }

        /// Return a copy of `self` with an updated `max_workspace_bytes` ceiling.
        #[inline]
        #[must_use]
        pub const fn with_max_workspace_bytes(mut self, max_workspace_bytes: usize) -> Self {
            self.max_workspace_bytes = max_workspace_bytes;
            self
        }

        pub(crate) fn check_rows(&self, rows: usize) -> Result<(), ConfigError> {
            if rows > self.max_rows {
                return Err(ConfigError::AllocationFailed {
                    context: "coupled row count exceeds limit",
                    elements: rows,
                    element_size: core::mem::size_of::<usize>(),
                });
            }
            Ok(())
        }

        pub(crate) fn check_bytes(
            &self,
            context: &'static str,
            bytes: usize,
        ) -> Result<(), ConfigError> {
            if bytes > self.max_workspace_bytes {
                return Err(ConfigError::AllocationFailed {
                    context,
                    elements: bytes,
                    element_size: 1,
                });
            }
            Ok(())
        }
    }

    /// Geometry and frozen syndrome convention for `l` interleaved Reed–Solomon
    /// rows sharing block length `n` and first consecutive root offset `b`,
    /// with per-row dimensions `k_0, …, k_{l-1}`.
    #[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
    #[derive(Clone, PartialEq, Eq)]
    pub struct CoupledParams<F: FieldBuffer> {
        n: usize,
        dimensions: Vec<usize>,
        b: usize,
        field: PhantomData<F>,
    }

    impl<F: FieldBuffer> core::fmt::Debug for CoupledParams<F> {
        fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            formatter
                .debug_struct("CoupledParams")
                .field("n", &self.n)
                .field("dimensions", &self.dimensions)
                .field("b", &self.b)
                .field("field", &F::NAME)
                .finish()
        }
    }

    impl<F: FieldBuffer> CoupledParams<F> {
        /// Validate the shared block length, per-row dimensions, and root offset.
        ///
        /// # Panics
        ///
        /// Panics if `dimensions` is empty, `n` exceeds `|F| - 1`, any `k_r` lies
        /// outside `1..=n`, `b` is not below `|F| - 1`, or the combined byte
        /// geometry overflows `usize`.
        #[track_caller]
        #[must_use]
        pub fn new(n: usize, dimensions: &[usize], b: usize) -> Self {
            assert!(
                !dimensions.is_empty(),
                "CoupledParams::new: dimensions must be non-empty"
            );
            let order = F::ORDER - 1;
            assert!(
                (n as u128) <= order,
                "CoupledParams::new: length {n} exceeds order {order}"
            );
            assert!(
                (b as u128) < order,
                "CoupledParams::new: offset {b} exceeds order {order}"
            );
            for (row, &k) in dimensions.iter().enumerate() {
                assert!(
                    k > 0 && k <= n,
                    "CoupledParams::new: row {row} dimension {k} outside 1..={n}"
                );
            }
            let row_bytes = n
                .checked_mul(F::BYTES)
                .expect("CoupledParams::new: row byte geometry overflows");
            dimensions
                .len()
                .checked_mul(row_bytes)
                .expect("CoupledParams::new: total byte geometry overflows");
            Self {
                n,
                dimensions: dimensions.to_vec(),
                b,
                field: PhantomData,
            }
        }

        /// Shared block length.
        #[must_use]
        pub fn n(&self) -> usize {
            self.n
        }

        /// Number of interleaved rows `l`.
        #[must_use]
        pub fn rows(&self) -> usize {
            self.dimensions.len()
        }

        /// Per-row dimensions `k_0, …, k_{l-1}`.
        #[must_use]
        pub fn dimensions(&self) -> &[usize] {
            &self.dimensions
        }

        /// Dimension `k_row` of one row.
        ///
        /// # Panics
        ///
        /// Panics if `row >= self.rows()`.
        #[must_use]
        pub fn dimension(&self, row: usize) -> usize {
            self.dimensions[row]
        }

        /// First consecutive root offset `b`.
        #[must_use]
        pub fn b(&self) -> usize {
            self.b
        }

        /// Redundancy `n - k_row` of one row.
        ///
        /// # Panics
        ///
        /// Panics if `row >= self.rows()`.
        #[must_use]
        pub fn redundancy(&self, row: usize) -> usize {
            self.n - self.dimensions[row]
        }

        /// Sum of per-row redundancies `Σ_r (n - k_r)`.
        #[must_use]
        pub fn total_redundancy(&self) -> usize {
            self.dimensions.iter().map(|&k| self.n - k).sum()
        }

        /// Minimum redundancy across all rows.
        ///
        /// # Panics
        ///
        /// Panics if the validated non-empty invariant is violated.
        #[must_use]
        pub fn min_redundancy(&self) -> usize {
            self.dimensions
                .iter()
                .map(|&k| self.n - k)
                .min()
                .expect("dimensions is non-empty")
        }

        /// Maximum redundancy across all rows.
        ///
        /// # Panics
        ///
        /// Panics if the validated non-empty invariant is violated.
        #[must_use]
        pub fn max_redundancy(&self) -> usize {
            self.dimensions
                .iter()
                .map(|&k| self.n - k)
                .max()
                .expect("dimensions is non-empty")
        }

        /// Collaborative error-correction radius `⌊Σ_r (n - k_r) / (l + 1)⌋`.
        #[must_use]
        pub fn collaborative_radius(&self) -> usize {
            self.total_redundancy() / (self.dimensions.len() + 1)
        }

        /// Scalar [`RsParams`] view for one row.
        ///
        /// # Panics
        ///
        /// Panics if `row >= self.rows()`.
        #[must_use]
        pub fn row_params(&self, row: usize) -> RsParams<F> {
            RsParams::new(self.n, self.dimensions[row], self.b)
        }

        pub(crate) fn matches_geometry(&self, other: &Self) -> bool {
            self.n == other.n && self.b == other.b && self.dimensions == other.dimensions
        }
    }
}

#[cfg(feature = "coupled")]
pub use coupled_params::{CoupledLimits, CoupledParams};
