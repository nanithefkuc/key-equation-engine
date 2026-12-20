//! Caller-configurable resource limits for [`crate::curve`].

use crate::curve::error::Error;

/// Default maximum code length (`places.len()`).
const DEFAULT_MAX_CODE_LENGTH: usize = 16_384;

/// Default maximum precomputed/workspace byte budget (`64 MiB`).
const DEFAULT_MAX_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum fallback sweep levels tried past the optimal certified level.
const DEFAULT_MAX_SWEEP_LEVELS: usize = 256;

/// Resource ceilings bounding [`crate::curve::Decoder`] precomputation,
/// [`crate::curve::Workspace`] allocation, and bounded fallback sweeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Limits {
    max_code_length: usize,
    max_workspace_bytes: usize,
    max_sweep_levels: usize,
    funcfield: funcfield::params::Limits,
}

impl Default for Limits {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Limits {
    /// Create resource limits initialized to crate defaults
    /// (`max_code_length = 16_384`, `max_workspace_bytes = 64 MiB`,
    /// `max_sweep_levels = 256`, and `funcfield::params::Limits::default()`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_code_length: DEFAULT_MAX_CODE_LENGTH,
            max_workspace_bytes: DEFAULT_MAX_WORKSPACE_BYTES,
            max_sweep_levels: DEFAULT_MAX_SWEEP_LEVELS,
            funcfield: funcfield::params::Limits::new(),
        }
    }

    /// Maximum permitted code length `n = places.len()`.
    #[inline]
    #[must_use]
    pub const fn max_code_length(&self) -> usize {
        self.max_code_length
    }

    /// Maximum permitted memory footprint in bytes for precomputed tables or a
    /// decode workspace.
    #[inline]
    #[must_use]
    pub const fn max_workspace_bytes(&self) -> usize {
        self.max_workspace_bytes
    }

    /// Maximum number of additional prepared levels explored in the bounded
    /// deterministic fallback sweep when the optimal certified level misses.
    #[inline]
    #[must_use]
    pub const fn max_sweep_levels(&self) -> usize {
        self.max_sweep_levels
    }

    /// Upstream `funcfield` limits forwarded to Riemann–Roch and evaluation
    /// construction.
    #[inline]
    #[must_use]
    pub const fn funcfield(&self) -> funcfield::params::Limits {
        self.funcfield
    }

    /// Return a copy of `self` with an updated `max_code_length` ceiling.
    #[inline]
    #[must_use]
    pub const fn with_max_code_length(mut self, max_code_length: usize) -> Self {
        self.max_code_length = max_code_length;
        self
    }

    /// Return a copy of `self` with an updated `max_workspace_bytes` ceiling.
    #[inline]
    #[must_use]
    pub const fn with_max_workspace_bytes(mut self, max_workspace_bytes: usize) -> Self {
        self.max_workspace_bytes = max_workspace_bytes;
        self
    }

    /// Return a copy of `self` with an updated `max_sweep_levels` ceiling.
    #[inline]
    #[must_use]
    pub const fn with_max_sweep_levels(mut self, max_sweep_levels: usize) -> Self {
        self.max_sweep_levels = max_sweep_levels;
        self
    }

    /// Return a copy of `self` with updated `funcfield` resource limits.
    #[inline]
    #[must_use]
    pub const fn with_funcfield(mut self, funcfield: funcfield::params::Limits) -> Self {
        self.funcfield = funcfield;
        self
    }

    /// Verify `required <= self.max_code_length`.
    #[inline]
    pub(crate) const fn check_code_length(&self, required: usize) -> Result<(), Error> {
        if required > self.max_code_length {
            return Err(Error::ResourceLimit {
                resource: "curve code length",
                required,
                limit: self.max_code_length,
            });
        }
        Ok(())
    }

    /// Verify `required <= self.max_workspace_bytes`.
    #[inline]
    pub(crate) const fn check_workspace_bytes(
        &self,
        resource: &'static str,
        required: usize,
    ) -> Result<(), Error> {
        if required > self.max_workspace_bytes {
            return Err(Error::ResourceLimit {
                resource,
                required,
                limit: self.max_workspace_bytes,
            });
        }
        Ok(())
    }
}
