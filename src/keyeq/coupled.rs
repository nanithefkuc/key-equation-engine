//! Multi-sequence coupled key-equation solvers: exact Beckermann–Labahn /
//! multi-sequence Berlekamp–Massey synthesis and `polymat`-backed simultaneous
//! Padé reduction.
//!
//! Given `l` syndrome sequences `S^{(0)}, …, S^{(l-1)}` of lengths
//! `N_0, …, N_{l-1}` (possibly unequal under heterogeneous dimensions), both
//! solvers compute a shifted weak Popov basis of the module
//! `{(Λ, Ω^{(0)}, …, Ω^{(l-1)}) : Λ·S^{(r)} ≡ Ω^{(r)} (mod x^{N_r})}`
//! under zero shifts with greater-column tie-breaking, then extract the unique
//! row with leading position `0`. The result satisfies `Λ(0) = 1`,
//! `Ω^{(r)} ≡ Λ·S^{(r)} (mod x^{N_r})`, `deg Ω^{(r)} < deg Λ`, and
//! `deg Λ ≤ ⌊Σ_r N_r / (l + 1)⌋`.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem as _, ops};
use poly_ring::poly::Polynomial;
use polymat::{MatrixError, PolynomialMatrix, ReductionWorkspace};

use crate::cost::BM_EUCLIDEAN_CROSSOVER;
use crate::decoder::{reserve_list, reserved_polynomial};
use crate::error::{ConfigError, DecodeError};

/// Summary counts for a coupled key-equation solve.
#[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoupledReport {
    rows: usize,
    locator_degree: usize,
    total_syndromes: usize,
    radius_budget: usize,
}

impl CoupledReport {
    #[inline]
    pub(crate) const fn new(
        rows: usize,
        locator_degree: usize,
        total_syndromes: usize,
        radius_budget: usize,
    ) -> Self {
        Self {
            rows,
            locator_degree,
            total_syndromes,
            radius_budget,
        }
    }

    /// Number of syndrome rows solved jointly.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Degree of the synthesized common error locator `Λ`.
    #[inline]
    #[must_use]
    pub const fn locator_degree(&self) -> usize {
        self.locator_degree
    }

    /// Total number of syndrome entries `Σ_r N_r` across all rows.
    #[inline]
    #[must_use]
    pub const fn total_syndromes(&self) -> usize {
        self.total_syndromes
    }

    /// Collaborative degree budget `⌊Σ_r N_r / (l + 1)⌋`.
    #[inline]
    #[must_use]
    pub const fn radius_budget(&self) -> usize {
        self.radius_budget
    }
}

/// Solved coupled key equation: one common locator `Λ` (`Λ(0) = 1`) and `l`
/// row evaluators `Ω^{(0..l)}`.
#[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
#[derive(Debug)]
pub struct CoupledKeyEquation<F: FieldBuffer> {
    pub(crate) locator: Polynomial<F>,
    pub(crate) evaluators: Vec<Polynomial<F>>,
    pub(crate) report: CoupledReport,
}

impl<F: FieldBuffer> CoupledKeyEquation<F> {
    /// Pre-allocate buffers for `rows` sequences up to length `max_syndromes`.
    ///
    /// # Panics
    ///
    /// Panics if `rows == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::AllocationFailed`] when a buffer cannot be
    /// reserved.
    pub fn with_capacity(rows: usize, max_syndromes: usize) -> Result<Self, ConfigError> {
        assert!(
            rows > 0,
            "CoupledKeyEquation::with_capacity: rows must be at least 1"
        );
        let locator = reserved_polynomial::<F>(max_syndromes + 1, "coupled keyeq locator")?;
        let mut evaluators = reserve_list(rows, "coupled keyeq evaluator list")?;
        for _ in 0..rows {
            evaluators.push(reserved_polynomial::<F>(
                max_syndromes,
                "coupled keyeq evaluator",
            )?);
        }
        Ok(Self {
            locator,
            evaluators,
            report: CoupledReport::new(rows, 0, 0, 0),
        })
    }

    /// Common error locator `Λ`, normalized to `Λ(0) = 1`.
    #[must_use]
    pub fn locator(&self) -> &Polynomial<F> {
        &self.locator
    }

    /// Row evaluators `Ω^{(0)}, …, Ω^{(l-1)}`.
    #[must_use]
    pub fn evaluators(&self) -> &[Polynomial<F>] {
        &self.evaluators
    }

    /// Evaluator `Ω^{(row)}` for one row.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.row_count()`.
    #[must_use]
    pub fn evaluator(&self, row: usize) -> &Polynomial<F> {
        &self.evaluators[row]
    }

    /// Number of rows stored in this result.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.evaluators.len()
    }

    /// Degree of the common locator `Λ`.
    #[must_use]
    pub fn locator_degree(&self) -> usize {
        self.locator.coefficient_count().saturating_sub(1)
    }

    /// Summary counts from the last successful solve.
    #[must_use]
    pub fn report(&self) -> CoupledReport {
        self.report
    }
}

/// Caller-owned reusable workspace for coupled key-equation solvers.
///
/// Pre-sizes buffers for [`MultiSequenceBm`] and the `polymat` matrix and
/// reduction slab for [`SimultaneousPade`], so warmed solves allocate no heap
/// memory.
#[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
#[derive(Debug)]
pub struct CoupledKeyEqScratch<F: FieldBuffer> {
    rows: usize,
    max_syndromes: usize,
    bm_c: Vec<Vec<u8>>,
    bm_c_lens: Vec<usize>,
    bm_r: Vec<u8>,
    bm_sdeg: Vec<usize>,
    bm_lp: Vec<usize>,
    bm_deltas: Vec<Elem<F>>,
    bm_series: Polynomial<F>,
    pade_matrix: PolynomialMatrix<F>,
    pade_workspace: ReductionWorkspace<F>,
    pade_shifts: Vec<usize>,
    pade_x_pow: Polynomial<F>,
    pade_one: Polynomial<F>,
}

impl<F: FieldBuffer> CoupledKeyEqScratch<F> {
    /// Pre-allocate scratch for `rows` syndrome sequences of length up to
    /// `max_syndromes`.
    ///
    /// # Panics
    ///
    /// Panics if `rows == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::AllocationFailed`] when a buffer cannot be
    /// reserved or byte geometry overflows `usize`.
    pub fn with_capacity(rows: usize, max_syndromes: usize) -> Result<Self, ConfigError> {
        assert!(
            rows > 0,
            "CoupledKeyEqScratch::with_capacity: rows must be at least 1"
        );
        let dim = rows.checked_add(1).ok_or(ConfigError::AllocationFailed {
            context: "coupled keyeq dimension overflow",
            elements: rows,
            element_size: core::mem::size_of::<usize>(),
        })?;
        let slots = max_syndromes
            .checked_add(1)
            .ok_or(ConfigError::AllocationFailed {
                context: "coupled keyeq capacity overflow",
                elements: max_syndromes,
                element_size: F::BYTES,
            })?;
        let c_bytes = slots
            .checked_mul(F::BYTES)
            .ok_or(ConfigError::AllocationFailed {
                context: "coupled bm locator register geometry",
                elements: slots,
                element_size: F::BYTES,
            })?;
        let r_bytes = dim
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(max_syndromes))
            .and_then(|v| v.checked_mul(F::BYTES))
            .ok_or(ConfigError::AllocationFailed {
                context: "coupled bm residual slab geometry",
                elements: max_syndromes,
                element_size: F::BYTES,
            })?;

        let mut bm_c = reserve_list(dim, "coupled bm locator register list")?;
        for _ in 0..dim {
            bm_c.push(reserve_vec(c_bytes, 0_u8, "coupled bm locator register")?);
        }

        let bm_c_lens = reserve_vec(dim, 0, "coupled bm locator lengths")?;
        let bm_sdeg = reserve_vec(dim, 0, "coupled bm shifted degrees")?;
        let bm_lp = reserve_vec(dim, 0, "coupled bm leading positions")?;
        let bm_deltas = reserve_vec(dim, Elem::<F>::ZERO, "coupled bm discrepancies")?;
        let bm_r = reserve_vec(r_bytes, 0_u8, "coupled bm residual slab")?;

        let pade_matrix =
            PolynomialMatrix::zeros(dim, dim).map_err(|_| ConfigError::AllocationFailed {
                context: "coupled pade matrix",
                elements: dim.saturating_mul(dim),
                element_size: core::mem::size_of::<Polynomial<F>>(),
            })?;
        let pade_shifts = reserve_vec(dim, 0, "coupled pade shifts")?;
        let pade_one = Polynomial::one().map_err(|_| ConfigError::AllocationFailed {
            context: "coupled pade unit polynomial",
            elements: 1,
            element_size: F::BYTES,
        })?;

        Ok(Self {
            rows,
            max_syndromes,
            bm_c,
            bm_c_lens,
            bm_r,
            bm_sdeg,
            bm_lp,
            bm_deltas,
            bm_series: reserved_polynomial(max_syndromes, "coupled bm series")?,
            pade_matrix,
            pade_workspace: ReductionWorkspace::with_initial_width(slots + 1),
            pade_shifts,
            pade_x_pow: reserved_polynomial(slots, "coupled pade modulus power")?,
            pade_one,
        })
    }
}

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// Sealed trait for multi-sequence coupled key-equation solvers.
///
/// Backends: [`MultiSequenceBm`], [`SimultaneousPade`], and
/// [`CoupledAdaptive`].
#[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
pub trait CoupledKeyEquationSolver<F: FieldBuffer>: sealed::Sealed {
    /// Solve for the common locator `Λ` (`Λ(0) = 1`) and row evaluators
    /// `Ω^{(r)} ≡ Λ·S^{(r)} (mod x^{N_r})`.
    ///
    /// # Panics
    ///
    /// Panics if `sequences` is empty or exceeds the capacity of `scratch` or
    /// `out`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::TooManyErrors`] when the locator degree exceeds
    /// `⌊Σ_r N_r / (l + 1)⌋`, [`DecodeError::Ambiguous`] when shifted weak
    /// Popov reduction proves a competing admissible solution at or below the
    /// locator degree, [`DecodeError::Inconsistent`] when normalization or
    /// degree bounds fail, and [`DecodeError::AllocationFailed`] when an
    /// upstream buffer cannot be reserved.
    fn solve(
        &self,
        sequences: &[&[Elem<F>]],
        out: &mut CoupledKeyEquation<F>,
        scratch: &mut CoupledKeyEqScratch<F>,
    ) -> Result<CoupledReport, DecodeError>;
}

/// Exact multi-sequence shift-register / order-basis synthesis
/// (Beckermann–Labahn / multi-row Berlekamp–Massey), supporting arbitrary
/// unequal syndrome lengths `N_0, …, N_{l-1}` with zero steady-state heap
/// allocations and zero polynomial divisions.
#[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultiSequenceBm;

impl sealed::Sealed for MultiSequenceBm {}

impl<F: FieldBuffer> CoupledKeyEquationSolver<F> for MultiSequenceBm {
    fn solve(
        &self,
        sequences: &[&[Elem<F>]],
        out: &mut CoupledKeyEquation<F>,
        scratch: &mut CoupledKeyEqScratch<F>,
    ) -> Result<CoupledReport, DecodeError> {
        let (rows, max_len, total_len, budget) = check_coupled_inputs(sequences, out, scratch);
        if total_len == 0 || sequences.iter().all(|seq| seq.iter().all(|v| v.is_zero())) {
            return set_zero_solution(rows, total_len, budget, out, &scratch.pade_one);
        }

        let dim = rows + 1;
        let width = F::BYTES;
        let row_stride = rows * max_len * width;
        let col_stride = max_len * width;
        bm_init_basis(scratch, sequences, dim, row_stride, col_stride);

        for n in 0..max_len {
            for (s, &seq) in sequences.iter().enumerate() {
                if n < seq.len() {
                    bm_eliminate_step(scratch, sequences, dim, n, s, row_stride, col_stride);
                }
            }
        }

        let mut lead_row = None;
        let mut min_other: Option<usize> = None;
        for i in 0..dim {
            let lp = scratch.bm_lp[i];
            if lp == 0 {
                lead_row = Some(i);
            } else if !sequences[lp - 1].is_empty() {
                let sd = scratch.bm_sdeg[i];
                min_other = Some(min_other.map_or(sd, |cur| cur.min(sd)));
            }
        }
        let Some(lead) = lead_row else {
            return Err(DecodeError::Inconsistent);
        };
        let sdeg0 = scratch.bm_sdeg[lead];
        let mut locator_len = scratch.bm_c_lens[lead];
        if locator_len == 0 {
            return Err(DecodeError::Inconsistent);
        }
        locator_len =
            trim_trailing_zeros::<F>(&scratch.bm_c[lead][..locator_len * width], locator_len);
        let locator_degree = locator_len - 1;
        if locator_degree > budget {
            return Err(DecodeError::TooManyErrors {
                errors: locator_degree,
                erasures: 0,
                limit: budget,
            });
        }
        if min_other.is_some_and(|other| other < sdeg0) {
            return Err(DecodeError::Ambiguous);
        }

        let loc_bytes = &mut scratch.bm_c[lead][..locator_len * width];
        ops::canonicalize_assign::<F>(loc_bytes);
        let constant = F::decode(&loc_bytes[..width]);
        if constant.is_zero() {
            return Err(DecodeError::Inconsistent);
        }
        let scale = constant.inv();
        out.locator.assign_packed(loc_bytes)?;
        out.locator.scale_assign(scale);

        for (row, &seq) in sequences.iter().enumerate() {
            if seq.is_empty() {
                out.evaluators[row].set_zero();
            } else {
                scratch.bm_series.assign_coefficients(seq)?;
                out.locator.multiply_truncated_into(
                    &scratch.bm_series,
                    seq.len(),
                    &mut out.evaluators[row],
                )?;
            }
        }
        let report = validate_coupled(out, rows, total_len, budget)?;
        out.report = report;
        Ok(report)
    }
}

/// Initialize basis `I_{l+1}`: row `0` holds `c = 1` and `R[0][s] = S^(s)`;
/// row `r + 1` holds `c = 0` and `R[r+1][r] = -1` (representing `w_r = 1`).
fn bm_init_basis<F: FieldBuffer>(
    scratch: &mut CoupledKeyEqScratch<F>,
    sequences: &[&[Elem<F>]],
    dim: usize,
    row_stride: usize,
    col_stride: usize,
) {
    let width = F::BYTES;
    let neg_one = Elem::<F>::ONE.neg();
    scratch.bm_r[..dim * row_stride].fill(0);
    for i in 0..dim {
        scratch.bm_sdeg[i] = 0;
        scratch.bm_lp[i] = i;
        if i == 0 {
            scratch.bm_c[0][..width].copy_from_slice(scratch.pade_one.as_packed());
            scratch.bm_c_lens[0] = 1;
        } else {
            scratch.bm_c_lens[i] = 0;
            let r = i - 1;
            if !sequences[r].is_empty() {
                let off = i * row_stride + r * col_stride;
                F::encode(&mut scratch.bm_r[off..off + width], neg_one);
            }
        }
    }
    for (s, &seq) in sequences.iter().enumerate() {
        let base = s * col_stride;
        for (j, &val) in seq.iter().enumerate() {
            let off = base + j * width;
            F::encode(&mut scratch.bm_r[off..off + width], val);
        }
    }
}

fn bm_eliminate_step<F: FieldBuffer>(
    scratch: &mut CoupledKeyEqScratch<F>,
    sequences: &[&[Elem<F>]],
    dim: usize,
    n: usize,
    s: usize,
    row_stride: usize,
    col_stride: usize,
) {
    let width = F::BYTES;
    let mut pivot: Option<usize> = None;
    for i in 0..dim {
        let off = i * row_stride + s * col_stride + n * width;
        let delta = F::decode(&scratch.bm_r[off..off + width]);
        scratch.bm_deltas[i] = delta;
        if !delta.is_zero()
            && pivot.is_none_or(|p| {
                (scratch.bm_sdeg[i], scratch.bm_lp[i]) < (scratch.bm_sdeg[p], scratch.bm_lp[p])
            })
        {
            pivot = Some(i);
        }
    }
    let Some(p) = pivot else {
        return;
    };
    let dp_inv = scratch.bm_deltas[p].inv();
    let p_c_len = scratch.bm_c_lens[p];

    for i in 0..dim {
        if i == p || scratch.bm_deltas[i].is_zero() {
            continue;
        }
        let factor = scratch.bm_deltas[i].mul(dp_inv).neg();
        if p_c_len > 0 {
            let cur_len = scratch.bm_c_lens[i];
            if p_c_len > cur_len {
                scratch.bm_c[i][cur_len * width..p_c_len * width].fill(0);
                scratch.bm_c_lens[i] = p_c_len;
            }
            let (dst_c, src_c) = two_slice_mut(&mut scratch.bm_c, i, p);
            apply_mul_add::<F>(
                &mut dst_c[..p_c_len * width],
                factor,
                &src_c[..p_c_len * width],
                p_c_len,
            );
        }
        for (t, &t_seq) in sequences.iter().enumerate() {
            if n >= t_seq.len() {
                continue;
            }
            let start = n * width;
            let len = t_seq.len() - n;
            let byte_len = len * width;
            let dst_off = i * row_stride + t * col_stride + start;
            let src_off = p * row_stride + t * col_stride + start;
            let (dst_r, src_r) =
                disjoint_subslice_mut(&mut scratch.bm_r, dst_off, src_off, byte_len);
            apply_mul_add::<F>(dst_r, factor, src_r, len);
        }
    }

    // Multiply pivot row by x (shifts c by 1 lane and R[p][t][n..N_t] right by 1).
    if p_c_len > 0 {
        let c_buf = &mut scratch.bm_c[p];
        c_buf.copy_within(0..p_c_len * width, width);
        c_buf[..width].fill(0);
        scratch.bm_c_lens[p] = p_c_len + 1;
    }
    for (t, &t_seq) in sequences.iter().enumerate() {
        if n + 1 < t_seq.len() {
            let base = p * row_stride + t * col_stride;
            let src_start = base + n * width;
            let src_end = base + (t_seq.len() - 1) * width;
            scratch
                .bm_r
                .copy_within(src_start..src_end, src_start + width);
            scratch.bm_r[src_start..src_start + width].fill(0);
        } else if n < t_seq.len() {
            let off = p * row_stride + t * col_stride + n * width;
            scratch.bm_r[off..off + width].fill(0);
        }
    }
    scratch.bm_sdeg[p] += 1;
}

/// Simultaneous Padé key-equation solver via `polymat`'s shifted weak Popov
/// reduction with the uniqueness certificate `sdeg(v^(0)) <= min_{j != 0} sdeg(v^(j))`.
#[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimultaneousPade;

impl sealed::Sealed for SimultaneousPade {}

impl<F: FieldBuffer> CoupledKeyEquationSolver<F> for SimultaneousPade {
    fn solve(
        &self,
        sequences: &[&[Elem<F>]],
        out: &mut CoupledKeyEquation<F>,
        scratch: &mut CoupledKeyEqScratch<F>,
    ) -> Result<CoupledReport, DecodeError> {
        let (rows, _max_len, total_len, budget) = check_coupled_inputs(sequences, out, scratch);
        if total_len == 0 || sequences.iter().all(|seq| seq.iter().all(|v| v.is_zero())) {
            return set_zero_solution(rows, total_len, budget, out, &scratch.pade_one);
        }

        let dim = rows + 1;
        scratch.pade_matrix.clear_entries();
        scratch
            .pade_matrix
            .assign_entry(0, 0, &scratch.pade_one)
            .map_err(|err| matrix_err_to_decode(&err))?;
        for (row, &seq) in sequences.iter().enumerate() {
            if !seq.is_empty() {
                scratch.bm_series.assign_coefficients(seq)?;
                scratch
                    .pade_matrix
                    .assign_entry(0, row + 1, &scratch.bm_series)
                    .map_err(|err| matrix_err_to_decode(&err))?;
            }
            scratch.pade_x_pow.set_zero();
            scratch
                .pade_x_pow
                .set_coefficient(seq.len(), Elem::<F>::ONE)?;
            scratch
                .pade_matrix
                .assign_entry(row + 1, row + 1, &scratch.pade_x_pow)
                .map_err(|err| matrix_err_to_decode(&err))?;
        }

        scratch.pade_shifts.fill(0);
        scratch
            .pade_matrix
            .reduce_weak_popov_scratch(&scratch.pade_shifts[..dim], &mut scratch.pade_workspace)
            .map_err(|err| matrix_err_to_decode(&err))?;

        let (lead_row, sdeg0, min_other) = find_unique_col0_row_filtered(
            &scratch.pade_matrix,
            &scratch.pade_shifts[..dim],
            |col| col > 0 && sequences[col - 1].is_empty(),
        )
        .ok_or(DecodeError::Inconsistent)?;
        let locator = scratch
            .pade_matrix
            .entry(lead_row, 0)
            .ok_or(DecodeError::Inconsistent)?;
        let Some(locator_degree) = locator.degree() else {
            return Err(DecodeError::Inconsistent);
        };
        if locator_degree > budget {
            return Err(DecodeError::TooManyErrors {
                errors: locator_degree,
                erasures: 0,
                limit: budget,
            });
        }
        // Under polymat's tie-breaking (ties go to the greater column),
        // `LP(v^(0)) = 0` already guarantees strict `deg(Omega_r) < deg(Lambda)`.
        // A strictly smaller `sdeg(v^(j))` for `j != 0` admits a second
        // distinct solution of degree `<= deg(Lambda)`.
        if min_other.is_some_and(|other| other < sdeg0) {
            return Err(DecodeError::Ambiguous);
        }
        let constant = locator.coefficient(0);
        if constant.is_zero() {
            return Err(DecodeError::Inconsistent);
        }
        let scale = constant.inv();

        out.locator.assign_packed(locator.as_packed())?;
        out.locator.scale_assign(scale);
        for (row, eval) in out.evaluators.iter_mut().enumerate().take(rows) {
            let entry = scratch
                .pade_matrix
                .entry(lead_row, row + 1)
                .ok_or(DecodeError::Inconsistent)?;
            eval.assign_packed(entry.as_packed())?;
            eval.scale_assign(scale);
        }
        let report = validate_coupled(out, rows, total_len, budget)?;
        out.report = report;
        Ok(report)
    }
}

/// Adaptive coupled solver selecting between [`MultiSequenceBm`] and
/// [`SimultaneousPade`] based on sequence geometry.
#[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoupledAdaptive;

impl sealed::Sealed for CoupledAdaptive {}

impl<F: FieldBuffer> CoupledKeyEquationSolver<F> for CoupledAdaptive {
    fn solve(
        &self,
        sequences: &[&[Elem<F>]],
        out: &mut CoupledKeyEquation<F>,
        scratch: &mut CoupledKeyEqScratch<F>,
    ) -> Result<CoupledReport, DecodeError> {
        let max_len = sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        if max_len > BM_EUCLIDEAN_CROSSOVER {
            SimultaneousPade.solve(sequences, out, scratch)
        } else {
            MultiSequenceBm.solve(sequences, out, scratch)
        }
    }
}

fn check_coupled_inputs<F: FieldBuffer>(
    sequences: &[&[Elem<F>]],
    out: &CoupledKeyEquation<F>,
    scratch: &CoupledKeyEqScratch<F>,
) -> (usize, usize, usize, usize) {
    let rows = sequences.len();
    assert!(
        rows > 0,
        "CoupledKeyEquationSolver::solve: sequences must be non-empty"
    );
    assert_eq!(
        rows, scratch.rows,
        "CoupledKeyEquationSolver::solve: scratch row count {} does not match {rows}",
        scratch.rows
    );
    assert_eq!(
        rows,
        out.evaluators.len(),
        "CoupledKeyEquationSolver::solve: output row count {} does not match {rows}",
        out.evaluators.len()
    );
    let mut max_len = 0_usize;
    let mut total_len = 0_usize;
    for (row, &seq) in sequences.iter().enumerate() {
        assert!(
            seq.len() <= scratch.max_syndromes,
            "CoupledKeyEquationSolver::solve: row {row} length {} exceeds scratch capacity {}",
            seq.len(),
            scratch.max_syndromes
        );
        max_len = max_len.max(seq.len());
        total_len = total_len
            .checked_add(seq.len())
            .expect("CoupledKeyEquationSolver::solve: total syndrome count overflows");
    }
    let budget = total_len / (rows + 1);
    (rows, max_len, total_len, budget)
}

fn set_zero_solution<F: FieldBuffer>(
    rows: usize,
    total_len: usize,
    budget: usize,
    out: &mut CoupledKeyEquation<F>,
    one: &Polynomial<F>,
) -> Result<CoupledReport, DecodeError> {
    out.locator.assign_packed(one.as_packed())?;
    for eval in &mut out.evaluators {
        eval.set_zero();
    }
    let report = CoupledReport::new(rows, 0, total_len, budget);
    out.report = report;
    Ok(report)
}

fn validate_coupled<F: FieldBuffer>(
    out: &CoupledKeyEquation<F>,
    rows: usize,
    total_len: usize,
    budget: usize,
) -> Result<CoupledReport, DecodeError> {
    let degree = out.locator_degree();
    if degree > budget {
        return Err(DecodeError::TooManyErrors {
            errors: degree,
            erasures: 0,
            limit: budget,
        });
    }
    for eval in &out.evaluators {
        if !eval.is_zero() && eval.coefficient_count() >= out.locator.coefficient_count() {
            return Err(DecodeError::Inconsistent);
        }
    }
    Ok(CoupledReport::new(rows, degree, total_len, budget))
}

/// Find the unique row of a shifted weak Popov matrix whose leading column is
/// `0`, returning `(row_index, sdeg_0, min_{j != row_index} sdeg_j)`.
pub(crate) fn find_unique_col0_row<F: FieldBuffer>(
    matrix: &PolynomialMatrix<F>,
    shifts: &[usize],
) -> Option<(usize, usize, Option<usize>)> {
    find_unique_col0_row_filtered(matrix, shifts, |_| false)
}

fn find_unique_col0_row_filtered<F: FieldBuffer>(
    matrix: &PolynomialMatrix<F>,
    shifts: &[usize],
    ignore_col: impl Fn(usize) -> bool,
) -> Option<(usize, usize, Option<usize>)> {
    let (rows, cols) = matrix.shape();
    if rows == 0 || cols != shifts.len() {
        return None;
    }
    let mut found: Option<(usize, usize)> = None;
    let mut min_other: Option<usize> = None;
    for row in 0..rows {
        let entries = matrix.row(row)?;
        let (lead_col, sdeg) = shifted_leading(entries, shifts)?;
        if lead_col == 0 {
            if found.is_some() {
                return None;
            }
            found = Some((row, sdeg));
        } else if !ignore_col(lead_col) {
            min_other = Some(min_other.map_or(sdeg, |cur| cur.min(sdeg)));
        }
    }
    let (lead_row, sdeg0) = found?;
    Some((lead_row, sdeg0, min_other))
}

fn shifted_leading<F: FieldBuffer>(
    entries: &[Polynomial<F>],
    shifts: &[usize],
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (col, (entry, &shift)) in entries.iter().zip(shifts.iter()).enumerate() {
        let Some(deg) = entry.degree() else {
            continue;
        };
        let sdeg = deg.checked_add(shift)?;
        if best.is_none_or(|(best_col, best_sdeg)| (sdeg, col) > (best_sdeg, best_col)) {
            best = Some((col, sdeg));
        }
    }
    best
}

fn matrix_err_to_decode(err: &MatrixError) -> DecodeError {
    match err {
        MatrixError::AllocationFailed { .. } | MatrixError::Polynomial(_) => {
            DecodeError::AllocationFailed {
                context: "coupled simultaneous pade",
            }
        }
        _ => DecodeError::Inconsistent,
    }
}

#[inline]
fn two_slice_mut(bufs: &mut [Vec<u8>], dst: usize, src: usize) -> (&mut [u8], &[u8]) {
    if dst < src {
        let (left, right) = bufs.split_at_mut(src);
        (&mut left[dst], &right[0])
    } else {
        let (left, right) = bufs.split_at_mut(dst);
        (&mut right[0], &left[src])
    }
}

#[inline]
fn disjoint_subslice_mut(
    buf: &mut [u8],
    dst_off: usize,
    src_off: usize,
    len: usize,
) -> (&mut [u8], &[u8]) {
    if dst_off < src_off {
        let (left, right) = buf.split_at_mut(src_off);
        (&mut left[dst_off..dst_off + len], &right[..len])
    } else {
        let (left, right) = buf.split_at_mut(dst_off);
        (&mut right[..len], &left[src_off..src_off + len])
    }
}

#[inline]
fn trim_trailing_zeros<F: FieldBuffer>(buf: &[u8], mut len: usize) -> usize {
    let width = F::BYTES;
    while len > 1 && F::decode(&buf[(len - 1) * width..len * width]).is_zero() {
        len -= 1;
    }
    len
}

#[inline]
fn apply_mul_add<F: FieldBuffer>(dst: &mut [u8], factor: Elem<F>, src: &[u8], elems: usize) {
    let width = F::BYTES;
    if src.len() < 32 {
        for j in 0..elems {
            let off = j * width;
            let sv = F::decode(&src[off..off + width]);
            if !sv.is_zero() {
                let dv = F::decode(&dst[off..off + width]);
                F::encode(&mut dst[off..off + width], dv.add(factor.mul(sv)));
            }
        }
    } else {
        ops::mul_add::<F>(dst, factor, src);
    }
}

fn reserve_vec<T: Clone>(
    len: usize,
    value: T,
    context: &'static str,
) -> Result<Vec<T>, ConfigError> {
    let mut buf = reserve_list(len, context)?;
    buf.resize(len, value);
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;
    use fgf::binary::{AES, Polynomial as BinaryPoly};

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    #[test]
    fn coupled_helpers_error_mapping_and_trimming() {
        let alloc_err = MatrixError::AllocationFailed { entries: 1 };
        assert!(matches!(
            matrix_err_to_decode(&alloc_err),
            DecodeError::AllocationFailed { .. }
        ));
        let other = MatrixError::GeometryOverflow { context: "test" };
        assert_eq!(matrix_err_to_decode(&other), DecodeError::Inconsistent);

        // trim_trailing_zeros strips zero MSBs while keeping at least length 1.
        let buf = [0_u8, 0, 0, 0];
        assert_eq!(trim_trailing_zeros::<Gf8>(&buf, 4), 1);
        let buf2 = [1_u8, 2, 0, 0];
        assert_eq!(trim_trailing_zeros::<Gf8>(&buf2, 4), 2);
    }
}
