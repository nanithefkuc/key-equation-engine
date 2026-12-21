//! Zero-allocation steady-state ECP/SV decode workspace and pipeline (`C8b`, `R2`, `A4`).

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem as _, ops};
use gfm::dense::{Matrix, Ple, SolveScratch};

use crate::curve::build::DecoderInner;
use crate::curve::error::{
    Error, charge_bytes, checked_add, checked_mul, estimate_matrix_bytes, try_reserve_vec,
    vec_bytes, zeros_matrix,
};
use crate::curve::outcome::DecodeReport;

/// Fixed-shape pre-warmed locator kernel solver (`Ple::redecompose` + `rref_into`).
#[derive(Debug)]
struct LocatorSolver<F: FieldBuffer> {
    ple: Ple<F>,
    rref: Matrix<F>,
    is_pivot: Vec<bool>,
    kernel_vec: Vec<Elem<F>>,
    zero_locus_mask: Vec<bool>,
}

impl<F: FieldBuffer> LocatorSolver<F> {
    fn new(
        max_rows: usize,
        max_cols: usize,
        code_length: usize,
        budget: &mut usize,
        inner: &DecoderInner<F>,
    ) -> Result<Self, Error> {
        let mat_bytes = estimate_matrix_bytes::<F>(max_rows, max_cols, "locator Ple matrix")?;
        let ple_meta = checked_add(
            vec_bytes::<usize>(max_rows, "locator row perms")?,
            vec_bytes::<usize>(max_cols, "locator col perms")?,
            "locator ple perms",
        )?;
        let total_ple = checked_add(
            checked_mul(2, mat_bytes, "locator Ple + RREF matrices")?,
            checked_mul(2, ple_meta, "locator ple metadata")?,
            "locator solver",
        )?;
        let vec_total = checked_add(
            vec_bytes::<Elem<F>>(max_cols, "locator kernel vector")?,
            checked_add(
                vec_bytes::<bool>(max_cols, "locator pivot flags")?,
                vec_bytes::<bool>(code_length, "locator zero locus mask")?,
                "locator masks",
            )?,
            "locator scratch vectors",
        )?;
        charge_bytes(
            budget,
            checked_add(total_ple, vec_total, "locator solver")?,
            "locator solver",
            inner.limits,
        )?;

        let zeros = zeros_matrix(max_rows, max_cols, "locator Ple matrix")?;
        let ple = Ple::decompose(zeros);
        let rref = zeros_matrix(max_rows, max_cols, "locator RREF matrix")?;
        let mut is_pivot = try_reserve_vec(max_cols, "locator pivot flags")?;
        is_pivot.resize(max_cols, false);
        let mut kernel_vec = try_reserve_vec(max_cols, "locator kernel vector")?;
        kernel_vec.resize(max_cols, Elem::<F>::ZERO);
        let mut zero_locus_mask = try_reserve_vec(code_length, "locator zero locus mask")?;
        zero_locus_mask.resize(code_length, false);

        Ok(Self {
            ple,
            rref,
            is_pivot,
            kernel_vec,
            zero_locus_mask,
        })
    }
}

/// Fixed-shape pre-warmed error-value solver (`H_{C, [:, J]} e_J = sigma`).
#[derive(Debug)]
struct ValueSolver<F: FieldBuffer> {
    ple: Ple<F>,
    rhs: Matrix<F>,
    out: Matrix<F>,
    scratch: SolveScratch<F>,
}

impl<F: FieldBuffer> ValueSolver<F> {
    fn new(
        check_count: usize,
        max_support: usize,
        budget: &mut usize,
        inner: &DecoderInner<F>,
    ) -> Result<Self, Error> {
        let ple_mat = estimate_matrix_bytes::<F>(check_count, max_support, "value solver Ple")?;
        let rhs_bytes = estimate_matrix_bytes::<F>(check_count, 1, "value solver rhs")?;
        let out_bytes = estimate_matrix_bytes::<F>(max_support, 1, "value solver out")?;
        let total = checked_add(
            ple_mat,
            checked_add(
                checked_mul(2, rhs_bytes, "value solver rhs + scratch")?,
                out_bytes,
                "value solver vectors",
            )?,
            "value solver",
        )?;
        charge_bytes(budget, total, "value solver", inner.limits)?;

        let zeros = zeros_matrix(check_count, max_support, "value solver Ple")?;
        let ple = Ple::decompose(zeros);
        let rhs = zeros_matrix(check_count, 1, "value solver rhs")?;
        let mut out = zeros_matrix(max_support, 1, "value solver out")?;
        let mut scratch = SolveScratch::<F>::new();
        // Pre-warm `SolveScratch` once at workspace creation for zero steady-state allocations.
        let _ = ple.solve_into(&rhs, &mut out, &mut scratch);

        Ok(Self {
            ple,
            rhs,
            out,
            scratch,
        })
    }
}

/// Pre-allocated, zero-allocation steady-state decode workspace internals.
#[derive(Debug)]
pub(crate) struct WorkspaceInner<F: FieldBuffer> {
    pub(crate) fingerprint: u64,
    pub(crate) code_length: usize,
    pub(crate) check_count: usize,
    pub(crate) designed_distance: usize,
    pub(crate) syndromes: Vec<Elem<F>>,
    pub(crate) erased_sorted: Vec<usize>,
    pub(crate) erased_bits: Vec<u64>,
    pub(crate) candidate_support: Vec<usize>,
    pub(crate) out_positions: Vec<usize>,
    pub(crate) out_magnitudes: Vec<Elem<F>>,
    locator: Option<LocatorSolver<F>>,
    value: Option<ValueSolver<F>>,
}

impl<F: FieldBuffer> WorkspaceInner<F> {
    pub(crate) fn new(inner: &DecoderInner<F>) -> Result<Self, Error> {
        let n = inner.code_length;
        let m = inner.check_count;
        let max_s = inner.designed_distance.saturating_sub(1);
        let bit_words = n.div_ceil(64);
        let mut budget = 0usize;

        let base_bytes = checked_add(
            checked_add(
                vec_bytes::<Elem<F>>(m, "workspace syndromes")?,
                vec_bytes::<u64>(bit_words, "workspace erasure bitset")?,
                "workspace buffers",
            )?,
            checked_add(
                checked_mul(
                    3,
                    vec_bytes::<usize>(max_s, "workspace index buffers")?,
                    "workspace index buffers",
                )?,
                vec_bytes::<Elem<F>>(max_s, "workspace magnitudes")?,
                "workspace output buffers",
            )?,
            "workspace base buffers",
        )?;
        charge_bytes(&mut budget, base_bytes, "workspace buffers", inner.limits)?;

        let syndromes = try_reserve_vec(m, "workspace syndromes")?;
        let erased_sorted = try_reserve_vec(max_s, "workspace erased_sorted")?;
        let mut erased_bits = try_reserve_vec(bit_words, "workspace erased_bits")?;
        erased_bits.resize(bit_words, 0);
        let candidate_support = try_reserve_vec(max_s, "workspace candidate_support")?;
        let out_positions = try_reserve_vec(max_s, "workspace out_positions")?;
        let out_magnitudes = try_reserve_vec(max_s, "workspace out_magnitudes")?;

        let locator = if inner.max_k_rows > 0 && inner.max_k_cols > 0 {
            Some(LocatorSolver::new(
                inner.max_k_rows,
                inner.max_k_cols,
                n,
                &mut budget,
                inner,
            )?)
        } else {
            None
        };

        let value = if m > 0 && max_s > 0 {
            Some(ValueSolver::new(m, max_s, &mut budget, inner)?)
        } else {
            None
        };

        Ok(Self {
            fingerprint: inner.fingerprint,
            code_length: n,
            check_count: m,
            designed_distance: inner.designed_distance,
            syndromes,
            erased_sorted,
            erased_bits,
            candidate_support,
            out_positions,
            out_magnitudes,
            locator,
            value,
        })
    }

    #[inline]
    pub(crate) fn matches(&self, inner: &DecoderInner<F>) -> bool {
        self.fingerprint == inner.fingerprint
            && self.code_length == inner.code_length
            && self.check_count == inner.check_count
            && self.designed_distance == inner.designed_distance
    }
}

/// Extract full syndrome vector `σ = H_C y` into `ws.syndromes` using `F::decode`
/// (via `fgf::ops::dot_product`, never comparing raw prime-field bytes).
pub(crate) fn extract_syndromes<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    word: &[u8],
    ws: &mut WorkspaceInner<F>,
) {
    let row_bytes = inner.code_length * F::BYTES;
    ws.syndromes.clear();
    for k in 0..inner.check_count {
        let h_row = &inner.h_c.row(k)[..row_bytes];
        ws.syndromes.push(ops::dot_product::<F>(h_row, word));
    }
}

/// Clear bitset flags for `positions`.
#[inline]
pub(crate) fn clear_erased_bits(bits: &mut [u64], positions: &[usize]) {
    for &pos in positions {
        bits[pos >> 6] &= !(1u64 << (pos & 63));
    }
}

/// Validate an erasure slice for bounds (`< n`) and uniqueness using `erased_bits`
/// with zero allocations, leaving `erased_bits` cleared even if panicking.
#[track_caller]
pub(crate) fn validate_erasures_panic<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    erased: &[usize],
    ws: &mut WorkspaceInner<F>,
) {
    assert!(
        erased.len() <= inner.code_length,
        "curve::Decoder: too many erasure positions ({} > code length {})",
        erased.len(),
        inner.code_length
    );
    for (idx, &pos) in erased.iter().enumerate() {
        if pos >= inner.code_length {
            clear_erased_bits(&mut ws.erased_bits, &erased[..idx]);
            panic!(
                "curve::Decoder: erasure position {pos} out of bounds for code length {}",
                inner.code_length
            );
        }
        let word_idx = pos >> 6;
        let bit = 1u64 << (pos & 63);
        if (ws.erased_bits[word_idx] & bit) != 0 {
            clear_erased_bits(&mut ws.erased_bits, &erased[..idx]);
            panic!("curve::Decoder: duplicate erasure position {pos}");
        }
        ws.erased_bits[word_idx] |= bit;
    }
    clear_erased_bits(&mut ws.erased_bits, erased);
}

/// Core zero-allocation syndrome + erasure decode pipeline (`C8b`, `R2`).
///
/// Expects `ws.syndromes` populated (`check_count` elements) and `ws.erased_sorted`
/// populated with sorted distinct indices (`len <= max_erasures`).
/// On `Ok(report)`, `ws.out_positions` and `ws.out_magnitudes` hold the strictly
/// nonzero verified error vector; on `Err`, they are cleared.
pub(crate) fn decode_syndromes_core<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    ws: &mut WorkspaceInner<F>,
) -> Result<DecodeReport, Error> {
    let rho = ws.erased_sorted.len();
    let d_star = inner.designed_distance;
    debug_assert!(rho < d_star);

    ws.out_positions.clear();
    ws.out_magnitudes.clear();

    // Step 1: Zero-syndrome fast path (0 unflagged errors; erased lanes still canonicalized by caller).
    if ws.syndromes.iter().all(|s| s.is_zero()) {
        return Ok(DecodeReport::new(0, 0, rho));
    }

    // Mark erased coordinates in bitset for O(1) membership queries throughout this decode.
    for &pos in &ws.erased_sorted {
        ws.erased_bits[pos >> 6] |= 1u64 << (pos & 63);
    }

    let result = decode_nonzero_syndrome(inner, ws, rho, d_star);

    clear_erased_bits(&mut ws.erased_bits, &ws.erased_sorted);
    if result.is_err() {
        ws.out_positions.clear();
        ws.out_magnitudes.clear();
    }
    result
}

fn decode_nonzero_syndrome<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    ws: &mut WorkspaceInner<F>,
    rho: usize,
    d_star: usize,
) -> Result<DecodeReport, Error> {
    // Step 2: Pure-erasure fast path (1 <= rho < d^*).
    // If inconsistent or singular, CONTINUE to mixed error+erasure locator decoding!
    if rho >= 1 {
        ws.candidate_support.clear();
        ws.candidate_support.extend_from_slice(&ws.erased_sorted);
        if let Some(report) = solve_and_verify_support(inner, ws, rho) {
            return Ok(report);
        }
    }

    // Step 3: Remaining solutions require tau >= 1 unflagged error, so 2*1 + rho < d^*.
    let tau_max = (d_star - 1 - rho) / 2;
    if tau_max == 0 || inner.levels.len() == 0 {
        return Err(Error::DecodingFailed);
    }

    let (t_cert, opt_idx) = inner.select_optimal_level(rho);

    // Try optimal certified level s*(rho) FIRST (handles 100% of errors <= t_cert in 1 level).
    let mut tried_opt = None;
    if t_cert > 0
        && let Some(idx) = opt_idx
    {
        tried_opt = Some(idx);
        if let Some(report) = try_level(inner, ws, idx, rho) {
            return Ok(report);
        }
    }

    // If t_cert already reaches the full Goppa unique-ball ceiling, a miss at
    // s*(rho) proves no pattern in the Goppa ball exists.
    if t_cert >= tau_max {
        return Err(Error::DecodingFailed);
    }

    // Step 4: Bounded deterministic O(g) fallback sweep (R2) over remaining
    // prepared levels that can locate weight in (t_cert, tau_max].
    let max_sweep = inner.limits.max_sweep_levels();
    let mut swept = 0usize;
    for idx in 0..inner.levels.len() {
        if swept >= max_sweep {
            break;
        }
        if tried_opt == Some(idx) {
            continue;
        }
        let meta = inner.levels.meta(idx);
        if meta.deg_a >= d_star
            || meta.deg_a <= rho
            || meta.dim_u <= rho + t_cert
            || meta.dim_v <= t_cert
        {
            continue;
        }
        swept += 1;
        if let Some(report) = try_level(inner, ws, idx, rho) {
            return Ok(report);
        }
    }

    Err(Error::DecodingFailed)
}

/// Execute one ECP level: build erasure-shortened locator matrix
/// `K = [U_{s, [:, E]}^T ; E_σ]`, extract the FULL kernel basis via fixed-shape
/// `Ple::redecompose` + `rref_into`, intersect the zero loci of ALL basis
/// vectors, form `J = Z ∪ E`, and run full-rank verified support solve.
fn try_level<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    ws: &mut WorkspaceInner<F>,
    level_idx: usize,
    rho: usize,
) -> Option<DecodeReport> {
    let meta = inner.levels.meta(level_idx);
    let dim_u = meta.dim_u;
    let dim_v = meta.dim_v;
    let m = inner.check_count;
    let n = inner.code_length;
    let d_star = inner.designed_distance;

    let locator = ws.locator.as_mut()?;
    let u_mat = inner.levels.u_matrix(level_idx);

    // Fill K into fixed-shape (max_k_rows x max_k_cols) Ple, leaving unused
    // rows and columns identically zero.
    locator.ple.redecompose(|view| {
        // Top block: rho rows enforcing u(P_i) = 0 for every i in E.
        for (r, &pos) in ws.erased_sorted.iter().enumerate() {
            for a in 0..dim_u {
                let val = u_mat.get(a, pos);
                if !val.is_zero() {
                    view.set(r, a, val);
                }
            }
        }
        // Bottom block: dim_v rows enforcing E_sigma(u, v_b) = 0.
        for b in 0..dim_v {
            let row_idx = rho + b;
            for a in 0..dim_u {
                let g = inner.levels.gamma_slice(level_idx, b, a, m);
                let mut acc = Elem::<F>::ZERO;
                for (&coeff, &syn) in g.iter().zip(ws.syndromes.iter()) {
                    if !coeff.is_zero() && !syn.is_zero() {
                        acc = acc.add(coeff.mul(syn));
                    }
                }
                if !acc.is_zero() {
                    view.set(row_idx, a, acc);
                }
            }
        }
    });

    let rank = locator.ple.rank();
    // Trivial kernel: no nonzero locator at this level.
    if rank >= dim_u {
        return None;
    }

    locator.ple.rref_into(&mut locator.rref);
    let pivots = locator.ple.col_rank_profile();

    for flag in &mut locator.is_pivot[..dim_u] {
        *flag = false;
    }
    for &pcol in pivots {
        debug_assert!(pcol < dim_u);
        locator.is_pivot[pcol] = true;
    }

    // Intersect zero loci of ALL kernel basis vectors (one per free column f < dim_u).
    locator.zero_locus_mask.fill(true);
    for free_col in 0..dim_u {
        if locator.is_pivot[free_col] {
            continue;
        }
        for entry in &mut locator.kernel_vec[..dim_u] {
            *entry = Elem::<F>::ZERO;
        }
        locator.kernel_vec[free_col] = Elem::<F>::ONE;
        for (piv_row, &pcol) in pivots.iter().enumerate() {
            let entry = locator.rref.get(piv_row, free_col);
            if !entry.is_zero() {
                locator.kernel_vec[pcol] = entry.neg();
            }
        }

        for (i, is_zero) in locator.zero_locus_mask.iter_mut().enumerate() {
            if !*is_zero {
                continue;
            }
            let mut val = Elem::<F>::ZERO;
            for (a, &ca) in locator.kernel_vec.iter().enumerate().take(dim_u) {
                if !ca.is_zero() {
                    val = val.add(ca.mul(u_mat.get(a, i)));
                }
            }
            if !val.is_zero() {
                *is_zero = false;
            }
        }
    }

    // Form J = Z ∪ E in ascending order, requiring 1 <= |J| < d^*.
    ws.candidate_support.clear();
    for (i, &in_z) in locator.zero_locus_mask.iter().enumerate() {
        let in_e = (ws.erased_bits[i >> 6] & (1u64 << (i & 63))) != 0;
        if in_z || in_e {
            if ws.candidate_support.len() + 1 >= d_star {
                return None;
            }
            ws.candidate_support.push(i);
        }
    }
    if ws.candidate_support.is_empty() {
        return None;
    }
    let _ = n;

    solve_and_verify_support(inner, ws, rho)
}

/// Solve `H_{C, [:, J]} e_J = σ` requiring full column rank (`rank == |J|`),
/// filter strictly nonzero magnitudes, and verify BOTH `2 * unflagged + rho < d^*`
/// AND full parity check `H_C e == σ` across all `check_count` rows.
fn solve_and_verify_support<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    ws: &mut WorkspaceInner<F>,
    rho: usize,
) -> Option<DecodeReport> {
    let support_len = ws.candidate_support.len();
    let m = inner.check_count;
    let d_star = inner.designed_distance;
    debug_assert!(support_len >= 1 && support_len < d_star);

    let value = ws.value.as_mut()?;
    let h_c = &inner.h_c;

    // Place H_{C, [:, J]} in columns 0..support_len; leave trailing columns 0.
    value.ple.redecompose(|view| {
        for r in 0..m {
            for (c, &pos) in ws.candidate_support.iter().enumerate() {
                let entry = h_c.get(r, pos);
                if !entry.is_zero() {
                    view.set(r, c, entry);
                }
            }
        }
    });

    // Mandatory full-column-rank guard: reject singular candidate supports.
    if value.ple.rank() != support_len {
        return None;
    }

    for (r, &syn) in ws.syndromes.iter().enumerate() {
        value.rhs.set(r, 0, syn);
    }
    if value
        .ple
        .solve_into(&value.rhs, &mut value.out, &mut value.scratch)
        .is_err()
    {
        return None;
    }

    ws.out_positions.clear();
    ws.out_magnitudes.clear();
    let mut unflagged_errors = 0usize;
    for (idx, &pos) in ws.candidate_support.iter().enumerate() {
        let mag = value.out.get(idx, 0);
        if mag.is_zero() {
            continue;
        }
        ws.out_positions.push(pos);
        ws.out_magnitudes.push(mag);
        if (ws.erased_bits[pos >> 6] & (1u64 << (pos & 63))) == 0 {
            unflagged_errors += 1;
        }
    }

    // Strict unique Goppa-sphere guard: 2 * unflagged + rho < d^*.
    let cost = unflagged_errors.saturating_mul(2).saturating_add(rho);
    if cost >= d_star {
        ws.out_positions.clear();
        ws.out_magnitudes.clear();
        return None;
    }

    // Mandatory full parity-check verification across every row of H_C.
    for (k, &expected) in ws.syndromes.iter().enumerate() {
        let mut acc = Elem::<F>::ZERO;
        for (&pos, &mag) in ws.out_positions.iter().zip(ws.out_magnitudes.iter()) {
            acc = acc.add(h_c.get(k, pos).mul(mag));
        }
        if acc != expected {
            ws.out_positions.clear();
            ws.out_magnitudes.clear();
            return None;
        }
    }

    Some(DecodeReport::new(
        ws.out_positions.len(),
        unflagged_errors,
        rho,
    ))
}

/// Transactional commit: canonicalize every erased lane (even when its error
/// magnitude is zero) and subtract every verified nonzero error magnitude.
pub(crate) fn apply_correction_and_canonicalize<F: FieldBuffer>(
    word: &mut [u8],
    positions: &[usize],
    magnitudes: &[Elem<F>],
    erased: &[usize],
) {
    let b = F::BYTES;
    for &pos in erased {
        let lane = &mut word[pos * b..(pos + 1) * b];
        let val = F::decode(lane);
        F::encode(lane, val);
    }
    for (&pos, &mag) in positions.iter().zip(magnitudes.iter()) {
        let lane = &mut word[pos * b..(pos + 1) * b];
        let fixed = F::decode(lane).sub(mag);
        F::encode(lane, fixed);
    }
}
