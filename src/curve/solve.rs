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
use crate::keyeq::dot_product_fast;

/// Minimum bucket size for power-of-two [`SolveLadder`] rungs.
const LADDER_MIN_DIM: usize = 8;

/// Round `dim` up to the next power of two (at least [`LADDER_MIN_DIM`]),
/// capped at `max_dim`.
#[inline]
fn ladder_bucket(dim: usize, max_dim: usize) -> usize {
    dim.max(LADDER_MIN_DIM).next_power_of_two().min(max_dim)
}

/// One pre-warmed `Ple` shape inside the locator [`SolveLadder`].
#[derive(Debug)]
struct LocatorRung<F: FieldBuffer> {
    cap_rows: usize,
    cap_cols: usize,
    ple: Ple<F>,
}

/// Power-of-two `Ple` ladder for active-submatrix locator kernel extraction
/// (`Ple::redecompose_rect` + `Ple::right_kernel_column_into`).
#[derive(Debug)]
struct LocatorSolver<F: FieldBuffer> {
    buf: Matrix<F>,
    rungs: Vec<LocatorRung<F>>,
    kernel_vec: Vec<Elem<F>>,
    eval_acc: Vec<u8>,
    survivors: Vec<usize>,
}

impl<F: FieldBuffer> LocatorSolver<F> {
    fn new(
        max_rows: usize,
        max_cols: usize,
        code_length: usize,
        budget: &mut usize,
        inner: &DecoderInner<F>,
    ) -> Result<Option<Self>, Error> {
        let max_locator_erasures = inner.designed_distance.saturating_sub(3);
        let mut shapes: Vec<(usize, usize)> = Vec::new();
        for idx in 0..inner.levels.len() {
            let meta = inner.levels.meta(idx);
            if meta.dim_u == 0 || meta.dim_v == 0 {
                continue;
            }
            let ccap = ladder_bucket(meta.dim_u, max_cols);
            let r_hi = max_locator_erasures
                .saturating_add(meta.dim_v)
                .min(max_rows);
            let hi_bucket = ladder_bucket(r_hi, max_rows);
            let mut r = meta.dim_v.min(max_rows);
            loop {
                let rcap = ladder_bucket(r, max_rows);
                shapes.push((rcap, ccap));
                if rcap >= hi_bucket {
                    break;
                }
                r = rcap.saturating_add(1).min(r_hi);
            }
        }
        shapes.sort_unstable();
        shapes.dedup();
        if shapes.is_empty() {
            return Ok(None);
        }

        let buf_bytes = estimate_matrix_bytes::<F>(max_rows, max_cols, "locator active buffer")?;
        let eval_bytes = checked_mul(code_length, F::BYTES, "locator eval accumulator")?;
        let vec_total = checked_add(
            vec_bytes::<Elem<F>>(max_cols, "locator kernel vector")?,
            checked_add(
                vec_bytes::<u8>(eval_bytes, "locator eval accumulator")?,
                vec_bytes::<usize>(code_length, "locator survivor list")?,
                "locator masks",
            )?,
            "locator scratch vectors",
        )?;
        charge_bytes(
            budget,
            checked_add(buf_bytes, vec_total, "locator solver")?,
            "locator solver",
            inner.limits,
        )?;

        let mut rungs = try_reserve_vec(shapes.len(), "locator ladder rungs")?;
        for (cap_rows, cap_cols) in shapes {
            let mat_bytes =
                estimate_matrix_bytes::<F>(cap_rows, cap_cols, "locator ladder Ple matrix")?;
            let ple_meta = checked_add(
                vec_bytes::<usize>(cap_rows, "locator row perms")?,
                vec_bytes::<usize>(cap_cols, "locator col perms")?,
                "locator ple perms",
            )?;
            charge_bytes(
                budget,
                checked_add(
                    mat_bytes,
                    checked_mul(2, ple_meta, "locator ple metadata")?,
                    "locator ladder rung",
                )?,
                "locator ladder rung",
                inner.limits,
            )?;
            let zeros = zeros_matrix(cap_rows, cap_cols, "locator ladder Ple matrix")?;
            rungs.push(LocatorRung {
                cap_rows,
                cap_cols,
                ple: Ple::decompose(zeros),
            });
        }

        let buf = zeros_matrix(max_rows, max_cols, "locator active buffer")?;
        let mut kernel_vec = try_reserve_vec(max_cols, "locator kernel vector")?;
        kernel_vec.resize(max_cols, Elem::<F>::ZERO);
        let mut eval_acc = try_reserve_vec(eval_bytes, "locator eval accumulator")?;
        eval_acc.resize(eval_bytes, 0);
        let survivors = try_reserve_vec(code_length, "locator survivor list")?;

        Ok(Some(Self {
            buf,
            rungs,
            kernel_vec,
            eval_acc,
            survivors,
        }))
    }

    #[inline]
    fn select_rung_index(&self, rows: usize, cols: usize) -> usize {
        let mut best_idx = None;
        let mut best_key = (usize::MAX, usize::MAX);
        for (idx, rung) in self.rungs.iter().enumerate() {
            if rung.cap_rows >= rows && rung.cap_cols >= cols {
                let key = (rung.cap_cols, rung.cap_rows);
                if key < best_key {
                    best_key = key;
                    best_idx = Some(idx);
                }
            }
        }
        best_idx.expect("locator ladder covers every active shape")
    }
}

/// One pre-warmed `(check_count x cap_cols)` rung inside the value [`SolveLadder`].
#[derive(Debug)]
struct ValueRung<F: FieldBuffer> {
    cap_cols: usize,
    ple: Ple<F>,
    out: Matrix<F>,
    scratch: SolveScratch<F>,
}

/// Power-of-two `Ple` ladder for error-value solves (`H_{C, [:, J]} e_J = sigma`).
#[derive(Debug)]
struct ValueSolver<F: FieldBuffer> {
    buf: Matrix<F>,
    rhs: Matrix<F>,
    mags_packed: Vec<u8>,
    rungs: Vec<ValueRung<F>>,
}

impl<F: FieldBuffer> ValueSolver<F> {
    fn new(
        check_count: usize,
        max_support: usize,
        budget: &mut usize,
        inner: &DecoderInner<F>,
    ) -> Result<Self, Error> {
        let mut caps: Vec<usize> = Vec::new();
        let mut cap = LADDER_MIN_DIM;
        while cap < max_support {
            caps.push(cap);
            cap = cap.saturating_mul(2);
        }
        caps.push(max_support);

        let buf_bytes = estimate_matrix_bytes::<F>(check_count, max_support, "value solver buf")?;
        let rhs_bytes = estimate_matrix_bytes::<F>(check_count, 1, "value solver rhs")?;
        let mag_bytes = checked_mul(max_support, F::BYTES, "value solver magnitudes")?;
        charge_bytes(
            budget,
            checked_add(
                buf_bytes,
                checked_add(rhs_bytes, mag_bytes, "value solver vectors")?,
                "value solver base",
            )?,
            "value solver base",
            inner.limits,
        )?;

        let buf = zeros_matrix(check_count, max_support, "value solver buf")?;
        let rhs = zeros_matrix(check_count, 1, "value solver rhs")?;
        let mut mags_packed = try_reserve_vec(mag_bytes, "value solver magnitudes")?;
        mags_packed.resize(mag_bytes, 0);

        let mut rungs = try_reserve_vec(caps.len(), "value ladder rungs")?;
        for cap_cols in caps {
            let ple_mat =
                estimate_matrix_bytes::<F>(check_count, cap_cols, "value solver Ple rung")?;
            let out_bytes = estimate_matrix_bytes::<F>(cap_cols, 1, "value solver out rung")?;
            charge_bytes(
                budget,
                checked_add(
                    ple_mat,
                    checked_add(rhs_bytes, out_bytes, "value solver rung vectors")?,
                    "value solver rung",
                )?,
                "value solver rung",
                inner.limits,
            )?;

            let zeros = zeros_matrix(check_count, cap_cols, "value solver Ple rung")?;
            let ple = Ple::decompose(zeros);
            let mut out = zeros_matrix(cap_cols, 1, "value solver out rung")?;
            let mut scratch = SolveScratch::<F>::new();
            // Pre-warm `SolveScratch` once at workspace creation for zero steady-state allocations.
            let _ = ple.solve_into(&rhs, &mut out, &mut scratch);
            rungs.push(ValueRung {
                cap_cols,
                ple,
                out,
                scratch,
            });
        }

        Ok(Self {
            buf,
            rhs,
            mags_packed,
            rungs,
        })
    }

    #[inline]
    fn select_rung_index(&self, support_len: usize) -> usize {
        self.rungs
            .partition_point(|rung| rung.cap_cols < support_len)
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
    pub(crate) syndromes_packed: Vec<u8>,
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
        let syn_bytes = checked_mul(m, F::BYTES, "workspace packed syndromes")?;
        let mut budget = 0usize;

        let base_bytes = checked_add(
            checked_add(
                checked_add(
                    vec_bytes::<Elem<F>>(m, "workspace syndromes")?,
                    syn_bytes,
                    "workspace syndrome buffers",
                )?,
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
        let mut syndromes_packed = try_reserve_vec(syn_bytes, "workspace packed syndromes")?;
        syndromes_packed.resize(syn_bytes, 0);
        let erased_sorted = try_reserve_vec(max_s, "workspace erased_sorted")?;
        let mut erased_bits = try_reserve_vec(bit_words, "workspace erased_bits")?;
        erased_bits.resize(bit_words, 0);
        let candidate_support = try_reserve_vec(max_s, "workspace candidate_support")?;
        let out_positions = try_reserve_vec(max_s, "workspace out_positions")?;
        let out_magnitudes = try_reserve_vec(max_s, "workspace out_magnitudes")?;

        let locator = if inner.max_k_rows > 0 && inner.max_k_cols > 0 {
            LocatorSolver::new(inner.max_k_rows, inner.max_k_cols, n, &mut budget, inner)?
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
            syndromes_packed,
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

/// Extract full syndrome vector `σ = H_C y` into `ws.syndromes` and
/// `ws.syndromes_packed` using `F::decode` (never comparing raw prime-field bytes).
pub(crate) fn extract_syndromes<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    word: &[u8],
    ws: &mut WorkspaceInner<F>,
) {
    let row_bytes = inner.code_length * F::BYTES;
    ws.syndromes.clear();
    for k in 0..inner.check_count {
        let h_row = &inner.h_c.row(k)[..row_bytes];
        let val = dot_product_fast::<F>(h_row, word);
        ws.syndromes.push(val);
        F::encode(
            &mut ws.syndromes_packed[k * F::BYTES..(k + 1) * F::BYTES],
            val,
        );
    }
}

/// Copy caller-supplied syndromes into `ws.syndromes` and `ws.syndromes_packed`.
#[inline]
pub(crate) fn load_syndromes<F: FieldBuffer>(syndromes: &[Elem<F>], ws: &mut WorkspaceInner<F>) {
    ws.syndromes.clear();
    ws.syndromes.extend_from_slice(syndromes);
    for (k, &val) in syndromes.iter().enumerate() {
        F::encode(
            &mut ws.syndromes_packed[k * F::BYTES..(k + 1) * F::BYTES],
            val,
        );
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
/// Expects `ws.syndromes` and `ws.syndromes_packed` populated (`check_count`
/// elements) and `ws.erased_sorted` populated with sorted distinct indices
/// (`len <= max_erasures`).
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

/// Evaluate `sum_a kernel[a] * U[a, :]` row-wise into `eval_acc[..n_bytes]`
/// using contiguous `fgf::ops::mul_add`.
#[inline]
fn eval_locator_rowwise<F: FieldBuffer>(
    u_mat: &Matrix<F>,
    kernel: &[Elem<F>],
    eval_acc: &mut [u8],
) {
    eval_acc.fill(0);
    let n_bytes = eval_acc.len();
    for (a, &ca) in kernel.iter().enumerate() {
        if !ca.is_zero() {
            ops::mul_add::<F>(eval_acc, ca, &u_mat.row(a)[..n_bytes]);
        }
    }
}

/// Execute one ECP level: assemble the active erasure-shortened locator matrix
/// `K = [U_{s, [:, E]}^T ; E_σ]` (`(rho + dim_v) x dim_u`), decompose via the
/// power-of-two `SolveLadder` (`Ple::redecompose_rect`), extract each kernel
/// basis vector via `Ple::right_kernel_column_into`, intersect their zero loci
/// via row-wise contiguous evaluation, form `J = Z ∪ E`, and run full-rank
/// verified support solve.
fn try_level<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    ws: &mut WorkspaceInner<F>,
    level_idx: usize,
    rho: usize,
) -> Option<DecodeReport> {
    let meta = inner.levels.meta(level_idx);
    let dim_u = meta.dim_u;
    let dim_v = meta.dim_v;
    let k_rows = rho + dim_v;
    let m = inner.check_count;
    let n = inner.code_length;
    let d_star = inner.designed_distance;
    let width = F::BYTES;
    let m_bytes = m * width;
    let n_bytes = n * width;

    let locator = ws.locator.as_mut()?;
    let u_mat = inner.levels.u_matrix(level_idx);

    // Top block: rho rows enforcing u(P_i) = 0 for every i in E.
    for (r, &pos) in ws.erased_sorted.iter().enumerate() {
        let dst_row = locator.buf.row_mut(r);
        let src_off = pos * width;
        for a in 0..dim_u {
            let src = &u_mat.row(a)[src_off..src_off + width];
            dst_row[a * width..(a + 1) * width].copy_from_slice(src);
        }
    }

    // Bottom block: dim_v rows enforcing E_sigma(u, v_b) = 0 via contiguous
    // packed gamma dot products.
    let syn_packed = &ws.syndromes_packed[..m_bytes];
    for b in 0..dim_v {
        let dst_row = locator.buf.row_mut(rho + b);
        let g_row = inner.levels.gamma_row_slice(level_idx, b, dim_u, m);
        for a in 0..dim_u {
            let g_off = a * m_bytes;
            let acc = dot_product_fast::<F>(&g_row[g_off..g_off + m_bytes], syn_packed);
            F::encode(&mut dst_row[a * width..(a + 1) * width], acc);
        }
    }

    let rung_idx = locator.select_rung_index(k_rows, dim_u);
    let ple = &mut locator.rungs[rung_idx].ple;
    ple.redecompose_rect(&locator.buf, k_rows, dim_u);
    let rank = ple.rank();
    // Trivial kernel: no nonzero locator at this level.
    if rank >= dim_u {
        return None;
    }

    let nullity = dim_u - rank;
    let kernel = &mut locator.kernel_vec[..dim_u];
    let eval_acc = &mut locator.eval_acc[..n_bytes];

    if nullity == 1 {
        // Common case: single kernel vector — evaluate row-wise and merge Z ∪ E directly.
        ple.right_kernel_column_into(0, kernel);
        eval_locator_rowwise(u_mat, kernel, eval_acc);
        ws.candidate_support.clear();
        for i in 0..n {
            let in_z = F::decode(&eval_acc[i * width..(i + 1) * width]).is_zero();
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
        return solve_and_verify_support(inner, ws, rho);
    }

    // Multiple kernel vectors: intersect their common zero locus Z.
    let survivors = &mut locator.survivors;
    survivors.clear();
    ple.right_kernel_column_into(0, kernel);
    eval_locator_rowwise(u_mat, kernel, eval_acc);
    for i in 0..n {
        if F::decode(&eval_acc[i * width..(i + 1) * width]).is_zero() {
            survivors.push(i);
        }
    }
    if survivors.is_empty() {
        return None;
    }

    for free_idx in 1..nullity {
        ple.right_kernel_column_into(free_idx, kernel);
        if survivors.len() * 4 >= n {
            eval_locator_rowwise(u_mat, kernel, eval_acc);
            survivors.retain(|&i| F::decode(&eval_acc[i * width..(i + 1) * width]).is_zero());
        } else {
            survivors.retain(|&i| {
                let mut val = Elem::<F>::ZERO;
                for (a, &ca) in kernel.iter().enumerate() {
                    if !ca.is_zero() {
                        val = val.add(ca.mul(u_mat.get(a, i)));
                    }
                }
                val.is_zero()
            });
        }
        if survivors.is_empty() {
            return None;
        }
    }

    // Merge sorted Z (`survivors`) and sorted E (`ws.erased_sorted`) into J,
    // requiring 1 <= |J| < d^*.
    if !merge_support(
        survivors,
        &ws.erased_sorted,
        d_star,
        &mut ws.candidate_support,
    ) {
        return None;
    }

    solve_and_verify_support(inner, ws, rho)
}

/// Merge two strictly ascending index lists (`z` and `e`) into `out`, returning
/// `false` if the union is empty or reaches `d_star`.
#[inline]
fn merge_support(z: &[usize], e: &[usize], d_star: usize, out: &mut Vec<usize>) -> bool {
    out.clear();
    let (mut zi, mut ei) = (0usize, 0usize);
    while zi < z.len() || ei < e.len() {
        let next = match (z.get(zi), e.get(ei)) {
            (Some(&zv), Some(&ev)) if zv < ev => {
                zi += 1;
                zv
            }
            (Some(&zv), Some(&ev)) if ev < zv => {
                ei += 1;
                ev
            }
            (Some(&zv), Some(_)) => {
                zi += 1;
                ei += 1;
                zv
            }
            (Some(&zv), None) => {
                zi += 1;
                zv
            }
            (None, Some(&ev)) => {
                ei += 1;
                ev
            }
            (None, None) => unreachable!(),
        };
        if out.len() + 1 >= d_star {
            return false;
        }
        out.push(next);
    }
    !out.is_empty()
}

/// Solve `H_{C, [:, J]} e_J = σ` requiring full column rank (`rank == |J|`),
/// filter strictly nonzero magnitudes, and verify BOTH `2 * unflagged + rho < d^*`
/// AND full parity check `H_C e == σ` contiguously across every row of the
/// retained `H_{C, [:, J]}` buffer.
fn solve_and_verify_support<F: FieldBuffer>(
    inner: &DecoderInner<F>,
    ws: &mut WorkspaceInner<F>,
    rho: usize,
) -> Option<DecodeReport> {
    let support_len = ws.candidate_support.len();
    let m = inner.check_count;
    let d_star = inner.designed_distance;
    let width = F::BYTES;
    debug_assert!(support_len >= 1 && support_len < d_star);

    let value = ws.value.as_mut()?;
    let h_c = &inner.h_c;

    // Copy active columns H_{C, [:, J]} contiguously row-wise into `value.buf`.
    for r in 0..m {
        let src_row = h_c.row(r);
        let dst_row = value.buf.row_mut(r);
        for (c, &pos) in ws.candidate_support.iter().enumerate() {
            let src_off = pos * width;
            dst_row[c * width..(c + 1) * width].copy_from_slice(&src_row[src_off..src_off + width]);
        }
    }

    let support_bytes = support_len * width;
    let rung_idx = value.select_rung_index(support_len);
    let rung = &mut value.rungs[rung_idx];
    let cap_cols = rung.cap_cols;
    if cap_cols > support_len {
        let tail_end = cap_cols * width;
        for r in 0..m {
            value.buf.row_mut(r)[support_bytes..tail_end].fill(0);
        }
    }

    rung.ple.redecompose_rect(&value.buf, m, cap_cols);

    // Mandatory full-column-rank guard: reject singular candidate supports.
    if rung.ple.rank() != support_len {
        return None;
    }

    for (r, &syn) in ws.syndromes.iter().enumerate() {
        value.rhs.set(r, 0, syn);
    }
    if rung
        .ple
        .solve_into(&value.rhs, &mut rung.out, &mut rung.scratch)
        .is_err()
    {
        return None;
    }

    ws.out_positions.clear();
    ws.out_magnitudes.clear();
    let mut unflagged_errors = 0usize;
    let mags_packed = &mut value.mags_packed[..support_bytes];
    for (idx, &pos) in ws.candidate_support.iter().enumerate() {
        let mag = rung.out.get(idx, 0);
        F::encode(&mut mags_packed[idx * width..(idx + 1) * width], mag);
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

    // Mandatory full parity-check verification across every row of H_C,
    // reusing the untouched contiguous H_{C, [:, J]} rows in `value.buf`.
    for (k, &expected) in ws.syndromes.iter().enumerate() {
        let acc = dot_product_fast::<F>(&value.buf.row(k)[..support_bytes], mags_packed);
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
