//! Curve AG code validation, anchor selection, RREF-adapted SV filtrations,
//! single nested dual-basis complements, local trivialization (`R1`), and
//! product-tensor precomputation.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem as _};
use funcfield::divisor::Divisor;
use funcfield::field::FunctionField;
use funcfield::place::{ExpansionWorkspace, LocalParameter, PlaceKey, RationalPlace};
use funcfield::space::RiemannRochSpace;
use gfm::dense::{Matrix, Ple, SolveScratch, mul_into};

use crate::curve::error::{
    Error, charge_bytes, checked_add_i64, checked_mul, checked_neg_i64, checked_sub_i64,
    estimate_matrix_bytes, i64_to_usize, map_funcfield_error, try_reserve_vec, usize_to_i64,
    vec_bytes, zeros_matrix,
};
use crate::curve::params::Limits;

/// Code construction mode: primal evaluation `C_L(D, G)` or dual differential
/// `C_Ω(D, G)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CodeKind {
    Evaluation,
    Differential,
}

/// Summary metadata for one prepared ECP level `(U_s, V_s)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelMeta {
    pub(crate) deg_a: usize,
    pub(crate) dim_u: usize,
    pub(crate) dim_v: usize,
}

/// Per-level storage for local-trivialization (`A = P_0 ∈ D`) and explicit
/// locator families.
#[derive(Debug)]
pub(crate) struct SeparateLevel<F: FieldBuffer> {
    pub(crate) meta: LevelMeta,
    pub(crate) u_mat: Matrix<F>,
    /// Packed product tensor `γ_{b, a, k}` (`dim_v * dim_u * check_count * F::BYTES`).
    pub(crate) gamma: Vec<u8>,
}

/// Prepared ECP level tables: either nested shared-prefix storage (`A ∉ D`) or
/// per-level frames (`A = P_0 ∈ D` or explicit locators).
#[derive(Debug)]
pub(crate) enum LevelStore<F: FieldBuffer> {
    Nested {
        u_all: Matrix<F>,
        levels: Vec<LevelMeta>,
        gamma_row_starts: Vec<usize>,
        gamma_data: Vec<u8>,
    },
    Separate {
        levels: Vec<SeparateLevel<F>>,
    },
}

impl<F: FieldBuffer> LevelStore<F> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Nested { levels, .. } => levels.len(),
            Self::Separate { levels } => levels.len(),
        }
    }

    #[inline]
    pub(crate) fn meta(&self, idx: usize) -> LevelMeta {
        match self {
            Self::Nested { levels, .. } => levels[idx],
            Self::Separate { levels } => levels[idx].meta,
        }
    }

    #[inline]
    pub(crate) fn u_matrix(&self, idx: usize) -> &Matrix<F> {
        match self {
            Self::Nested { u_all, .. } => u_all,
            Self::Separate { levels } => &levels[idx].u_mat,
        }
    }

    #[inline]
    pub(crate) fn gamma_row_slice(&self, idx: usize, b: usize, dim_u: usize, m: usize) -> &[u8] {
        let row_bytes = m * F::BYTES;
        match self {
            Self::Nested {
                gamma_row_starts,
                gamma_data,
                ..
            } => {
                let start = gamma_row_starts[b] * row_bytes;
                &gamma_data[start..start + dim_u * row_bytes]
            }
            Self::Separate { levels } => {
                let lvl = &levels[idx];
                debug_assert_eq!(lvl.meta.dim_u, dim_u);
                let start = b * dim_u * row_bytes;
                &lvl.gamma[start..start + dim_u * row_bytes]
            }
        }
    }
}

/// Immutable precomputed state owned behind `Arc` by [`crate::curve::Decoder`].
#[derive(Debug)]
pub(crate) struct DecoderInner<F: FieldBuffer> {
    pub(crate) code_length: usize,
    pub(crate) check_count: usize,
    pub(crate) designed_distance: usize,
    pub(crate) limits: Limits,
    /// Full-row-rank parity-check matrix `H_C` (`check_count x code_length`).
    pub(crate) h_c: Matrix<F>,
    pub(crate) levels: LevelStore<F>,
    pub(crate) max_k_rows: usize,
    pub(crate) max_k_cols: usize,
    pub(crate) fingerprint: u64,
}

impl<F: FieldBuffer> DecoderInner<F> {
    /// Select the optimal certified ECP level index and certified unflagged
    /// error radius for `erasures < designed_distance`.
    pub(crate) fn select_optimal_level(&self, erasures: usize) -> (usize, Option<usize>) {
        debug_assert!(erasures < self.designed_distance);
        let tau_max = (self.designed_distance - 1 - erasures) / 2;
        if tau_max == 0 {
            return (0, None);
        }
        let mut best_t = 0usize;
        let mut best_idx: Option<usize> = None;
        for idx in 0..self.levels.len() {
            let meta = self.levels.meta(idx);
            if meta.deg_a >= self.designed_distance || meta.dim_u <= erasures || meta.dim_v == 0 {
                continue;
            }
            let by_u = meta.dim_u - erasures - 1;
            let by_v = self.designed_distance - meta.deg_a - 1;
            let t_s = by_u.min(by_v).min(tau_max);
            if t_s > best_t {
                best_t = t_s;
                best_idx = Some(idx);
            }
        }
        (best_t, best_idx)
    }
}

/// Chosen rational degree-1 anchor for automatic SV filtration `A_s = s A`.
enum Anchor<F: FieldBuffer> {
    /// Anchor outside `D` (`A ∉ D`): nested shared-prefix filtration.
    External(RationalPlace<F>),
    /// Fallback anchor `A = P_0 = places[0] ∈ D` with local trivialization (`R1`).
    LocalZero(RationalPlace<F>),
}

/// Direction of local-jet RREF basis adaptation.
#[derive(Clone, Copy)]
enum AdaptMode {
    /// Ascending pole order at `A`: `L(D_base + s A)`, window `[-(m0 + S), -m0)`.
    PoleOrder,
    /// Descending vanishing order at `A`: `L(G - s A)`, window `[-m0, -m0 + S)`.
    ZeroOrder,
}

/// Result of RREF-adapting a Riemann–Roch basis against local jets at a place.
struct AdaptedBasis<F: FieldBuffer> {
    transform: Matrix<F>,
    bounds: Vec<usize>,
    jets: Option<Matrix<F>>,
}

/// Precomputed dual base `L(G)` and full-row-rank `H_C`.
struct DualBase<F: FieldBuffer> {
    space_g: RiemannRochSpace<F>,
    eval_g: Matrix<F>,
    h_c: Matrix<F>,
}

/// Build an automatic-filtration [`DecoderInner`] for `C_L(D, G)` or `C_Ω(D, G)`.
pub(crate) fn build_auto<F: FieldBuffer>(
    kind: CodeKind,
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    limits: Limits,
) -> Result<DecoderInner<F>, Error> {
    let (n, deg_g, sorted_keys) = validate_common(field, places, divisor, limits)?;
    let d_star = compute_designed_distance(kind, field, n, deg_g)?;
    let anchor = select_anchor(field, places, divisor, &sorted_keys)?;

    match (kind, anchor) {
        (CodeKind::Evaluation, Anchor::External(a)) => {
            build_primal_nested(field, places, divisor, d_star, &a, limits)
        }
        (CodeKind::Differential, Anchor::External(a)) => {
            build_dual_nested(field, places, divisor, d_star, &a, limits)
        }
        (CodeKind::Evaluation, Anchor::LocalZero(p0)) => {
            build_primal_local_zero(field, places, divisor, d_star, &p0, limits)
        }
        (CodeKind::Differential, Anchor::LocalZero(p0)) => {
            build_dual_local_zero(field, places, divisor, d_star, &p0, limits)
        }
    }
}

/// Build a [`DecoderInner`] with caller-supplied explicit locator divisors.
#[allow(clippy::too_many_lines)]
pub(crate) fn build_with_locators<F: FieldBuffer>(
    kind: CodeKind,
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    locators: &[Divisor<F>],
    limits: Limits,
) -> Result<DecoderInner<F>, Error> {
    let (n, deg_g, _) = validate_common(field, places, divisor, limits)?;
    if locators.is_empty() {
        return Err(Error::InvalidCurveGeometry {
            reason: "at least one explicit locator divisor is required",
        });
    }
    let d_star = compute_designed_distance(kind, field, n, deg_g)?;
    let ff_limits = limits.funcfield();

    let mut validated: Vec<(usize, &Divisor<F>)> = try_reserve_vec(locators.len(), "locator list")?;
    for loc in locators {
        if !field.owns_divisor(loc) {
            return Err(Error::InvalidCurveGeometry {
                reason: "locator divisor does not belong to function field",
            });
        }
        let deg_a = loc.degree().map_err(map_funcfield_error)?;
        if deg_a < 0 || deg_a >= i64::try_from(d_star).unwrap_or(i64::MAX) {
            return Err(Error::InvalidCurveGeometry {
                reason: "locator divisor degree must satisfy 0 <= deg(A) < designed_distance",
            });
        }
        validated.push((i64_to_usize(deg_a, "locator degree")?, loc));
    }
    validated.sort_by_key(|&(deg_a, _)| deg_a);

    let mut budget = 0usize;
    let h_c = match kind {
        CodeKind::Evaluation => build_primal_base_h_c(field, places, divisor, &mut budget, limits)?,
        CodeKind::Differential => {
            build_dual_base(field, places, divisor, d_star, &mut budget, limits)?.h_c
        }
    };
    let m = h_c.rows();
    if m == 0 || d_star <= 1 {
        return Ok(finalize_inner(n, d_star, limits, h_c, empty_levels()));
    }

    let ple_ht = decompose_transpose(&h_c)?;
    let mut separate_levels: Vec<SeparateLevel<F>> =
        try_reserve_vec(validated.len(), "explicit locator levels")?;
    let mut params_cache: Vec<Option<LocalParameter<F>>> = vec![None; n];

    for (deg_a, loc) in validated {
        let space_u = field
            .riemann_roch_space(loc, ff_limits)
            .map_err(map_funcfield_error)?;
        let dim_u = space_u.dimension();
        if dim_u == 0 {
            continue;
        }
        let coeffs: Vec<i64> = places
            .iter()
            .map(|p| loc.coefficient(p.as_place()))
            .collect();
        let u_exps: Vec<i64> = coeffs
            .iter()
            .map(|&a| checked_neg_i64(a, "locator trivialization exponent"))
            .collect::<Result<_, _>>()?;
        let u_mat = eval_space_with_trivialization(
            field,
            &space_u,
            places,
            &coeffs,
            &u_exps,
            &mut params_cache,
            ff_limits,
        )?;

        let v_mat = match kind {
            CodeKind::Evaluation => {
                let g_plus_a = divisor.add(loc).map_err(map_funcfield_error)?;
                let space_ga = field
                    .riemann_roch_space(&g_plus_a, ff_limits)
                    .map_err(map_funcfield_error)?;
                let dim_ga = space_ga.dimension();
                if dim_ga >= n {
                    continue;
                }
                let ga_mat = eval_space_with_trivialization(
                    field,
                    &space_ga,
                    places,
                    &coeffs,
                    &u_exps,
                    &mut params_cache,
                    ff_limits,
                )?;
                let ple_ga = Ple::decompose(ga_mat);
                debug_assert_eq!(ple_ga.rank(), dim_ga);
                right_kernel_rows(&ple_ga)?
            }
            CodeKind::Differential => {
                let g_minus_a = divisor.sub(loc).map_err(map_funcfield_error)?;
                let space_gma = field
                    .riemann_roch_space(&g_minus_a, ff_limits)
                    .map_err(map_funcfield_error)?;
                if space_gma.dimension() == 0 {
                    continue;
                }
                eval_space_with_trivialization(
                    field,
                    &space_gma,
                    places,
                    &coeffs,
                    &coeffs,
                    &mut params_cache,
                    ff_limits,
                )?
            }
        };

        let dim_v = v_mat.rows();
        charge_bytes(
            &mut budget,
            estimate_matrix_bytes::<F>(dim_u, n, "locator U matrix")?,
            "locator U matrix",
            limits,
        )?;
        let gamma = compute_separate_gamma(&ple_ht, &u_mat, &v_mat, m, &mut budget, limits)?;
        separate_levels.push(SeparateLevel {
            meta: LevelMeta {
                deg_a,
                dim_u,
                dim_v,
            },
            u_mat,
            gamma,
        });
    }

    Ok(finalize_inner(
        n,
        d_star,
        limits,
        h_c,
        LevelStore::Separate {
            levels: separate_levels,
        },
    ))
}

/// Validate shared code geometry invariants and return `(n, deg(G), sorted_place_keys)`.
fn validate_common<'a, F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &'a [RationalPlace<F>],
    divisor: &Divisor<F>,
    limits: Limits,
) -> Result<(usize, i64, Vec<&'a PlaceKey>), Error> {
    let n = places.len();
    if n == 0 {
        return Err(Error::InvalidCurveGeometry {
            reason: "evaluation place list must be non-empty",
        });
    }
    limits.check_code_length(n)?;
    if !field.owns_divisor(divisor) {
        return Err(Error::InvalidCurveGeometry {
            reason: "divisor does not belong to function field",
        });
    }

    let mut keys: Vec<&PlaceKey> = try_reserve_vec(n, "evaluation place keys")?;
    for p in places {
        if !field.owns_place(p.as_place()) {
            return Err(Error::InvalidCurveGeometry {
                reason: "evaluation place does not belong to function field",
            });
        }
        if divisor.coefficient(p.as_place()) != 0 {
            return Err(Error::InvalidCurveGeometry {
                reason: "evaluation places must be disjoint from divisor support",
            });
        }
        keys.push(p.key());
    }
    keys.sort_unstable();
    for pair in keys.windows(2) {
        if pair[0] == pair[1] {
            return Err(Error::InvalidCurveGeometry {
                reason: "evaluation places must be distinct",
            });
        }
    }

    let deg_g = divisor.degree().map_err(map_funcfield_error)?;
    Ok((n, deg_g, keys))
}

/// Compute and validate `designed_distance >= 1` for `Evaluation` or `Differential`.
fn compute_designed_distance<F: FieldBuffer>(
    kind: CodeKind,
    field: &FunctionField<F>,
    n: usize,
    deg_g: i64,
) -> Result<usize, Error> {
    let n_i64 = usize_to_i64(n, "code length i64")?;
    match kind {
        CodeKind::Evaluation => {
            if deg_g < 0 {
                return Err(Error::InvalidCurveGeometry {
                    reason: "Riemann-Roch space L(G) has dimension zero",
                });
            }
            let d_star_i64 = checked_sub_i64(n_i64, deg_g, "primal designed distance")?;
            if d_star_i64 < 1 {
                return Err(Error::InvalidCurveGeometry {
                    reason: "primal designed distance n - deg(G) must be at least 1",
                });
            }
            i64_to_usize(d_star_i64, "primal designed distance")
        }
        CodeKind::Differential => {
            let g_i64 = usize_to_i64(field.genus(), "curve genus i64")?;
            let two_g = checked_add_i64(g_i64, g_i64, "canonical divisor degree")?;
            let two_g_minus_2 = checked_sub_i64(two_g, 2, "canonical divisor degree")?;
            let d_star_i64 =
                checked_sub_i64(deg_g, two_g_minus_2, "differential designed distance")?;
            if d_star_i64 < 1 {
                return Err(Error::InvalidCurveGeometry {
                    reason: "differential designed distance deg(G) - (2g - 2) must be at least 1",
                });
            }
            i64_to_usize(d_star_i64, "differential designed distance")
        }
    }
}

/// Deterministic rational degree-1 anchor selection without ever calling
/// `FunctionField::rational_places()`.
fn select_anchor<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    sorted_d_keys: &[&PlaceKey],
) -> Result<Anchor<F>, Error> {
    // Priority 1: rational place in supp(G) with largest PlaceKey.
    let mut best_in_supp: Option<RationalPlace<F>> = None;
    for (place, coeff) in divisor.terms() {
        if *coeff != 0
            && let Some(rp) = place.as_rational()
            && best_in_supp.as_ref().is_none_or(|cur| rp.key() > cur.key())
        {
            best_in_supp = Some(rp);
        }
    }
    if let Some(rp) = best_in_supp {
        return Ok(Anchor::External(rp));
    }

    // Priority 2a: rational infinite place outside D.
    for place in field.infinite_places() {
        if let Some(rp) = place.as_rational()
            && sorted_d_keys.binary_search(&rp.key()).is_err()
        {
            return Ok(Anchor::External(rp));
        }
    }

    // Priority 2b: bounded small-x probe outside D.
    let probe_limit = places.len().saturating_add(16).min(256) as u128;
    for idx in 0..probe_limit {
        let Ok(alpha) = Elem::<F>::from_index(idx) else {
            break;
        };
        let fibre = field.places_above_x(alpha).map_err(map_funcfield_error)?;
        for place in fibre {
            if let Some(rp) = place.try_into_rational()
                && sorted_d_keys.binary_search(&rp.key()).is_err()
            {
                return Ok(Anchor::External(rp));
            }
        }
    }

    // Priority 3: local trivialization fallback at A = P_0 ∈ D (R1).
    Ok(Anchor::LocalZero(places[0].clone()))
}

/// Build full-row-rank primal parity-check matrix `H_C = ev_D(L(G))^perp`.
fn build_primal_base_h_c<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    budget: &mut usize,
    limits: Limits,
) -> Result<Matrix<F>, Error> {
    let n = places.len();
    let ff_limits = limits.funcfield();
    let space_g = field
        .riemann_roch_space(divisor, ff_limits)
        .map_err(map_funcfield_error)?;
    let dim_g = space_g.dimension();
    if dim_g == 0 {
        return Err(Error::InvalidCurveGeometry {
            reason: "Riemann-Roch space L(G) has dimension zero",
        });
    }
    let eval_g = space_g
        .evaluation_plan(places.to_vec(), ff_limits)
        .map_err(map_funcfield_error)?
        .to_matrix()
        .map_err(map_funcfield_error)?;
    let ple_g = Ple::decompose(eval_g);
    debug_assert_eq!(ple_g.rank(), dim_g);
    let m = n - dim_g;
    charge_bytes(
        budget,
        estimate_matrix_bytes::<F>(m, n, "parity-check matrix H_C")?,
        "parity-check matrix H_C",
        limits,
    )?;
    if m == 0 {
        zeros_matrix(0, n, "parity-check matrix H_C")
    } else {
        right_kernel_rows(&ple_g)
    }
}

/// Build dual `L(G)`, its evaluation matrix, and full-row-rank `H_C` (`m x n`).
fn build_dual_base<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    d_star: usize,
    budget: &mut usize,
    limits: Limits,
) -> Result<DualBase<F>, Error> {
    let n = places.len();
    let ff_limits = limits.funcfield();
    let space_g = field
        .riemann_roch_space(divisor, ff_limits)
        .map_err(map_funcfield_error)?;
    let dim_g = space_g.dimension();
    if dim_g == 0 {
        let h_c = zeros_matrix(0, n, "parity-check matrix H_C")?;
        let eval_g = zeros_matrix(0, n, "L(G) evaluation")?;
        return Ok(DualBase {
            space_g,
            eval_g,
            h_c,
        });
    }
    let eval_g = space_g
        .evaluation_plan(places.to_vec(), ff_limits)
        .map_err(map_funcfield_error)?
        .to_matrix()
        .map_err(map_funcfield_error)?;
    let ple_g = Ple::decompose(eval_g.clone());
    let m = ple_g.rank();
    if m >= n || d_star > n {
        return Err(Error::InvalidCurveGeometry {
            reason: "differential code C_Omega(D, G) has dimension zero",
        });
    }
    charge_bytes(
        budget,
        estimate_matrix_bytes::<F>(m, n, "parity-check matrix H_C")?,
        "parity-check matrix H_C",
        limits,
    )?;
    let h_c = if m == dim_g {
        eval_g.clone()
    } else {
        let mut h = zeros_matrix(m, n, "parity-check matrix H_C")?;
        for (dst_row, &src_row) in ple_g.pivot_rows().iter().enumerate() {
            h.row_mut(dst_row).copy_from_slice(eval_g.row(src_row));
        }
        h
    };
    Ok(DualBase {
        space_g,
        eval_g,
        h_c,
    })
}

/// Primal evaluation code `C_L(D, G)` with `A ∉ D`:
/// single `L(G + S A)` RREF adaptation + single `O(n^2)` nested dual-basis
/// complement producing `H_C` AND every `V_s = H_C[0..n - k_s]` in one pass.
#[allow(clippy::too_many_lines)]
fn build_primal_nested<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    d_star: usize,
    anchor: &RationalPlace<F>,
    limits: Limits,
) -> Result<DecoderInner<F>, Error> {
    let n = places.len();
    let max_s = d_star - 1;
    let ff_limits = limits.funcfield();
    let mut budget = 0usize;

    if max_s == 0 {
        let h_c = build_primal_base_h_c(field, places, divisor, &mut budget, limits)?;
        return Ok(finalize_inner(n, d_star, limits, h_c, empty_levels()));
    }

    let s_i64 = usize_to_i64(max_s, "filtration top level")?;
    let a_div = Divisor::from_place(anchor.as_place().clone(), s_i64);
    let top_g_div = divisor.add(&a_div).map_err(map_funcfield_error)?;
    let top_g = field
        .riemann_roch_space(&top_g_div, ff_limits)
        .map_err(map_funcfield_error)?;

    let param_a = field
        .canonical_parameter(anchor)
        .map_err(map_funcfield_error)?;
    let m0 = divisor.coefficient(anchor.as_place());
    let adapted_g = adapt_basis_at_place(
        &top_g,
        &param_a,
        m0,
        max_s,
        AdaptMode::PoleOrder,
        false,
        limits,
    )?;
    let k_0 = adapted_g.bounds.iter().take_while(|&&lvl| lvl == 0).count();
    if k_0 == 0 {
        return Err(Error::InvalidCurveGeometry {
            reason: "Riemann-Roch space L(G) has dimension zero",
        });
    }

    let eval_top_g = top_g
        .evaluation_plan(places.to_vec(), ff_limits)
        .map_err(map_funcfield_error)?
        .to_matrix()
        .map_err(map_funcfield_error)?;
    let e_nested = mat_mul(
        &adapted_g.transform,
        &eval_top_g,
        "nested L(G + sA) evaluation",
    )?;
    let ple_e = Ple::decompose(e_nested.clone());
    debug_assert_eq!(ple_e.rank(), top_g.dimension());

    let m = n - k_0;
    charge_bytes(
        &mut budget,
        estimate_matrix_bytes::<F>(m, n, "parity-check matrix H_C")?,
        "parity-check matrix H_C",
        limits,
    )?;
    let h_c = nested_dual_complement(&e_nested, &ple_e, k_0)?;

    let top_u = field
        .riemann_roch_space(&a_div, ff_limits)
        .map_err(map_funcfield_error)?;
    let adapted_u = adapt_basis_at_place(
        &top_u,
        &param_a,
        0,
        max_s,
        AdaptMode::PoleOrder,
        false,
        limits,
    )?;
    let eval_top_u = top_u
        .evaluation_plan(places.to_vec(), ff_limits)
        .map_err(map_funcfield_error)?
        .to_matrix()
        .map_err(map_funcfield_error)?;
    let u_all = mat_mul(&adapted_u.transform, &eval_top_u, "nested L(sA) evaluation")?;
    charge_bytes(
        &mut budget,
        estimate_matrix_bytes::<F>(u_all.rows(), n, "nested U_all matrix")?,
        "nested U_all matrix",
        limits,
    )?;

    let mut levels: Vec<LevelMeta> = try_reserve_vec(max_s, "nested level metadata")?;
    let mut prev_dim_u = 1usize;
    for s in 1..=max_s {
        let dim_u = count_le(&adapted_u.bounds, s);
        if dim_u <= prev_dim_u {
            continue;
        }
        prev_dim_u = dim_u;
        let dim_v = n - count_le(&adapted_g.bounds, s);
        if dim_v > 0 {
            levels.push(LevelMeta {
                deg_a: s,
                dim_u,
                dim_v,
            });
        }
    }

    let ple_ht = decompose_transpose(&h_c)?;
    let (gamma_row_starts, gamma_data) =
        compute_nested_gamma(&ple_ht, &u_all, &h_c, &levels, m, &mut budget, limits)?;

    Ok(finalize_inner(
        n,
        d_star,
        limits,
        h_c,
        LevelStore::Nested {
            u_all,
            levels,
            gamma_row_starts,
            gamma_data,
        },
    ))
}

/// Dual differential code `C_Ω(D, G)` with `A ∉ D`:
/// nested shared-prefix filtration `U_s = ev_D(L(s A))` and `V_s = ev_D(L(G - s A))`.
fn build_dual_nested<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    d_star: usize,
    anchor: &RationalPlace<F>,
    limits: Limits,
) -> Result<DecoderInner<F>, Error> {
    let n = places.len();
    let max_s = d_star - 1;
    let ff_limits = limits.funcfield();
    let mut budget = 0usize;

    let base = build_dual_base(field, places, divisor, d_star, &mut budget, limits)?;
    let m = base.h_c.rows();
    if m == 0 || max_s == 0 {
        return Ok(finalize_inner(n, d_star, limits, base.h_c, empty_levels()));
    }

    let param_a = field
        .canonical_parameter(anchor)
        .map_err(map_funcfield_error)?;
    let m0 = divisor.coefficient(anchor.as_place());
    let adapted_v = adapt_basis_at_place(
        &base.space_g,
        &param_a,
        m0,
        max_s,
        AdaptMode::ZeroOrder,
        false,
        limits,
    )?;
    let v_all = mat_mul(
        &adapted_v.transform,
        &base.eval_g,
        "nested L(G - sA) evaluation",
    )?;

    let s_i64 = usize_to_i64(max_s, "filtration top level")?;
    let a_div = Divisor::from_place(anchor.as_place().clone(), s_i64);
    let top_u = field
        .riemann_roch_space(&a_div, ff_limits)
        .map_err(map_funcfield_error)?;
    let adapted_u = adapt_basis_at_place(
        &top_u,
        &param_a,
        0,
        max_s,
        AdaptMode::PoleOrder,
        false,
        limits,
    )?;
    let eval_top_u = top_u
        .evaluation_plan(places.to_vec(), ff_limits)
        .map_err(map_funcfield_error)?
        .to_matrix()
        .map_err(map_funcfield_error)?;
    let u_all = mat_mul(&adapted_u.transform, &eval_top_u, "nested L(sA) evaluation")?;
    charge_bytes(
        &mut budget,
        estimate_matrix_bytes::<F>(u_all.rows(), n, "nested U_all matrix")?,
        "nested U_all matrix",
        limits,
    )?;

    let mut levels: Vec<LevelMeta> = try_reserve_vec(max_s, "nested level metadata")?;
    let mut prev_dim_u = 1usize;
    for s in 1..=max_s {
        let dim_u = count_le(&adapted_u.bounds, s);
        if dim_u <= prev_dim_u {
            continue;
        }
        prev_dim_u = dim_u;
        let dim_v = count_ge(&adapted_v.bounds, s);
        if dim_v > 0 {
            levels.push(LevelMeta {
                deg_a: s,
                dim_u,
                dim_v,
            });
        }
    }

    let ple_ht = decompose_transpose(&base.h_c)?;
    let (gamma_row_starts, gamma_data) =
        compute_nested_gamma(&ple_ht, &u_all, &v_all, &levels, m, &mut budget, limits)?;

    Ok(finalize_inner(
        n,
        d_star,
        limits,
        base.h_c,
        LevelStore::Nested {
            u_all,
            levels,
            gamma_row_starts,
            gamma_data,
        },
    ))
}

/// Assemble a `dim x n` locally trivialized matrix with col `0` taken from
/// `jets[:, jet_col]` and cols `1..n` taken from `rest[0..dim, 0..n-1]`.
fn assemble_local_zero_matrix<F: FieldBuffer>(
    dim: usize,
    n: usize,
    jets: &Matrix<F>,
    jet_col: usize,
    rest: &Matrix<F>,
    resource: &'static str,
) -> Result<Matrix<F>, Error> {
    let mut mat = zeros_matrix(dim, n, resource)?;
    for r in 0..dim {
        let v0 = jets.get(r, jet_col);
        if !v0.is_zero() {
            mat.set(r, 0, v0);
        }
        for i in 1..n {
            let vi = rest.get(r, i - 1);
            if !vi.is_zero() {
                mat.set(r, i, vi);
            }
        }
    }
    Ok(mat)
}

/// Primal evaluation code `C_L(D, G)` when all rational places lie in `D`:
/// local trivialization `[t_0^{-s}]` at `A = P_0 = places[0]` (`R1`), per-level frames.
#[allow(clippy::too_many_lines)]
fn build_primal_local_zero<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    d_star: usize,
    p0: &RationalPlace<F>,
    limits: Limits,
) -> Result<DecoderInner<F>, Error> {
    let n = places.len();
    let max_s = d_star - 1;
    let ff_limits = limits.funcfield();
    let mut budget = 0usize;

    let h_c = build_primal_base_h_c(field, places, divisor, &mut budget, limits)?;
    let m = h_c.rows();
    if m == 0 || max_s == 0 {
        return Ok(finalize_inner(n, d_star, limits, h_c, empty_levels()));
    }

    let param_0 = field.canonical_parameter(p0).map_err(map_funcfield_error)?;
    let s_i64 = usize_to_i64(max_s, "filtration top level")?;
    let a_div = Divisor::from_place(p0.as_place().clone(), s_i64);

    let top_u = field
        .riemann_roch_space(&a_div, ff_limits)
        .map_err(map_funcfield_error)?;
    let adapted_u = adapt_basis_at_place(
        &top_u,
        &param_0,
        0,
        max_s,
        AdaptMode::PoleOrder,
        true,
        limits,
    )?;
    let jets_u = adapted_u.jets.expect("jet matrix requested");
    let eval_u_rest = top_u
        .evaluation_plan(places[1..].to_vec(), ff_limits)
        .map_err(map_funcfield_error)?
        .to_matrix()
        .map_err(map_funcfield_error)?;
    let u_rest = mat_mul(&adapted_u.transform, &eval_u_rest, "local-zero U rest")?;

    let top_ga_div = divisor.add(&a_div).map_err(map_funcfield_error)?;
    let top_ga = field
        .riemann_roch_space(&top_ga_div, ff_limits)
        .map_err(map_funcfield_error)?;
    let adapted_ga = adapt_basis_at_place(
        &top_ga,
        &param_0,
        0,
        max_s,
        AdaptMode::PoleOrder,
        true,
        limits,
    )?;
    let jets_ga = adapted_ga.jets.expect("jet matrix requested");
    let eval_ga_rest = top_ga
        .evaluation_plan(places[1..].to_vec(), ff_limits)
        .map_err(map_funcfield_error)?
        .to_matrix()
        .map_err(map_funcfield_error)?;
    let ga_rest = mat_mul(
        &adapted_ga.transform,
        &eval_ga_rest,
        "local-zero G+sP0 rest",
    )?;

    let ple_ht = decompose_transpose(&h_c)?;
    let mut separate_levels: Vec<SeparateLevel<F>> =
        try_reserve_vec(max_s, "local-zero primal levels")?;

    for s in 1..=max_s {
        let dim_u = count_le(&adapted_u.bounds, s);
        let dim_ga = count_le(&adapted_ga.bounds, s);
        if dim_ga >= n {
            continue;
        }
        let u_mat = assemble_local_zero_matrix(
            dim_u,
            n,
            &jets_u,
            max_s - s,
            &u_rest,
            "local-zero U_s matrix",
        )?;
        let ga_mat = assemble_local_zero_matrix(
            dim_ga,
            n,
            &jets_ga,
            max_s - s,
            &ga_rest,
            "local-zero G+sP0 matrix",
        )?;
        let ple_ga = Ple::decompose(ga_mat);
        debug_assert_eq!(ple_ga.rank(), dim_ga);
        let v_mat = right_kernel_rows(&ple_ga)?;
        let dim_v = v_mat.rows();
        charge_bytes(
            &mut budget,
            estimate_matrix_bytes::<F>(dim_u, n, "local-zero U_s matrix")?,
            "local-zero U_s matrix",
            limits,
        )?;
        let gamma = compute_separate_gamma(&ple_ht, &u_mat, &v_mat, m, &mut budget, limits)?;
        separate_levels.push(SeparateLevel {
            meta: LevelMeta {
                deg_a: s,
                dim_u,
                dim_v,
            },
            u_mat,
            gamma,
        });
    }

    Ok(finalize_inner(
        n,
        d_star,
        limits,
        h_c,
        LevelStore::Separate {
            levels: separate_levels,
        },
    ))
}

/// Dual differential code `C_Ω(D, G)` when all rational places lie in `D`:
/// local trivialization `[t_0^{-s}]` on `L(s P_0)` paired with `[t_0^{+s}]` on
/// `L(G - s P_0)` at `A = P_0 = places[0]` (`R1`), per-level frames.
fn build_dual_local_zero<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    d_star: usize,
    p0: &RationalPlace<F>,
    limits: Limits,
) -> Result<DecoderInner<F>, Error> {
    let n = places.len();
    let max_s = d_star - 1;
    let ff_limits = limits.funcfield();
    let mut budget = 0usize;

    let base = build_dual_base(field, places, divisor, d_star, &mut budget, limits)?;
    let m = base.h_c.rows();
    if m == 0 || max_s == 0 {
        return Ok(finalize_inner(n, d_star, limits, base.h_c, empty_levels()));
    }

    let param_0 = field.canonical_parameter(p0).map_err(map_funcfield_error)?;
    let s_i64 = usize_to_i64(max_s, "filtration top level")?;
    let a_div = Divisor::from_place(p0.as_place().clone(), s_i64);

    let top_u = field
        .riemann_roch_space(&a_div, ff_limits)
        .map_err(map_funcfield_error)?;
    let adapted_u = adapt_basis_at_place(
        &top_u,
        &param_0,
        0,
        max_s,
        AdaptMode::PoleOrder,
        true,
        limits,
    )?;
    let jets_u = adapted_u.jets.expect("jet matrix requested");
    let eval_u_rest = top_u
        .evaluation_plan(places[1..].to_vec(), ff_limits)
        .map_err(map_funcfield_error)?
        .to_matrix()
        .map_err(map_funcfield_error)?;
    let u_rest = mat_mul(&adapted_u.transform, &eval_u_rest, "local-zero U rest")?;

    let adapted_v = adapt_basis_at_place(
        &base.space_g,
        &param_0,
        0,
        max_s,
        AdaptMode::ZeroOrder,
        true,
        limits,
    )?;
    let jets_v = adapted_v.jets.expect("jet matrix requested");
    let dim_g = base.space_g.dimension();
    let mut base_rest = zeros_matrix(dim_g, n - 1, "local-zero G rest")?;
    for r in 0..dim_g {
        for i in 1..n {
            let val = base.eval_g.get(r, i);
            if !val.is_zero() {
                base_rest.set(r, i - 1, val);
            }
        }
    }
    let v_rest = mat_mul(&adapted_v.transform, &base_rest, "local-zero V rest")?;

    let ple_ht = decompose_transpose(&base.h_c)?;
    let mut separate_levels: Vec<SeparateLevel<F>> =
        try_reserve_vec(max_s, "local-zero dual levels")?;

    for s in 1..=max_s {
        let dim_u = count_le(&adapted_u.bounds, s);
        let dim_v = count_ge(&adapted_v.bounds, s);
        if dim_v == 0 {
            continue;
        }
        let u_mat = assemble_local_zero_matrix(
            dim_u,
            n,
            &jets_u,
            max_s - s,
            &u_rest,
            "local-zero U_s matrix",
        )?;
        let v_mat =
            assemble_local_zero_matrix(dim_v, n, &jets_v, s, &v_rest, "local-zero V_s matrix")?;
        charge_bytes(
            &mut budget,
            estimate_matrix_bytes::<F>(dim_u, n, "local-zero U_s matrix")?,
            "local-zero U_s matrix",
            limits,
        )?;
        let gamma = compute_separate_gamma(&ple_ht, &u_mat, &v_mat, m, &mut budget, limits)?;
        separate_levels.push(SeparateLevel {
            meta: LevelMeta {
                deg_a: s,
                dim_u,
                dim_v,
            },
            u_mat,
            gamma,
        });
    }

    Ok(finalize_inner(
        n,
        d_star,
        limits,
        base.h_c,
        LevelStore::Separate {
            levels: separate_levels,
        },
    ))
}

/// RREF-adapt a Riemann–Roch basis against local Laurent jets at `param.place()`.
fn adapt_basis_at_place<F: FieldBuffer>(
    space: &RiemannRochSpace<F>,
    param: &LocalParameter<F>,
    m0: i64,
    max_s: usize,
    mode: AdaptMode,
    keep_jets: bool,
    limits: Limits,
) -> Result<AdaptedBasis<F>, Error> {
    let dim = space.dimension();
    debug_assert!(dim >= 1 && max_s >= 1);

    let span = if keep_jets { max_s + 1 } else { max_s };
    if span > limits.funcfield().max_precision() {
        return Err(Error::ResourceLimit {
            resource: "local expansion precision",
            required: span,
            limit: limits.funcfield().max_precision(),
        });
    }

    let neg_m0 = checked_neg_i64(m0, "jet window base")?;
    let (start, cutoff) = match mode {
        AdaptMode::PoleOrder => {
            let s_i64 = usize_to_i64(max_s, "pole window span")?;
            let st = checked_sub_i64(neg_m0, s_i64, "pole window start")?;
            let cut = if keep_jets {
                checked_add_i64(neg_m0, 1, "pole window cutoff")?
            } else {
                neg_m0
            };
            (st, cut)
        }
        AdaptMode::ZeroOrder => {
            let span_i64 = usize_to_i64(span, "zero-order window span")?;
            let cut = checked_add_i64(neg_m0, span_i64, "zero-order window cutoff")?;
            (neg_m0, cut)
        }
    };

    let mut aug = zeros_matrix(dim, max_s + dim, "basis adaptation augmented matrix")?;
    let mut raw_jets = if keep_jets {
        Some(zeros_matrix(dim, span, "raw jet matrix")?)
    } else {
        None
    };

    // Ensure cutoff >= 1 so finite rational-place expansions always resolve
    // denominator valuations up to max_den_deg accurately.
    let eff_cutoff = cutoff.max(1);
    let eff_span = i64_to_usize(
        checked_sub_i64(eff_cutoff, start, "jet window span")?,
        "jet window span",
    )?;

    let mut exp_ws = ExpansionWorkspace::new();
    let mut buf = vec![Elem::<F>::ZERO; eff_span];
    for (r, func) in space.basis().iter().enumerate() {
        func.expand_window_into(param, start, eff_cutoff, &mut exp_ws, &mut buf)
            .map_err(map_funcfield_error)?;
        for (j, &val) in buf[..max_s].iter().enumerate() {
            if !val.is_zero() {
                aug.set(r, j, val);
            }
        }
        aug.set(r, max_s + r, Elem::<F>::ONE);
        if let Some(j_mat) = raw_jets.as_mut() {
            for (j, &val) in buf[..span].iter().enumerate() {
                if !val.is_zero() {
                    j_mat.set(r, j, val);
                }
            }
        }
    }

    let ple = Ple::decompose(aug);
    debug_assert_eq!(ple.rank(), dim);
    let mut rref = zeros_matrix(dim, max_s + dim, "basis adaptation rref matrix")?;
    ple.rref_into(&mut rref);
    let pivots = ple.col_rank_profile();

    let mut transform = zeros_matrix(dim, dim, "basis adaptation transform")?;
    let mut bounds = try_reserve_vec(dim, "basis adaptation bounds")?;
    for (out_r, src_r) in (0..dim).rev().enumerate() {
        let bound = match mode {
            AdaptMode::PoleOrder => max_s.saturating_sub(pivots[src_r]),
            AdaptMode::ZeroOrder => pivots[src_r].min(max_s),
        };
        bounds.push(bound);
        for c in 0..dim {
            let val = rref.get(src_r, max_s + c);
            if !val.is_zero() {
                transform.set(out_r, c, val);
            }
        }
    }

    let jets = match raw_jets {
        Some(raw) => Some(mat_mul(&transform, &raw, "adapted jets")?),
        None => None,
    };

    Ok(AdaptedBasis {
        transform,
        bounds,
        jets,
    })
}

/// Evaluate a Riemann–Roch space at `places`, using regular evaluation where
/// `coeffs[i] == 0` and local trivialization `[t_i^{exps[i]}]` where `coeffs[i] != 0`.
fn eval_space_with_trivialization<F: FieldBuffer>(
    field: &FunctionField<F>,
    space: &RiemannRochSpace<F>,
    places: &[RationalPlace<F>],
    coeffs: &[i64],
    exps: &[i64],
    params_cache: &mut [Option<LocalParameter<F>>],
    ff_limits: funcfield::params::Limits,
) -> Result<Matrix<F>, Error> {
    let dim = space.dimension();
    let n = places.len();

    let mut regular_idx = Vec::new();
    let mut triv_idx = Vec::new();
    for (i, &c) in coeffs.iter().enumerate() {
        if c == 0 {
            regular_idx.push(i);
        } else {
            triv_idx.push(i);
        }
    }

    if triv_idx.is_empty() {
        return space
            .evaluation_plan(places.to_vec(), ff_limits)
            .map_err(map_funcfield_error)?
            .to_matrix()
            .map_err(map_funcfield_error);
    }

    let mut out = zeros_matrix(dim, n, "trivialized evaluation matrix")?;

    if !regular_idx.is_empty() {
        let reg_places: Vec<RationalPlace<F>> =
            regular_idx.iter().map(|&i| places[i].clone()).collect();
        let reg_mat = space
            .evaluation_plan(reg_places, ff_limits)
            .map_err(map_funcfield_error)?
            .to_matrix()
            .map_err(map_funcfield_error)?;
        for r in 0..dim {
            for (c, &orig_i) in regular_idx.iter().enumerate() {
                let val = reg_mat.get(r, c);
                if !val.is_zero() {
                    out.set(r, orig_i, val);
                }
            }
        }
    }

    let mut exp_ws = ExpansionWorkspace::new();
    let mut buf = Vec::new();
    for &i in &triv_idx {
        let param = if let Some(p) = &params_cache[i] {
            p
        } else {
            let p = field
                .canonical_parameter(&places[i])
                .map_err(map_funcfield_error)?;
            params_cache[i] = Some(p);
            params_cache[i].as_ref().expect("just inserted")
        };
        let start = exps[i];
        let cutoff = checked_add_i64(start, 1, "trivialized jet cutoff")?;
        let eff_cutoff = cutoff.max(1);
        let eff_span = i64_to_usize(
            checked_sub_i64(eff_cutoff, start, "trivialized jet span")?,
            "trivialized jet span",
        )?;
        buf.resize(eff_span, Elem::<F>::ZERO);
        for (r, func) in space.basis().iter().enumerate() {
            func.expand_window_into(param, start, eff_cutoff, &mut exp_ws, &mut buf)
                .map_err(map_funcfield_error)?;
            if !buf[0].is_zero() {
                out.set(r, i, buf[0]);
            }
        }
    }

    Ok(out)
}

/// Build the single nested dual-basis complement `H_C` (`(n - k_0) x n`) from a
/// full-row-rank nested evaluation matrix `e_nested` (`k_max x n`).
fn nested_dual_complement<F: FieldBuffer>(
    e_nested: &Matrix<F>,
    ple_e: &Ple<F>,
    k_0: usize,
) -> Result<Matrix<F>, Error> {
    let k_max = e_nested.rows();
    let n = e_nested.cols();
    debug_assert_eq!(ple_e.rank(), k_max);

    let mut m_full = zeros_matrix(n, n, "nested dual complement matrix")?;
    for r in 0..k_max {
        m_full.row_mut(r).copy_from_slice(e_nested.row(r));
    }

    let mut is_pivot = vec![false; n];
    for &c in ple_e.col_rank_profile() {
        is_pivot[c] = true;
    }
    let mut next_row = k_max;
    for (c, &piv) in is_pivot.iter().enumerate() {
        if !piv {
            m_full.set(next_row, c, Elem::<F>::ONE);
            next_row += 1;
        }
    }
    debug_assert_eq!(next_row, n);

    let ple_full = Ple::decompose(m_full);
    let mut m_inv = zeros_matrix(n, n, "nested dual complement inverse")?;
    ple_full
        .inverse_into(&mut m_inv)
        .expect("completed full-rank basis is invertible");

    let m = n - k_0;
    let mut h_c = zeros_matrix(m, n, "parity-check matrix H_C")?;
    for r in 0..m {
        let inv_col = n - 1 - r;
        for i in 0..n {
            let val = m_inv.get(i, inv_col);
            if !val.is_zero() {
                h_c.set(r, i, val);
            }
        }
    }
    Ok(h_c)
}

/// Extract right kernel of `ple` as row-major `(cols - rank) x cols` matrix.
fn right_kernel_rows<F: FieldBuffer>(ple: &Ple<F>) -> Result<Matrix<F>, Error> {
    let n = ple.cols();
    let nullity = n - ple.rank();
    let mut ker = zeros_matrix(n, nullity, "right kernel matrix")?;
    ple.right_kernel_into(&mut ker);
    let mut rows = zeros_matrix(nullity, n, "transposed kernel matrix")?;
    for r in 0..nullity {
        for c in 0..n {
            let val = ker.get(c, r);
            if !val.is_zero() {
                rows.set(r, c, val);
            }
        }
    }
    Ok(rows)
}

/// Decompose `H_C^T` (`n x m`, full column rank `m`) for batched product-tensor solves.
fn decompose_transpose<F: FieldBuffer>(h_c: &Matrix<F>) -> Result<Ple<F>, Error> {
    let m = h_c.rows();
    let n = h_c.cols();
    let mut h_t = zeros_matrix(n, m, "transposed parity-check matrix")?;
    for r in 0..m {
        for c in 0..n {
            let val = h_c.get(r, c);
            if !val.is_zero() {
                h_t.set(c, r, val);
            }
        }
    }
    let ple = Ple::decompose(h_t);
    debug_assert_eq!(ple.rank(), m);
    Ok(ple)
}

/// Precompute shared product tensor `γ_{b, a, k}` for all valid `(b, a)` pairs
/// across nested levels.
fn compute_nested_gamma<F: FieldBuffer>(
    ple_ht: &Ple<F>,
    u_all: &Matrix<F>,
    v_all: &Matrix<F>,
    levels: &[LevelMeta],
    m: usize,
    budget: &mut usize,
    limits: Limits,
) -> Result<(Vec<usize>, Vec<u8>), Error> {
    let max_dim_v = levels.iter().map(|l| l.dim_v).max().unwrap_or(0);
    if max_dim_v == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut max_a_for_b = vec![0usize; max_dim_v];
    for lvl in levels {
        for max_a in &mut max_a_for_b[..lvl.dim_v] {
            if lvl.dim_u > *max_a {
                *max_a = lvl.dim_u;
            }
        }
    }

    let mut row_starts = try_reserve_vec(max_dim_v, "gamma row starts")?;
    let mut total_pairs = 0usize;
    for &len_a in &max_a_for_b {
        row_starts.push(total_pairs);
        total_pairs += len_a;
    }

    let total_elems = checked_mul(total_pairs, m, "gamma element count")?;
    let total_bytes = checked_mul(total_elems, F::BYTES, "gamma byte count")?;
    charge_bytes(
        budget,
        vec_bytes::<u8>(total_bytes, "nested gamma table")?,
        "nested gamma table",
        limits,
    )?;

    let mut pairs = try_reserve_vec::<(usize, usize)>(total_pairs, "gamma pair index list")?;
    for (b, &len_a) in max_a_for_b.iter().enumerate() {
        for a in 0..len_a {
            pairs.push((b, a));
        }
    }

    let gamma_data = solve_gamma_pairs(ple_ht, u_all, v_all, &pairs, m)?;
    Ok((row_starts, gamma_data))
}

/// Precompute packed product tensor `γ_{b, a, k}` (`dim_v * dim_u * m * F::BYTES`)
/// for one separate level.
fn compute_separate_gamma<F: FieldBuffer>(
    ple_ht: &Ple<F>,
    u_mat: &Matrix<F>,
    v_mat: &Matrix<F>,
    m: usize,
    budget: &mut usize,
    limits: Limits,
) -> Result<Vec<u8>, Error> {
    let dim_u = u_mat.rows();
    let dim_v = v_mat.rows();
    let total_pairs = checked_mul(dim_v, dim_u, "separate gamma pair count")?;
    let total_elems = checked_mul(total_pairs, m, "separate gamma element count")?;
    let total_bytes = checked_mul(total_elems, F::BYTES, "separate gamma byte count")?;
    charge_bytes(
        budget,
        vec_bytes::<u8>(total_bytes, "separate gamma table")?,
        "separate gamma table",
        limits,
    )?;

    let mut pairs = try_reserve_vec::<(usize, usize)>(total_pairs, "gamma pair index list")?;
    for b in 0..dim_v {
        for a in 0..dim_u {
            pairs.push((b, a));
        }
    }
    solve_gamma_pairs(ple_ht, u_mat, v_mat, &pairs, m)
}

/// Solve `H_C^T · γ_{b, a} = u_a ⋆ v_b` in bounded batches of 64 RHS columns,
/// packing each `m`-element vector contiguously into `F::BYTES` lanes.
fn solve_gamma_pairs<F: FieldBuffer>(
    ple_ht: &Ple<F>,
    u_mat: &Matrix<F>,
    v_mat: &Matrix<F>,
    pairs: &[(usize, usize)],
    m: usize,
) -> Result<Vec<u8>, Error> {
    const BATCH: usize = 64;
    let n = ple_ht.rows();
    let row_bytes = checked_mul(m, F::BYTES, "gamma row byte width")?;
    let total_bytes = checked_mul(pairs.len(), row_bytes, "gamma buffer")?;
    let mut gamma = try_reserve_vec::<u8>(total_bytes, "gamma buffer")?;
    gamma.resize(total_bytes, 0);
    let mut scratch = SolveScratch::<F>::new();
    let mut offset = 0usize;

    for chunk in pairs.chunks(BATCH) {
        let width = chunk.len();
        let mut rhs = zeros_matrix(n, width, "gamma batch rhs")?;
        let mut sol = zeros_matrix(m, width, "gamma batch solution")?;
        for (col, &(b, a)) in chunk.iter().enumerate() {
            for i in 0..n {
                let prod = u_mat.get(a, i).mul(v_mat.get(b, i));
                if !prod.is_zero() {
                    rhs.set(i, col, prod);
                }
            }
        }
        ple_ht
            .solve_into(&rhs, &mut sol, &mut scratch)
            .expect("ECP product inclusion U * V <= C^perp holds by Riemann-Roch");
        for col in 0..width {
            let dst = &mut gamma[offset..offset + row_bytes];
            for k in 0..m {
                F::encode(&mut dst[k * F::BYTES..(k + 1) * F::BYTES], sol.get(k, col));
            }
            offset += row_bytes;
        }
    }
    Ok(gamma)
}

/// Compute `lhs * rhs` via `gfm::dense::mul_into`.
fn mat_mul<F: FieldBuffer>(
    lhs: &Matrix<F>,
    rhs: &Matrix<F>,
    resource: &'static str,
) -> Result<Matrix<F>, Error> {
    let mut out = zeros_matrix(lhs.rows(), rhs.cols(), resource)?;
    if lhs.rows() > 0 && rhs.cols() > 0 && lhs.cols() > 0 {
        mul_into(&mut out, lhs, rhs);
    }
    Ok(out)
}

#[inline]
fn empty_levels<F: FieldBuffer>() -> LevelStore<F> {
    LevelStore::Separate { levels: Vec::new() }
}

#[inline]
fn count_le(non_decreasing: &[usize], bound: usize) -> usize {
    non_decreasing.partition_point(|&v| v <= bound)
}

#[inline]
fn count_ge(non_increasing: &[usize], bound: usize) -> usize {
    non_increasing.partition_point(|&v| v >= bound)
}

/// Finalize [`DecoderInner`] sizing maxima and deterministic geometry fingerprint.
fn finalize_inner<F: FieldBuffer>(
    code_length: usize,
    designed_distance: usize,
    limits: Limits,
    h_c: Matrix<F>,
    levels: LevelStore<F>,
) -> DecoderInner<F> {
    let check_count = h_c.rows();
    let max_locator_erasures = designed_distance.saturating_sub(3);
    let mut max_k_rows = 0usize;
    let mut max_k_cols = 0usize;
    for idx in 0..levels.len() {
        let meta = levels.meta(idx);
        max_k_rows = max_k_rows.max(max_locator_erasures + meta.dim_v);
        max_k_cols = max_k_cols.max(meta.dim_u);
    }

    let fingerprint = compute_fingerprint(
        code_length,
        check_count,
        designed_distance,
        max_k_rows,
        max_k_cols,
        &h_c,
    );

    DecoderInner {
        code_length,
        check_count,
        designed_distance,
        limits,
        h_c,
        levels,
        max_k_rows,
        max_k_cols,
        fingerprint,
    }
}

/// Deterministic FNV-1a geometry and parity-check fingerprint for workspace
/// compatibility checks across all targets (including `wasm32` `no_std`).
fn compute_fingerprint<F: FieldBuffer>(
    code_length: usize,
    check_count: usize,
    designed_distance: usize,
    max_k_rows: usize,
    max_k_cols: usize,
    h_c: &Matrix<F>,
) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(PRIME);
        }
    };

    mix(&(code_length as u64).to_le_bytes());
    mix(&(check_count as u64).to_le_bytes());
    mix(&(designed_distance as u64).to_le_bytes());
    mix(&(max_k_rows as u64).to_le_bytes());
    mix(&(max_k_cols as u64).to_le_bytes());
    let row_bytes = code_length * F::BYTES;
    for r in 0..check_count {
        mix(&h_c.row(r)[..row_bytes]);
    }
    hash
}
