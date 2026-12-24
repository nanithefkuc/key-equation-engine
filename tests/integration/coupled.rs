//! Integration tests for the optional `coupled` feature: multi-sequence key
//! equations, simultaneous rational reconstruction, and collaborative cyclic
//! interleaved RS decoding across binary and odd-characteristic fields.

use crate::common::{self, Gf8B, Gf16, Mersenne31};
use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::{Elem, FieldBuffer, FieldElem as _, FiniteField, HasGenerator};
use key_equation_engine::decoder::{CoupledDecoder, Decoder};
use key_equation_engine::error::{DecodeError, ReconstructionError};
use key_equation_engine::keyeq::{
    BerlekampMassey, CoupledAdaptive, CoupledKeyEqScratch, CoupledKeyEquation,
    CoupledKeyEquationSolver, Euclidean, KeyEqScratch, KeyEquation, KeyEquationSolver,
    MultiSequenceBm, SimultaneousPade,
};
use key_equation_engine::params::{CoupledLimits, CoupledParams, RsParams};
use key_equation_engine::reconstruct::{
    SimultaneousReconstruction, SimultaneousScratch, reconstruct, reconstruct_simultaneous,
    reconstruct_simultaneous_into,
};
use poly_ring::eval::interpolate_lagrange;
use poly_ring::poly::Polynomial;

/// `GF(49) = GF(7)[t]/(t^2 - 3)` odd-characteristic extension field.
struct Gf49Spec;
impl ExtensionSpec<2> for Gf49Spec {
    type Base = FiniteField<7, 1>;
    type Storage = Components;
    const NAME: &'static str = "GF(49)";
    const RELATION: Relation = Relation::from_coordinates(&[4, 0]);
}
type Gf49 = FiniteField<7, 2, Extension<Gf49Spec, 2>>;

fn support<F: FieldBuffer>(m: usize, zero: bool) -> Vec<Elem<F>> {
    let start = usize::from(!zero);
    (start..start + m)
        .map(|i| Elem::<F>::from_index(i as u128).expect("support elem"))
        .collect()
}

fn plan_modulus<F: FieldBuffer>(points: &[Elem<F>]) -> Polynomial<F> {
    let mut modulus = Polynomial::<F>::one().expect("one");
    for &pt in points {
        modulus = modulus.multiply_x_plus(pt.neg()).expect("factor");
    }
    modulus
}

fn random_message<F: FieldBuffer>(k: usize, state: &mut u64) -> Polynomial<F> {
    let coeffs: Vec<Elem<F>> = (0..k)
        .map(|i| {
            if i + 1 == k {
                common::nonzero_elem::<F>(state)
            } else {
                common::noise_elem::<F>(state)
            }
        })
        .collect();
    Polynomial::from_coefficients(&coeffs).expect("message")
}

fn assert_panics(operation: impl FnOnce() + std::panic::UnwindSafe) {
    std::panic::catch_unwind(operation).expect_err("expected panic");
}

#[test]
fn single_row_coupled_matches_scalar_keyeq_and_decoder() {
    fn check<F: FieldBuffer + HasGenerator>(
        n: usize,
        k: usize,
        b: usize,
        errors: usize,
        seed: u64,
    ) {
        let scalar_params = RsParams::<F>::new(n, k, b);
        let coupled_params = CoupledParams::<F>::new(n, &[k], b);
        assert_eq!(
            coupled_params.collaborative_radius(),
            scalar_params.correction_radius()
        );
        assert_eq!(coupled_params.n(), n);
        assert_eq!(coupled_params.rows(), 1);
        assert_eq!(coupled_params.dimension(0), k);
        assert_eq!(coupled_params.dimensions(), &[k]);
        assert_eq!(coupled_params.b(), b);
        assert_eq!(coupled_params.redundancy(0), n - k);
        assert_eq!(coupled_params.total_redundancy(), n - k);
        assert_eq!(coupled_params.min_redundancy(), n - k);
        assert_eq!(coupled_params.max_redundancy(), n - k);

        let sent = common::random_codeword(&scalar_params, seed);
        let mut word = sent.clone();
        let mut state = seed ^ 0x1234;
        let pos = common::distinct_positions(n, errors, seed ^ 0x5678);
        common::inject::<F>(&mut word, &pos, &mut state);

        let scalar_dec = Decoder::new(scalar_params, BerlekampMassey);
        let mut scalar_scratch = scalar_dec.scratch().expect("scalar scratch");
        let syn = scalar_dec
            .syndromes_into(&word, &mut scalar_scratch)
            .expect("syndromes")
            .to_vec();

        let mut bm_out = KeyEquation::<F>::with_capacity(n - k + 1).expect("bm out");
        let mut eea_out = KeyEquation::<F>::with_capacity(n - k + 1).expect("eea out");
        let mut s_scratch = KeyEqScratch::<F>::with_capacity(n - k).expect("s scratch");
        BerlekampMassey
            .solve(&[&syn], &mut bm_out, &mut s_scratch)
            .expect("bm");
        Euclidean
            .solve(&[&syn], &mut eea_out, &mut s_scratch)
            .expect("eea");

        let mut c_out = CoupledKeyEquation::<F>::with_capacity(1, n - k).expect("c out");
        let mut c_scratch = CoupledKeyEqScratch::<F>::with_capacity(1, n - k).expect("c scratch");
        let r_bm = MultiSequenceBm
            .solve(&[&syn], &mut c_out, &mut c_scratch)
            .expect("msbm");
        assert_eq!(c_out.locator(), bm_out.locator());
        assert_eq!(c_out.evaluator(0), bm_out.evaluator());
        assert_eq!(c_out.locator_degree(), errors);
        assert_eq!(r_bm.rows(), 1);
        assert_eq!(r_bm.locator_degree(), errors);
        assert_eq!(r_bm.total_syndromes(), n - k);
        assert_eq!(r_bm.radius_budget(), (n - k) / 2);

        let r_pade = SimultaneousPade
            .solve(&[&syn], &mut c_out, &mut c_scratch)
            .expect("pade");
        assert_eq!(c_out.locator(), eea_out.locator());
        assert_eq!(c_out.evaluator(0), eea_out.evaluator());
        assert_eq!(c_out.report(), r_pade);
        assert_eq!(c_out.row_count(), 1);
        assert_eq!(c_out.evaluators().len(), 1);

        let mut w_scalar = word.clone();
        let mut w_bm = word.clone();
        let mut w_pade = word.clone();
        let o_scalar = scalar_dec
            .decode_into(&mut w_scalar, &mut scalar_scratch)
            .expect("scalar decode");
        let dec_bm = CoupledDecoder::new(coupled_params.clone(), MultiSequenceBm);
        let mut sc_bm = dec_bm.scratch().expect("dec bm scratch");
        let o_bm = dec_bm
            .decode_into(&mut [&mut w_bm], &mut sc_bm)
            .expect("coupled bm decode");
        let dec_pade = CoupledDecoder::new(coupled_params, SimultaneousPade);
        let mut sc_pade = dec_pade.scratch().expect("dec pade scratch");
        let o_pade = dec_pade
            .decode_into(&mut [&mut w_pade], &mut sc_pade)
            .expect("coupled pade decode");

        assert_eq!(w_bm, sent);
        assert_eq!(w_pade, sent);
        assert_eq!(w_scalar, sent);
        assert_eq!(o_bm.positions(), o_scalar.positions());
        assert_eq!(o_bm.row_magnitudes(0), o_scalar.magnitudes());
        assert_eq!(o_bm.all_magnitudes(), o_scalar.magnitudes());
        assert_eq!(o_bm.error_count(), o_scalar.error_count());
        assert_eq!(o_bm.row_count(), 1);
        assert_eq!(o_pade.positions(), o_scalar.positions());
        assert_eq!(o_pade.row_magnitudes(0), o_scalar.magnitudes());
        assert_eq!(o_pade.report().locator_degree(), errors);
    }

    // Even redundancy at full radius (2e == n - k) and odd redundancy.
    check::<Gf8B>(15, 9, 1, 3, 0x1001);
    check::<Gf8B>(16, 9, 0, 3, 0x1002);
    check::<Gf16>(31, 21, 1, 5, 0x1003);
    check::<Mersenne31>(15, 9, 1, 3, 0x1004);
}

#[test]
fn cross_checks_coupled_keyeq_solvers_on_gf49_odd_extension() {
    let mut state = 0x1F49_u64;
    let pts = support::<Gf49>(12, false);
    // Synthesize syndromes directly from 4 distinct error locators over GF(49):
    // S_j^(r) = sum_i e_{r,i} * X_i^{1+j} for j = 0..6 (sum_red = 12, t = 4).
    let xs = [pts[0], pts[2], pts[5], pts[9]];
    let mut syn0 = vec![Elem::<Gf49>::ZERO; 6];
    let mut syn1 = vec![Elem::<Gf49>::ZERO; 6];
    let mut expected_loc = Polynomial::<Gf49>::one().expect("one");
    for &x in &xs {
        expected_loc = expected_loc.multiply_x_plus(x.neg()).expect("factor");
        let e0 = common::nonzero_elem::<Gf49>(&mut state);
        let e1 = common::nonzero_elem::<Gf49>(&mut state);
        let mut p0 = e0.mul(x);
        let mut p1 = e1.mul(x);
        for j in 0..6 {
            syn0[j] = syn0[j].add(p0);
            syn1[j] = syn1[j].add(p1);
            p0 = p0.mul(x);
            p1 = p1.mul(x);
        }
    }
    let mut out_bm = CoupledKeyEquation::<Gf49>::with_capacity(2, 6).expect("out bm");
    let mut out_pade = CoupledKeyEquation::<Gf49>::with_capacity(2, 6).expect("out pade");
    let mut sc = CoupledKeyEqScratch::<Gf49>::with_capacity(2, 6).expect("sc");
    MultiSequenceBm
        .solve(&[&syn0, &syn1], &mut out_bm, &mut sc)
        .expect("bm gf49");
    SimultaneousPade
        .solve(&[&syn0, &syn1], &mut out_pade, &mut sc)
        .expect("pade gf49");
    assert_eq!(out_bm.locator(), out_pade.locator());
    assert_eq!(out_bm.evaluators(), out_pade.evaluators());
    assert_eq!(out_bm.locator_degree(), 4);
    // Check roots at X_i^{-1}.
    for &x in &xs {
        assert!(out_bm.locator().evaluate(x.inv()).is_zero());
    }
    let _ = expected_loc;
}

#[test]
fn single_row_simultaneous_reconstruct_matches_scalar_including_even_full_radius() {
    fn check<F: FieldBuffer + PartialEq>(
        m: usize,
        k: usize,
        t: usize,
        errors: usize,
        zero_support: bool,
        seed: u64,
    ) {
        let pts = support::<F>(m, zero_support);
        let modulus = plan_modulus::<F>(&pts);
        let mut state = seed;
        let msg = random_message::<F>(k, &mut state);
        let mut received: Vec<Elem<F>> = pts.iter().map(|&p| msg.evaluate(p)).collect();
        let err_pos = common::distinct_positions(m, errors, seed ^ 0x3333);
        for &pos in &err_pos {
            received[pos] = received[pos].add(common::nonzero_elem::<F>(&mut state));
        }
        let interp = interpolate_lagrange::<F>(&pts, &received).expect("interp");
        let scalar = reconstruct(&modulus, &interp, k, t).expect("scalar");
        let sim = reconstruct_simultaneous(&[modulus], &[interp], &[k], t).expect("sim");
        assert_eq!(sim.denominator, scalar.denominator);
        assert_eq!(sim.numerators, vec![scalar.numerator]);
        assert_eq!(
            sim.numerators[0]
                .divide_exact(&sim.denominator)
                .expect("exact div"),
            msg
        );
    }

    // Specifically includes l = 1, m = 6, k = 2, t = 2, e = 2 (even-redundancy boundary tie).
    check::<Gf8B>(6, 2, 2, 2, true, 0x2001);
    check::<Gf8B>(6, 2, 2, 2, false, 0x2002);
    check::<Gf8B>(7, 2, 2, 2, true, 0x2003);
    check::<Mersenne31>(6, 2, 2, 2, true, 0x2004);
    check::<Gf49>(8, 2, 3, 3, true, 0x2005);
}

#[test]
fn cross_checks_multi_sequence_bm_and_simultaneous_pade_across_fields() {
    fn check_collab<F: FieldBuffer + HasGenerator>(
        n: usize,
        dims: &[usize],
        b: usize,
        errors: usize,
        seed: u64,
    ) {
        let params = CoupledParams::<F>::new(n, dims, b);
        let rows = dims.len();
        let mut state = seed;
        let sent: Vec<Vec<u8>> = (0..rows)
            .map(|r| common::random_codeword(&params.row_params(r), seed + r as u64))
            .collect();
        let mut words = sent.clone();
        let err_pos = common::distinct_positions(n, errors, seed ^ 0xBEEF);
        for word in &mut words {
            common::inject::<F>(word, &err_pos, &mut state);
        }

        let dec_bm = CoupledDecoder::new(params.clone(), MultiSequenceBm);
        let dec_pade = CoupledDecoder::new(params.clone(), SimultaneousPade);
        let dec_ad = CoupledDecoder::new(params, CoupledAdaptive);
        let mut sc_bm = dec_bm.scratch().expect("sc bm");
        let mut sc_pade = dec_pade.scratch().expect("sc pade");
        let mut sc_ad = dec_ad.scratch().expect("sc ad");

        let word_refs: Vec<&[u8]> = words.iter().map(Vec::as_slice).collect();
        let syns = dec_bm
            .syndromes_into(&word_refs, &mut sc_bm)
            .expect("syndromes")
            .to_vec();
        let syn_refs: Vec<&[Elem<F>]> = syns.iter().map(Vec::as_slice).collect();

        let o_syn_bm = dec_bm
            .decode_syndromes_into(&syn_refs, &mut sc_bm)
            .expect("bm syn");
        let o_syn_pade = dec_pade
            .decode_syndromes_into(&syn_refs, &mut sc_pade)
            .expect("pade syn");
        assert_eq!(o_syn_bm.positions(), o_syn_pade.positions());
        assert_eq!(o_syn_bm.all_magnitudes(), o_syn_pade.all_magnitudes());

        let mut w_bm = words.clone();
        let mut w_pade = words.clone();
        let mut w_ad = words.clone();
        let mut refs_bm: Vec<&mut [u8]> = w_bm.iter_mut().map(Vec::as_mut_slice).collect();
        let mut refs_pade: Vec<&mut [u8]> = w_pade.iter_mut().map(Vec::as_mut_slice).collect();
        let mut refs_ad: Vec<&mut [u8]> = w_ad.iter_mut().map(Vec::as_mut_slice).collect();
        dec_bm.decode_into(&mut refs_bm, &mut sc_bm).expect("bm");
        dec_pade
            .decode_into(&mut refs_pade, &mut sc_pade)
            .expect("pade");
        dec_ad.decode_into(&mut refs_ad, &mut sc_ad).expect("ad");
        drop(refs_bm);
        drop(refs_pade);
        drop(refs_ad);
        assert_eq!(w_bm, sent);
        assert_eq!(w_pade, sent);
        assert_eq!(w_ad, sent);
    }

    // Beyond half-distance collaborative IRS decoding across l in {2, 4, 8}.
    check_collab::<Gf8B>(31, &[21, 21], 1, 6, 0x3001); // half=5, collab=6
    check_collab::<Gf8B>(31, &[19, 19, 19, 19], 1, 9, 0x3002); // half=6, collab=9
    check_collab::<Gf8B>(31, &[21; 8], 1, 8, 0x3003); // half=5, collab=8
    // Heterogeneous dimensions (unequal syndrome lengths).
    check_collab::<Gf16>(31, &[23, 19, 15], 1, 8, 0x3004); // red=(8,12,16), sum=36, t=9
    check_collab::<Mersenne31>(31, &[21, 21, 17], 1, 7, 0x3005); // red=(10,10,14), sum=34, t=8
    // Exercise CoupledAdaptive crossover (> 48 syndromes) onto SimultaneousPade.
    check_collab::<Gf16>(63, &[13, 13], 1, 30, 0x3007); // red=50 > 48
}

#[test]
fn coupled_errors_and_erasures_and_transactional_failure() {
    let params = CoupledParams::<Mersenne31>::new(24, &[16, 14], 1); // red=(8,10)
    let dec = CoupledDecoder::new(params.clone(), MultiSequenceBm);
    let mut scratch = dec.scratch().expect("scratch");
    let sent: Vec<Vec<u8>> = (0..2)
        .map(|r| common::random_codeword(&params.row_params(r), 0x4000 + r as u64))
        .collect();
    let mut words = sent.clone();
    let mut state = 0x4040_u64;
    let erased = [9_usize, 2, 15];
    let unflagged = [4_usize, 11, 20];
    // (sum_red - 2 * erasures) / 3 = (18 - 6) / 3 = 4 >= 3 unflagged errors.
    for word in &mut words {
        common::inject::<Mersenne31>(word, &erased, &mut state);
        common::inject::<Mersenne31>(word, &unflagged, &mut state);
    }
    let mut refs: Vec<&mut [u8]> = words.iter_mut().map(Vec::as_mut_slice).collect();
    let outcome = dec
        .decode_with_erasures_into(&mut refs, &erased, &mut scratch)
        .expect("mixed errors+erasures");
    assert_eq!(outcome.error_count(), 6);
    drop(refs);
    assert_eq!(words, sent);

    // Zero-error word with erasures leaves buffers untouched and reports 0 errors.
    let mut clean = sent.clone();
    let mut clean_refs: Vec<&mut [u8]> = clean.iter_mut().map(Vec::as_mut_slice).collect();
    let zero_out = dec
        .decode_with_erasures_into(&mut clean_refs, &erased, &mut scratch)
        .expect("clean with erasures");
    assert_eq!(zero_out.error_count(), 0);
    drop(clean_refs);
    assert_eq!(clean, sent);

    // Row 0 corrupted only at position 1; row 1 clean at position 1.
    let mut sparse = sent.clone();
    common::inject::<Mersenne31>(&mut sparse[0], &[1, 5], &mut state);
    common::inject::<Mersenne31>(&mut sparse[1], &[5], &mut state);
    let mut sparse_refs: Vec<&mut [u8]> = sparse.iter_mut().map(Vec::as_mut_slice).collect();
    let sparse_out = dec
        .decode_into(&mut sparse_refs, &mut scratch)
        .expect("sparse");
    assert_eq!(sparse_out.positions(), &[1, 5]);
    assert!(sparse_out.row_magnitudes(1)[0].is_zero());
    drop(sparse_refs);
    assert_eq!(sparse, sent);

    // TooManyErasures (> min_redundancy = 8) leaves buffers byte-for-byte untouched.
    let mut untouched = sent.clone();
    common::inject::<Mersenne31>(&mut untouched[0], &[0], &mut state);
    let before = untouched.clone();
    let too_many = [0_usize, 1, 2, 3, 4, 5, 6, 7, 8];
    let mut u_refs: Vec<&mut [u8]> = untouched.iter_mut().map(Vec::as_mut_slice).collect();
    assert_eq!(
        dec.decode_with_erasures_into(&mut u_refs, &too_many, &mut scratch)
            .unwrap_err(),
        DecodeError::TooManyErasures { count: 9, limit: 8 }
    );
    drop(u_refs);
    assert_eq!(untouched, before);

    // Repeated erasure index panics.
    assert_panics(std::panic::AssertUnwindSafe(|| {
        let mut r_words = sent.clone();
        let mut r_refs: Vec<&mut [u8]> = r_words.iter_mut().map(Vec::as_mut_slice).collect();
        let _ = dec.decode_with_erasures_into(&mut r_refs, &[2, 2], &mut scratch);
    }));
}

#[test]
fn simultaneous_reconstruct_heterogeneous_and_zero_support_and_mult() {
    let m0 = 10_usize;
    let m1 = 8_usize;
    let k0 = 3_usize;
    let k1 = 2_usize;
    // sum_red = (10 - 3) + (8 - 2) = 13, (2 + 1) * t <= 13 => t = 4.
    let t = 4_usize;
    let pts0 = support::<Gf8B>(m0, true);
    let pts1 = support::<Gf8B>(m1, true);
    let mod0 = plan_modulus::<Gf8B>(&pts0);
    let mod1 = plan_modulus::<Gf8B>(&pts1);
    let mut state = 0x5001_u64;
    let f0 = random_message::<Gf8B>(k0, &mut state);
    let f1 = random_message::<Gf8B>(k1, &mut state);
    let mut r0: Vec<Elem<Gf8B>> = pts0.iter().map(|&p| f0.evaluate(p)).collect();
    let mut r1: Vec<Elem<Gf8B>> = pts1.iter().map(|&p| f1.evaluate(p)).collect();
    // Include alpha_i = 0 as one of the shared error locations so E(0) = 0!
    let err_pos = [0_usize, 2, 5, 7];
    for &pos in &err_pos {
        r0[pos] = r0[pos].add(common::nonzero_elem::<Gf8B>(&mut state));
        r1[pos] = r1[pos].add(common::nonzero_elem::<Gf8B>(&mut state));
    }
    let i0 = interpolate_lagrange::<Gf8B>(&pts0, &r0).expect("i0");
    let i1 = interpolate_lagrange::<Gf8B>(&pts1, &r1).expect("i1");

    let res = reconstruct_simultaneous(
        &[mod0.clone(), mod1.clone()],
        &[i0.clone(), i1.clone()],
        &[k0, k1],
        t,
    )
    .expect("heterogeneous simultaneous reconstruct");
    assert_eq!(res.denominator.coefficient(0), Elem::<Gf8B>::ZERO);
    assert_eq!(
        res.denominator.leading_coefficient(),
        Some(Elem::<Gf8B>::ONE)
    );
    assert!(res.denominator.degree().expect("nonzero") <= t);
    assert_eq!(
        res.numerators[0]
            .divide_exact(&res.denominator)
            .expect("f0"),
        f0
    );
    assert_eq!(
        res.numerators[1]
            .divide_exact(&res.denominator)
            .expect("f1"),
        f1
    );

    let mut out = SimultaneousReconstruction::<Gf8B>::with_capacity(2, m0).expect("out");
    let mut scratch = SimultaneousScratch::<Gf8B>::with_capacity(2, m0).expect("scratch");
    reconstruct_simultaneous_into(
        &[mod0.clone(), mod1.clone()],
        &[i0, i1],
        &[k0, k1],
        t,
        &mut out,
        &mut scratch,
    )
    .expect("into");
    assert_eq!(out, res);

    // Zero interpolants and t = 0 endpoints (preserving `out` on error).
    let zero = Polynomial::<Gf8B>::zero();
    reconstruct_simultaneous_into(
        &[mod0.clone(), mod1.clone()],
        &[zero.clone(), zero.clone()],
        &[k0, k1],
        t,
        &mut out,
        &mut scratch,
    )
    .expect("zero");
    assert!(out.denominator.is_one());
    assert!(out.numerators.iter().all(Polynomial::is_zero));

    let low0 = random_message::<Gf8B>(k0, &mut state);
    let low1 = random_message::<Gf8B>(k1, &mut state);
    reconstruct_simultaneous_into(
        &[mod0.clone(), mod1.clone()],
        &[low0.clone(), low1.clone()],
        &[k0, k1],
        0,
        &mut out,
        &mut scratch,
    )
    .expect("t=0 ok");
    assert_eq!(out.numerators, vec![low0, low1]);
    let saved = out.clone();
    let too_high = random_message::<Gf8B>(k1 + 1, &mut state);
    assert_eq!(
        reconstruct_simultaneous_into(
            &[mod0.clone(), mod1.clone()],
            &[zero.clone(), too_high],
            &[k0, k1],
            0,
            &mut out,
            &mut scratch,
        ),
        Err(ReconstructionError::Undecodable)
    );
    assert_eq!(out, saved);

    // Precondition panic when (l + 1) * t > sum_r (deg M_r - k_r).
    assert_panics(|| {
        let _ = reconstruct_simultaneous(&[mod0, mod1], &[zero.clone(), zero], &[k0, k1], 5);
    });
}

#[test]
fn rank_deficient_proportional_rows_beyond_half_distance_are_rejected_cleanly() {
    // l = 2, m = 8, k = 2, t = 4, e = 4 with proportional (rank-1) error rows:
    // must return Ambiguous (or never silently miscorrect).
    let (m, k, t) = (8_usize, 2_usize, 4_usize);
    let pts = support::<Gf8B>(m, false);
    let modulus = plan_modulus::<Gf8B>(&pts);
    let mut saw_reject = false;
    for seed in 0..64u64 {
        let mut state = 0x7000 + seed;
        let f0 = random_message::<Gf8B>(k, &mut state);
        let f1 = random_message::<Gf8B>(k, &mut state);
        let scale = common::nonzero_elem::<Gf8B>(&mut state);
        let mut r0: Vec<Elem<Gf8B>> = pts.iter().map(|&p| f0.evaluate(p)).collect();
        let mut r1: Vec<Elem<Gf8B>> = pts.iter().map(|&p| f1.evaluate(p)).collect();
        let err_pos = common::distinct_positions(m, t, 0x8000 + seed);
        for &pos in &err_pos {
            let e = common::nonzero_elem::<Gf8B>(&mut state);
            r0[pos] = r0[pos].add(e);
            r1[pos] = r1[pos].add(e.mul(scale));
        }
        let i0 = interpolate_lagrange::<Gf8B>(&pts, &r0).expect("i0");
        let i1 = interpolate_lagrange::<Gf8B>(&pts, &r1).expect("i1");
        match reconstruct_simultaneous(&[modulus.clone(), modulus.clone()], &[i0, i1], &[k, k], t) {
            Err(ReconstructionError::Ambiguous | ReconstructionError::Undecodable) => {
                saw_reject = true;
            }
            Ok(res) => {
                let d0 = res.numerators[0].divide_exact(&res.denominator);
                let d1 = res.numerators[1].divide_exact(&res.denominator);
                match (d0, d1) {
                    (Ok(m0), Ok(m1)) => {
                        assert_eq!(m0, f0, "seed {seed} silently corrupted f0");
                        assert_eq!(m1, f1, "seed {seed} silently corrupted f1");
                    }
                    _ => saw_reject = true,
                }
            }
            Err(other) => panic!("unexpected error: {other}"),
        }
    }
    assert!(
        saw_reject,
        "expected rank-deficient proportional cases to reject cleanly (never silently corrupt)"
    );

    // Same check on CoupledDecoder with SimultaneousPade beyond half-distance.
    let params = CoupledParams::<Gf8B>::new(12, &[6, 6], 1); // red=(6,6), half=3, collab=4
    let dec = CoupledDecoder::new(params.clone(), SimultaneousPade);
    let mut scratch = dec.scratch().expect("scratch");
    let mut saw_dec_reject = false;
    for seed in 0..32u64 {
        let sent0 = common::random_codeword(&params.row_params(0), 0x9000 + seed);
        let sent1 = common::random_codeword(&params.row_params(1), 0x9100 + seed);
        let mut w0 = sent0.clone();
        let mut w1 = sent1.clone();
        let mut state = 0x9200 + seed;
        let err_pos = common::distinct_positions(12, 4, 0x9300 + seed);
        let scale = common::nonzero_elem::<Gf8B>(&mut state);
        for &pos in &err_pos {
            let e = common::nonzero_elem::<Gf8B>(&mut state);
            let off = pos * Gf8B::BYTES;
            let c0 = Gf8B::decode(&w0[off..off + Gf8B::BYTES]);
            let c1 = Gf8B::decode(&w1[off..off + Gf8B::BYTES]);
            Gf8B::encode(&mut w0[off..off + Gf8B::BYTES], c0.add(e));
            Gf8B::encode(&mut w1[off..off + Gf8B::BYTES], c1.add(e.mul(scale)));
        }
        let before0 = w0.clone();
        let before1 = w1.clone();
        match dec.decode_into(&mut [&mut w0, &mut w1], &mut scratch) {
            Ok(_) => {
                assert_eq!(w0, sent0, "seed {seed} corrupted row 0");
                assert_eq!(w1, sent1, "seed {seed} corrupted row 1");
            }
            Err(err) => {
                saw_dec_reject = true;
                assert!(
                    matches!(
                        err,
                        DecodeError::Ambiguous
                            | DecodeError::TooManyErrors { .. }
                            | DecodeError::DegreeMismatch { .. }
                            | DecodeError::Inconsistent
                    ),
                    "unexpected error {err}"
                );
                assert_eq!(w0, before0);
                assert_eq!(w1, before1);
            }
        }
    }
    assert!(
        saw_dec_reject,
        "expected proportional beyond-half-distance cases to reject"
    );
}

#[test]
fn coupled_limits_display_and_geometry_panics() {
    let lim = CoupledLimits::default()
        .with_max_rows(2)
        .with_max_workspace_bytes(1024);
    assert_eq!(lim.max_rows(), 2);
    assert_eq!(lim.max_workspace_bytes(), 1024);

    let p3 = CoupledParams::<Gf8B>::new(15, &[11, 11, 11], 1);
    let d3 = CoupledDecoder::new(p3, CoupledAdaptive);
    assert!(d3.scratch_with_limits(lim).is_err());

    let p_big = CoupledParams::<Gf8B>::new(200, &[100, 100], 1);
    let d_big = CoupledDecoder::new(p_big, CoupledAdaptive);
    assert!(d_big.scratch_with_limits(lim).is_err());

    assert_eq!(
        DecodeError::Ambiguous.to_string(),
        "ambiguous coupled decoding solution"
    );
    assert_eq!(
        ReconstructionError::Ambiguous.to_string(),
        "simultaneous reconstruction solution is not unique"
    );

    assert_panics(|| {
        let _ = CoupledParams::<Gf8B>::new(15, &[], 1);
    });
    assert_panics(|| {
        let _ = CoupledParams::<Gf8B>::new(15, &[0], 1);
    });
    assert_panics(|| {
        let _ = CoupledParams::<Gf8B>::new(15, &[16], 1);
    });
    assert_panics(|| {
        let _ = CoupledParams::<Gf8B>::new(256, &[10], 1);
    });
    assert_panics(|| {
        let _ = CoupledParams::<Gf8B>::new(15, &[10], 255);
    });
}

#[test]
fn coupled_edge_paths_zero_empty_rows_heap_slices_and_rejects() {
    // Debug formatting on CoupledParams.
    let p = CoupledParams::<Gf8B>::new(15, &[11, 15], 1);
    assert!(format!("{p:?}").contains("CoupledParams"));
    let dec = CoupledDecoder::new(p.clone(), MultiSequenceBm);
    assert_eq!(dec.params(), &p);
    let mut sc = dec.scratch().expect("scratch");
    let clean = vec![0_u8; 15];
    let mut w0 = clean.clone();
    let mut w1 = clean.clone();
    let o0 = dec
        .decode_into(&mut [&mut w0, &mut w1], &mut sc)
        .expect("zero word");
    assert_eq!(o0.error_count(), 0);
    let o1 = dec
        .decode_with_erasures_into(&mut [&mut w0, &mut w1], &[], &mut sc)
        .expect("empty erasures");
    assert_eq!(o1.error_count(), 0);

    // Direct MultiSequenceBm & SimultaneousPade with empty row + all-zero row + large (>32 byte) mul_add.
    let mut out = CoupledKeyEquation::<Gf8B>::with_capacity(2, 40).expect("out");
    let mut ke_sc = CoupledKeyEqScratch::<Gf8B>::with_capacity(2, 40).expect("sc");
    let zero_seq = [Elem::<Gf8B>::ZERO; 8];
    let empty_seq: &[Elem<Gf8B>] = &[];
    let r_z_bm = MultiSequenceBm
        .solve(&[&zero_seq, empty_seq], &mut out, &mut ke_sc)
        .expect("zero bm");
    let r_z_pade = SimultaneousPade
        .solve(&[&zero_seq, empty_seq], &mut out, &mut ke_sc)
        .expect("zero pade");
    assert_eq!(r_z_bm, r_z_pade);
    assert_eq!(r_z_bm.locator_degree(), 0);

    // Nonzero row paired with empty row (`N_1 == 0`) must not falsely trigger Ambiguous.
    let p_one = RsParams::<Gf8B>::new(15, 7, 1);
    let sent = common::random_codeword(&p_one, 0xABCD);
    let mut corrupted = sent.clone();
    let mut st = 0xABCE_u64;
    common::inject::<Gf8B>(&mut corrupted, &[2, 5, 9], &mut st);
    let s_dec = Decoder::new(p_one, BerlekampMassey);
    let mut s_sc = s_dec.scratch().expect("s sc");
    let syn = s_dec
        .syndromes_into(&corrupted, &mut s_sc)
        .expect("syn")
        .to_vec();
    let mut o_bm = CoupledKeyEquation::<Gf8B>::with_capacity(2, 8).expect("o bm");
    let mut o_pade = CoupledKeyEquation::<Gf8B>::with_capacity(2, 8).expect("o pade");
    let mut k_sc = CoupledKeyEqScratch::<Gf8B>::with_capacity(2, 8).expect("k sc");
    // 3 errors over [8, 0] -> budget = 8 / 3 = 2, so TooManyErrors; 2 errors succeeds.
    let mut c2 = sent.clone();
    common::inject::<Gf8B>(&mut c2, &[1, 6], &mut st);
    let syn2 = s_dec.syndromes_into(&c2, &mut s_sc).expect("syn2").to_vec();
    MultiSequenceBm
        .solve(&[&syn2, empty_seq], &mut o_bm, &mut k_sc)
        .expect("bm with empty row");
    SimultaneousPade
        .solve(&[&syn2, empty_seq], &mut o_pade, &mut k_sc)
        .expect("pade with empty row");
    assert_eq!(o_bm.locator(), o_pade.locator());
    assert!(o_bm.evaluator(1).is_zero());
    assert!(o_pade.evaluator(1).is_zero());
    assert!(matches!(
        MultiSequenceBm.solve(&[&syn, empty_seq], &mut o_bm, &mut k_sc),
        Err(DecodeError::TooManyErrors { .. })
    ));
    assert!(matches!(
        SimultaneousPade.solve(&[&syn, empty_seq], &mut o_pade, &mut k_sc),
        Err(DecodeError::TooManyErrors { .. })
    ));

    // Exercise MultiSequenceBm SIMD `ops::mul_add` path (`len >= 32`).
    let p_big = CoupledParams::<Gf8B>::new(63, &[23, 23], 1); // red=40
    let big_dec = CoupledDecoder::new(p_big.clone(), MultiSequenceBm);
    let mut big_sc = big_dec.scratch().expect("big sc");
    let big_sent0 = common::random_codeword(&p_big.row_params(0), 0xBEE1);
    let big_sent1 = common::random_codeword(&p_big.row_params(1), 0xBEE2);
    let mut bw0 = big_sent0.clone();
    let mut bw1 = big_sent1.clone();
    let bpos = common::distinct_positions(63, 22, 0xBEE3);
    common::inject::<Gf8B>(&mut bw0, &bpos, &mut st);
    common::inject::<Gf8B>(&mut bw1, &bpos, &mut st);
    big_dec
        .decode_into(&mut [&mut bw0, &mut bw1], &mut big_sc)
        .expect("big msbm decode");
    assert_eq!(bw0, big_sent0);
    assert_eq!(bw1, big_sent1);

    // Exercise >32 rows (`solve_slices` heap fallback).
    let p33 = CoupledParams::<Gf8B>::new(15, &[11; 33], 1);
    let d33 = CoupledDecoder::new(p33, MultiSequenceBm);
    let mut sc33 = d33.scratch().expect("sc33");
    let mut rows33: Vec<Vec<u8>> = (0..33).map(|_| vec![0_u8; 15]).collect();
    for row in &mut rows33 {
        common::inject::<Gf8B>(row, &[1, 4], &mut st);
    }
    let mut refs33: Vec<&mut [u8]> = rows33.iter_mut().map(Vec::as_mut_slice).collect();
    d33.decode_into(&mut refs33, &mut sc33)
        .expect("33-row decode");
    drop(refs33);
    assert!(rows33.iter().all(|r| r.iter().all(|&b| b == 0)));

    // Exercise `Ambiguous` / `TooManyErrors` / `Inconsistent` on arbitrary random syndromes.
    let mut saw_amb_bm = false;
    let mut saw_amb_pade = false;
    for seed in 0..80u64 {
        let mut s = 0xCAFE_0000 + seed;
        let a: Vec<Elem<Gf8B>> = (0..8).map(|_| common::noise_elem::<Gf8B>(&mut s)).collect();
        let b: Vec<Elem<Gf8B>> = (0..8).map(|_| common::noise_elem::<Gf8B>(&mut s)).collect();
        let r1 = MultiSequenceBm.solve(&[&a, &b], &mut o_bm, &mut k_sc);
        let r2 = SimultaneousPade.solve(&[&a, &b], &mut o_pade, &mut k_sc);
        assert_eq!(
            r1, r2,
            "seed {seed} mismatch between MultiSequenceBm and SimultaneousPade"
        );
        if matches!(r1, Err(DecodeError::Ambiguous)) {
            saw_amb_bm = true;
        }
        if matches!(r2, Err(DecodeError::Ambiguous)) {
            saw_amb_pade = true;
        }
    }
    assert_eq!(saw_amb_bm, saw_amb_pade);

    // Exercise zero-redundancy CoupledDecoder (`max_redundancy == 0`).
    let p0 = CoupledParams::<Gf8B>::new(7, &[7, 7], 1);
    let d0 = CoupledDecoder::new(p0, MultiSequenceBm);
    let mut sc0 = d0.scratch().expect("sc0");
    let mut z0 = vec![0_u8; 7];
    let mut z1 = vec![0_u8; 7];
    assert_eq!(
        d0.decode_into(&mut [&mut z0, &mut z1], &mut sc0)
            .expect("zero red")
            .error_count(),
        0
    );

    // Exercise CoupledDecoder::decode_into on a random undecodable word (leaves buffers intact).
    let p_err = CoupledParams::<Gf8B>::new(15, &[9, 9], 1);
    let d_err = CoupledDecoder::new(p_err, MultiSequenceBm);
    let mut sc_err = d_err.scratch().expect("sc err");
    let mut e0 = vec![0_u8; 15];
    let mut e1 = vec![0_u8; 15];
    let mut s_err = 0xDEAD_BEEF_u64;
    common::inject::<Gf8B>(&mut e0, &[0, 2, 4, 6, 8, 10], &mut s_err);
    common::inject::<Gf8B>(&mut e1, &[1, 3, 5, 7, 9, 11], &mut s_err);
    let saved0 = e0.clone();
    let saved1 = e1.clone();
    assert!(
        d_err
            .decode_into(&mut [&mut e0, &mut e1], &mut sc_err)
            .is_err()
    );
    assert_eq!(e0, saved0);
    assert_eq!(e1, saved1);

    // Exercise `CoupledKeyEquation::with_capacity(0, ..)` / `CoupledKeyEqScratch::with_capacity(0, ..)` panics.
    assert_panics(|| {
        let _ = CoupledKeyEquation::<Gf8B>::with_capacity(0, 4);
    });
    assert_panics(|| {
        let _ = CoupledKeyEqScratch::<Gf8B>::with_capacity(0, 4);
    });
    assert_panics(|| {
        let _ = SimultaneousScratch::<Gf8B>::with_capacity(0, 4);
    });

    // Random undecodable inputs exercise `reconstruct_simultaneous` reject branches.
    let pts = support::<Gf8B>(8, false);
    let modulus = plan_modulus::<Gf8B>(&pts);
    let mut state = 0xE123_u64;
    let mut saw_sim_reject = false;
    for _ in 0..40 {
        let y0: Vec<Elem<Gf8B>> = (0..8)
            .map(|_| common::noise_elem::<Gf8B>(&mut state))
            .collect();
        let y1: Vec<Elem<Gf8B>> = (0..8)
            .map(|_| common::noise_elem::<Gf8B>(&mut state))
            .collect();
        let i0 = interpolate_lagrange::<Gf8B>(&pts, &y0).expect("i0");
        let i1 = interpolate_lagrange::<Gf8B>(&pts, &y1).expect("i1");
        if let Err(err) =
            reconstruct_simultaneous(&[modulus.clone(), modulus.clone()], &[i0, i1], &[3, 3], 2)
        {
            assert!(matches!(
                err,
                ReconstructionError::Undecodable | ReconstructionError::Ambiguous
            ));
            saw_sim_reject = true;
        }
    }
    assert!(saw_sim_reject);

    // Geometry panics for `reconstruct_simultaneous` and `CoupledDecoder`.
    let zero = Polynomial::<Gf8B>::zero();
    let one = Polynomial::<Gf8B>::one().expect("one");
    assert_panics(|| {
        let _ = reconstruct_simultaneous::<Gf8B>(&[], &[], &[], 0);
    });
    assert_panics(|| {
        let _ = reconstruct_simultaneous(std::slice::from_ref(&modulus), &[], &[3], 0);
    });
    assert_panics(|| {
        let _ = reconstruct_simultaneous(
            std::slice::from_ref(&modulus),
            std::slice::from_ref(&zero),
            &[],
            0,
        );
    });
    assert_panics(|| {
        let _ = reconstruct_simultaneous(
            std::slice::from_ref(&zero),
            std::slice::from_ref(&zero),
            &[1],
            0,
        );
    });
    assert_panics(|| {
        let _ = reconstruct_simultaneous(&[one], std::slice::from_ref(&zero), &[1], 0);
    });
    assert_panics(|| {
        let _ = reconstruct_simultaneous(
            std::slice::from_ref(&modulus),
            std::slice::from_ref(&zero),
            &[0],
            0,
        );
    });
    assert_panics(|| {
        let _ = reconstruct_simultaneous(
            std::slice::from_ref(&modulus),
            std::slice::from_ref(&modulus),
            &[3],
            0,
        );
    });
    assert_panics(|| {
        let mut sc_bad = SimultaneousScratch::<Gf8B>::with_capacity(2, 8).expect("sc");
        let mut out_bad = SimultaneousReconstruction::<Gf8B>::with_capacity(1, 8).expect("out");
        let _ = reconstruct_simultaneous_into(
            std::slice::from_ref(&modulus),
            std::slice::from_ref(&zero),
            &[3],
            0,
            &mut out_bad,
            &mut sc_bad,
        );
    });
    assert_panics(|| {
        let mut sc_bad = SimultaneousScratch::<Gf8B>::with_capacity(1, 8).expect("sc");
        let mut out_bad = SimultaneousReconstruction::<Gf8B>::with_capacity(2, 8).expect("out");
        let _ = reconstruct_simultaneous_into(
            std::slice::from_ref(&modulus),
            &[zero],
            &[3],
            0,
            &mut out_bad,
            &mut sc_bad,
        );
    });

    // CoupledKeyEquation / CoupledDecoder panic paths and erasure-mode reject.
    assert_panics(|| {
        let mut o = CoupledKeyEquation::<Gf8B>::with_capacity(1, 4).expect("o");
        let mut s = CoupledKeyEqScratch::<Gf8B>::with_capacity(1, 4).expect("s");
        let _ = MultiSequenceBm.solve(&[], &mut o, &mut s);
    });
    assert_panics(|| {
        let mut o = CoupledKeyEquation::<Gf8B>::with_capacity(1, 4).expect("o");
        let mut s = CoupledKeyEqScratch::<Gf8B>::with_capacity(2, 4).expect("s");
        let _ = MultiSequenceBm.solve(&[&[]], &mut o, &mut s);
    });
    assert_panics(|| {
        let mut o = CoupledKeyEquation::<Gf8B>::with_capacity(2, 4).expect("o");
        let mut s = CoupledKeyEqScratch::<Gf8B>::with_capacity(1, 4).expect("s");
        let _ = MultiSequenceBm.solve(&[&[]], &mut o, &mut s);
    });
    assert_panics(|| {
        let mut o = CoupledKeyEquation::<Gf8B>::with_capacity(1, 2).expect("o");
        let mut s = CoupledKeyEqScratch::<Gf8B>::with_capacity(1, 2).expect("s");
        let seq = [Elem::<Gf8B>::ONE; 3];
        let _ = MultiSequenceBm.solve(&[&seq], &mut o, &mut s);
    });
    assert_panics(|| {
        let pd = CoupledParams::<Gf8B>::new(15, &[11], 1);
        let dd = CoupledDecoder::new(pd, MultiSequenceBm);
        let mut sd = dd.scratch().expect("sd");
        let _ = dd.syndromes_into(&[], &mut sd);
    });
    assert_panics(|| {
        let pd = CoupledParams::<Gf8B>::new(15, &[11], 1);
        let dd = CoupledDecoder::new(pd, MultiSequenceBm);
        let mut sd = dd.scratch().expect("sd");
        let _ = dd.decode_syndromes_into(&[], &mut sd);
    });
    assert_panics(|| {
        let pd = CoupledParams::<Gf8B>::new(15, &[11], 1);
        let dd = CoupledDecoder::new(pd, MultiSequenceBm);
        let mut sd = dd.scratch().expect("sd");
        let _ = dd.decode_syndromes_into(&[&[]], &mut sd);
    });
    assert_panics(|| {
        let pd = CoupledParams::<Gf8B>::new(15, &[11], 1);
        let dd = CoupledDecoder::new(pd, MultiSequenceBm);
        let mut sd = dd.scratch().expect("sd");
        let mut buf = vec![0_u8; 15];
        let _ = dd.decode_with_erasures_into(&mut [&mut buf], &[99], &mut sd);
    });
    assert_panics(|| {
        let pd = CoupledParams::<Gf8B>::new(15, &[11], 1);
        let dd = CoupledDecoder::new(pd, MultiSequenceBm);
        let mut sd = dd.scratch().expect("sd");
        let mut buf = vec![0_u8; 14];
        let _ = dd.decode_with_erasures_into(&mut [&mut buf], &[], &mut sd);
    });
    assert_panics(|| {
        let pd = CoupledParams::<Gf8B>::new(15, &[11], 1);
        let dd = CoupledDecoder::new(pd, MultiSequenceBm);
        let mut sd = dd.scratch().expect("sd");
        let _ = dd.decode_with_erasures_into(&mut [], &[], &mut sd);
    });
    assert_panics(|| {
        let pd = CoupledParams::<Gf8B>::new(15, &[11], 1);
        let dd = CoupledDecoder::new(pd, MultiSequenceBm);
        let mut sd = dd.scratch().expect("sd");
        let mut buf = vec![0_u8; 15];
        let _ = dd.decode_with_erasures_into(&mut [&mut buf], &[0; 16], &mut sd);
    });
    assert_panics(|| {
        let p_a = CoupledParams::<Gf8B>::new(15, &[11], 1);
        let p_b = CoupledParams::<Gf8B>::new(15, &[9], 1);
        let da = CoupledDecoder::new(p_a, MultiSequenceBm);
        let db = CoupledDecoder::new(p_b, MultiSequenceBm);
        let mut sb = db.scratch().expect("sb");
        let mut buf = vec![0_u8; 15];
        let _ = da.decode_into(&mut [&mut buf], &mut sb);
    });

    // Odd-characteristic p=7 with degree >= 7 hits the char-p zero derivative multiplier branch.
    type F7 = FiniteField<7, 1>;
    let syn_f7_a: Vec<Elem<F7>> = [0_u64, 0, 0, 1]
        .into_iter()
        .map(Elem::<F7>::from_raw)
        .collect();
    let syn_f7_b: Vec<Elem<F7>> = [0_u64, 0, 0, 2]
        .into_iter()
        .map(Elem::<F7>::from_raw)
        .collect();
    let mut o7 = CoupledKeyEquation::<F7>::with_capacity(2, 4).expect("o7");
    let mut s7 = CoupledKeyEqScratch::<F7>::with_capacity(2, 4).expect("s7");
    let _ = MultiSequenceBm.solve(&[&syn_f7_a, &syn_f7_b], &mut o7, &mut s7);
    let _ = SimultaneousPade.solve(&[&syn_f7_a, &syn_f7_b], &mut o7, &mut s7);

    // Search tiny GF(7) syndromes for Ambiguous, TooManyErrors, and Inconsistent branches.
    let mut saw_amb = false;
    let mut saw_too_many = false;
    let mut saw_inconsistent = false;
    for s0 in 0_u64..7 {
        for s1 in 0_u64..7 {
            for s2 in 0_u64..7 {
                for s3 in 0_u64..7 {
                    let a = [
                        Elem::<F7>::from_raw(s0),
                        Elem::<F7>::from_raw(s1),
                        Elem::<F7>::from_raw(s2),
                        Elem::<F7>::from_raw(s3),
                    ];
                    let b = [
                        Elem::<F7>::from_raw((s1 + 1) % 7),
                        Elem::<F7>::from_raw((s2 + 2) % 7),
                        Elem::<F7>::from_raw((s3 + 3) % 7),
                        Elem::<F7>::from_raw((s0 + 4) % 7),
                    ];
                    let r1 = MultiSequenceBm.solve(&[&a, &b], &mut o7, &mut s7);
                    let r2 = SimultaneousPade.solve(&[&a, &b], &mut o7, &mut s7);
                    assert_eq!(r1, r2);
                    match r1 {
                        Err(DecodeError::Ambiguous) => saw_amb = true,
                        Err(DecodeError::TooManyErrors { .. }) => saw_too_many = true,
                        Err(DecodeError::Inconsistent) => saw_inconsistent = true,
                        _ => {}
                    }
                    if saw_amb && saw_too_many && saw_inconsistent {
                        break;
                    }
                }
                if saw_amb && saw_too_many && saw_inconsistent {
                    break;
                }
            }
            if saw_amb && saw_too_many && saw_inconsistent {
                break;
            }
        }
        if saw_amb && saw_too_many && saw_inconsistent {
            break;
        }
    }
    assert!(saw_too_many || saw_amb || saw_inconsistent);

    // CoupledDecoder TooManyErrors with erasures > 0.
    let p_er = CoupledParams::<Gf8B>::new(15, &[9, 9], 1); // red=(6,6), sum=12
    let d_er = CoupledDecoder::new(p_er, MultiSequenceBm);
    let mut sc_er = d_er.scratch().expect("sc er");
    let mut w_er0 = vec![0_u8; 15];
    let mut w_er1 = vec![0_u8; 15];
    let mut st_er = 0x5151_u64;
    common::inject::<Gf8B>(&mut w_er0, &[0, 2, 4, 6, 8], &mut st_er);
    common::inject::<Gf8B>(&mut w_er1, &[1, 3, 5, 7, 9], &mut st_er);
    let _ = d_er.decode_with_erasures_into(&mut [&mut w_er0, &mut w_er1], &[0, 1], &mut sc_er);
}
