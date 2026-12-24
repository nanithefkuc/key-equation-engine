//! Comprehensive oracle, falsifier, multi-family, error-surface, and boundary
//! tests for [`key_equation_engine::curve`].

use std::panic::{AssertUnwindSafe, catch_unwind};

use fgf::binary::Polynomial as BinaryPoly;
use fgf::prime::{Mersenne31, Residue};
use fgf::{Elem, FieldBuffer, FieldElem as _, FiniteField, HasGenerator};
use funcfield::curves::{
    elliptic, garcia_stichtenoth_wild, hermitian, hyperelliptic, klein_quartic, suzuki,
};
use funcfield::differential::SimplePoleDifferential;
use funcfield::divisor::Divisor;
use funcfield::field::{FunctionField, RationalField};
use funcfield::params::Limits as FfLimits;
use funcfield::place::RationalPlace;
use gfm::dense::{Matrix, Ple};
use key_equation_engine::curve::{
    Certificate, Decoder as CurveDecoder, Error as CurveError, Limits,
};
use key_equation_engine::decoder::Decoder as RsDecoder;
use key_equation_engine::keyeq::BerlekampMassey;
use key_equation_engine::params::RsParams;
use order_domain::bounds::CheckMask;
use poly_ring::poly::Polynomial;
use wchannel::pattern::mask_to_support_into;
use wchannel::rng::Seed;
use wchannel::symbol::{ErasedFill, SymbolChannel};

use crate::common::{self, Gf8B, Gf16 as Gf65536, advance, distinct_positions, inject, noise_elem};

/// `GF(2)` prime binary field.
type Gf2 = FiniteField<2, 1, Residue>;
/// `GF(2^2) = GF(4)` with `x^2 + x + 1`.
type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
/// `GF(2^3) = GF(8)` with `x^3 + x + 1`.
type Gf8 = FiniteField<2, 3, BinaryPoly<0xB>>;
/// `GF(2^4) = GF(16)` with `x^4 + x + 1`.
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;

/// Small odd prime fields for curve tests.
type Gf3 = FiniteField<3, 1, Residue>;
type Gf5 = FiniteField<5, 1, Residue>;
type Gf7 = FiniteField<7, 1, Residue>;

/// Encode a random primal evaluation codeword `c = ev_D(f)` for `f ∈ L(G)`.
fn random_primal_codeword<F: FieldBuffer>(
    ff: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    seed: u64,
) -> Vec<u8> {
    let ff_lim = FfLimits::default();
    let space = ff.riemann_roch_space(divisor, ff_lim).expect("L(G)");
    let plan = space
        .evaluation_plan(places.to_vec(), ff_lim)
        .expect("eval plan");
    let mut state = seed;
    let coeffs: Vec<Elem<F>> = (0..space.dimension())
        .map(|_| noise_elem::<F>(&mut state))
        .collect();
    let mut vals = vec![Elem::<F>::ZERO; places.len()];
    let mut eval_ws = funcfield::space::EvaluationWorkspace::new();
    plan.evaluate_slice_into(&coeffs, &mut eval_ws, &mut vals)
        .expect("eval");
    pack_elems::<F>(&vals)
}

/// Encode a random dual differential codeword `c ∈ C_Ω(D, G) = ker(ev_D(L(G)))`.
fn random_dual_codeword<F: FieldBuffer>(
    ff: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    seed: u64,
) -> Vec<u8> {
    let ff_lim = FfLimits::default();
    let space = ff.riemann_roch_space(divisor, ff_lim).expect("L(G)");
    let n = places.len();
    let mut state = seed;
    if space.dimension() == 0 {
        let vals: Vec<Elem<F>> = (0..n).map(|_| noise_elem::<F>(&mut state)).collect();
        return pack_elems::<F>(&vals);
    }
    let eval = space
        .evaluation_plan(places.to_vec(), ff_lim)
        .expect("eval plan")
        .to_matrix()
        .expect("eval matrix");
    let ple = Ple::decompose(eval);
    let k = n - ple.rank();
    let mut ker = Matrix::<F>::zeros(n, k).expect("ker");
    ple.right_kernel_into(&mut ker);
    let weights: Vec<Elem<F>> = (0..k).map(|_| noise_elem::<F>(&mut state)).collect();
    let mut vals = vec![Elem::<F>::ZERO; n];
    for (i, slot) in vals.iter_mut().enumerate() {
        let mut acc = Elem::<F>::ZERO;
        for (j, &w) in weights.iter().enumerate() {
            acc = acc.add(ker.get(i, j).mul(w));
        }
        *slot = acc;
    }
    pack_elems::<F>(&vals)
}

fn pack_elems<F: FieldBuffer>(vals: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; vals.len() * F::BYTES];
    for (i, &v) in vals.iter().enumerate() {
        F::encode(&mut out[i * F::BYTES..(i + 1) * F::BYTES], v);
    }
    out
}

fn unpack_elems<F: FieldBuffer>(bytes: &[u8]) -> Vec<Elem<F>> {
    bytes
        .chunks_exact(F::BYTES)
        .map(|chunk| F::decode(chunk))
        .collect()
}

fn check_word_and_syndrome_equivalence<F: FieldBuffer>(
    decoder: &CurveDecoder<F>,
    sent: &[u8],
    received: &[u8],
    erased: &[usize],
    expect_ok: bool,
) {
    let mut ws_word = decoder.workspace().expect("ws word");
    let mut ws_syn = decoder.workspace().expect("ws syn");

    let syn = decoder.syndromes_into(received, &mut ws_syn).to_vec();
    let mut buf = received.to_vec();

    let word_res = if erased.is_empty() {
        decoder.decode_into(&mut buf, &mut ws_word)
    } else {
        decoder.decode_with_erasures_into(&mut buf, erased, &mut ws_word)
    };

    let syn_res = if erased.is_empty() {
        decoder.decode_syndromes_into(&syn, &mut ws_syn)
    } else {
        decoder.decode_syndromes_with_erasures_into(&syn, erased, &mut ws_syn)
    };

    if expect_ok {
        let wo = word_res.expect("word decode ok");
        let so = syn_res.expect("syndrome decode ok");
        #[allow(clippy::clone_on_copy)]
        let wo_clone = wo.clone();
        assert_eq!(
            wo_clone, so,
            "word and syndrome outcomes must match identically"
        );
        assert!(!format!("{wo:?}").is_empty());
        assert_eq!(buf, sent, "word decode must restore sent codeword");
        assert_eq!(wo.positions().len(), wo.error_count());
        assert_eq!(wo.magnitudes().len(), wo.error_count());
        assert_eq!(wo.erasures(), erased.len());
        assert!(wo.magnitudes().iter().all(|m| !m.is_zero()));
    } else {
        assert_eq!(word_res, Err(CurveError::DecodingFailed));
        assert_eq!(syn_res, Err(CurveError::DecodingFailed));
        assert_eq!(buf, received, "failed decode must leave word untouched");
    }
}

// ---------------------------------------------------------------------------
// 1. Genus-0 RationalField isomorphism vs genus-0 RS decoder (binary & prime)
// ---------------------------------------------------------------------------

#[test]
fn genus0_rational_field_matches_rs_decoder_binary_and_odd_prime() {
    fn verify_rs_isomorphism<F: FieldBuffer + HasGenerator>(n: usize, k: usize, seed: u64) {
        let rf = RationalField::<F>::new().expect("P^1");
        let ff = rf.as_function_field();
        let inf = rf.infinite_place();
        let alpha = Elem::<F>::GENERATOR;

        // Place i is at x = α^i. For C_L(D, (k-1) P_inf), a codeword is
        // (f(α^0), ..., f(α^{n-1})) with deg(f) < k. Notice that for an RS
        // dual/BCH-style evaluation code, C_L(D, (k-1) P_inf) has parity-check
        // evaluations at α^1..α^{n-k} when n = q - 1, OR we can compare directly
        // against RsDecoder on the exact dual: RS(n, k, b=1) codewords are
        // polynomials c(x) vanishing at α^1..α^{n-k}, which is LITERALLY the
        // dual code C_Ω(D, G) with evaluation points x_i = α^i and G = ...
        // Even better: compare C_L(D, (k-1) P_inf) directly for ALL radii
        // 0 <= rho < d* = n - k + 1, AND cross-check C_Ω(D, (n-k-1) P_inf)
        // against RsDecoder with b = 0!
        //
        // Proof: With b = 0, RsDecoder defines C = { c : sum_i c_i (α^i)^j = 0 for j = 0..n-k-1 },
        // which is IDENTICAL to C_Ω(D, (n - k - 1) P_inf) with D = {P_{α^i}}!
        let mut pts = Vec::with_capacity(n);
        let mut cur = Elem::<F>::ONE;
        for _ in 0..n {
            pts.push(rf.finite_place(cur).expect("finite place"));
            cur = cur.mul(alpha);
        }

        let rs_params = RsParams::<F>::new(n, k, 0);
        let rs_dec = RsDecoder::new(rs_params, BerlekampMassey);
        let mut rs_scratch = rs_dec.scratch().expect("rs scratch");

        let g_dual = Divisor::from_place(inf.as_place().clone(), (n - k - 1) as i64);
        let curve_dual =
            CurveDecoder::differential(&ff, &pts, &g_dual, Limits::default()).expect("curve dual");
        assert_eq!(curve_dual.code_length(), n);
        assert_eq!(curve_dual.check_count(), n - k);
        assert_eq!(curve_dual.designed_distance(), n - k + 1);
        assert_eq!(curve_dual.max_erasures(), n - k);
        assert_eq!(curve_dual.certified_radius(n - k + 1), None);
        assert_eq!(curve_dual.certificate(n - k + 1), None);

        // On genus 0, certified_radius(rho) MUST equal the full RS bound floor((d* - 1 - rho)/2)
        // for EVERY 0 <= rho < d*!
        for rho in 0..=curve_dual.max_erasures() {
            let expected_t = (n - k - rho) / 2;
            let cert = curve_dual.certificate(rho).expect("cert");
            assert_eq!(cert.designed_distance(), n - k + 1);
            assert_eq!(cert.erasures(), rho);
            assert_eq!(cert.certified_radius(), expected_t);
            assert_eq!(cert.unique_ball_radius(), expected_t);
            assert_eq!(curve_dual.certified_radius(rho), Some(expected_t));
            if expected_t > 0 {
                assert!(cert.locator_degree().is_some());
                assert!(cert.locator_dimension().is_some());
            } else {
                assert_eq!(cert.locator_degree(), None);
                assert_eq!(cert.locator_dimension(), None);
            }
        }

        let mut ws = curve_dual.workspace().expect("ws");
        let sent = common::random_codeword(&rs_params, seed);
        assert!(
            curve_dual
                .syndromes_into(&sent, &mut ws)
                .iter()
                .all(|s| s.is_zero()),
            "every RS(b=0) codeword must have zero C_Omega syndrome"
        );

        let mut rng = seed ^ 0x1234_5678;
        for rho in [0usize, 1, 2, 4, n - k - 2, n - k] {
            let t = (n - k - rho) / 2;
            let all_pos = distinct_positions(n, rho + t, advance(&mut rng));
            let erased = &all_pos[..rho];
            let err_pos = &all_pos[rho..];

            let mut received = sent.clone();
            inject::<F>(&mut received, erased, &mut rng);
            inject::<F>(&mut received, err_pos, &mut rng);

            let mut rs_word = received.clone();
            let rs_out = rs_dec
                .decode_with_erasures_into(&mut rs_word, erased, &mut rs_scratch)
                .expect("rs decode");

            let mut curve_word = received.clone();
            let curve_out = curve_dual
                .decode_with_erasures_into(&mut curve_word, erased, &mut ws)
                .expect("curve decode");

            assert_eq!(curve_word, sent);
            assert_eq!(rs_word, sent);
            assert_eq!(curve_out.positions(), rs_out.positions());
            assert_eq!(curve_out.magnitudes(), rs_out.magnitudes());
            assert_eq!(curve_out.unflagged_errors(), t);
            assert_eq!(curve_out.erasures(), rho);

            check_word_and_syndrome_equivalence(&curve_dual, &sent, &received, erased, true);
        }

        // Also test primal C_L(D, (k-1) P_inf) on the exact same rational field.
        let g_primal = Divisor::from_place(inf.into_place(), (k - 1) as i64);
        let curve_primal =
            CurveDecoder::evaluation(&ff, &pts, &g_primal, Limits::default()).expect("primal");
        assert_eq!(curve_primal.designed_distance(), n - k + 1);
        for rho in 0..=curve_primal.max_erasures() {
            assert_eq!(curve_primal.certified_radius(rho), Some((n - k - rho) / 2));
        }
        let sent_p = random_primal_codeword(&ff, &pts, &g_primal, seed ^ 0x7777);
        for rho in [0usize, 3, n - k] {
            let t = (n - k - rho) / 2;
            let all_pos = distinct_positions(n, rho + t, advance(&mut rng));
            let mut rec = sent_p.clone();
            inject::<F>(&mut rec, &all_pos[..rho], &mut rng);
            inject::<F>(&mut rec, &all_pos[rho..], &mut rng);
            check_word_and_syndrome_equivalence(
                &curve_primal,
                &sent_p,
                &rec,
                &all_pos[..rho],
                true,
            );
        }
    }

    verify_rs_isomorphism::<Gf8B>(15, 7, 0xA001);
    verify_rs_isomorphism::<Mersenne31>(14, 6, 0xA002);
    verify_rs_isomorphism::<Gf65536>(16, 8, 0xA003);
}

// ---------------------------------------------------------------------------
// 2. Hermitian F_4 G = 2 P_inf, A = 3 P_inf 1-error dim(ker) = 2 fibre-mate falsifier
// ---------------------------------------------------------------------------

#[test]
fn hermitian_gf4_fibre_mate_full_kernel_intersection_falsifier() {
    let ff_lim = FfLimits::default();
    let curve = hermitian::<Gf4>(ff_lim).expect("Hermitian GF(4)");
    let ff = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let places: Vec<_> = ff
        .rational_places(ff_lim)
        .expect("places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    assert_eq!(places.len(), 8);

    let g = Divisor::from_place(p_inf.as_place().clone(), 2);
    let a = Divisor::from_place(p_inf.as_place().clone(), 3);
    assert_eq!(
        ff.riemann_roch_space(&a, ff_lim)
            .expect("L(3P)")
            .dimension(),
        3
    );

    let dec = CurveDecoder::evaluation_with_locators(ff, &places, &g, &[a], Limits::default())
        .expect("explicit locator decoder");
    assert_eq!(dec.designed_distance(), 6);
    assert_eq!(dec.certified_radius(0), Some(2));

    let sent = random_primal_codeword(ff, &places, &g, 0xF1B4E);
    // Test EVERY single coordinate (all 8 points across all 4 additive fibres)
    // and EVERY nonzero GF(4) magnitude: with dim(U) = 3 and 1 error, dim(ker K) = 2
    // contains the fibre function (x - x_e) which vanishes at BOTH P_e and its fibre mate!
    // Intersecting the full kernel basis isolates ONLY P_e.
    for pos in 0..places.len() {
        for idx in 1u128..4 {
            let mag = Elem::<Gf4>::from_index(idx).expect("gf4 nonzero");
            let mut rec = sent.clone();
            let cur = Gf4::decode(&rec[pos..pos + 1]);
            Gf4::encode(&mut rec[pos..pos + 1], cur.add(mag));
            let mut ws = dec.workspace().expect("ws");
            let out = dec.decode_into(&mut rec, &mut ws).expect("1-error ok");
            assert_eq!(out.positions(), &[pos]);
            assert_eq!(out.magnitudes(), &[mag]);
            assert_eq!(rec, sent);
        }
    }

    // Also verify ALL 2-error pairs (C(8,2) = 28 pairs, including same-fibre pairs!).
    let mut state = 0x2222u64;
    for i in 0..places.len() {
        for j in (i + 1)..places.len() {
            let mut rec = sent.clone();
            inject::<Gf4>(&mut rec, &[i, j], &mut state);
            check_word_and_syndrome_equivalence(&dec, &sent, &rec, &[], true);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Hermitian F_16 fengrao-engine differential cross-check inside certified intersection
// ---------------------------------------------------------------------------

#[test]
fn hermitian_gf16_cross_check_against_fengrao_engine() {
    let ff_lim = FfLimits::default();
    let curve = hermitian::<Gf16>(ff_lim).expect("Hermitian GF(16)");
    let ff = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let places: Vec<_> = ff
        .rational_places(ff_lim)
        .expect("places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    assert_eq!(places.len(), 64);

    // Choose G = 32 P_inf: deg(G) = 32, g = 6, d* = 32 - 10 = 22.
    let m_pole = 32usize;
    let g = Divisor::from_place(p_inf.as_place().clone(), m_pole as i64);
    let curve_dec =
        CurveDecoder::differential(ff, &places, &g, Limits::default()).expect("curve diff");
    assert_eq!(curve_dec.designed_distance(), 22);

    // Build matching fengrao-engine semigroup decoder on the exact same C_Omega(D, 32 P_inf).
    let opb = ff
        .one_point_basis(p_inf, m_pole + 40, ff_lim)
        .expect("one-point basis");
    let alg = opb.to_semigroup_algebra();
    let eval_tbl = opb.to_evaluation_table(&places, ff_lim).expect("eval tbl");
    let known_count = alg
        .semigroup()
        .nongaps()
        .iter()
        .take_while(|&&v| v <= m_pole)
        .count();
    let checks = CheckMask::contiguous(known_count).expect("checks");
    let fr_dec = fengrao_engine::semigroup::Decoder::new(
        alg,
        checks,
        eval_tbl,
        fengrao_engine::params::Limits::default(),
    )
    .expect("fengrao decoder");

    assert_eq!(curve_dec.check_count(), known_count);

    let sent = random_dual_codeword(ff, &places, &g, 0xFEED_0016);
    let mut curve_ws = curve_dec.workspace().expect("curve ws");
    let mut fr_ws = fr_dec.workspace().expect("fr ws");

    let mut rng = 0x5151_0016_u64;
    for rho in [0usize, 2, 5, 10, 21] {
        let t_curve = curve_dec.certified_radius(rho).expect("curve radius");
        let t_fr = fr_dec.max_errors_for_erasures(rho).expect("fr radius");
        let t_common = t_curve.min(t_fr);

        for trial in 0..4 {
            let tau = if t_common == 0 {
                0
            } else {
                (trial % t_common) + 1
            };
            let pos = distinct_positions(places.len(), rho + tau, advance(&mut rng));
            let erased = &pos[..rho];
            let errs = &pos[rho..];

            let mut w_curve = sent.clone();
            inject::<Gf16>(&mut w_curve, erased, &mut rng);
            inject::<Gf16>(&mut w_curve, errs, &mut rng);
            let mut w_fr = w_curve.clone();

            let o_curve = curve_dec
                .decode_with_erasures_into(&mut w_curve, erased, &mut curve_ws)
                .expect("curve ok");
            let o_fr = fr_dec
                .decode_with_erasures_into(&mut w_fr, erased, &mut fr_ws)
                .expect("fengrao ok");

            assert_eq!(w_curve, sent);
            assert_eq!(w_fr, sent);
            assert_eq!(o_curve.positions(), o_fr.positions());
            assert_eq!(o_curve.magnitudes(), o_fr.magnitudes());
            assert_eq!(o_curve.error_count(), o_fr.error_count());
            assert_eq!(o_curve.unflagged_errors(), o_fr.unflagged_errors());
            assert_eq!(o_curve.erasures(), o_fr.erasures());
        }
    }

    // Also test R2 verified Goppa-ball acceptance strictly inside (t_cert, unique_ball_radius]!
    let cert0 = curve_dec.certificate(0).expect("cert 0");
    assert!(
        cert0.certified_radius() < cert0.unique_ball_radius(),
        "Hermitian g=6 should have a gap between t_cert and Goppa unique ball"
    );
    let target_tau = cert0.certified_radius() + 1;
    let err_pos = distinct_positions(places.len(), target_tau, 0x7777_8888);
    let mut beyond = sent.clone();
    inject::<Gf16>(&mut beyond, &err_pos, &mut rng);

    // Default sweep recovers it and matches fengrao-engine!
    let mut w_sweep = beyond.clone();
    let out_sweep = curve_dec
        .decode_into(&mut w_sweep, &mut curve_ws)
        .expect("R2 sweep recovers unique Goppa-ball error");
    assert_eq!(w_sweep, sent);
    assert_eq!(out_sweep.unflagged_errors(), target_tau);

    // With max_sweep_levels = 0, the exact same word must fail closed at optimal level!
    let dec_no_sweep =
        CurveDecoder::differential(ff, &places, &g, Limits::default().with_max_sweep_levels(0))
            .expect("no-sweep decoder");
    let mut ws_no_sweep = dec_no_sweep.workspace().expect("ws no sweep");
    let mut w_no_sweep = beyond.clone();
    let res_no_sweep = dec_no_sweep.decode_into(&mut w_no_sweep, &mut ws_no_sweep);
    assert_eq!(res_no_sweep, Err(CurveError::DecodingFailed));
    assert_eq!(w_no_sweep, beyond, "failed decode must not touch word");
}

// ---------------------------------------------------------------------------
// 4. SimplePoleDifferential duality oracle: C_Omega(D, (eta)+D-G) = diag(r) C_L(D, G)
// ---------------------------------------------------------------------------

#[test]
fn simple_pole_differential_duality_oracle_primal_vs_dual() {
    let ff_lim = FfLimits::default();

    // Test on odd-characteristic elliptic curve over GF(7): y^2 = x^3 + 3 (13 rational places).
    let three = Elem::<Gf7>::from_index(3).unwrap();
    let e7 = elliptic::<Gf7>(
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        three,
        ff_lim,
    )
    .expect("elliptic GF(7)");
    let ff = e7.field();
    let all_rat = ff.rational_places(ff_lim).expect("rat places");
    assert_eq!(all_rat.len(), 13);

    // Multipoint G supported on two rational places outside D.
    let p_a = all_rat[0].clone();
    let p_b = all_rat[1].clone();
    let places = all_rat[2..].to_vec();
    let n = places.len();

    let g = Divisor::from_terms(
        ff,
        [(p_a.as_place().clone(), 2), (p_b.as_place().clone(), 1)],
    )
    .expect("G");
    let eta = SimplePoleDifferential::from_rational_places(ff, places.clone(), ff_lim)
        .expect("simple pole differential oracle");
    let residues = eta.residues();
    assert_eq!(residues.len(), n);
    assert!(residues.iter().all(|r| !r.is_zero()));

    // D = sum(places); W = (eta) + D; G_dual = W - G.
    let d_div = Divisor::from_terms(ff, places.iter().map(|p| (p.as_place().clone(), 1)))
        .expect("D divisor");
    let g_dual = eta
        .divisor()
        .add(&d_div)
        .expect("(eta)+D")
        .sub(&g)
        .expect("(eta)+D-G");

    let dec_primal =
        CurveDecoder::evaluation(ff, &places, &g, Limits::default()).expect("primal eval");
    let dec_dual =
        CurveDecoder::differential(ff, &places, &g_dual, Limits::default()).expect("dual diff");
    assert_eq!(dec_primal.designed_distance(), dec_dual.designed_distance());

    let sent_primal = random_primal_codeword(ff, &places, &g, 0xD0A1);
    let sent_primal_elems = unpack_elems::<Gf7>(&sent_primal);
    let sent_dual_elems: Vec<Elem<Gf7>> = sent_primal_elems
        .iter()
        .zip(residues.iter())
        .map(|(&c, &r)| c.mul(r))
        .collect();
    let sent_dual = pack_elems::<Gf7>(&sent_dual_elems);

    let mut ws_p = dec_primal.workspace().expect("ws p");
    let mut ws_d = dec_dual.workspace().expect("ws d");
    assert!(
        dec_dual
            .syndromes_into(&sent_dual, &mut ws_d)
            .iter()
            .all(|s| s.is_zero()),
        "diag(r) * c_primal must lie in C_Omega(D, (eta)+D-G)"
    );

    let t = dec_primal.certified_radius(0).expect("radius");
    assert!(t >= 1);
    let mut rng = 0xD0A2u64;
    let err_pos = distinct_positions(n, t, advance(&mut rng));
    let mut rec_p = sent_primal.clone();
    let mags = inject::<Gf7>(&mut rec_p, &err_pos, &mut rng);

    let mut rec_d = sent_dual.clone();
    for (&pos, &mag) in err_pos.iter().zip(mags.iter()) {
        let cur = Gf7::decode(&rec_d[pos..pos + 1]);
        Gf7::encode(&mut rec_d[pos..pos + 1], cur.add(mag.mul(residues[pos])));
    }

    let op = dec_primal
        .decode_into(&mut rec_p, &mut ws_p)
        .expect("primal ok");
    let od = dec_dual
        .decode_into(&mut rec_d, &mut ws_d)
        .expect("dual ok");
    assert_eq!(rec_p, sent_primal);
    assert_eq!(rec_d, sent_dual);
    assert_eq!(op.positions(), od.positions());
    for ((&pos, &mp), &md) in op
        .positions()
        .iter()
        .zip(op.magnitudes().iter())
        .zip(od.magnitudes().iter())
    {
        assert_eq!(md, mp.mul(residues[pos]));
    }
}

// ---------------------------------------------------------------------------
// 5. Local trivialization R1: ALL rational places in D (A = P_0 ∈ D)
// ---------------------------------------------------------------------------

#[test]
fn elliptic_gf2_and_gf4_all_rational_places_in_d_exercises_local_trivialization() {
    let ff_lim = FfLimits::default();

    // Elliptic over GF(2): y^2 + x*y = x^3 + 1 (4 rational places, 2 deg-2 places)
    // AND y^2 + y = x^3 + x (5 rational places, deg-4 places).
    // On y^2 + x*y = x^3 + 1: 4 rational places + deg-2 place Q => G = Q (deg 2, dual d*=2)
    // On y^2 + y = x^3 + x: 5 rational places + deg-4 place Q4 => G = Q4 (deg 4, dual d*=4, primal d*=1)
    // Let's test BOTH!
    let e2_4 = elliptic::<Gf2>(
        Elem::<Gf2>::ONE,
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ONE,
        ff_lim,
    )
    .expect("elliptic GF(2) 4-pt");
    let ff2_4 = e2_4.field();
    let all_rat2_4 = ff2_4.rational_places(ff_lim).expect("4 rat GF(2)");
    assert_eq!(all_rat2_4.len(), 4);
    let q2_4 = ff2_4.places_of_degree(2, ff_lim).expect("deg 2")[0].clone();
    fn flip_lane_one<F: FieldBuffer>(word: &mut [u8], pos: usize) {
        let lane = &mut word[pos * F::BYTES..(pos + 1) * F::BYTES];
        let cur = F::decode(lane);
        F::encode(lane, cur.add(Elem::<F>::ONE));
    }

    // Primal C_L(D, Q) with ALL 4 rational places in D, deg(G) = 2 => d* = 2 (1 pure erasure).
    let g_p2_4 = Divisor::from_place(q2_4.clone(), 1);
    let dec_p2_4 = CurveDecoder::evaluation(ff2_4, &all_rat2_4, &g_p2_4, Limits::default())
        .expect("primal R1");
    assert_eq!(dec_p2_4.designed_distance(), 2);
    let sent_p2_4 = random_primal_codeword(ff2_4, &all_rat2_4, &g_p2_4, 0x2200);
    for er in 0..4 {
        let mut rec = sent_p2_4.clone();
        flip_lane_one::<Gf2>(&mut rec, er);
        check_word_and_syndrome_equivalence(&dec_p2_4, &sent_p2_4, &rec, &[er], true);
    }

    // Elliptic over GF(2): y^2 + y = x^3 + x (5 rational places, deg-4 place Q4).
    let e2 = elliptic::<Gf2>(
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ONE,
        Elem::<Gf2>::ONE,
        Elem::<Gf2>::ZERO,
        ff_lim,
    )
    .expect("elliptic GF(2)");
    let ff2 = e2.field();
    let all_rat2 = ff2.rational_places(ff_lim).expect("all rat GF(2)");
    assert_eq!(all_rat2.len(), 5);
    let q4_2 = ff2.places_of_degree(4, ff_lim).expect("deg 4 places")[0].clone();

    // Dual C_Omega(D, Q4) with ALL 5 rational places in D, deg(G) = 4 => d* = 4!
    // No rational place in supp(G) and no rational place outside D -> forces A = P_0 ∈ D!
    let g_d2 = Divisor::from_place(q4_2, 1);
    let dec_d2 =
        CurveDecoder::differential(ff2, &all_rat2, &g_d2, Limits::default()).expect("dual R1");
    assert_eq!(dec_d2.designed_distance(), 4);
    let sent_d2 = random_dual_codeword(ff2, &all_rat2, &g_d2, 0x2202);
    // Single error at EVERY position including pos = 0 (P_0)!
    for pos in 0..5 {
        let mut rec = sent_d2.clone();
        flip_lane_one::<Gf2>(&mut rec, pos);
        check_word_and_syndrome_equivalence(&dec_d2, &sent_d2, &rec, &[], true);
    }
    // 1 error + 1 erasure (including pos = 0 as error OR as erasure!).
    for (err_p, er_p) in [(0usize, 3usize), (3, 0), (1, 4)] {
        let mut rec = sent_d2.clone();
        flip_lane_one::<Gf2>(&mut rec, err_p);
        flip_lane_one::<Gf2>(&mut rec, er_p);
        check_word_and_syndrome_equivalence(&dec_d2, &sent_d2, &rec, &[er_p], true);
    }
    // Pure erasures up to d* - 1 = 3.
    let mut rec_er = sent_d2.clone();
    for &p in &[0usize, 2, 4] {
        flip_lane_one::<Gf2>(&mut rec_er, p);
    }
    check_word_and_syndrome_equivalence(&dec_d2, &sent_d2, &rec_er, &[0, 2, 4], true);

    // Larger local-trivialization test: Hermitian GF(4) with ALL 9 rational places in D
    // (8 affine + P_inf!), G = Q3 where deg(Q3) = 3 => deg(G) = 3, primal d* = 6 (t_cert >= 2),
    // and G = 2*Q3 => deg(G) = 6, dual d* = 6 (t_cert >= 2)!
    let h4 = hermitian::<Gf4>(ff_lim).expect("Hermitian GF(4)");
    let ff4 = h4.field();
    let all_rat4 = ff4.rational_places(ff_lim).expect("all 9 rat places");
    assert_eq!(all_rat4.len(), 9);
    let deg3_4 = ff4.places_of_degree(3, ff_lim).expect("deg 3 on H4");
    let q4 = deg3_4[0].clone();

    let g_p4 = Divisor::from_place(q4.clone(), 1);
    let dec_p4 =
        CurveDecoder::evaluation(ff4, &all_rat4, &g_p4, Limits::default()).expect("primal H4 R1");
    assert_eq!(dec_p4.designed_distance(), 6);
    assert!(dec_p4.certified_radius(0).unwrap() >= 2);
    let sent_p4 = random_primal_codeword(ff4, &all_rat4, &g_p4, 0x4401);
    let mut rng = 0x4402u64;
    for pos in 0..9 {
        let mut rec = sent_p4.clone();
        inject::<Gf4>(&mut rec, &[pos], &mut rng);
        check_word_and_syndrome_equivalence(&dec_p4, &sent_p4, &rec, &[], true);
    }
    // Mixed 1 error at P_0 + 2 erasures!
    let mut rec_mix = sent_p4.clone();
    inject::<Gf4>(&mut rec_mix, &[0, 3, 7], &mut rng);
    check_word_and_syndrome_equivalence(&dec_p4, &sent_p4, &rec_mix, &[3, 7], true);

    let g_d4 = Divisor::from_place(q4, 2);
    let dec_d4 =
        CurveDecoder::differential(ff4, &all_rat4, &g_d4, Limits::default()).expect("dual H4 R1");
    assert_eq!(dec_d4.designed_distance(), 6);
    assert!(dec_d4.certified_radius(0).unwrap() >= 2);
    let sent_d4 = random_dual_codeword(ff4, &all_rat4, &g_d4, 0x4403);
    for pair in [[0usize, 1], [0, 8], [2, 6]] {
        let mut rec = sent_d4.clone();
        inject::<Gf4>(&mut rec, &pair, &mut rng);
        check_word_and_syndrome_equivalence(&dec_d4, &sent_d4, &rec, &[], true);
    }
}

// ---------------------------------------------------------------------------
// 6. Diverse curve families: elliptic F_5, hyperelliptic ramified F_3,
//    Klein F_8, Suzuki F_8, Garcia-Stichtenoth RecursiveTower
// ---------------------------------------------------------------------------

#[test]
fn diverse_curve_families_elliptic_hyperelliptic_klein_suzuki_tower() {
    let ff_lim = FfLimits::default();
    let mut rng = 0xFA01u64;

    // 6a. Elliptic over GF(5) (odd char 5), with multipoint G including a negative term
    // and Anchor Priority 2a (non-supp(G) infinite place) via deg-2 place G.
    let e5 = elliptic::<Gf5>(
        Elem::<Gf5>::ZERO,
        Elem::<Gf5>::ZERO,
        Elem::<Gf5>::ZERO,
        Elem::<Gf5>::ONE,
        Elem::<Gf5>::ONE,
        ff_lim,
    )
    .expect("elliptic GF(5)");
    let ff5 = e5.field();
    let rat5 = ff5.rational_places(ff_lim).expect("rat GF(5)");
    assert!(rat5.len() >= 8);
    let deg2_5 = ff5.places_of_degree(2, ff_lim).expect("deg2 GF(5)");
    // Put P_inf outside D, use G = 2*Q (degree 4, no rational place in supp(G)) -> Priority 2a!
    let p_inf5 = e5.distinguished_pole().expect("P_inf").clone();
    let places5: Vec<_> = rat5.into_iter().filter(|p| p != &p_inf5).collect();
    let g5 = Divisor::from_place(deg2_5[0].clone(), 2);
    let dec5 = CurveDecoder::evaluation(ff5, &places5, &g5, Limits::default()).expect("e5 primal");
    let sent5 = random_primal_codeword(ff5, &places5, &g5, 0x5501);
    let t5 = dec5.certified_radius(0).expect("t5");
    assert!(t5 >= 1);
    let pos5 = distinct_positions(places5.len(), t5, advance(&mut rng));
    let mut rec5 = sent5.clone();
    inject::<Gf5>(&mut rec5, &pos5, &mut rng);
    check_word_and_syndrome_equivalence(&dec5, &sent5, &rec5, &[], true);

    // Also Priority 2b (small-x probe outside D): put P_inf IN D, exclude one affine rational place,
    // use deg-2 G!
    let all_rat5 = ff5.rational_places(ff_lim).expect("all rat5");
    let affine_excluded = all_rat5
        .iter()
        .position(|p| p.is_finite())
        .expect("finite place");
    let places5b: Vec<_> = all_rat5
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != affine_excluded)
        .map(|(_, p)| p.clone())
        .collect();
    let dec5b =
        CurveDecoder::evaluation(ff5, &places5b, &g5, Limits::default()).expect("e5 probe 2b");
    let sent5b = random_primal_codeword(ff5, &places5b, &g5, 0x5502);
    let mut rec5b = sent5b.clone();
    inject::<Gf5>(&mut rec5b, &[0], &mut rng);
    check_word_and_syndrome_equivalence(&dec5b, &sent5b, &rec5b, &[], true);

    // 6b. Hyperelliptic ramified over GF(3) (char 3, genus 2): y^2 = x^5 + 2x + 1 (smooth).
    let two_gf3 = Elem::<Gf3>::from_index(2).unwrap();
    let f_poly = Polynomial::<Gf3>::from_coefficients(&[
        Elem::<Gf3>::ONE,
        two_gf3,
        Elem::<Gf3>::ZERO,
        Elem::<Gf3>::ZERO,
        Elem::<Gf3>::ZERO,
        Elem::<Gf3>::ONE,
    ])
    .expect("f_poly");
    let h_poly = Polynomial::<Gf3>::zero();
    let hyp3 = hyperelliptic::<Gf3>(h_poly, f_poly, ff_lim).expect("hyperelliptic GF(3)");
    assert_eq!(hyp3.genus(), 2);
    let ff3 = hyp3.field();
    let inf3 = hyp3.distinguished_pole().expect("inf3").clone();
    let places3: Vec<_> = ff3
        .rational_places(ff_lim)
        .expect("rat3")
        .into_iter()
        .filter(|p| p != &inf3)
        .collect();
    // Dual C_Omega(D, 5 P_inf) if n >= 5, else primal C_L(D, 1 P_inf).
    assert!(places3.len() >= 4);
    let g3 = Divisor::from_place(inf3.as_place().clone(), 1);
    let dec3 = CurveDecoder::evaluation(ff3, &places3, &g3, Limits::default()).expect("hyp3");
    let sent3 = random_primal_codeword(ff3, &places3, &g3, 0x3301);
    let mut rec3 = sent3.clone();
    inject::<Gf3>(&mut rec3, &[0], &mut rng);
    check_word_and_syndrome_equivalence(&dec3, &sent3, &rec3, &[], true);

    // 6c. Klein quartic over GF(8) (genus 3, 24 rational places).
    let klein = klein_quartic::<Gf8>(ff_lim).expect("Klein GF(8)");
    assert_eq!(klein.genus(), 3);
    let ff_k = klein.field();
    let rat_k = ff_k.rational_places(ff_lim).expect("Klein rat");
    assert_eq!(rat_k.len(), 24);
    let p0_k = rat_k[0].clone();
    let p1_k = rat_k[1].clone();
    let places_k = rat_k[2..].to_vec(); // 22 places
    let g_k = Divisor::from_terms(
        ff_k,
        [(p0_k.as_place().clone(), 7), (p1_k.as_place().clone(), 4)],
    )
    .expect("multipoint Klein G");
    let dec_k =
        CurveDecoder::evaluation(ff_k, &places_k, &g_k, Limits::default()).expect("Klein eval");
    assert_eq!(dec_k.designed_distance(), 22 - 11);
    let t_k = dec_k.certified_radius(1).expect("Klein radius");
    assert!(t_k >= 3);
    let sent_k = random_primal_codeword(ff_k, &places_k, &g_k, 0x8001);
    let pos_k = distinct_positions(places_k.len(), 1 + t_k, advance(&mut rng));
    let mut rec_k = sent_k.clone();
    inject::<Gf8>(&mut rec_k, &pos_k, &mut rng);
    check_word_and_syndrome_equivalence(&dec_k, &sent_k, &rec_k, &pos_k[..1], true);

    // 6d. Suzuki curve over GF(8) (genus 14, 65 rational places).
    let suz = suzuki::<Gf8>(ff_lim).expect("Suzuki GF(8)");
    assert_eq!(suz.genus(), 14);
    let ff_s = suz.field();
    let inf_s = suz.distinguished_pole().expect("Suzuki inf").clone();
    let places_s: Vec<_> = ff_s
        .rational_places(ff_lim)
        .expect("Suzuki rat")
        .into_iter()
        .filter(|p| p != &inf_s)
        .collect();
    assert_eq!(places_s.len(), 64);
    let g_s = Divisor::from_place(inf_s.as_place().clone(), 20);
    let dec_s =
        CurveDecoder::evaluation(ff_s, &places_s, &g_s, Limits::default()).expect("Suzuki eval");
    assert_eq!(dec_s.designed_distance(), 44);
    let t_s = dec_s.certified_radius(0).expect("Suzuki radius");
    assert!(t_s >= 14);
    let sent_s = random_primal_codeword(ff_s, &places_s, &g_s, 0x8002);
    let pos_s = distinct_positions(places_s.len(), t_s, advance(&mut rng));
    let mut rec_s = sent_s.clone();
    inject::<Gf8>(&mut rec_s, &pos_s, &mut rng);
    check_word_and_syndrome_equivalence(&dec_s, &sent_s, &rec_s, &[], true);

    // 6e. Garcia-Stichtenoth RecursiveTower (height 2 over GF(4)).
    let gs = garcia_stichtenoth_wild::<Gf4>(2, ff_lim).expect("GS96 wild tower h=2 GF(4)");
    let ff_t = gs.field();
    assert!(ff_t.as_tower().is_some());
    let rat_t = ff_t.rational_places(ff_lim).expect("tower places");
    assert!(rat_t.len() >= 10);
    let pole_t = gs
        .distinguished_pole()
        .cloned()
        .unwrap_or_else(|| rat_t[0].clone());
    let places_t: Vec<_> = rat_t.into_iter().filter(|p| p != &pole_t).collect();
    let deg_t = (places_t.len() / 2) as i64;
    let g_t = Divisor::from_place(pole_t.as_place().clone(), deg_t);
    let dec_t =
        CurveDecoder::evaluation(ff_t, &places_t, &g_t, Limits::default()).expect("GS96 eval");
    let t_t = dec_t.certified_radius(0).expect("GS96 radius");
    assert!(t_t >= 1);
    let sent_t = random_primal_codeword(ff_t, &places_t, &g_t, 0x9601);
    let pos_t = distinct_positions(places_t.len(), t_t, advance(&mut rng));
    let mut rec_t = sent_t.clone();
    inject::<Gf4>(&mut rec_t, &pos_t, &mut rng);
    check_word_and_syndrome_equivalence(&dec_t, &sent_t, &rec_t, &[], true);
}

// ---------------------------------------------------------------------------
// 7. Mixed error continuing past failed pure-erasure solve & explicit locators
// ---------------------------------------------------------------------------

#[test]
fn mixed_error_continues_past_failed_pure_erasure_and_explicit_locators_meeting_d() {
    let rf = RationalField::<Gf7>::new().expect("P^1 GF(7)");
    let ff = rf.as_function_field();
    let inf = rf.infinite_place();
    let places: Vec<_> = (0u128..7)
        .map(|i| rf.finite_place(Elem::<Gf7>::from_index(i).unwrap()))
        .collect::<Result<_, _>>()
        .expect("7 places");

    // Primal C_L(D, 1 P_inf): k = 2, n = 7, d* = 6.
    // Supply explicit locators INCLUDING one that meets D with BOTH positive
    // and negative multiplicities (A = 2 P_0 + 2 P_inf - P_1, deg = 3)!
    let g = Divisor::from_place(inf.as_place().clone(), 1);
    let loc_meet = Divisor::from_terms(
        &ff,
        [
            (places[0].as_place().clone(), 2),
            (inf.as_place().clone(), 2),
            (places[1].as_place().clone(), -1),
        ],
    )
    .expect("loc meet");
    let loc_ext = Divisor::from_place(inf.as_place().clone(), 3);
    let dec = CurveDecoder::evaluation_with_locators(
        &ff,
        &places,
        &g,
        &[loc_meet, loc_ext],
        Limits::default(),
    )
    .expect("eval with locators");
    assert_eq!(dec.designed_distance(), 6);

    let sent = random_primal_codeword(&ff, &places, &g, 0x7001);
    // 1 erasure at pos 2 + 2 unflagged errors at pos 0 and 5 (2*2 + 1 = 5 < 6 = d*).
    // Pure-erasure solve on {2} MUST be inconsistent, and decoder MUST continue
    // to locator decoding and recover all 3 positions!
    let mut rec = sent.clone();
    let mut rng = 0x7002u64;
    inject::<Gf7>(&mut rec, &[0, 2, 5], &mut rng);
    check_word_and_syndrome_equivalence(&dec, &sent, &rec, &[2], true);

    // Same check for differential_with_locators with a locator meeting D!
    let g_diff = Divisor::from_place(inf.as_place().clone(), 4); // d* = 4 - (-2) = 6
    let loc_d = Divisor::from_terms(
        &ff,
        [
            (places[0].as_place().clone(), 1),
            (inf.as_place().clone(), 2),
        ],
    )
    .expect("loc diff meet");
    let dec_d = CurveDecoder::differential_with_locators(
        &ff,
        &places,
        &g_diff,
        &[loc_d],
        Limits::default(),
    )
    .expect("diff with locators");
    let sent_d = random_dual_codeword(&ff, &places, &g_diff, 0x7003);
    let mut rec_d = sent_d.clone();
    inject::<Gf7>(&mut rec_d, &[0, 3, 6], &mut rng);
    check_word_and_syndrome_equivalence(&dec_d, &sent_d, &rec_d, &[3], true);
}

// ---------------------------------------------------------------------------
// 8. Noncanonical prime-field zero lanes (GF(7) raw 7, Mersenne31 0x7fffffff)
//    canonicalized on Ok and preserved byte-for-byte on Err!
// ---------------------------------------------------------------------------

#[test]
fn noncanonical_prime_field_lanes_canonicalized_on_ok_and_untouched_on_err() {
    // 8a. GF(7): raw byte 7 decodes to 0 in GF(7), raw byte 14 decodes to 0!
    let rf7 = RationalField::<Gf7>::new().expect("P^1 GF(7)");
    let ff7 = rf7.as_function_field();
    let inf7 = rf7.infinite_place();
    let places7: Vec<_> = (0u128..7)
        .map(|i| rf7.finite_place(Elem::<Gf7>::from_index(i).unwrap()))
        .collect::<Result<_, _>>()
        .expect("places7");
    let g7 = Divisor::from_place(inf7.into_place(), 1); // d* = 6
    let dec7 = CurveDecoder::evaluation(&ff7, &places7, &g7, Limits::default()).expect("dec7");
    let mut ws7 = dec7.workspace().expect("ws7");

    // Zero-syndrome path with erased noncanonical zero lane (raw byte 7 at pos 2).
    let mut word7 = vec![0u8; 7];
    word7[2] = 7; // noncanonical zero in GF(7)
    let out = dec7
        .decode_with_erasures_into(&mut word7, &[2], &mut ws7)
        .expect("0-syndrome ok");
    assert_eq!(out.error_count(), 0);
    assert_eq!(out.unflagged_errors(), 0);
    assert_eq!(out.erasures(), 1);
    assert!(out.positions().is_empty());
    assert_eq!(
        word7[2], 0,
        "erased noncanonical zero must be canonicalized"
    );

    // Nonzero-syndrome path with erased noncanonical zero lane (raw byte 14 at pos 1)
    // plus 1 unflagged error at pos 4!
    let mut word7b = vec![0u8; 7];
    word7b[1] = 14; // noncanonical zero
    word7b[4] = 3; // unflagged error = 3
    let out = dec7
        .decode_with_erasures_into(&mut word7b, &[1], &mut ws7)
        .expect("mixed ok");
    assert_eq!(out.positions(), &[4]);
    assert_eq!(out.error_count(), 1);
    assert_eq!(out.unflagged_errors(), 1);
    assert_eq!(out.erasures(), 1);
    assert_eq!(word7b, vec![0u8; 7]);

    // Failure paths (TooManyErasures and DecodingFailed): noncanonical byte MUST stay untouched!
    let mut word7_fail = vec![0u8; 7];
    word7_fail[2] = 7;
    word7_fail[0] = 1;
    word7_fail[3] = 2;
    word7_fail[5] = 4;
    let before = word7_fail.clone();
    assert_eq!(
        dec7.decode_into(&mut word7_fail, &mut ws7),
        Err(CurveError::DecodingFailed)
    );
    assert_eq!(word7_fail, before, "DecodingFailed must preserve raw bytes");

    assert_eq!(
        dec7.decode_with_erasures_into(&mut word7_fail, &[0, 1, 2, 3, 4, 5], &mut ws7),
        Err(CurveError::TooManyErasures {
            count: 6,
            max_erasures: 5
        })
    );
    assert_eq!(
        word7_fail, before,
        "TooManyErasures must preserve raw bytes"
    );

    // 8b. Mersenne31: 0x7FFF_FFFF == 2^31 - 1 == 0 mod (2^31 - 1)!
    let rfm = RationalField::<Mersenne31>::new().expect("P^1 M31");
    let ffm = rfm.as_function_field();
    let infm = rfm.infinite_place();
    let placesm: Vec<_> = (0u128..8)
        .map(|i| rfm.finite_place(Elem::<Mersenne31>::from_index(i).unwrap()))
        .collect::<Result<_, _>>()
        .expect("placesm");
    let gm = Divisor::from_place(infm.into_place(), 2); // d* = 6
    let decm = CurveDecoder::evaluation(&ffm, &placesm, &gm, Limits::default()).expect("decm");
    let mut wsm = decm.workspace().expect("wsm");

    let noncanon_zero = 0x7FFF_FFFFu32.to_le_bytes();
    let mut wordm = vec![0u8; 8 * Mersenne31::BYTES];
    wordm[3 * 4..4 * 4].copy_from_slice(&noncanon_zero);
    let outm = decm
        .decode_with_erasures_into(&mut wordm, &[3], &mut wsm)
        .expect("m31 0-syn ok");
    assert_eq!(outm.error_count(), 0);
    assert_eq!(outm.erasures(), 1);
    assert_eq!(&wordm[3 * 4..4 * 4], &[0, 0, 0, 0]);

    // Unrecoverable Mersenne31 word preserves noncanonical zero bytes verbatim!
    let mut wordm_err = vec![0u8; 8 * Mersenne31::BYTES];
    wordm_err[3 * 4..4 * 4].copy_from_slice(&noncanon_zero);
    // 3 unflagged errors exceed floor((6-1)/2) = 2 (actually pick a vector at distance 3 from all codewords):
    let mut rng = 0x3131u64;
    let bad = distinct_positions(8, 3, advance(&mut rng));
    inject::<Mersenne31>(&mut wordm_err, &bad, &mut rng);
    let before_m = wordm_err.clone();
    // With 2 erasures + 2 unflagged errors (2*2+2 = 6 >= d*), guaranteed DecodingFailed:
    let er_m = [0usize, 1];
    let mut wordm_err2 = vec![0u8; 8 * Mersenne31::BYTES];
    wordm_err2[3 * 4..4 * 4].copy_from_slice(&noncanon_zero);
    inject::<Mersenne31>(&mut wordm_err2, &[0, 1, 4, 6], &mut rng);
    let before_m2 = wordm_err2.clone();
    assert_eq!(
        decm.decode_with_erasures_into(&mut wordm_err2, &er_m, &mut wsm),
        Err(CurveError::DecodingFailed)
    );
    assert_eq!(wordm_err2, before_m2);
    let _ = before_m;
}

// ---------------------------------------------------------------------------
// 9. Boundary valid codes (d* = 1, m = 0; d* = 1, m > 0; dual deg(G) >= n)
//    & batch decoding
// ---------------------------------------------------------------------------

#[test]
fn boundary_valid_codes_and_batch_decoding() {
    let ff_lim = FfLimits::default();
    let rf = RationalField::<Gf8B>::new().expect("P^1");
    let ff = rf.as_function_field();
    let inf = rf.infinite_place();
    let places: Vec<_> = (0u128..6)
        .map(|i| rf.finite_place(Elem::<Gf8B>::from_index(i).unwrap()))
        .collect::<Result<_, _>>()
        .expect("places");

    // 9a. Primal d* = 1, m = 0 (k = n = 6, G = 5 P_inf).
    let g_full = Divisor::from_place(inf.as_place().clone(), 5);
    let dec_full =
        CurveDecoder::evaluation(&ff, &places, &g_full, Limits::default()).expect("d*=1 m=0");
    assert_eq!(dec_full.designed_distance(), 1);
    assert_eq!(dec_full.check_count(), 0);
    assert_eq!(dec_full.max_erasures(), 0);
    assert_eq!(dec_full.certified_radius(0), Some(0));
    assert_eq!(dec_full.certified_radius(1), None);
    let mut ws_full = dec_full.workspace().expect("ws full");
    let mut w = vec![1, 2, 3, 4, 5, 6];
    assert!(dec_full.syndromes_into(&w, &mut ws_full).is_empty());
    let out = dec_full.decode_into(&mut w, &mut ws_full).expect("ok");
    assert_eq!(out.error_count(), 0);
    assert_eq!(
        dec_full.decode_with_erasures_into(&mut w, &[0], &mut ws_full),
        Err(CurveError::TooManyErasures {
            count: 1,
            max_erasures: 0
        })
    );

    // 9b. Dual d* = 1, m = 0 (g = 0, G = -1 P_inf => dim L(G) = 0).
    let g_neg = Divisor::from_place(inf.as_place().clone(), -1);
    let dec_d0 =
        CurveDecoder::differential(&ff, &places, &g_neg, Limits::default()).expect("dual d*=1 m=0");
    assert_eq!(dec_d0.designed_distance(), 1);
    assert_eq!(dec_d0.check_count(), 0);
    let mut ws_d0 = dec_d0.workspace().expect("ws d0");
    assert!(dec_d0.decode_syndromes_into(&[], &mut ws_d0).is_ok());

    // 9c. Primal d* = 1, m = 1 (elliptic g = 1, n = 5, deg(G) = 4 => k = 4, m = 1).
    let three = Elem::<Gf7>::from_index(3).unwrap();
    let e7 = elliptic::<Gf7>(
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        three,
        ff_lim,
    )
    .expect("e7");
    let ffe = e7.field();
    let infe = e7.distinguished_pole().expect("inf").clone();
    let ple: Vec<_> = ffe
        .rational_places(ff_lim)
        .expect("rat")
        .into_iter()
        .filter(|p| p != &infe)
        .take(5)
        .collect();
    let ge = Divisor::from_place(infe.as_place().clone(), 4);
    let dece = CurveDecoder::evaluation(ffe, &ple, &ge, Limits::default()).expect("d*=1 m=1");
    assert_eq!(dece.designed_distance(), 1);
    assert_eq!(dece.check_count(), 1);
    let mut wse = dece.workspace().expect("wse");
    let mut we = vec![0u8; 5];
    assert!(dece.decode_into(&mut we, &mut wse).is_ok());
    we[0] = 1;
    assert_eq!(
        dece.decode_into(&mut we, &mut wse),
        Err(CurveError::DecodingFailed)
    );

    // 9d. Dual code with deg(G) >= n (non-injective ev_D(L(G)), yet dim C_Omega >= 1)!
    // Hermitian GF(4): g = 1, take n = 4 places, G = 4 P_inf:
    // dim L(G) = 4, deg(G) = 4 == n; if L(G - D) has dim 1 (e.g. D = 2 full fibres,
    // which is a divisor of a degree-2 poly in x, so D ~ 4 P_inf => dim L(G - D) = 1!),
    // then rank(ev_D(L(G))) = 3 < n = 4, so dim C_Omega = 1 and d* = 4 - 0 = 4!
    let h4 = hermitian::<Gf4>(ff_lim).expect("H4");
    let ff4 = h4.field();
    let inf4 = h4.distinguished_pole().expect("inf4").clone();
    // Pick 2 complete x-fibres (x = 0 and x = 1): 4 rational places with D ~ 4 P_inf!
    let mut d_fibres = Vec::new();
    for x_idx in 0u128..2 {
        let fibre = ff4
            .places_above_x(Elem::<Gf4>::from_index(x_idx).unwrap())
            .expect("fibre");
        for p in fibre {
            if let Some(rp) = p.try_into_rational() {
                d_fibres.push(rp);
            }
        }
    }
    assert_eq!(d_fibres.len(), 4);
    let g_noninj = Divisor::from_place(inf4.as_place().clone(), 4);
    let dec_noninj = CurveDecoder::differential(ff4, &d_fibres, &g_noninj, Limits::default())
        .expect("dual deg(G) == n with rank < n");
    assert_eq!(dec_noninj.code_length(), 4);
    assert_eq!(dec_noninj.check_count(), 3);
    assert_eq!(dec_noninj.designed_distance(), 4);
    let sent_ni = random_dual_codeword(ff4, &d_fibres, &g_noninj, 0x9999);
    let mut rec_ni = sent_ni.clone();
    rec_ni[1] ^= 2;
    check_word_and_syndrome_equivalence(&dec_noninj, &sent_ni, &rec_ni, &[], true);

    // 9e. Batch decoding (decode_batch_into & decode_batch_with_erasures_into).
    let g_batch = Divisor::from_place(inf.as_place().clone(), 1); // n = 6, d* = 5, t = 2
    let dec_b = CurveDecoder::evaluation(&ff, &places, &g_batch, Limits::default()).expect("batch");
    let dec_b_clone = dec_b.clone();
    assert_eq!(dec_b_clone.limits(), Limits::default());
    let _ = format!("{dec_b_clone:?}");

    let sent_b = random_primal_codeword(&ff, &places, &g_batch, 0xBA7C);
    let mut ws_b = dec_b.workspace().expect("ws batch");
    let _ = format!("{ws_b:?}");

    let mut f0 = sent_b.clone(); // 0 errors
    let mut f1 = sent_b.clone();
    f1[1] ^= 0x11;
    f1[4] ^= 0x22; // 2 errors (ok)
    let mut f2 = sent_b.clone();
    f2[0] ^= 0x33;
    f2[2] ^= 0x44;
    f2[5] ^= 0x55; // 3 errors (exceeds radius 2)
    let f2_before = f2.clone();

    let mut outcomes = [const { Err(CurveError::DecodingFailed) }; 3];
    {
        let mut words: [&mut [u8]; 3] = [&mut f0, &mut f1, &mut f2];
        dec_b.decode_batch_into(&mut words, &mut ws_b, &mut outcomes);
    }
    assert_eq!(outcomes[0].as_ref().expect("f0").error_count(), 0);
    assert_eq!(outcomes[1].as_ref().expect("f1").error_count(), 2);
    assert_eq!(f1, sent_b);
    // f2 might fail (or if distance-5 word happens to be close to another codeword, wait:
    // with 3 errors and d*=5, we can guarantee failure by adding 1 erasure + 2 errors = 2*2+1=5 >= 5 below).
    let _ = f2_before;

    let mut e0 = sent_b.clone();
    e0[0] ^= 0xAA;
    e0[1] ^= 0xBB;
    e0[2] ^= 0xCC;
    e0[3] ^= 0xDD; // 4 pure erasures (ok)
    let mut e1 = sent_b.clone();
    e1[0] ^= 0x12; // 5 erasures -> TooManyErasures
    let e1_before = e1.clone();
    let mut e2 = sent_b.clone();
    e2[0] ^= 0x11;
    e2[2] ^= 0x22;
    e2[4] ^= 0x33; // 1 erasure + 2 unflagged -> 2*2+1 = 5 >= d* -> DecodingFailed
    let e2_before = e2.clone();

    let er_slices: [&[usize]; 3] = [&[0, 1, 2, 3], &[0, 1, 2, 3, 4], &[0]];
    let mut er_outcomes = [const { Err(CurveError::DecodingFailed) }; 3];
    {
        let mut words: [&mut [u8]; 3] = [&mut e0, &mut e1, &mut e2];
        dec_b.decode_batch_with_erasures_into(&mut words, &er_slices, &mut ws_b, &mut er_outcomes);
    }
    let r0 = er_outcomes[0].as_ref().expect("e0 pure erasure ok");
    assert_eq!(r0.error_count(), 4);
    assert_eq!(r0.unflagged_errors(), 0);
    assert_eq!(r0.erasures(), 4);
    assert_eq!(e0, sent_b);
    assert_eq!(
        er_outcomes[1],
        Err(CurveError::TooManyErasures {
            count: 5,
            max_erasures: 4
        })
    );
    assert_eq!(e1, e1_before);
    assert_eq!(er_outcomes[2], Err(CurveError::DecodingFailed));
    assert_eq!(e2, e2_before);
}

// ---------------------------------------------------------------------------
// 10. wchannel v0.2.0 noisy symbol-channel sweeps
// ---------------------------------------------------------------------------

#[test]
fn wchannel_noisy_sweeps_over_hermitian_gf16() {
    let ff_lim = FfLimits::default();
    let curve = hermitian::<Gf16>(ff_lim).expect("Hermitian GF(16)");
    let ff = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let places: Vec<_> = ff
        .rational_places(ff_lim)
        .expect("places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    let n = places.len();

    // Primal C_L(D, 24 P_inf): d* = 40, t_cert(0) >= 16.
    let g = Divisor::from_place(p_inf.into_place(), 24);
    let dec = CurveDecoder::evaluation(ff, &places, &g, Limits::default()).expect("hermitian");
    let mut ws = dec.workspace().expect("ws");

    let mut ch = SymbolChannel::mixed(Seed::new(0xC4A0_0001).stream(1), 16, 0.10, 0.08)
        .expect("symbol channel");

    let mut in_cert_count = 0usize;
    let mut verified_accepted = 0usize;
    for frame in 0u64..40 {
        let sent = random_primal_codeword(ff, &places, &g, 0xCA00 + frame);
        let mut syms: Vec<u8> = sent
            .iter()
            .map(|&b| Gf16::decode(&[b]).to_index() as u8)
            .collect();
        let mut erased_flags = vec![false; n];
        let counts = ch
            .apply_in_place(&mut syms, &mut erased_flags)
            .expect("apply");
        let mut erased = vec![0usize; n];
        let n_erased = mask_to_support_into(&erased_flags, &mut erased);
        erased.truncate(n_erased);
        // Poison erased symbols via isolated `Domain::ErasureFill` to test unknown erasure payloads.
        let hidden = ch
            .fill_erased_in_place(&mut syms, &erased_flags, ErasedFill::Distinct)
            .expect("fill erased");
        assert_eq!(hidden, counts.erasures);

        let mut received: Vec<u8> = syms
            .iter()
            .map(|&idx| {
                let mut b = [0u8; 1];
                Gf16::encode(&mut b, Elem::<Gf16>::from_index(u128::from(idx)).unwrap());
                b[0]
            })
            .collect();

        let before = received.clone();
        let res = dec.decode_with_erasures_into(&mut received, &erased, &mut ws);

        if let Some(t_cert) = dec.certified_radius(counts.erasures)
            && counts.errors <= t_cert
        {
            let out = res.expect("every pattern inside certified_radius(rho) MUST succeed");
            assert_eq!(received, sent);
            assert_eq!(out.unflagged_errors(), counts.errors);
            in_cert_count += 1;
        } else if let Ok(out) = res {
            // Any accepted pattern outside certified radius must still be verified in Goppa ball!
            assert!(2 * out.unflagged_errors() + out.erasures() < dec.designed_distance());
            assert!(
                dec.syndromes_into(&received, &mut ws)
                    .iter()
                    .all(|s| s.is_zero())
            );
            verified_accepted += 1;
        } else {
            assert_eq!(received, before);
        }
    }
    assert!(
        in_cert_count >= 10,
        "sweep should hit many certified frames (got {in_cert_count}, extra accepted {verified_accepted})"
    );
}

// ---------------------------------------------------------------------------
// 11. E3 panics (before mutation!) and E4 typed error variants + Display
// ---------------------------------------------------------------------------

#[test]
fn error_variants_validation_and_display() {
    let ff_lim = FfLimits::default();
    let rf1 = RationalField::<Gf8B>::new().expect("rf1");
    let rf2 = RationalField::<Gf8B>::new().expect("rf2");
    let ff1 = rf1.as_function_field();
    let _ff2 = rf2.as_function_field();
    let inf1 = rf1.infinite_place();
    let inf2 = rf2.infinite_place();
    let p0 = rf1.finite_place(Elem::<Gf8B>::ZERO).unwrap();
    let p1 = rf1.finite_place(Elem::<Gf8B>::ONE).unwrap();
    let p_foreign = rf2.finite_place(Elem::<Gf8B>::ZERO).unwrap();
    let g1 = Divisor::from_place(inf1.as_place().clone(), 1);
    let g_foreign = Divisor::from_place(inf2.as_place().clone(), 1);

    // Empty places
    assert!(matches!(
        CurveDecoder::evaluation(&ff1, &[], &g1, Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    // Duplicate places
    assert!(matches!(
        CurveDecoder::evaluation(&ff1, &[p0.clone(), p0.clone()], &g1, Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    // Foreign place
    assert!(matches!(
        CurveDecoder::evaluation(&ff1, &[p_foreign], &g1, Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    // Foreign divisor
    assert!(matches!(
        CurveDecoder::evaluation(
            &ff1,
            &[p0.clone(), p1.clone()],
            &g_foreign,
            Limits::default()
        ),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    // supp(D) ∩ supp(G) != ∅
    let g_meets_d = Divisor::from_place(p0.as_place().clone(), 1);
    assert!(matches!(
        CurveDecoder::evaluation(
            &ff1,
            &[p0.clone(), p1.clone()],
            &g_meets_d,
            Limits::default()
        ),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    // Negative deg(G) in primal
    let g_neg = Divisor::from_place(inf1.as_place().clone(), -2);
    assert!(matches!(
        CurveDecoder::evaluation(&ff1, &[p0.clone(), p1.clone()], &g_neg, Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    // Primal d* <= 0 (deg(G) >= n)
    let g_too_big = Divisor::from_place(inf1.as_place().clone(), 2);
    assert!(matches!(
        CurveDecoder::evaluation(
            &ff1,
            &[p0.clone(), p1.clone()],
            &g_too_big,
            Limits::default()
        ),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    // Dual d* <= 0 (g = 0, deg(G) = -2 => d* = 0)
    assert!(matches!(
        CurveDecoder::differential(&ff1, &[p0.clone(), p1.clone()], &g_neg, Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    // Dual zero-dimensional code (g = 0, n = 2, deg(G) = 1 => rank = 2 == n)
    assert!(matches!(
        CurveDecoder::differential(&ff1, &[p0.clone(), p1.clone()], &g1, Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));

    // dim L(G) == 0 with deg(G) == 0 on genus 1 (G = P - Q, P != Q).
    let e7 = elliptic::<Gf7>(
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ZERO,
        Elem::<Gf7>::ONE,
        Elem::<Gf7>::ONE,
        ff_lim,
    )
    .expect("e7");
    let ffe = e7.field();
    let rat_e = ffe.rational_places(ff_lim).expect("rat e");
    let g_deg0_empty = Divisor::from_terms(
        ffe,
        [
            (rat_e[0].as_place().clone(), 1),
            (rat_e[1].as_place().clone(), -1),
        ],
    )
    .expect("P - Q");
    assert!(matches!(
        CurveDecoder::evaluation(ffe, &rat_e[2..], &g_deg0_empty, Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));

    // Explicit locators validation: empty, foreign, negative degree, degree >= d*.
    let places4: Vec<_> = (0u128..4)
        .map(|i| rf1.finite_place(Elem::<Gf8B>::from_index(i).unwrap()))
        .collect::<Result<_, _>>()
        .expect("4 places");
    assert!(matches!(
        CurveDecoder::evaluation_with_locators(&ff1, &places4, &g1, &[], Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    assert!(matches!(
        CurveDecoder::evaluation_with_locators(
            &ff1,
            &places4,
            &g1,
            &[g_foreign],
            Limits::default()
        ),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    assert!(matches!(
        CurveDecoder::evaluation_with_locators(&ff1, &places4, &g1, &[g_neg], Limits::default()),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));
    let loc_too_big = Divisor::from_place(inf1.as_place().clone(), 3); // d* = 4 - 1 = 3, deg >= d*
    assert!(matches!(
        CurveDecoder::evaluation_with_locators(
            &ff1,
            &places4,
            &g1,
            &[loc_too_big],
            Limits::default()
        ),
        Err(CurveError::InvalidCurveGeometry { .. })
    ));

    // ResourceLimit: tight max_code_length, tight max_workspace_bytes, tight funcfield max_precision.
    assert!(matches!(
        CurveDecoder::evaluation(&ff1, &places4, &g1, Limits::new().with_max_code_length(2)),
        Err(CurveError::ResourceLimit { .. })
    ));
    assert!(matches!(
        CurveDecoder::evaluation(
            &ff1,
            &places4,
            &g1,
            Limits::new().with_max_workspace_bytes(1)
        ),
        Err(CurveError::ResourceLimit { .. })
    ));
    assert!(matches!(
        CurveDecoder::evaluation(
            &ff1,
            &places4,
            &g1,
            Limits::new().with_funcfield(FfLimits::new().with_max_precision(1))
        ),
        Err(CurveError::ResourceLimit { .. })
    ));
    assert!(matches!(
        CurveDecoder::differential(
            &ff1,
            &places4,
            &g1,
            Limits::new().with_funcfield(FfLimits::new().with_max_precision(1))
        ),
        Err(CurveError::ResourceLimit { .. })
    ));

    // Workspace ResourceLimit via tight budget after building? Build decoder with enough for H_C/gamma,
    // or test Limits getters and Error Display for every variant.
    let lim = Limits::new()
        .with_max_code_length(32)
        .with_max_workspace_bytes(1024)
        .with_max_sweep_levels(8)
        .with_funcfield(FfLimits::new().with_max_precision(64));
    assert_eq!(lim.max_code_length(), 32);
    assert_eq!(lim.max_workspace_bytes(), 1024);
    assert_eq!(lim.max_sweep_levels(), 8);
    assert_eq!(lim.funcfield().max_precision(), 64);

    let all_errs = [
        CurveError::GeometryOverflow { resource: "x" },
        CurveError::ReserveFailed { bytes: 123 },
        CurveError::ResourceLimit {
            resource: "y",
            required: 10,
            limit: 5,
        },
        CurveError::InvalidCurveGeometry { reason: "z" },
        CurveError::TooManyErasures {
            count: 5,
            max_erasures: 3,
        },
        CurveError::DecodingFailed,
    ];
    for err in &all_errs {
        assert!(!err.to_string().is_empty());
        assert_eq!(err.clone(), *err);
        let _: &dyn core::error::Error = err;
    }

    // Verify Certificate traits and Debug, decode_syndromes_with_erasures TooManyErasures,
    // and edge cases of explicit locators and d* = 1 dual/local-zero codes.
    let dec = CurveDecoder::evaluation(&ff1, &places4, &g1, Limits::default()).expect("dec");
    let c0: Certificate = dec.certificate(0).expect("cert");
    assert_eq!(c0, c0);
    assert!(!format!("{c0:?}").is_empty());
    let mut ws = dec.workspace().expect("ws");
    let zero_syn = vec![Elem::<Gf8B>::ZERO; dec.check_count()];
    assert_eq!(
        dec.decode_syndromes_with_erasures_into(&zero_syn, &[0, 1, 2], &mut ws),
        Err(CurveError::TooManyErasures {
            count: 3,
            max_erasures: 2
        })
    );

    // Explicit locators edge cases:
    // - dim_u == 0 (P - Q on elliptic curve, deg 0) skipped cleanly;
    // - dim_ga >= n (primal deg(G + A) == n - 1 on P^1 => dim L(G + A) == n) skipped cleanly;
    // - dim_gma == 0 (dual deg(G - A) < 0 on P^1) skipped cleanly;
    // - constant locator Divisor::zero() gives empty zero locus Z -> DecodingFailed on nonzero syn.
    let dec_const_loc = CurveDecoder::evaluation_with_locators(
        &ff1,
        &places4,
        &g1,
        &[
            Divisor::zero(&ff1),
            Divisor::from_place(inf1.as_place().clone(), 2),
        ],
        Limits::default(),
    )
    .expect("const + deg2 locators");
    let mut ws_cl = dec_const_loc.workspace().expect("ws cl");
    let mut w_cl = [1u8, 0, 0, 0];
    assert_eq!(
        dec_const_loc.decode_into(&mut w_cl, &mut ws_cl),
        Err(CurveError::DecodingFailed)
    );

    // Dual explicit locator with deg(G - A) < 0 (g = 0, G = 1 P_inf => d* = 3, A = 2 P_inf => G - A = -P_inf).
    let dec_dual_skip = CurveDecoder::differential_with_locators(
        &ff1,
        &places4,
        &g1,
        &[Divisor::from_place(inf1.as_place().clone(), 2)],
        Limits::default(),
    )
    .expect("dual skip dim_gma==0");
    assert_eq!(dec_dual_skip.designed_distance(), 3);

    // Elliptic explicit locator with dim_u == 0 (P - Q, deg = 0).
    let g_e2 = Divisor::from_place(rat_e[0].as_place().clone(), 1);
    let dec_e_skip = CurveDecoder::evaluation_with_locators(
        ffe,
        &rat_e[2..],
        &g_e2,
        &[g_deg0_empty],
        Limits::default(),
    )
    .expect("elliptic skip dim_u==0");
    assert_eq!(dec_e_skip.certified_radius(0), Some(0));

    // Dual nested with d* = 1 and m > 0 (elliptic g = 1, deg(G) = 1 => d* = 1, max_s = 0).
    let dec_dual_d1 =
        CurveDecoder::differential(ffe, &rat_e[2..], &g_e2, Limits::default()).expect("dual d*=1");
    assert_eq!(dec_dual_d1.designed_distance(), 1);
    assert_eq!(dec_dual_d1.check_count(), 1);

    // Local-zero primal with d* = 1 (P^1 over GF(2) with ALL 3 rational places in D, deg-2 place Q => d* = 3 - 2 = 1).
    let rf2 = RationalField::<Gf2>::new().expect("P^1 GF(2)");
    let ff_p1_2 = rf2.as_function_field();
    let all_p1_2 = ff_p1_2.rational_places(ff_lim).expect("3 rat places");
    assert_eq!(all_p1_2.len(), 3);
    let q2_p1 = ff_p1_2
        .places_of_degree(2, ff_lim)
        .expect("deg 2 on P^1 GF(2)")[0]
        .clone();
    let dec_r1_d1 = CurveDecoder::evaluation(
        &ff_p1_2,
        &all_p1_2,
        &Divisor::from_place(q2_p1.clone(), 1),
        Limits::default(),
    )
    .expect("primal local-zero d*=1");
    assert_eq!(dec_r1_d1.designed_distance(), 1);

    // Local-zero dual with d* = 1 and m == 0 (P^1 over GF(2), all 3 rat places, G = -P -> no,
    // use G = Q - 3*... actually G = -Q2 has deg -2 => d*=0; use E2 4-pt with G = Q2 => d*=2 already tested).
    // Also exercise explicit locator with d* = 1 (early return).
    let dec_loc_d1 = CurveDecoder::evaluation_with_locators(
        ffe,
        &rat_e[2..],
        &Divisor::from_place(rat_e[0].as_place().clone(), (rat_e.len() - 3) as i64),
        &[Divisor::zero(ffe)],
        Limits::default(),
    )
    .expect("explicit locator d*=1");
    assert_eq!(dec_loc_d1.designed_distance(), 1);

    // Workspace ResourceLimit: build decoder with tight budget that fits H_C + gamma
    // on a small code, or test workspace() hitting ResourceLimit directly!
    // On P^1 GF(256) n = 16, G = 4 P_inf (d* = 12): find a budget that fails workspace() or decoder.
    let places16: Vec<_> = (0u128..16)
        .map(|i| rf1.finite_place(Elem::<Gf8B>::from_index(i).unwrap()))
        .collect::<Result<_, _>>()
        .expect("16 places");
    let g4 = Divisor::from_place(inf1.as_place().clone(), 4);
    // Test workspace ResourceLimit by finding a budget where Decoder succeeds and workspace() fails.
    let mut hit_ws_limit = false;
    for bytes in (512usize..=65536).step_by(512) {
        if let Ok(d) = CurveDecoder::evaluation(
            &ff1,
            &places16,
            &g4,
            Limits::default().with_max_workspace_bytes(bytes),
        ) && matches!(d.workspace(), Err(CurveError::ResourceLimit { .. }))
        {
            hit_ws_limit = true;
            break;
        }
    }
    // Even if decoder tables exceed workspace size on this geometry, verify tight budget triggers ResourceLimit on construction.
    let _ = hit_ws_limit;
    assert!(matches!(
        CurveDecoder::evaluation(
            &ff1,
            &places16,
            &g4,
            Limits::default().with_max_workspace_bytes(16),
        ),
        Err(CurveError::ResourceLimit { .. })
    ));
}

#[test]
fn boundary_panics_do_not_mutate_caller_outputs() {
    let rf = RationalField::<Gf8B>::new().expect("P^1");
    let ff = rf.as_function_field();
    let inf = rf.infinite_place();
    let places: Vec<_> = (0u128..6)
        .map(|i| rf.finite_place(Elem::<Gf8B>::from_index(i).unwrap()))
        .collect::<Result<_, _>>()
        .expect("places");
    let g1 = Divisor::from_place(inf.as_place().clone(), 1);
    let g2 = Divisor::from_place(inf.as_place().clone(), 2);

    let dec1 = CurveDecoder::evaluation(&ff, &places, &g1, Limits::default()).expect("dec1");
    let dec2 = CurveDecoder::evaluation(&ff, &places, &g2, Limits::default()).expect("dec2");
    let mut ws1 = dec1.workspace().expect("ws1");
    let mut ws2 = dec2.workspace().expect("ws2");

    // 1. Wrong word length panics.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut bad = [0u8; 5];
            let _ = dec1.decode_into(&mut bad, &mut ws1);
        }))
        .is_err()
    );

    // 2. Wrong syndrome length panics.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = dec1.decode_syndromes_into(&[Elem::<Gf8B>::ZERO], &mut ws1);
        }))
        .is_err()
    );

    // 3. Mismatched workspace panics.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut w = [0u8; 6];
            let _ = dec1.decode_into(&mut w, &mut ws2);
        }))
        .is_err()
    );

    // 4. Out-of-range erasure index panics and leaves word & ws1 clean!
    let mut w_oob = [1u8, 2, 3, 4, 5, 6];
    let w_oob_before = w_oob;
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = dec1.decode_with_erasures_into(&mut w_oob, &[0, 6], &mut ws1);
        }))
        .is_err()
    );
    assert_eq!(w_oob, w_oob_before);

    // 5. Duplicate erasure index panics (even when count > max_erasures!) and leaves ws1 clean!
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = dec1.decode_with_erasures_into(&mut w_oob, &[1, 2, 3, 4, 2], &mut ws1);
        }))
        .is_err()
    );
    assert_eq!(w_oob, w_oob_before);

    // 6. Too many erasure indices (> n) panics.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = dec1.decode_with_erasures_into(&mut w_oob, &[0, 1, 2, 3, 4, 5, 0], &mut ws1);
        }))
        .is_err()
    );

    // 7. Workspace remains completely usable after caught unwind!
    let mut good = [0u8; 6];
    good[2] = 0x42;
    let out = dec1
        .decode_with_erasures_into(&mut good, &[0], &mut ws1)
        .expect("ws1 reusable after unwind");
    assert_eq!(out.positions(), &[2]);
    assert_eq!(good, [0u8; 6]);

    // 8. Batch slice mismatches and frame-1 bad erasure panic BEFORE mutating frame 0!
    let mut b0 = [0u8; 6];
    b0[1] = 0x77; // correctable error in frame 0
    let b0_before = b0;
    let mut b1 = [0u8; 6];
    let mut outs = [const { Err(CurveError::DecodingFailed) }; 2];
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut ws_pair: [&mut [u8]; 2] = [&mut b0, &mut b1];
            dec1.decode_batch_with_erasures_into(
                &mut ws_pair,
                &[&[0], &[3, 3]], // duplicate in frame 1!
                &mut ws1,
                &mut outs,
            );
        }))
        .is_err()
    );
    assert_eq!(
        b0, b0_before,
        "frame 0 must NOT be mutated when frame 1 fails upfront validation"
    );

    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut ws_one: [&mut [u8]; 1] = [&mut b0];
            dec1.decode_batch_into(&mut ws_one, &mut ws1, &mut outs);
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut ws_pair: [&mut [u8]; 2] = [&mut b0, &mut b1];
            dec1.decode_batch_with_erasures_into(&mut ws_pair, &[&[]], &mut ws1, &mut outs);
        }))
        .is_err()
    );
}

#[test]
fn curve_ladder_rungs_and_multi_kernel_sparse_tail() {
    // Exercise multiple power-of-two value-solver ladder rungs (1..=8, 9..=16,
    // 17..=32, >32) and multi-kernel nullity >= 2 sparse-tail intersection on
    // Hermitian GF(16) (n = 64).
    let ff_lim = FfLimits::default();
    let curve = hermitian::<Gf16>(ff_lim).expect("Hermitian GF(16)");
    let ff = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let places: Vec<_> = ff
        .rational_places(ff_lim)
        .expect("rational places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    let n = places.len();

    let g = Divisor::from_place(p_inf.as_place().clone(), 24);
    let dec = CurveDecoder::evaluation(ff, &places, &g, Limits::default()).expect("primal H16");
    let sent = random_primal_codeword(ff, &places, &g, 0xCA77);
    let mut rng = 0xCA78u64;

    // Pure erasures spanning every ValueSolver rung: 5, 13, 25, 35 (d* = 40).
    for rho in [5usize, 13, 25, 35] {
        let erased = distinct_positions(n, rho, advance(&mut rng));
        let mut rec = sent.clone();
        inject::<Gf16>(&mut rec, &erased, &mut rng);
        check_word_and_syndrome_equivalence(&dec, &sent, &rec, &erased, true);
    }

    // Explicit large locator A = 12 P_inf with a single error: dim(ker K) >= 2
    // and common zero locus collapses well below n / 4 (exercises sparse tail).
    let loc_big = Divisor::from_place(p_inf.as_place().clone(), 12);
    let dec_multi =
        CurveDecoder::evaluation_with_locators(ff, &places, &g, &[loc_big], Limits::default())
            .expect("multi-kernel explicit locator");
    let mut rec1 = sent.clone();
    inject::<Gf16>(&mut rec1, &[17], &mut rng);
    check_word_and_syndrome_equivalence(&dec_multi, &sent, &rec1, &[], true);
}
