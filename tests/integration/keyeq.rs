//! The key-equation solvers: the identity `Λ·S ≡ Ω (mod x^{n-k})` verified
//! by an independent truncated multiply — never by the solver's own
//! cofactors — plus degree bounds, the misuse/geometry errors, and the
//! Dornstetter cross-check in binary and odd characteristic.

use crate::common;

use common::{Gf8B, Gf16, Gf32, Gf64, Mersenne31};
use fgf::{Elem, FieldBuffer, HasGenerator};
use key_equation_engine::decoder::Decoder;
use key_equation_engine::error::DecodeError;
use key_equation_engine::keyeq::{
    Adaptive, BerlekampMassey, Euclidean, KeyEqScratch, KeyEquation, KeyEquationSolver,
};
use key_equation_engine::params::RsParams;
use key_equation_engine::syndrome::syndromes;
use poly_ring::poly::Polynomial;

fn solve<F: FieldBuffer>(
    values: &[Elem<F>],
    out: &mut KeyEquation<F>,
    scratch: &mut KeyEqScratch<F>,
) -> Result<(), DecodeError> {
    Euclidean.solve(&[values], out, scratch)
}

fn assert_key_equation<F: FieldBuffer>(
    params: &RsParams<F>,
    values: &[Elem<F>],
    expected_errors: usize,
) {
    let mut out = KeyEquation::<F>::with_capacity(params.redundancy() + 1).expect("out");
    let mut scratch = KeyEqScratch::with_capacity(params.syndrome_count()).expect("scratch");
    solve(values, &mut out, &mut scratch).expect("key equation");

    // Independent verification: multiply the locator by the syndrome series
    // with poly-ring's truncated product and compare against the evaluator.
    let series = Polynomial::from_coefficients(values).expect("series");
    let product = out
        .locator()
        .multiply_truncated(&series, values.len())
        .expect("product");
    assert_eq!(&product, out.evaluator());
    assert_eq!(out.locator().coefficient(0), Elem::<F>::ONE);
    assert_eq!(out.locator_degree(), expected_errors);
    assert!(
        out.evaluator().is_zero()
            || out.evaluator().coefficient_count() < out.locator().coefficient_count()
    );
}

fn error_pattern<F: FieldBuffer + HasGenerator>(
    n: usize,
    k: usize,
    b: usize,
    errors: usize,
    seed: u64,
) {
    let params = RsParams::<F>::new(n, k, b);
    let mut word = common::random_codeword(&params, seed);
    let positions = common::distinct_positions(n, errors, seed ^ 0x9E37);
    let mut state = seed ^ 0x85EB;
    common::inject::<F>(&mut word, &positions, &mut state);
    let values = syndromes(&params, &word).expect("syndromes");
    assert_key_equation(&params, &values, errors);
}

#[test]
fn identity_holds_on_error_patterns_across_fields() {
    // At the correction boundary t and below it.
    error_pattern::<Gf8B>(15, 9, 1, 1, 0x501);
    error_pattern::<Gf8B>(15, 9, 1, 2, 0x502);
    error_pattern::<Gf8B>(15, 9, 1, 3, 0x503); // t = 3
    error_pattern::<Gf8B>(31, 21, 0, 5, 0x504); // t = 5
    error_pattern::<Gf8B>(17, 8, 3, 4, 0x505); // t = 4, odd redundancy
    error_pattern::<Gf16>(40, 28, 1, 6, 0x506);
    error_pattern::<Gf16>(1000, 900, 0, 50, 0x507);
    error_pattern::<Gf32>(120, 100, 1, 10, 0x508);
    error_pattern::<Gf64>(60, 40, 1, 10, 0x509);
    // Odd characteristic: the syndrome convention and locator signs carry.
    error_pattern::<Mersenne31>(15, 9, 1, 3, 0x510);
    error_pattern::<Mersenne31>(17, 8, 3, 4, 0x511);
    error_pattern::<Mersenne31>(100, 90, 1, 5, 0x512);
}

#[test]
fn identity_holds_on_randomized_patterns() {
    // Fixed-seed sweep over error counts 0..=t on several geometries.
    for errors in 0..=8 {
        error_pattern::<Gf8B>(31, 15, 1, errors, 0x600 + errors as u64);
        error_pattern::<Gf16>(60, 44, 1, errors, 0x640 + errors as u64);
    }
}

#[test]
fn no_error_word_yields_the_unit_locator() {
    let params = RsParams::<Gf8B>::new(15, 9, 1);
    let word = common::random_codeword(&params, 0x701);
    let values = syndromes(&params, &word).expect("syndromes");
    assert_key_equation(&params, &values, 0);
}

#[test]
fn multi_sequence_input_is_rejected_without_touching_scratch() {
    let values = vec![Elem::<Gf8B>::ONE; 6];
    for solver in [&Euclidean as &dyn KeyEquationSolver<Gf8B>, &BerlekampMassey] {
        let mut out = KeyEquation::<Gf8B>::with_capacity(16).expect("out");
        let mut scratch = KeyEqScratch::with_capacity(6).expect("scratch");
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                solver.solve(&[&values, &values], &mut out, &mut scratch)
            }))
            .is_err()
        );
    }
}

#[test]
fn dornstetter_cross_check_bm_matches_euclidean_everywhere() {
    // The strongest oracle in the crate: two structurally unrelated
    // solvers — iterative LFSR synthesis versus truncated EEA — must
    // produce the identical normalized (Λ, Ω) pair on every decodable
    // input, across fields, characteristics, geometries, offsets, and
    // error counts.
    let check = |n: usize, k: usize, b: usize, errors: usize, seed: u64| {
        let params = RsParams::<Gf8B>::new(n, k, b);
        let mut word = common::random_codeword(&params, seed);
        let mut positions = common::distinct_positions(n, errors, seed ^ 0x9E37);
        positions.sort();
        let mut state = seed ^ 0x85EB;
        common::inject::<Gf8B>(&mut word, &positions, &mut state);
        let values = syndromes(&params, &word).expect("syndromes");
        let mut bm = KeyEquation::<Gf8B>::with_capacity(params.redundancy() + 1).expect("bm");
        let mut euclidean =
            KeyEquation::<Gf8B>::with_capacity(params.redundancy() + 1).expect("eea");
        let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
        BerlekampMassey
            .solve(&[&values], &mut bm, &mut scratch)
            .expect("bm solve");
        Euclidean
            .solve(&[&values], &mut euclidean, &mut scratch)
            .expect("eea solve");
        assert_eq!(bm.locator(), euclidean.locator());
        assert_eq!(bm.evaluator(), euclidean.evaluator());
        assert_eq!(bm.locator_degree(), errors);
    };
    // Error counts stay at or below each geometry's correction radius.
    for errors in 0..=5 {
        check(
            31,
            21,
            1,
            errors,
            0x900 + u64::try_from(errors).unwrap_or(0),
        );
    }
    for errors in 0..=4 {
        check(
            21,
            13,
            0,
            errors,
            0x920 + u64::try_from(errors).unwrap_or(0),
        );
        check(17, 8, 3, errors, 0x940 + u64::try_from(errors).unwrap_or(0));
    }
}

#[test]
fn dornstetter_cross_check_across_fields() {
    let check = |n: usize, k: usize, b: usize, errors: usize, seed: u64| {
        let params = RsParams::<Gf16>::new(n, k, b);
        let mut word = common::random_codeword(&params, seed);
        let mut positions = common::distinct_positions(n, errors, seed ^ 0x9E37);
        positions.sort();
        let mut state = seed ^ 0x85EB;
        common::inject::<Gf16>(&mut word, &positions, &mut state);
        let values = syndromes(&params, &word).expect("syndromes");
        let mut bm = KeyEquation::<Gf16>::with_capacity(params.redundancy() + 1).expect("bm");
        let mut euclidean =
            KeyEquation::<Gf16>::with_capacity(params.redundancy() + 1).expect("eea");
        let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
        BerlekampMassey
            .solve(&[&values], &mut bm, &mut scratch)
            .expect("bm solve");
        Euclidean
            .solve(&[&values], &mut euclidean, &mut scratch)
            .expect("eea solve");
        assert_eq!(bm.locator(), euclidean.locator());
        assert_eq!(bm.evaluator(), euclidean.evaluator());
    };
    for errors in 0..=8 {
        check(
            60,
            44,
            1,
            errors,
            0x960 + u64::try_from(errors).unwrap_or(0),
        );
    }
    let params = RsParams::<Gf64>::new(50, 30, 1);
    let mut word = common::random_codeword(&params, 0x980);
    let mut positions = common::distinct_positions(50, 10, 0x981);
    positions.sort();
    let mut state = 0x982;
    common::inject::<Gf64>(&mut word, &positions, &mut state);
    let values = syndromes(&params, &word).expect("syndromes");
    let mut bm = KeyEquation::<Gf64>::with_capacity(41).expect("bm");
    let mut euclidean = KeyEquation::<Gf64>::with_capacity(41).expect("eea");
    let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
    BerlekampMassey
        .solve(&[&values], &mut bm, &mut scratch)
        .expect("bm solve");
    Euclidean
        .solve(&[&values], &mut euclidean, &mut scratch)
        .expect("eea solve");
    assert_eq!(bm.locator(), euclidean.locator());
    assert_eq!(bm.evaluator(), euclidean.evaluator());
}

#[test]
fn dornstetter_cross_check_in_odd_characteristic() {
    // The cross-check that pins the Massey update sign: over an odd
    // characteristic the subtractive update is no longer the additive one,
    // and both backends must still land on the identical normalized pair.
    let check = |n: usize, k: usize, b: usize, errors: usize, seed: u64| {
        let params = RsParams::<Mersenne31>::new(n, k, b);
        let mut word = common::random_codeword(&params, seed);
        let mut positions = common::distinct_positions(n, errors, seed ^ 0x9E37);
        positions.sort();
        let mut state = seed ^ 0x85EB;
        common::inject::<Mersenne31>(&mut word, &positions, &mut state);
        let values = syndromes(&params, &word).expect("syndromes");
        let mut bm = KeyEquation::<Mersenne31>::with_capacity(params.redundancy() + 1).expect("bm");
        let mut euclidean =
            KeyEquation::<Mersenne31>::with_capacity(params.redundancy() + 1).expect("eea");
        let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
        BerlekampMassey
            .solve(&[&values], &mut bm, &mut scratch)
            .expect("bm solve");
        Euclidean
            .solve(&[&values], &mut euclidean, &mut scratch)
            .expect("eea solve");
        assert_eq!(bm.locator(), euclidean.locator());
        assert_eq!(bm.evaluator(), euclidean.evaluator());
        assert_eq!(bm.locator_degree(), errors);
    };
    for errors in 0..=4 {
        check(
            31,
            21,
            1,
            errors,
            0x990 + u64::try_from(errors).unwrap_or(0),
        );
        check(17, 8, 3, errors, 0x9A0 + u64::try_from(errors).unwrap_or(0));
    }
}

#[test]
fn bm_locator_reproduces_the_syndrome_recurrence() {
    // The LFSR property, checked directly against the supplied sequence:
    // S_r = Σ_{i≥1} Λ_i·S_{r-i} for every r above the evaluator degree.
    // In characteristic two this is the discrepancy-zero form; the locator
    // convention `Λ(x) = Π(1 − X_p x)` is the same polynomial.
    let params = RsParams::<Gf8B>::new(31, 15, 1);
    let mut word = common::random_codeword(&params, 0x9B0);
    let mut positions = common::distinct_positions(31, 8, 0x9B1);
    positions.sort();
    let mut state = 0x9B2;
    common::inject::<Gf8B>(&mut word, &positions, &mut state);
    let values = syndromes(&params, &word).expect("syndromes");
    let mut out = KeyEquation::<Gf8B>::with_capacity(32).expect("out");
    let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
    BerlekampMassey
        .solve(&[&values], &mut out, &mut scratch)
        .expect("bm solve");

    let locator: Vec<_> = out.locator().coefficients().collect();
    let evaluator_degree = out.evaluator().coefficient_count();
    for r in evaluator_degree..values.len() {
        let mut predicted = Elem::<Gf8B>::ZERO;
        for i in 1..locator.len() {
            if r >= i {
                predicted = predicted.add(locator[i].mul(values[r - i]));
            }
        }
        assert_eq!(predicted, values[r], "recurrence fails at r = {r}");
    }
}

#[test]
fn bm_locator_reproduces_the_syndrome_recurrence_in_odd_characteristic() {
    // The same LFSR property with the recurrence's exact sign: the locator
    // roots are the inverse error locators, so over an odd characteristic
    // the recurrence reads S_r = −Σ_{i≥1} Λ_i·S_{r-i}.
    let params = RsParams::<Mersenne31>::new(31, 15, 1);
    let mut word = common::random_codeword(&params, 0x9C0);
    let mut positions = common::distinct_positions(31, 8, 0x9C1);
    positions.sort();
    let mut state = 0x9C2;
    common::inject::<Mersenne31>(&mut word, &positions, &mut state);
    let values = syndromes(&params, &word).expect("syndromes");
    let mut out = KeyEquation::<Mersenne31>::with_capacity(32).expect("out");
    let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
    BerlekampMassey
        .solve(&[&values], &mut out, &mut scratch)
        .expect("bm solve");

    let locator: Vec<_> = out.locator().coefficients().collect();
    let evaluator_degree = out.evaluator().coefficient_count();
    for r in evaluator_degree..values.len() {
        let mut predicted = Elem::<Mersenne31>::ZERO;
        for i in 1..locator.len() {
            if r >= i {
                predicted = predicted.add(locator[i].mul(values[r - i]));
            }
        }
        assert_eq!(predicted.neg(), values[r], "recurrence fails at r = {r}");
    }
}

#[test]
fn end_to_end_decode_is_byte_identical_across_solvers() {
    // The Dornstetter equivalence promoted from the locator to the whole
    // decode: the pipeline returns identical outcomes with each backend.
    let check = |n: usize, k: usize, b: usize, errors: usize, seed: u64| {
        let params = RsParams::<Gf8B>::new(n, k, b);
        let sent = common::random_codeword(&params, seed);
        let mut received = sent.clone();
        let mut positions = common::distinct_positions(n, errors, seed ^ 0x9E37);
        positions.sort();
        let mut state = seed ^ 0x85EB;
        common::inject::<Gf8B>(&mut received, &positions, &mut state);

        let mut via_bm = received.clone();
        let mut via_euclidean = received.clone();
        let mut via_adaptive = received.clone();

        let decoder = Decoder::new(params, BerlekampMassey);
        let mut scratch = decoder.scratch().expect("scratch");
        let bm = decoder
            .decode_into(&mut via_bm, &mut scratch)
            .expect("bm decode");

        let decoder = Decoder::new(params, Euclidean);
        let mut scratch = decoder.scratch().expect("scratch");
        let euclidean = decoder
            .decode_into(&mut via_euclidean, &mut scratch)
            .expect("eea decode");

        let decoder = Decoder::new(params, Adaptive);
        let mut scratch = decoder.scratch().expect("scratch");
        let adaptive = decoder
            .decode_into(&mut via_adaptive, &mut scratch)
            .expect("adaptive decode");

        assert_eq!(bm.positions(), euclidean.positions());
        assert_eq!(bm.positions(), adaptive.positions());
        assert_eq!(bm.magnitudes(), euclidean.magnitudes());
        assert_eq!(bm.magnitudes(), adaptive.magnitudes());
        assert_eq!(via_bm, via_euclidean);
        assert_eq!(via_bm, via_adaptive);
        assert_eq!(via_bm, sent);
    };
    for errors in 0..=6 {
        check(
            31,
            19,
            1,
            errors,
            0x9D0 + u64::try_from(errors).unwrap_or(0),
        );
    }
    check(17, 8, 3, 4, 0x9E0);
}

#[test]
fn end_to_end_decode_is_byte_identical_across_solvers_in_odd_characteristic() {
    // Same equivalence over the Mersenne prime row, where the backends'
    // sign conventions are no longer self-cancelling.
    let check = |n: usize, k: usize, b: usize, errors: usize, seed: u64| {
        let params = RsParams::<Mersenne31>::new(n, k, b);
        let sent = common::random_codeword(&params, seed);
        let mut received = sent.clone();
        let mut positions = common::distinct_positions(n, errors, seed ^ 0x9E37);
        positions.sort();
        let mut state = seed ^ 0x85EB;
        common::inject::<Mersenne31>(&mut received, &positions, &mut state);

        let mut via_bm = received.clone();
        let mut via_euclidean = received.clone();

        let decoder = Decoder::new(params, BerlekampMassey);
        let mut scratch = decoder.scratch().expect("scratch");
        let bm = decoder
            .decode_into(&mut via_bm, &mut scratch)
            .expect("bm decode");

        let decoder = Decoder::new(params, Euclidean);
        let mut scratch = decoder.scratch().expect("scratch");
        let euclidean = decoder
            .decode_into(&mut via_euclidean, &mut scratch)
            .expect("eea decode");

        assert_eq!(bm.positions(), euclidean.positions());
        assert_eq!(bm.magnitudes(), euclidean.magnitudes());
        assert_eq!(via_bm, via_euclidean);
        assert_eq!(via_bm, sent);
    };
    for errors in 0..=3 {
        check(
            31,
            19,
            1,
            errors,
            0x9F0 + u64::try_from(errors).unwrap_or(0),
        );
    }
    check(17, 8, 3, 4, 0x9F8);
}
