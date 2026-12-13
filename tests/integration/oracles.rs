//! Naive reference oracles, written once and never optimized: a textbook
//! Peterson–Gorenstein–Zierler matrix-solve locator (the O(ν³) algorithm
//! the key equation replaces), a brute-force small-`ν` magnitude solve by
//! direct Vandermonde elimination, and self-tests pinning both against the
//! production solvers. Deliberately structurally different from
//! Berlekamp–Massey / Euclid / Forney.

use crate::common;

use common::{Gf8B, Gf16, Mersenne31, brute_force_magnitudes, gaussian_solve, pgz_locator};
use fgf::{Elem, FieldBuffer, HasGenerator};
use key_equation_engine::keyeq::{Euclidean, KeyEqScratch, KeyEquation, KeyEquationSolver};
use key_equation_engine::params::RsParams;
use key_equation_engine::syndrome::syndromes;
use poly_ring::poly::Polynomial;

fn fixture<F: FieldBuffer + HasGenerator>(n: usize, k: usize, b: usize, errors: usize, seed: u64) {
    let params = RsParams::<F>::new(n, k, b);
    let mut word = common::random_codeword(&params, seed);
    let mut positions = common::distinct_positions(n, errors, seed ^ 0x9E37);
    positions.sort();
    let mut state = seed ^ 0x85EB;
    let magnitudes = common::inject::<F>(&mut word, &positions, &mut state);

    let values = syndromes(&params, &word).expect("syndromes");
    let radius = params.correction_radius();

    // PGZ must reproduce the production Euclidean locator exactly.
    let oracle_locator = pgz_locator::<F>(&values, radius);
    let mut out = KeyEquation::<F>::with_capacity(radius + 1).expect("out");
    let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
    Euclidean
        .solve(&[&values], &mut out, &mut scratch)
        .expect("solve");
    let produced: Vec<Elem<F>> = out.locator().coefficients().collect();
    assert_eq!(produced.len(), oracle_locator.len());
    for (produced, oracle) in produced.iter().zip(&oracle_locator) {
        assert_eq!(*produced, *oracle);
    }

    // The brute-force magnitudes must match what was injected.
    if errors <= 2 {
        let brute = brute_force_magnitudes(&params, &positions, &values);
        for (brute, injected) in brute.iter().zip(&magnitudes) {
            assert_eq!(*brute, *injected);
        }
    }
}

#[test]
fn pgz_and_brute_force_agree_with_production() {
    for errors in 1..=4 {
        fixture::<Gf8B>(15, 7, 1, errors, 0xA00 + errors as u64); // t = 4
        fixture::<Gf8B>(21, 13, 0, errors, 0xA10 + errors as u64);
        fixture::<Gf8B>(17, 8, 3, errors, 0xA20 + errors as u64);
        fixture::<Gf16>(40, 28, 1, errors, 0xA30 + errors as u64);
    }
}

#[test]
fn pgz_and_brute_force_agree_with_production_in_odd_characteristic() {
    // The Hankel right side carries the recurrence's minus sign; over an
    // odd characteristic the PGZ oracle and the production locator must
    // still agree coefficient for coefficient.
    for errors in 1..=4 {
        fixture::<Mersenne31>(15, 7, 1, errors, 0xA40 + errors as u64); // t = 4
        fixture::<Mersenne31>(21, 13, 0, errors, 0xA50 + errors as u64);
        fixture::<Mersenne31>(17, 8, 3, errors, 0xA60 + errors as u64);
    }
}

#[test]
fn gaussian_solve_rejects_singular_systems() {
    let matrix = vec![
        vec![Elem::<Gf8B>::from_raw(1), Elem::<Gf8B>::from_raw(1)],
        vec![Elem::<Gf8B>::from_raw(1), Elem::<Gf8B>::from_raw(1)],
    ];
    let rhs = vec![Elem::<Gf8B>::from_raw(1), Elem::<Gf8B>::from_raw(0)];
    let solved = gaussian_solve::<Gf8B>(matrix, rhs);
    assert!(solved.is_none());
}

#[test]
fn locator_from_positions_matches_solver() {
    // The locator implied by the error positions — Π(1 − X_p x) built with
    // poly-ring — must equal the solved locator, tying the root→position
    // convention to the solver output.
    let params = RsParams::<Gf8B>::new(15, 7, 1);
    let mut word = common::random_codeword(&params, 0xB00);
    let mut positions = common::distinct_positions(15, 3, 0xB01);
    positions.sort();
    let mut state = 0xB02;
    common::inject::<Gf8B>(&mut word, &positions, &mut state);
    let values = syndromes(&params, &word).expect("syndromes");
    let mut out = KeyEquation::<Gf8B>::with_capacity(8).expect("out");

    let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
    Euclidean
        .solve(&[&values], &mut out, &mut scratch)
        .expect("solve");

    let alpha = Elem::<Gf8B>::GENERATOR;
    // The locator implied by the positions: Π(1 − X_p x), monic at the
    // constant term. Build Π(x − X_p^{-1}) and rescale by Π(−X_p): each
    // factor satisfies (−X_p)·(x − X_p^{-1}) = 1 − X_p x.
    let mut expected = Polynomial::one().expect("one");
    let mut scale = Elem::<Gf8B>::ONE;
    for &position in &positions {
        let locator = alpha.pow(position as u128);
        scale = scale.mul(locator.neg());
        expected = expected
            .multiply_x_plus(locator.inv().neg())
            .expect("locator product");
    }
    expected.scale_assign(scale);
    assert_eq!(out.locator(), &expected);
}
