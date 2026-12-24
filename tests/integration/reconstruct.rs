//! The evaluation-domain rational reconstruction: admissible normalized
//! output over binary and odd-prime fields, support containing zero, zero
//! locators, even and odd redundancy, the `R = 0` / `t = 0` endpoints, and
//! typed undecodability. Each success case runs the codec side of the
//! contract: exact division to the message and re-evaluation against the
//! received word.

use crate::common;

use common::{Gf8B, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem as _};
use key_equation_engine::error::ReconstructionError;
use key_equation_engine::reconstruct::{Reconstruction, reconstruct};
use poly_ring::eval::interpolate_lagrange;
use poly_ring::poly::Polynomial;

/// Distinct presentation-indexed support, optionally including zero.
/// Reconstruction does not require a multiplicative generator.
fn support<F: FieldBuffer>(m: usize, zero: bool) -> Vec<Elem<F>> {
    let start = usize::from(!zero);
    (start..start + m)
        .map(|index| Elem::<F>::from_index(index as u128).expect("bounded support index"))
        .collect()
}

/// The plan modulus `M = Π(X − s)` over the support.
fn plan_modulus<F: FieldBuffer>(points: &[Elem<F>]) -> Polynomial<F> {
    let mut modulus = Polynomial::<F>::one().expect("one");
    for &point in points {
        modulus = modulus
            .multiply_x_plus(point.neg())
            .expect("modulus factor");
    }
    modulus
}

/// One codec-shaped reconstruction case: message `f` of degree `< k`,
/// codeword `f(s)`, `errors` nonzero additive corruptions, interpolation of
/// the received word, reconstruction, and the codec-side checks — exact
/// division back to `f`, admissibility bounds, monic normalization, the
/// cofactor relation, and re-evaluation against the received word.
fn codec_case<F: FieldBuffer>(
    m: usize,
    k: usize,
    t: usize,
    errors: usize,
    zero_support: bool,
    seed: u64,
) {
    assert!(errors <= t, "case setup");
    let points = support::<F>(m, zero_support);
    let modulus = plan_modulus::<F>(&points);
    let mut state = seed;

    // Message polynomial of degree < k.
    let degree =
        usize::try_from(common::advance(&mut state) % u64::try_from(k).expect("dimension"))
            .expect("degree");
    let mut message = Vec::with_capacity(degree + 1);
    for index in 0..=degree {
        let value = if index == degree {
            // A nonzero leading coefficient keeps the degree honest.
            common::nonzero_elem::<F>(&mut state)
        } else {
            common::noise_elem::<F>(&mut state)
        };
        message.push(value);
    }
    let f = Polynomial::from_coefficients(&message).expect("message");

    // Codeword and corrupted received word.
    let codeword: Vec<Elem<F>> = points.iter().map(|&point| f.evaluate(point)).collect();
    let mut error_positions = common::distinct_positions(m, errors, seed ^ 0x9E37);
    error_positions.sort();
    let mut received = codeword.clone();
    for &position in &error_positions {
        let magnitude = common::nonzero_elem::<F>(&mut state);
        received[position] = received[position].add(magnitude);
    }

    // The codec's interpolant of the received word over the support.
    let interpolant =
        interpolate_lagrange::<F>(&points, &received).expect("interpolant over distinct support");

    let reconstruction = reconstruct(&modulus, &interpolant, k, t).expect("reconstruction");
    let Reconstruction {
        numerator,
        denominator,
    } = reconstruction;

    // Normalization: the denominator is monic by its leading coefficient.
    assert_eq!(
        denominator.leading_coefficient(),
        Some(Elem::<F>::ONE),
        "denominator must be monic"
    );
    // Admissibility bounds.
    let locator_degree = denominator.degree().expect("nonzero denominator");
    assert!(locator_degree <= t, "denominator degree within the budget");
    if !numerator.is_zero() {
        let numerator_degree = numerator.degree().expect("nonzero numerator");
        assert!(
            numerator_degree < k + locator_degree,
            "numerator degree below k + deg E"
        );
    }
    // Cofactor relation: N ≡ E·R (mod M).
    assert_eq!(
        denominator
            .multiply_mod(&interpolant, &modulus)
            .expect("relation"),
        numerator,
        "numerator must be the canonical locator·interpolant mod modulus"
    );
    // The codec's exact division recovers the message, in every
    // characteristic.
    let recovered = numerator
        .divide_exact(&denominator)
        .expect("exact division");
    assert_eq!(recovered, f, "N/E must be the message polynomial");
    // Re-evaluation against the received word: every corrupted position is
    // a denominator root (the locator is not promised minimal, so it may
    // also cover clean points — only this direction is contractual).
    for &index in &error_positions {
        assert!(
            denominator.evaluate(points[index]).is_zero(),
            "corrupted position {index} must be a denominator root"
        );
    }
}

#[test]
fn reconstructs_bounded_error_patterns_over_the_binary_row() {
    // Even redundancy (m − k = 4, t = 2) and odd redundancy (m − k = 3,
    // t = 1), with and without zero in the support.
    codec_case::<Gf8B>(6, 2, 2, 0, false, 0xC001);
    codec_case::<Gf8B>(6, 2, 2, 1, false, 0xC002);
    codec_case::<Gf8B>(6, 2, 2, 2, true, 0xC003);
    codec_case::<Gf8B>(6, 3, 1, 1, true, 0xC004);
    codec_case::<Gf8B>(9, 4, 2, 2, true, 0xC005);
    codec_case::<Gf8B>(9, 4, 2, 1, false, 0xC006);
    codec_case::<Gf8B>(10, 3, 3, 3, true, 0xC007); // m − k = 7, t = 3
    codec_case::<Gf8B>(15, 9, 3, 2, false, 0xC008);
}

#[test]
fn reconstructs_bounded_error_patterns_over_the_odd_prime_row() {
    // The Mersenne prime row: same plans, where the locator's leading
    // coefficient and the evaluator's signs are no longer self-cancelling.
    codec_case::<Mersenne31>(6, 2, 2, 0, false, 0xC101);
    codec_case::<Mersenne31>(6, 2, 2, 1, true, 0xC102);
    codec_case::<Mersenne31>(6, 2, 2, 2, false, 0xC103);
    codec_case::<Mersenne31>(6, 3, 1, 1, true, 0xC104);
    codec_case::<Mersenne31>(9, 4, 2, 2, true, 0xC105);
    codec_case::<Mersenne31>(10, 3, 3, 2, false, 0xC106);
    codec_case::<Mersenne31>(15, 9, 3, 3, true, 0xC107);
}

#[test]
fn zero_received_polynomial_returns_the_unit_ratio() {
    let points = support::<Gf8B>(6, true);
    let modulus = plan_modulus::<Gf8B>(&points);
    let zero = Polynomial::<Gf8B>::zero();
    let reconstruction = reconstruct(&modulus, &zero, 2, 2).expect("zero interpolant");
    assert!(reconstruction.numerator.is_zero());
    assert!(reconstruction.denominator.is_one());

    let points = support::<Mersenne31>(5, false);
    let modulus = plan_modulus::<Mersenne31>(&points);
    let reconstruction =
        reconstruct(&modulus, &Polynomial::zero(), 2, 1).expect("zero interpolant");
    assert!(reconstruction.numerator.is_zero());
    assert!(reconstruction.denominator.is_one());
}

#[test]
fn zero_error_budget_returns_the_interpolant_only_below_the_dimension() {
    let points = support::<Gf8B>(6, false);
    let modulus = plan_modulus::<Gf8B>(&points);
    // deg R < k: the interpolant is its own message over the unit locator.
    let interpolant = Polynomial::from_coefficients(&[
        Elem::<Gf8B>::from_raw(0x11),
        Elem::<Gf8B>::from_raw(0x22),
    ])
    .expect("low-degree interpolant");
    let reconstruction = reconstruct(&modulus, &interpolant, 3, 0).expect("t=0 admissible");
    assert_eq!(reconstruction.numerator, interpolant);
    assert!(reconstruction.denominator.is_one());

    // deg R ≥ k with t = 0: the locator is forced to the unit and the
    // numerator degree bound cannot hold — typed failure.
    let interpolant = Polynomial::from_coefficients(&[
        Elem::<Gf8B>::from_raw(0x11),
        Elem::<Gf8B>::from_raw(0x22),
        Elem::<Gf8B>::from_raw(0x33),
    ])
    .expect("degree-2 interpolant");
    assert_eq!(
        reconstruct(&modulus, &interpolant, 2, 0),
        Err(ReconstructionError::Undecodable)
    );
}

#[test]
fn zero_error_budget_returns_the_interpolant_over_the_odd_prime_row() {
    let points = support::<Mersenne31>(6, true);
    let modulus = plan_modulus::<Mersenne31>(&points);
    let interpolant =
        Polynomial::from_coefficients(&[Elem::<Mersenne31>::from_residue(5).expect("residue")])
            .expect("constant interpolant");
    let reconstruction = reconstruct(&modulus, &interpolant, 3, 0).expect("t=0 admissible");
    assert_eq!(reconstruction.numerator, interpolant);
    assert!(reconstruction.denominator.is_one());
    let interpolant = Polynomial::from_coefficients(&[
        Elem::<Mersenne31>::from_residue(5).expect("residue"),
        Elem::<Mersenne31>::ONE,
    ])
    .expect("degree-one interpolant");
    assert_eq!(
        reconstruct(&modulus, &interpolant, 1, 0),
        Err(ReconstructionError::Undecodable)
    );
}

#[test]
fn interpolant_between_dimension_and_stop_fails_typed() {
    // A valid-geometry interpolant of degree in [k, k+t): the stopped EEA
    // lands on the interpolant over the unit locator, whose numerator
    // degree violates the bound — and no admissible pair exists, since a
    // message within `t` disagreements would force the interpolant degree
    // to at least `m − t ≥ k + t`.
    for zero_support in [false, true] {
        let points = support::<Gf8B>(6, zero_support);
        let modulus = plan_modulus::<Gf8B>(&points);
        let interpolant = Polynomial::from_coefficients(&[
            Elem::<Gf8B>::from_raw(0x11),
            Elem::<Gf8B>::from_raw(0x22),
            Elem::<Gf8B>::from_raw(0x33),
        ])
        .expect("degree-2 interpolant, inside [k, k+t) = [2, 4)");
        assert_eq!(
            reconstruct(&modulus, &interpolant, 2, 2),
            Err(ReconstructionError::Undecodable)
        );
    }
}

#[test]
fn zero_locator_is_normalized_by_the_leading_coefficient() {
    // Support containing zero with the single error at the zero point:
    // the minimal locator is X itself, so the admissible denominator has
    // E(0) = 0 — legal, because the normalization is by the leading
    // coefficient, never the constant term.
    let points = support::<Gf8B>(4, true); // {0, 1, α, α²}
    let modulus = plan_modulus::<Gf8B>(&points);
    let mut state = 0xC201_u64;
    let message = vec![
        common::noise_elem::<Gf8B>(&mut state),
        common::nonzero_elem::<Gf8B>(&mut state),
    ];
    let f = Polynomial::from_coefficients(&message).expect("message");
    let codeword: Vec<Elem<Gf8B>> = points.iter().map(|&point| f.evaluate(point)).collect();
    let mut received = codeword.clone();
    let error = common::nonzero_elem::<Gf8B>(&mut state);
    received[0] = received[0].add(error); // the zero support point

    let interpolant = interpolate_lagrange::<Gf8B>(&points, &received).expect("interpolant");
    let reconstruction = reconstruct(&modulus, &interpolant, 2, 1).expect("reconstruction");
    assert_eq!(
        reconstruction.denominator.coefficient(0),
        Elem::<Gf8B>::ZERO,
        "the locator covers the zero point and keeps its zero constant term"
    );
    assert_eq!(
        reconstruction.denominator.leading_coefficient(),
        Some(Elem::<Gf8B>::ONE)
    );
    let recovered = reconstruction
        .numerator
        .divide_exact(&reconstruction.denominator)
        .expect("exact division");
    assert_eq!(recovered, f);
}

#[test]
fn reconstruction_geometry_is_panicking() {
    let points = support::<Gf8B>(4, false);
    let modulus = plan_modulus::<Gf8B>(&points);
    let interpolant = Polynomial::from_coefficients(&[Elem::<Gf8B>::from_raw(0x11)]).expect("r");

    // Zero modulus.
    let zero = Polynomial::<Gf8B>::zero();
    assert_panics(|| {
        let _ = reconstruct(&zero, &interpolant, 2, 1);
    });
    // Constant modulus.
    let constant = Polynomial::from_coefficients(&[Elem::<Gf8B>::from_raw(0x11)]).expect("const");
    assert_panics(|| {
        let _ = reconstruct(&constant, &interpolant, 2, 1);
    });
    // Zero dimension.
    assert_panics(|| {
        let _ = reconstruct(&modulus, &interpolant, 0, 1);
    });
    // Dimension above the modulus degree.
    assert_panics(|| {
        let _ = reconstruct(&modulus, &interpolant, 5, 1);
    });
    // Budget above half the redundancy: 2·2 > 4 − 2 = 2.
    assert_panics(|| {
        let _ = reconstruct(&modulus, &interpolant, 2, 2);
    });
    // Interpolant degree not below the modulus degree.
    let high = Polynomial::from_coefficients(&[
        Elem::<Gf8B>::from_raw(0x11),
        Elem::<Gf8B>::from_raw(0x22),
        Elem::<Gf8B>::from_raw(0x33),
        Elem::<Gf8B>::from_raw(0x44),
        Elem::<Gf8B>::ONE,
    ])
    .expect("degree-4 interpolant");
    assert_panics(|| {
        let _ = reconstruct(&modulus, &high, 2, 1);
    });
}

/// Runs `operation` and requires it to panic: mis-shaped reconstruction
/// geometry is a precondition failure, never a typed outcome.
fn assert_panics(operation: impl FnOnce() + std::panic::UnwindSafe) {
    std::panic::catch_unwind(operation).expect_err("mis-shaped geometry must panic");
}

/// Arbitrary received words, almost all beyond the decoding radius: every
/// call either returns an admissible pair satisfying `N ≡ E·R (mod M)` within
/// the degree bounds, or reports `Undecodable` — never anything else.
fn arbitrary_interpolants_are_admissible_or_undecodable<F: FieldBuffer>(seed: u64) {
    let (m, k, t) = (12, 4, 2);
    let points = support::<F>(m, false);
    let modulus = plan_modulus::<F>(&points);
    let (mut accepted, mut rejected) = (0, 0);
    for case in 0..400u64 {
        let mut state = seed + case;
        let received: Vec<Elem<F>> = (0..m)
            .map(|_| common::noise_elem::<F>(&mut state))
            .collect();
        let interpolant = interpolate_lagrange::<F>(&points, &received).expect("interpolant");
        match reconstruct(&modulus, &interpolant, k, t) {
            Ok(Reconstruction {
                numerator,
                denominator,
            }) => {
                let locator_degree = denominator.degree().expect("nonzero denominator");
                assert!(locator_degree <= t);
                if let Some(numerator_degree) = numerator.degree() {
                    assert!(numerator_degree < k + locator_degree);
                }
                assert_eq!(
                    denominator
                        .multiply_mod(&interpolant, &modulus)
                        .expect("relation"),
                    numerator
                );
                accepted += 1;
            }
            Err(error) => {
                assert_eq!(error, ReconstructionError::Undecodable);
                rejected += 1;
            }
        }
    }
    assert!(rejected > 0, "{accepted} accepted, {rejected} rejected");
}

#[test]
fn arbitrary_interpolants_are_admissible_or_undecodable_over_both_rows() {
    arbitrary_interpolants_are_admissible_or_undecodable::<Gf8B>(0xD000);
    arbitrary_interpolants_are_admissible_or_undecodable::<Mersenne31>(0xD100);
}

#[test]
fn reconstruct_into_matches_reconstruct_and_preserves_output_on_error() {
    use key_equation_engine::keyeq::KeyEqScratch;
    use key_equation_engine::reconstruct::reconstruct_into;

    fn check_field<F: FieldBuffer + PartialEq>(seed: u64) {
        let (m, k, t) = (12, 4, 2);
        let points = support::<F>(m, true);
        let modulus = plan_modulus::<F>(&points);
        let mut scratch = KeyEqScratch::<F>::with_capacity(m).expect("scratch");
        let mut out = Reconstruction {
            numerator: Polynomial::zero(),
            denominator: Polynomial::zero(),
        };

        // Zero interpolant.
        let zero = Polynomial::<F>::zero();
        reconstruct_into(&modulus, &zero, k, t, &mut out, &mut scratch).expect("zero");
        assert_eq!(out, reconstruct(&modulus, &zero, k, t).expect("zero ref"));

        // t = 0 admissible and undecodable (leaves `out` untouched).
        let low = Polynomial::from_coefficients(&[Elem::<F>::ONE]).expect("low");
        reconstruct_into(&modulus, &low, 2, 0, &mut out, &mut scratch).expect("t=0 ok");
        assert_eq!(out, reconstruct(&modulus, &low, 2, 0).expect("t=0 ref"));
        let saved = out.clone();
        let high = Polynomial::from_coefficients(&[Elem::<F>::ONE, Elem::<F>::ONE, Elem::<F>::ONE])
            .expect("deg 2");
        assert_eq!(
            reconstruct_into(&modulus, &high, 2, 0, &mut out, &mut scratch),
            Err(ReconstructionError::Undecodable)
        );
        assert_eq!(out, saved, "t=0 undecodable must leave out untouched");

        // Error-free, zero-locator, full-radius, and undecodable sweeps.
        for case in 0..80u64 {
            let mut state = seed + case;
            let received: Vec<Elem<F>> = (0..m)
                .map(|_| common::noise_elem::<F>(&mut state))
                .collect();
            let interpolant = interpolate_lagrange::<F>(&points, &received).expect("interp");
            let expected = reconstruct(&modulus, &interpolant, k, t);
            let before = out.clone();
            let got = reconstruct_into(&modulus, &interpolant, k, t, &mut out, &mut scratch);
            match (got, expected) {
                (Ok(()), Ok(exp)) => assert_eq!(out, exp, "case {case}"),
                (Err(g), Err(e)) => {
                    assert_eq!(g, e, "case {case}");
                    assert_eq!(out, before, "failed reconstruct_into must preserve out");
                }
                (g, e) => panic!("case {case}: mismatch {g:?} vs {e:?}"),
            }
        }

        // Mis-shaped geometry still panics.
        let mut out_ref = out.clone();
        assert_panics(std::panic::AssertUnwindSafe(|| {
            let _ = reconstruct_into(&zero, &low, 2, 1, &mut out_ref, &mut scratch);
        }));
    }

    check_field::<Gf8B>(0xE000);
    check_field::<Mersenne31>(0xE100);
}

#[test]
fn reconstruct_supports_non_square_free_multiplicity_moduli() {
    use key_equation_engine::keyeq::KeyEqScratch;
    use key_equation_engine::reconstruct::reconstruct_into;

    fn check_mult<F: FieldBuffer + PartialEq>(
        sites: usize,
        mult: usize,
        k: usize,
        corrupted_sites: usize,
        zero_support: bool,
        seed: u64,
    ) {
        let points = support::<F>(sites, zero_support);
        let mut modulus = Polynomial::<F>::one().expect("one");
        for &pt in &points {
            let mut factor = Polynomial::<F>::one().expect("one");
            for _ in 0..mult {
                factor = factor.multiply_x_plus(pt.neg()).expect("factor");
            }
            modulus = modulus.multiply(&factor).expect("mul");
        }
        let m = sites * mult;
        let t = corrupted_sites * mult;
        assert!(2 * t <= m - k);
        let mut state = seed;
        let msg_coeffs: Vec<Elem<F>> = (0..k)
            .map(|i| {
                if i + 1 == k {
                    common::nonzero_elem::<F>(&mut state)
                } else {
                    common::noise_elem::<F>(&mut state)
                }
            })
            .collect();
        let message = Polynomial::from_coefficients(&msg_coeffs).expect("msg");
        let err_sites = common::distinct_positions(sites, corrupted_sites, seed ^ 0x55AA);
        // Build CRT perturbation R = f + sum_{i in err} h_i * prod_{j!=i} (x - pt_j)^mult
        // (scaled to be nonzero mod (x - pt_i)^mult).
        let mut received = message.clone();
        for &idx in &err_sites {
            let mut lag = Polynomial::<F>::one().expect("one");
            for (j, &pt) in points.iter().enumerate() {
                if j != idx {
                    for _ in 0..mult {
                        lag = lag.multiply_x_plus(pt.neg()).expect("lag factor");
                    }
                }
            }
            let bump = common::nonzero_elem::<F>(&mut state);
            lag.scale_assign(bump);
            let mut sum = received.clone();
            sum.add_scaled_assign(Elem::<F>::ONE, &lag).expect("add");
            received = sum;
        }
        let (_, interpolant) = received.div_rem(&modulus).expect("reduce mod M");
        let res = reconstruct(&modulus, &interpolant, k, t).expect("non-square-free reconstruct");
        assert_eq!(res.denominator.leading_coefficient(), Some(Elem::<F>::ONE));
        assert!(res.denominator.degree().expect("nonzero") <= t);
        assert_eq!(
            res.denominator
                .multiply_mod(&interpolant, &modulus)
                .expect("rel"),
            res.numerator
        );
        let recovered = res
            .numerator
            .divide_exact(&res.denominator)
            .expect("exact div");
        assert_eq!(recovered, message);

        let mut out = Reconstruction {
            numerator: Polynomial::zero(),
            denominator: Polynomial::zero(),
        };
        let mut scratch = KeyEqScratch::<F>::with_capacity(m).expect("scratch");
        reconstruct_into(&modulus, &interpolant, k, t, &mut out, &mut scratch)
            .expect("reconstruct_into");
        assert_eq!(out, res);
    }

    check_mult::<Gf8B>(6, 2, 4, 2, true, 0xF001);
    check_mult::<Gf8B>(5, 3, 5, 1, false, 0xF002);
    check_mult::<Mersenne31>(6, 2, 4, 2, true, 0xF003);
    check_mult::<Mersenne31>(5, 3, 3, 2, true, 0xF004);
}

#[test]
fn reconstruct_proper_recovers_syndrome_pairs_and_handles_edge_cases() {
    use key_equation_engine::keyeq::KeyEqScratch;
    use key_equation_engine::reconstruct::{reconstruct_proper, reconstruct_proper_into};

    fn check_proper<F: FieldBuffer + PartialEq>(
        m: usize,
        t: usize,
        errors: usize,
        zero_support: bool,
        seed: u64,
    ) {
        let pts = support::<F>(m, zero_support);
        let mut state = seed;
        let err_pos = common::distinct_positions(m, errors, seed ^ 0x7711);

        let mut sigma_true = Polynomial::<F>::one().expect("one");
        for &pos in &err_pos {
            sigma_true = sigma_true
                .multiply_x_plus(pts[pos].neg())
                .expect("sigma factor");
        }
        // Build a Goppa/Alternant-style modulus M of degree m coprime to sigma_true
        // (matching g(alpha_i) != 0).
        let mut modulus = Polynomial::<F>::one().expect("one");
        for i in 0..m {
            let root = Elem::<F>::from_index((m + 1 + i) as u128).expect("disjoint modulus root");
            modulus = modulus.multiply_x_plus(root.neg()).expect("modulus factor");
        }
        // Build a proper numerator omega of degree < errors with gcd(omega, sigma) = 1
        // via random nonzero evaluations at the error points (Chinese Remainder).
        let mut omega_true = Polynomial::<F>::zero();
        for &pos in &err_pos {
            let mut basis = Polynomial::<F>::one().expect("one");
            let mut denom = Elem::<F>::ONE;
            for &other in &err_pos {
                if other != pos {
                    basis = basis
                        .multiply_x_plus(pts[other].neg())
                        .expect("basis factor");
                    denom = denom.mul(pts[pos].sub(pts[other]));
                }
            }
            let val = common::nonzero_elem::<F>(&mut state).mul(denom.inv());
            basis.scale_assign(val);
            omega_true
                .add_scaled_assign(Elem::<F>::ONE, &basis)
                .expect("add");
        }
        let inv_sigma = {
            let bez = sigma_true.extended_gcd(&modulus).expect("bezout");
            assert!(bez.gcd.is_one());
            bez.a_cofactor
        };
        let syndrome = omega_true
            .multiply_mod(&inv_sigma, &modulus)
            .expect("syndrome");

        let got = reconstruct_proper(&modulus, &syndrome, t).expect("reconstruct_proper");
        assert_eq!(got.denominator, sigma_true);
        assert_eq!(got.numerator, omega_true);
        assert_eq!(got.denominator.leading_coefficient(), Some(Elem::<F>::ONE));
        assert!(got.denominator.degree().expect("nonzero") <= t);
        if let Some(d_omega) = got.numerator.degree() {
            assert!(d_omega < got.denominator.degree().expect("nonzero"));
        }
        assert_eq!(
            got.denominator
                .multiply_mod(&syndrome, &modulus)
                .expect("check"),
            got.numerator
        );

        let mut out = Reconstruction {
            numerator: Polynomial::zero(),
            denominator: Polynomial::zero(),
        };
        let mut scratch = KeyEqScratch::<F>::with_capacity(m).expect("scratch");
        reconstruct_proper_into(&modulus, &syndrome, t, &mut out, &mut scratch)
            .expect("reconstruct_proper_into");
        assert_eq!(out, got);
    }

    // Binary and odd characteristic, including errors at alpha_i = 0 (sigma(0) = 0).
    check_proper::<Gf8B>(8, 4, 4, true, 0xA001);
    check_proper::<Gf8B>(9, 4, 3, true, 0xA002);
    check_proper::<Gf8B>(12, 6, 6, false, 0xA003);
    check_proper::<Mersenne31>(8, 4, 4, true, 0xA101);
    check_proper::<Mersenne31>(9, 4, 2, true, 0xA102);

    // Explicit zero-point error check: sigma(0) = 0 is legal and monic.
    let pts = support::<Gf8B>(6, true);
    let modulus = plan_modulus::<Gf8B>(&pts);
    let sigma_x =
        Polynomial::from_coefficients(&[Elem::<Gf8B>::ZERO, Elem::<Gf8B>::ONE]).expect("x");
    let modulus_rest = modulus.divide_exact(&sigma_x).expect("div by x");
    let inv_rest = sigma_x;
    let _ = inv_rest;
    // Choose M = x * (x - 1) * (x - a) * (x - a^2) and a polynomial S such that
    // omega = 1 (deg 0 < 1 = deg sigma) satisfies 1 == x * S (mod M_rest).
    let inv_x = {
        let x = Polynomial::from_coefficients(&[Elem::<Gf8B>::ZERO, Elem::<Gf8B>::ONE]).expect("x");
        let bez = x.extended_gcd(&modulus_rest).expect("bezout");
        assert!(bez.gcd.is_one());
        bez.a_cofactor
    };
    let got = reconstruct_proper(&modulus_rest, &inv_x, 2).expect("sigma = x");
    assert_eq!(got.denominator.coefficient(0), Elem::<Gf8B>::ZERO);
    assert_eq!(
        got.denominator.leading_coefficient(),
        Some(Elem::<Gf8B>::ONE)
    );
    assert!(got.numerator.is_one());

    // Zero syndrome, t = 0, undecodable preserving `out`, and geometry panics.
    let zero = Polynomial::<Gf8B>::zero();
    let one = Polynomial::<Gf8B>::one().expect("one");
    let mut out = Reconstruction {
        numerator: one.clone(),
        denominator: one.clone(),
    };
    let mut scratch = KeyEqScratch::<Gf8B>::with_capacity(6).expect("scratch");
    reconstruct_proper_into(&modulus, &zero, 0, &mut out, &mut scratch).expect("zero syn t=0");
    assert!(out.numerator.is_zero() && out.denominator.is_one());
    let z = reconstruct_proper(&modulus, &zero, 3).expect("zero syn");
    assert!(z.numerator.is_zero() && z.denominator.is_one());

    let saved = out.clone();
    let nz = Polynomial::from_coefficients(&[Elem::<Gf8B>::from_raw(5)]).expect("const");
    assert_eq!(
        reconstruct_proper(&modulus, &nz, 0),
        Err(ReconstructionError::Undecodable)
    );
    assert_eq!(
        reconstruct_proper_into(&modulus, &nz, 0, &mut out, &mut scratch),
        Err(ReconstructionError::Undecodable)
    );
    assert_eq!(out, saved);
    // Degree-0 denominator with nonzero constant syndrome violates deg(omega) < deg(sigma).
    assert_eq!(
        reconstruct_proper(&modulus, &nz, 1),
        Err(ReconstructionError::Undecodable)
    );

    // Mis-shaped geometry panics.
    assert_panics(|| {
        let _ = reconstruct_proper(&zero, &zero, 0);
    });
    assert_panics(|| {
        let _ = reconstruct_proper(&one, &zero, 0);
    });
    assert_panics(|| {
        let _ = reconstruct_proper(&modulus, &zero, 4); // 2*4 > 6
    });
    assert_panics(|| {
        let _ = reconstruct_proper(&modulus, &modulus, 1); // deg S == deg M
    });

    // Random undecodable proper syndromes return Undecodable and leave `out` untouched.
    let mut state = 0xC900_u64;
    let mut saw_undecodable = false;
    for _ in 0..40 {
        let coeffs: Vec<Elem<Gf8B>> = (0..6)
            .map(|_| common::noise_elem::<Gf8B>(&mut state))
            .collect();
        let syn = Polynomial::from_coefficients(&coeffs).expect("syn");
        let saved = out.clone();
        if let Err(err) = reconstruct_proper_into(&modulus, &syn, 2, &mut out, &mut scratch) {
            assert_eq!(err, ReconstructionError::Undecodable);
            assert_eq!(out, saved);
            saw_undecodable = true;
        }
    }
    assert!(saw_undecodable);
}
