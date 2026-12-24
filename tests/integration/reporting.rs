//! Error reporting and the unstable `internals` stage entry points: messages
//! carry their diagnostic fields, upstream allocation failures keep their
//! context, and the stage functions agree with the public facade.

use crate::common;

use common::Gf8B;
use key_equation_engine::error::{ConfigError, DecodeError, ReconstructionError};
use key_equation_engine::params::RsParams;

fn assert_mentions(message: &str, parts: &[&str]) {
    for part in parts {
        assert!(
            message.contains(part),
            "`{message}` does not mention `{part}`"
        );
    }
}

#[test]
fn error_messages_carry_their_fields() {
    let config = ConfigError::AllocationFailed {
        context: "syndrome buffer",
        elements: 37,
        element_size: 8,
    };
    assert_mentions(&config.to_string(), &["37", "8-byte", "syndrome buffer"]);

    let messages = [
        DecodeError::TooManyErrors {
            errors: 5,
            erasures: 3,
            limit: 10,
        }
        .to_string(),
        DecodeError::Inconsistent.to_string(),
        DecodeError::DegreeMismatch {
            expected: 4,
            got: 2,
        }
        .to_string(),
        DecodeError::TooManyErasures {
            count: 11,
            limit: 6,
        }
        .to_string(),
        DecodeError::AllocationFailed { context: "locator" }.to_string(),
    ];
    assert_mentions(&messages[0], &["5 errors", "3 erasures", "10"]);
    assert_mentions(&messages[2], &["degree 4", "2 position roots"]);
    assert_mentions(&messages[3], &["11 erasures", "6"]);
    assert_mentions(&messages[4], &["locator"]);
    for (index, message) in messages.iter().enumerate() {
        assert!(!message.is_empty());
        assert!(
            messages[index + 1..].iter().all(|other| other != message),
            "decode error messages must be distinguishable"
        );
    }

    let undecodable = ReconstructionError::Undecodable.to_string();
    let reservation = ReconstructionError::AllocationFailed { context: "ratio" }.to_string();
    assert_ne!(undecodable, reservation);
    assert_mentions(&reservation, &["ratio"]);

    let sources: [&dyn core::error::Error; 3] = [
        &config,
        &DecodeError::Inconsistent,
        &ReconstructionError::Undecodable,
    ];
    assert!(sources.iter().all(|error| error.source().is_none()));
}

#[test]
fn upstream_allocation_failures_keep_their_context() {
    let upstream = poly_ring::AllocationError {
        context: "multipoint tree",
        elements: 64,
        element_size: 2,
    };
    assert_eq!(
        DecodeError::from(upstream),
        DecodeError::AllocationFailed {
            context: "multipoint tree"
        }
    );
    assert_eq!(
        ReconstructionError::from(upstream),
        ReconstructionError::AllocationFailed {
            context: "multipoint tree"
        }
    );
}

#[test]
fn params_debug_names_geometry_and_field() {
    let params = RsParams::<Gf8B>::new(15, 9, 1);
    let rendered = format!("{params:?}");
    assert_mentions(&rendered, &["RsParams", "n: 15", "k: 9", "b: 1", "field"]);
}

#[cfg(feature = "internals")]
mod internals {
    use super::common::{Gf8B, Gf16, Mersenne31};
    use fgf::{Elem, FieldBuffer, FieldElem as _, HasGenerator};
    use key_equation_engine::internals::{compute_into, locator_into};
    use key_equation_engine::params::RsParams;
    use key_equation_engine::syndrome::syndromes;
    use poly_ring::eval::MultipointScratch;
    use poly_ring::poly::Polynomial;

    fn stage_syndromes_match_facade<F: FieldBuffer + HasGenerator>(
        n: usize,
        k: usize,
        b: usize,
        seed: u64,
    ) {
        let params = RsParams::<F>::new(n, k, b);
        let mut word = super::common::random_codeword(&params, seed);
        word[0] ^= 0x5A;
        word[F::BYTES * (n / 2)] ^= 0x21;
        let alpha = Elem::<F>::GENERATOR;
        let points: Vec<Elem<F>> = (0..params.syndrome_count())
            .map(|j| alpha.pow((b + j) as u128))
            .collect();
        let mut scratch_word = Polynomial::zero();
        let mut eval = MultipointScratch::new();
        let mut values = Vec::new();
        compute_into(
            &params,
            &word,
            &points,
            &mut scratch_word,
            &mut eval,
            &mut values,
        )
        .expect("stage syndromes");
        assert_eq!(values, syndromes(&params, &word).expect("facade syndromes"));
        assert!(values.iter().any(|value| !value.is_zero()));
    }

    #[test]
    fn stage_syndromes_match_the_facade() {
        stage_syndromes_match_facade::<Gf8B>(15, 9, 1, 0x501);
        stage_syndromes_match_facade::<Gf16>(40, 28, 0, 0x502);
        stage_syndromes_match_facade::<Mersenne31>(40, 28, 1, 0x503);
    }

    fn locator_vanishes_on_erasures<F: FieldBuffer + HasGenerator>(positions: &[usize]) {
        let params = RsParams::<F>::new(40, 28, 1);
        let mut locator = Polynomial::zero();
        let mut swap = Polynomial::zero();
        locator_into(&params, positions, &mut locator, &mut swap).expect("locator");
        assert_eq!(locator.coefficient_count(), positions.len() + 1);
        assert_eq!(locator.coefficient(0), Elem::<F>::ONE);
        let alpha = Elem::<F>::GENERATOR;
        for &position in positions {
            let root = alpha.pow(position as u128).inv();
            assert!(locator.evaluate(root).is_zero(), "Γ(α^-{position}) != 0");
        }
        let kept = (0..40).find(|p| !positions.contains(p)).unwrap();
        assert!(!locator.evaluate(alpha.pow(kept as u128).inv()).is_zero());
    }

    #[test]
    fn erasure_locator_vanishes_exactly_on_erased_positions() {
        locator_vanishes_on_erasures::<Gf8B>(&[0, 3, 17]);
        locator_vanishes_on_erasures::<Gf16>(&[1, 2, 5, 39]);
        locator_vanishes_on_erasures::<Mersenne31>(&[4, 9]);
        locator_vanishes_on_erasures::<Gf16>(&[]);
    }

    #[test]
    fn locate_into_finds_erasure_locator_roots() {
        use key_equation_engine::internals::{locate_into, position_points_into};
        let params = RsParams::<Gf8B>::new(15, 9, 1);
        let mut locator = Polynomial::zero();
        let mut swap = Polynomial::zero();
        locator_into(&params, &[2, 7, 13], &mut locator, &mut swap).expect("locator");
        let mut pts = Vec::new();
        position_points_into(&params, &mut pts);
        let mut eval = MultipointScratch::new();
        let mut values = Vec::new();
        let mut positions = Vec::new();
        locate_into(&locator, &pts, &mut eval, &mut values, &mut positions).expect("locate");
        assert_eq!(positions, vec![2, 7, 13]);
    }
}
