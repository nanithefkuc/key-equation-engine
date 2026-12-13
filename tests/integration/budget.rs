//! Decoder budgets: the adaptive solver past the Berlekamp–Massey ↔ Euclidean
//! crossover, and errors-and-erasures rejections reported in the decoder's
//! `n − k` terms rather than the solver's shortened sequence.

use crate::common;

use common::Gf16;
use key_equation_engine::decoder::Decoder;
use key_equation_engine::error::DecodeError;
use key_equation_engine::keyeq::{Adaptive, BerlekampMassey};
use key_equation_engine::params::RsParams;

#[test]
fn adaptive_decodes_full_radius_past_the_crossover() {
    // 100 syndromes: well past the crossover, so Adaptive routes to the
    // Euclidean backend.
    let params = RsParams::<Gf16>::new(200, 100, 1);
    let decoder = Decoder::new(params, Adaptive);
    assert_eq!(decoder.params(), &params);
    let mut scratch = decoder.scratch().expect("scratch");
    let sent = common::random_codeword(&params, 0x7100);
    let mut received = sent.clone();
    let mut positions = common::distinct_positions(200, 50, 0x7101);
    positions.sort_unstable();
    let mut state = 0x7102;
    common::inject::<Gf16>(&mut received, &positions, &mut state);
    let outcome = decoder
        .decode_into(&mut received, &mut scratch)
        .expect("full-radius pattern decodes");
    assert_eq!(outcome.error_count(), 50);
    let mut located = outcome.positions().to_vec();
    located.sort_unstable();
    assert_eq!(located, positions);
    assert_eq!(received, sent);
}

#[test]
fn erasure_budget_rejection_reports_decoder_terms() {
    // n − k = 12 with one erasure leaves an 11-long errors-only sequence;
    // heavy corruption drives the locator past its budget.
    let params = RsParams::<Gf16>::new(40, 28, 1);
    let decoder = Decoder::new(params, BerlekampMassey);
    let mut scratch = decoder.scratch().expect("scratch");
    let erased = [7usize];
    let mut remapped = 0;
    for seed in 0..32u64 {
        let mut received = common::random_codeword(&params, 0x7200 + seed);
        let positions = common::distinct_positions(40, 20, 0x7300 + seed);
        let mut state = 0x7400 + seed;
        common::inject::<Gf16>(&mut received, &positions, &mut state);
        common::inject::<Gf16>(&mut received, &erased, &mut state);
        let before = received.clone();
        match decoder.decode_with_erasures_into(&mut received, &erased, &mut scratch) {
            Err(DecodeError::TooManyErrors {
                erasures, limit, ..
            }) => {
                assert_eq!((erasures, limit), (1, 12));
                assert_eq!(received, before, "failed decode must not touch the word");
                remapped += 1;
            }
            Err(_) => assert_eq!(received, before, "failed decode must not touch the word"),
            Ok(_) => {}
        }
    }
    assert!(remapped > 0, "no seed exceeded the locator budget");
}

fn sorted_pattern<F: fgf::FieldBuffer>(
    outcome: &key_equation_engine::decoder::DecodeOutcome<'_, F>,
) -> Vec<(usize, fgf::Elem<F>)> {
    let mut pattern: Vec<_> = outcome
        .positions()
        .iter()
        .copied()
        .zip(outcome.magnitudes().iter().copied())
        .collect();
    pattern.sort_unstable_by_key(|&(position, _)| position);
    pattern
}

/// Arbitrary syndrome vectors, most of them beyond the decoding radius:
/// within the radius the error pattern is unique, so whenever both solvers
/// accept they must return the same pattern, and every acceptance (by either
/// solver) is the unique in-radius one.
fn solvers_agree_on_arbitrary_syndromes<F: fgf::FieldBuffer + fgf::HasGenerator>(
    params: RsParams<F>,
    seeds: u64,
) {
    use key_equation_engine::keyeq::Euclidean;

    let bm = Decoder::new(params, BerlekampMassey);
    let eea = Decoder::new(params, Euclidean);
    let mut bm_scratch = bm.scratch().expect("scratch");
    let mut eea_scratch = eea.scratch().expect("scratch");
    let count = params.syndrome_count();
    let (mut accepted, mut rejected) = (0, 0);
    for seed in 0..seeds {
        let mut state = 0x7500 + seed;
        let mut syndromes: Vec<fgf::Elem<F>> = (0..count)
            .map(|_| common::noise_elem::<F>(&mut state))
            .collect();
        // Sparse prefixes exercise degenerate recurrences.
        let zeros = (seed as usize) % (count + 1);
        for value in &mut syndromes[..zeros] {
            *value = <fgf::Elem<F> as fgf::FieldElem>::ZERO;
        }
        let left = bm.decode_syndromes_into(&syndromes, &mut bm_scratch);
        let right = eea.decode_syndromes_into(&syndromes, &mut eea_scratch);
        match (left, right) {
            (Ok(a), Ok(b)) => {
                assert!(2 * a.error_count() <= count);
                assert_eq!(sorted_pattern(&a), sorted_pattern(&b), "seed {seed}");
                accepted += 1;
            }
            (Err(a), Err(b)) => {
                for error in [a, b] {
                    assert!(
                        !matches!(error, DecodeError::AllocationFailed { .. }),
                        "seed {seed}: {error:?}"
                    );
                }
                rejected += 1;
            }
            (a, b) => panic!("seed {seed}: solvers disagree: {a:?} vs {b:?}"),
        }
    }
    assert!(
        accepted > 0 && rejected > 0,
        "{accepted} accepted, {rejected} rejected"
    );
}

#[test]
fn solvers_agree_on_arbitrary_syndromes_gf8() {
    solvers_agree_on_arbitrary_syndromes(RsParams::<common::Gf8B>::new(15, 11, 1), 4000);
    solvers_agree_on_arbitrary_syndromes(RsParams::<common::Gf8B>::new(15, 9, 0), 4000);
}

#[test]
fn solvers_agree_on_arbitrary_syndromes_odd_characteristic() {
    solvers_agree_on_arbitrary_syndromes(RsParams::<common::Mersenne31>::new(15, 11, 1), 2000);
}
