//! Steady-state zero allocation, proven under a counting global allocator
//! (S5).
//!
//! The counter is scoped to the counting thread: sibling tests running in
//! parallel must not be charged to a measurement.
//!
//! Scope note: the default `Adaptive` solver picks Berlekamp–Massey
//! through the measured crossover (`cost::BM_EUCLIDEAN_CROSSOVER`, see
//! `BENCHMARKS.md`), so every default decode in the parity band is
//! allocation-free — asserted here, warm scratch included. Past the
//! threshold it dispatches to the Euclidean backend, which composes
//! `poly-ring`'s allocating `truncated_eea` by design; that path is the
//! latency choice, not the zero-allocation choice. The reconstruction
//! entry ([`key_equation_engine::reconstruct`]) likewise returns owned
//! polynomials and composes the allocating EEA — it makes no steady-state
//! allocation promise and is not measured here. What this file proves is
//! exactly the Berlekamp–Massey-shaped decode: warm syndrome pass, warm
//! pure decode, warm syndromes-only decode, warm erasure decode — zero
//! allocations on every pass.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use common::{Gf8B, Gf16};
use fgf::{FieldBuffer, HasGenerator};
use key_equation_engine::decoder::Decoder;
use key_equation_engine::keyeq::{BerlekampMassey, Euclidean};
use key_equation_engine::params::RsParams;

struct CountingAllocator;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() && COUNTING.with(Cell::get) {
            COUNT.with(|count| count.set(count.get() + 1));
        }
        pointer
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocations<F: FnMut()>(mut operation: F) -> usize {
    COUNT.with(|count| count.set(0));
    COUNTING.with(|counting| counting.set(true));
    operation();
    COUNTING.with(|counting| counting.set(false));
    COUNT.with(Cell::get)
}

#[allow(clippy::chunks_exact_to_as_chunks)] // `as_chunks` cannot take a generic parameter's associated const
fn warmed_word<F: FieldBuffer + HasGenerator>(n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut bytes = vec![0_u8; n * F::BYTES];
    for chunk in bytes.chunks_exact_mut(F::BYTES) {
        let noise = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        state = noise;
        let raw = noise.to_le_bytes();
        chunk.copy_from_slice(&raw[..F::BYTES]);
    }
    bytes
}

#[test]
fn steady_state_syndrome_pass_allocates_nothing() {
    let params = RsParams::<Gf8B>::new(31, 21, 1);
    let decoder = Decoder::new(params, Euclidean);
    let mut scratch = decoder.scratch().expect("scratch");
    let word = warmed_word::<Gf8B>(31, 0x2A00);
    decoder
        .syndromes_into(&word, &mut scratch)
        .expect("warm syndromes");
    // Second warm pass: the ring's subproduct pools settle their internal
    // shapes on the second build, as in the decode test below.
    decoder
        .syndromes_into(&word, &mut scratch)
        .expect("warm syndromes again");

    let allocations = count_allocations(|| {
        decoder
            .syndromes_into(&word, &mut scratch)
            .expect("steady syndromes");
    });
    assert_eq!(allocations, 0, "warm syndrome pass must not allocate");

    let params = RsParams::<Gf16>::new(120, 100, 1);
    let decoder = Decoder::new(params, Euclidean);
    let mut scratch = decoder.scratch().expect("scratch");
    let word = warmed_word::<Gf16>(120, 0x2A01);
    decoder
        .syndromes_into(&word, &mut scratch)
        .expect("warm syndromes");
    decoder
        .syndromes_into(&word, &mut scratch)
        .expect("warm syndromes again");
    let allocations = count_allocations(|| {
        decoder
            .syndromes_into(&word, &mut scratch)
            .expect("steady syndromes");
    });
    assert_eq!(allocations, 0, "warm syndrome pass must not allocate");
}

#[test]
fn steady_state_decode_allocates_nothing() {
    // The Berlekamp–Massey decode is the hot path: warm the scratch with
    // two decodes (see the comment at the second warm call), then the next
    // decode over the same geometry must not allocate.
    let params = RsParams::<Gf8B>::new(31, 21, 1);
    let decoder = Decoder::new(params, BerlekampMassey);
    let mut scratch = decoder.scratch().expect("scratch");
    let sent = common::random_codeword(&params, 0x2B00);
    let mut word = sent.clone();
    word[3] ^= 0x5A;
    word[17] ^= 0xA5;
    word[30] ^= 0xFF;
    let outcome = decoder.decode_into(&mut word, &mut scratch).expect("warm");
    assert_eq!(outcome.error_count(), 3);
    // Second warm pass: the first sizes every pool, and `poly-ring`'s
    // subproduct pools settle their internal shapes on the second build.
    // The measured steady state is the converged one.
    decoder
        .decode_into(&mut word, &mut scratch)
        .expect("warm again");
    // The corrected word re-decodes to zero errors through the same
    // scratch; the steady pass must be allocation-free.
    let first = word.clone();
    let allocations = count_allocations(|| {
        let outcome = decoder
            .decode_into(&mut word, &mut scratch)
            .expect("steady decode");
        assert_eq!(outcome.error_count(), 0);
    });
    assert_eq!(allocations, 0, "warm decode must not allocate");
    assert_eq!(word, first);

    // From syndromes, too: the reliability-engine steady state.
    let values = decoder
        .syndromes_into(&word, &mut scratch)
        .expect("syndromes")
        .to_vec();
    let allocations = count_allocations(|| {
        decoder
            .decode_syndromes_into(&values, &mut scratch)
            .expect("steady syndrome decode");
    });
    assert_eq!(
        allocations, 0,
        "warm syndromes-only decode must not allocate"
    );
}

#[test]
fn steady_state_erasure_decode_allocates_nothing() {
    let params = RsParams::<Gf8B>::new(31, 21, 1);
    let decoder = Decoder::new(params, BerlekampMassey);
    let mut scratch = decoder.scratch().expect("scratch");
    let sent = common::random_codeword(&params, 0x2C00);
    let mut word = sent.clone();
    word[5] ^= 0x3C;
    word[11] ^= 0xC3;
    let erased = [5_usize, 11, 2];
    let warm_allocs = count_allocations(|| {
        decoder
            .decode_with_erasures_into(&mut word, &erased, &mut scratch)
            .expect("warm");
    });
    eprintln!("warm allocs: {warm_allocs}");
    let mid_allocs = count_allocations(|| {
        decoder
            .decode_with_erasures_into(&mut word, &erased, &mut scratch)
            .expect("mid");
    });
    eprintln!("mid allocs: {mid_allocs}");
    let allocations = count_allocations(|| {
        decoder
            .decode_with_erasures_into(&mut word, &erased, &mut scratch)
            .expect("steady erasure decode");
    });
    assert_eq!(allocations, 0, "warm erasure decode must not allocate");
}

#[test]
fn steady_state_reconstruct_into_allocates_nothing() {
    use fgf::{Elem, FieldElem as _};
    use key_equation_engine::keyeq::KeyEqScratch;
    use key_equation_engine::reconstruct::{Reconstruction, reconstruct_into};
    use poly_ring::eval::interpolate_lagrange;
    use poly_ring::poly::Polynomial;

    fn check<F: FieldBuffer>(m: usize, k: usize, t: usize, seed: u64) {
        let points: Vec<Elem<F>> = (1..=m)
            .map(|i| Elem::<F>::from_index(i as u128).expect("support point"))
            .collect();
        let mut modulus = Polynomial::<F>::one().expect("one");
        for &pt in &points {
            modulus = modulus.multiply_x_plus(pt.neg()).expect("factor");
        }
        let mut state = seed;
        let coeffs: Vec<Elem<F>> = (0..k)
            .map(|_| common::noise_elem::<F>(&mut state))
            .collect();
        let message = Polynomial::from_coefficients(&coeffs).expect("msg");
        let mut received: Vec<Elem<F>> = points.iter().map(|&pt| message.evaluate(pt)).collect();
        let err_pos = common::distinct_positions(m, t, seed ^ 0x4242);
        for &pos in &err_pos {
            let delta = common::nonzero_elem::<F>(&mut state);
            received[pos] = received[pos].add(delta);
        }
        let interpolant = interpolate_lagrange::<F>(&points, &received).expect("interpolant");
        let mut out = Reconstruction {
            numerator: Polynomial::zero(),
            denominator: Polynomial::zero(),
        };
        let mut scratch = KeyEqScratch::<F>::with_capacity(m).expect("scratch");
        // Warm buffers twice so ping-pong EEA capacities converge.
        reconstruct_into(&modulus, &interpolant, k, t, &mut out, &mut scratch).expect("warm 1");
        reconstruct_into(&modulus, &interpolant, k, t, &mut out, &mut scratch).expect("warm 2");
        let allocations = count_allocations(|| {
            reconstruct_into(&modulus, &interpolant, k, t, &mut out, &mut scratch)
                .expect("steady reconstruct_into");
        });
        assert_eq!(allocations, 0, "warm reconstruct_into must not allocate");
        assert_eq!(out.denominator.leading_coefficient(), Some(Elem::<F>::ONE));
    }

    check::<Gf8B>(15, 9, 3, 0x3A00);
    check::<common::Mersenne31>(15, 9, 3, 0x3A01);
}

#[test]
fn bisect_allocating_stage() {
    // Which stage allocates on the second pure decode?
    let params = RsParams::<Gf8B>::new(31, 21, 1);
    let decoder = Decoder::new(params, BerlekampMassey);
    let mut scratch = decoder.scratch().expect("scratch");
    let sent = common::random_codeword(&params, 0x2D00);
    let mut word = sent.clone();
    word[3] ^= 0x5A;
    decoder.decode_into(&mut word, &mut scratch).expect("warm");

    let a = count_allocations(|| {
        decoder.syndromes_into(&word, &mut scratch).expect("s");
    });
    let mut word2 = word.clone();
    let b = count_allocations(|| {
        let _ = decoder.decode_into(&mut word2, &mut scratch);
    });
    eprintln!("syndrome stage allocs: {a}, full decode allocs: {b}");
}

#[test]
fn bisect_erasure_stage() {
    let params = RsParams::<Gf8B>::new(31, 21, 1);
    let decoder = Decoder::new(params, BerlekampMassey);
    let mut scratch = decoder.scratch().expect("scratch");
    let sent = common::random_codeword(&params, 0x2C00);
    let mut word = sent.clone();
    word[5] ^= 0x3C;
    word[11] ^= 0xC3;
    let erased = [5_usize, 11, 2];
    let warm = decoder.decode_with_erasures_into(&mut word, &erased, &mut scratch);
    eprintln!(
        "warm: {:?}",
        warm.as_ref()
            .map(|o| o.error_count())
            .map_err(|e| e.to_string())
    );

    // zero-error steady call
    let a = count_allocations(|| {
        decoder
            .decode_with_erasures_into(&mut word, &erased, &mut scratch)
            .expect("steady");
    });
    eprintln!("erasure steady allocs: {a}");
}

#[cfg(feature = "curve")]
mod curve_zero_alloc {
    use super::count_allocations;
    use fgf::binary::Polynomial as BinaryPoly;
    use fgf::prime::{Mersenne31, Residue};
    use fgf::{Elem, FieldBuffer, FieldElem as _, FiniteField};
    use funcfield::curves::{elliptic, hermitian};
    use funcfield::divisor::Divisor;
    use funcfield::field::RationalField;
    use funcfield::params::Limits as FfLimits;
    use key_equation_engine::curve::{DecodeReport, Decoder, Error, Limits};

    type Gf2 = FiniteField<2, 1, Residue>;
    type Gf4 = FiniteField<2, 4, BinaryPoly<0x13>>;
    type Gf7 = FiniteField<7, 1, Residue>;

    fn exercise_zero_alloc_on_decoder<F: FieldBuffer>(
        dec: &Decoder<F>,
        n: usize,
        erased_a: &[usize],
        erased_b: &[usize],
        err_positions: &[usize],
    ) {
        let mut ws = dec.workspace().expect("workspace");
        let zero_word = vec![0u8; n * F::BYTES];

        // Prepare several distinct corrupted words with varying weights/ranks/erasures.
        let mut w_zero = zero_word.clone();
        let mut w_single = zero_word.clone();
        F::encode(&mut w_single[0..F::BYTES], Elem::<F>::ONE);

        let mut w_multi = zero_word.clone();
        for (idx, &pos) in err_positions.iter().enumerate() {
            let val = Elem::<F>::from_index(((idx % 3) + 1) as u128).unwrap_or(Elem::<F>::ONE);
            F::encode(&mut w_multi[pos * F::BYTES..(pos + 1) * F::BYTES], val);
        }

        let mut w_pure_er = zero_word.clone();
        for &pos in erased_a {
            F::encode(
                &mut w_pure_er[pos * F::BYTES..(pos + 1) * F::BYTES],
                Elem::<F>::ONE,
            );
        }

        let mut w_mixed = zero_word.clone();
        for &pos in erased_b {
            F::encode(
                &mut w_mixed[pos * F::BYTES..(pos + 1) * F::BYTES],
                Elem::<F>::ONE,
            );
        }
        if let Some(&ep) = err_positions.iter().find(|p| !erased_b.contains(p)) {
            F::encode(
                &mut w_mixed[ep * F::BYTES..(ep + 1) * F::BYTES],
                Elem::<F>::ONE,
            );
        }

        // Precompute syndromes outside allocation measurement.
        let syn_multi = dec.syndromes_into(&w_multi, &mut ws).to_vec();
        let syn_mixed = dec.syndromes_into(&w_mixed, &mut ws).to_vec();

        // Out-of-radius failing word (fails through sweep without allocating).
        let mut w_fail = zero_word.clone();
        let fail_count = dec.designed_distance().min(n);
        for pos in 0..fail_count {
            F::encode(
                &mut w_fail[pos * F::BYTES..(pos + 1) * F::BYTES],
                Elem::<F>::ONE,
            );
        }
        let mut w_batch0 = w_single.clone();
        let mut w_batch1 = w_mixed.clone();
        let mut batch_outs = [const { Err(Error::DecodingFailed) }; 2];
        let mut batch_er_outs = [const { Err(Error::DecodingFailed) }; 2];

        // Measure EVERY steady-state path immediately on a freshly constructed workspace
        // (NO warm-up decode required: Workspace::new pre-warms SolveScratch!).
        let allocs = count_allocations(|| {
            let s = dec.syndromes_into(&w_multi, &mut ws);
            assert_eq!(s.len(), dec.check_count());

            let o0 = dec.decode_into(&mut w_zero, &mut ws).expect("0-err");
            assert_eq!(o0.error_count(), 0);

            let o1 = dec.decode_into(&mut w_single, &mut ws).expect("1-err");
            assert_eq!(o1.error_count(), 1);

            let om = dec.decode_into(&mut w_multi, &mut ws).expect("multi-err");
            assert_eq!(om.error_count(), err_positions.len());

            let oe = dec
                .decode_with_erasures_into(&mut w_pure_er, erased_a, &mut ws)
                .expect("pure-er");
            assert_eq!(oe.unflagged_errors(), 0);

            let omix = dec
                .decode_with_erasures_into(&mut w_mixed, erased_b, &mut ws)
                .expect("mixed");
            assert_eq!(omix.erasures(), erased_b.len());

            let os = dec
                .decode_syndromes_into(&syn_multi, &mut ws)
                .expect("syn multi");
            assert_eq!(os.error_count(), err_positions.len());

            let osm = dec
                .decode_syndromes_with_erasures_into(&syn_mixed, erased_b, &mut ws)
                .expect("syn mixed");
            assert_eq!(osm.erasures(), erased_b.len());

            // Failing decode path (triggers fallback sweep) must also allocate 0 bytes!
            let _ = dec.decode_into(&mut w_fail, &mut ws);

            // Batch decodes (word + erasures).
            {
                let mut words: [&mut [u8]; 2] = [&mut w_batch0, &mut w_batch1];
                dec.decode_batch_into(&mut words, &mut ws, &mut batch_outs);
            }
            let _ = DecodeReport::error_count;
            {
                let mut words: [&mut [u8]; 2] = [&mut w_batch0, &mut w_batch1];
                dec.decode_batch_with_erasures_into(
                    &mut words,
                    &[erased_a, erased_b],
                    &mut ws,
                    &mut batch_er_outs,
                );
            }
        });
        assert_eq!(
            allocs, 0,
            "curve steady-state decode paths must perform ZERO heap allocations"
        );
    }

    #[test]
    fn curve_steady_state_zero_alloc_binary_and_odd_characteristic() {
        let ff_lim = FfLimits::default();

        // 1. Binary field: Hermitian GF(16) primal evaluation & dual differential.
        let h16 = hermitian::<Gf4>(ff_lim).expect("Hermitian GF(16)");
        let ff16 = h16.field();
        let inf16 = h16.distinguished_pole().expect("P_inf").clone();
        let places16: Vec<_> = ff16
            .rational_places(ff_lim)
            .expect("places16")
            .into_iter()
            .filter(|p| p != &inf16)
            .collect();
        let g16_p = Divisor::from_place(inf16.as_place().clone(), 30);
        let dec16_p =
            Decoder::evaluation(ff16, &places16, &g16_p, Limits::default()).expect("H16 primal");
        exercise_zero_alloc_on_decoder(&dec16_p, places16.len(), &[1, 5, 9], &[2, 7], &[3, 14, 40]);

        let g16_d = Divisor::from_place(inf16.as_place().clone(), 36);
        let dec16_d =
            Decoder::differential(ff16, &places16, &g16_d, Limits::default()).expect("H16 dual");
        exercise_zero_alloc_on_decoder(
            &dec16_d,
            places16.len(),
            &[0, 4, 8],
            &[3, 11],
            &[6, 20, 50],
        );

        // 2. Binary local trivialization (A = P_0 ∈ D): Elliptic GF(2) all 5 rational places.
        let e2 = elliptic::<Gf2>(
            Elem::<Gf2>::ZERO,
            Elem::<Gf2>::ZERO,
            Elem::<Gf2>::ONE,
            Elem::<Gf2>::ONE,
            Elem::<Gf2>::ZERO,
            ff_lim,
        )
        .expect("E2");
        let ff2 = e2.field();
        let rat2 = ff2.rational_places(ff_lim).expect("rat2");
        let q4 = ff2.places_of_degree(4, ff_lim).expect("deg4")[0].clone();
        let dec2 =
            Decoder::differential(ff2, &rat2, &Divisor::from_place(q4, 1), Limits::default())
                .expect("E2 dual R1");
        exercise_zero_alloc_on_decoder(&dec2, rat2.len(), &[0, 2], &[4], &[1]);

        // 3. Odd characteristic prime field GF(7) (elliptic curve y^2 = x^3 + 3, 13 rat places).
        let three = Elem::<Gf7>::from_index(3).unwrap();
        let e7 = elliptic::<Gf7>(
            Elem::<Gf7>::ZERO,
            Elem::<Gf7>::ZERO,
            Elem::<Gf7>::ZERO,
            Elem::<Gf7>::ZERO,
            three,
            ff_lim,
        )
        .expect("E7");
        let ff7 = e7.field();
        let inf7 = e7.distinguished_pole().expect("inf7").clone();
        let places7: Vec<_> = ff7
            .rational_places(ff_lim)
            .expect("rat7")
            .into_iter()
            .filter(|p| p != &inf7)
            .collect();
        let g7 = Divisor::from_place(inf7.into_place(), 2);
        let dec7 = Decoder::evaluation(ff7, &places7, &g7, Limits::default()).expect("E7 primal");
        exercise_zero_alloc_on_decoder(&dec7, places7.len(), &[0, 2], &[1], &[3]);

        // 4. Odd characteristic 31-bit prime field Mersenne31 (multi-byte lanes).
        let rfm = RationalField::<Mersenne31>::new().expect("P^1 M31");
        let ffm = rfm.as_function_field();
        let infm = rfm.infinite_place();
        let placesm: Vec<_> = (0u128..12)
            .map(|i| rfm.finite_place(Elem::<Mersenne31>::from_index(i).unwrap()))
            .collect::<Result<_, _>>()
            .expect("placesm");
        let gm = Divisor::from_place(infm.into_place(), 4);
        let decm = Decoder::evaluation(&ffm, &placesm, &gm, Limits::default()).expect("M31 primal");
        exercise_zero_alloc_on_decoder(&decm, placesm.len(), &[0, 3, 6], &[2, 8], &[1, 5, 10]);
    }
}
