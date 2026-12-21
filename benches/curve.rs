//! Algebraic-geometry curve ECP/SV decode benchmarks over warmed workspaces.
//!
//! Covers primal evaluation `C_L(D, G)` and dual differential `C_Ω(D, G)`
//! decoding on Hermitian `GF(16)` (`n = 64`), elliptic `GF(16)`, and
//! syndrome-only decoding. Baselines are deliberately not committed.

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::extension::Extension;
use fgf::{Elem, FieldBuffer, FieldElem as _, FiniteField};
use funcfield::curves::hermitian;
use funcfield::divisor::Divisor;
use funcfield::params::Limits as FfLimits;
use key_equation_engine::curve::{Decoder, Limits};

/// `GF(2^4) = GF(16)` with primitive polynomial `x^4 + x + 1`.
type Gf4 = FiniteField<2, 4, BinaryPoly<0x13>>;
/// `GF(2^8)` AES polynomial field.
type Gf8 = FiniteField<2, 8, BinaryPoly<AES>>;

fn inject_errors<F: FieldBuffer>(word: &mut [u8], positions: &[usize], seed: u64) {
    let mut state = seed;
    for &pos in positions {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mut val = Elem::<F>::ZERO;
        while val.is_zero() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bytes = state.to_le_bytes();
            val = F::decode(&bytes[..F::BYTES]);
        }
        let lane = &mut word[pos * F::BYTES..(pos + 1) * F::BYTES];
        let cur = F::decode(lane);
        F::encode(lane, cur.add(val));
    }
}

fn bench_hermitian_gf16(c: &mut Criterion) {
    let ff_lim = FfLimits::default();
    let curve = hermitian::<Gf4>(ff_lim).expect("Hermitian over GF(16)");
    let ff = curve.field();
    let p_inf = curve
        .distinguished_pole()
        .expect("distinguished pole")
        .clone();
    let places: Vec<_> = ff
        .rational_places(ff_lim)
        .expect("rational places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    let n = places.len();

    // Primal C_L(D, 24 P_inf): d* = 64 - 24 = 40, g = 6, t_cert >= 16.
    let g_primal = Divisor::from_place(p_inf.as_place().clone(), 24);
    let dec_primal =
        Decoder::evaluation(ff, &places, &g_primal, Limits::default()).expect("primal decoder");
    let t_primal = dec_primal.certified_radius(0).expect("radius");
    let mut ws_primal = dec_primal.workspace().expect("workspace");
    let mut err_word = vec![0u8; n * Gf4::BYTES];
    let err_pos: Vec<usize> = (0..t_primal).map(|i| (i * 3 + 1) % n).collect();
    inject_errors::<Gf4>(&mut err_word, &err_pos, 0xA11CE);
    let mut warm = err_word.clone();
    dec_primal
        .decode_into(&mut warm, &mut ws_primal)
        .expect("warm primal");

    c.bench_function(
        &format!("curve/hermitian_gf16_eval/n{n}_t{t_primal}"),
        |b| {
            b.iter_batched(
                || err_word.clone(),
                |mut w| {
                    let out = dec_primal
                        .decode_into(&mut w, &mut ws_primal)
                        .expect("decode");
                    assert_eq!(out.error_count(), t_primal);
                },
                BatchSize::SmallInput,
            );
        },
    );

    // Dual C_Omega(D, 36 P_inf): d* = 36 - 10 = 26, g = 6.
    let g_dual = Divisor::from_place(p_inf.as_place().clone(), 36);
    let dec_dual =
        Decoder::differential(ff, &places, &g_dual, Limits::default()).expect("dual decoder");
    let t_dual = dec_dual.certified_radius(0).expect("radius");
    let mut ws_dual = dec_dual.workspace().expect("workspace");
    let mut err_dual = vec![0u8; n * Gf4::BYTES];
    let dual_pos: Vec<usize> = (0..t_dual).map(|i| (i * 5 + 2) % n).collect();
    inject_errors::<Gf4>(&mut err_dual, &dual_pos, 0xB0B0);
    let syn_dual = dec_dual.syndromes_into(&err_dual, &mut ws_dual).to_vec();
    dec_dual
        .decode_syndromes_into(&syn_dual, &mut ws_dual)
        .expect("warm dual");

    c.bench_function(
        &format!("curve/hermitian_gf16_diff_syndromes/n{n}_t{t_dual}"),
        |b| {
            b.iter(|| {
                let out = dec_dual
                    .decode_syndromes_into(&syn_dual, &mut ws_dual)
                    .expect("decode");
                assert_eq!(out.error_count(), t_dual);
            });
        },
    );
}

fn bench_rational_gf256(c: &mut Criterion) {
    let rf = funcfield::field::RationalField::<Gf8>::new().expect("P^1");
    let ff = rf.as_function_field();
    let inf = rf.infinite_place();
    let places: Vec<_> = (0u128..32)
        .map(|i| rf.finite_place(Elem::<Gf8>::from_index(i).expect("idx")))
        .collect::<Result<_, _>>()
        .expect("places");
    let g = Divisor::from_place(inf.into_place(), 15);
    let dec = Decoder::evaluation(&ff, &places, &g, Limits::default()).expect("decoder");
    let mut ws = dec.workspace().expect("workspace");
    let t = dec.certified_radius(4).expect("radius");
    let erased = [0usize, 5, 11, 27];
    let err_pos: Vec<usize> = [2usize, 8, 14, 19, 23, 30][..t].to_vec();
    let mut word = vec![0u8; 32 * Gf8::BYTES];
    inject_errors::<Gf8>(&mut word, &err_pos, 0xC0DE);
    inject_errors::<Gf8>(&mut word, &erased, 0xDEAD);
    let mut warm = word.clone();
    dec.decode_with_erasures_into(&mut warm, &erased, &mut ws)
        .expect("warm");

    c.bench_function(&format!("curve/rational_gf256_erasure/n32_e4_t{t}"), |b| {
        b.iter_batched(
            || word.clone(),
            |mut w| {
                let out = dec
                    .decode_with_erasures_into(&mut w, &erased, &mut ws)
                    .expect("decode");
                assert_eq!(out.unflagged_errors(), t);
            },
            BatchSize::SmallInput,
        );
    });
}

// Keep `Extension` imported cleanly if needed later; avoid unused import lint.
const _: fn() = || {
    let _ = core::marker::PhantomData::<Extension<fgf::binary::Rijndael16, 2>>;
};

criterion_group!(benches, bench_hermitian_gf16, bench_rational_gf256);
criterion_main!(benches);
