//! Decode-stage benchmarks: syndrome evaluation, both key-equation
//! backends, the Chien position scan against the whole-field scan, and the
//! end-to-end decode at the correction boundary. Every case warms its
//! scratch first — the numbers describe the allocation-free steady state
//! that `tests/zero_alloc.rs` proves for the Berlekamp–Massey paths. The
//! Euclidean backend and the reconstruction entry allocate through
//! `poly-ring` by design and are measured as latency, not as steady state.
//! Baselines are deliberately not committed.

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use fgf::{Elem, FieldBuffer, FieldElem as _, FiniteField, HasGenerator};
use key_equation_engine::decoder::Decoder;
use key_equation_engine::internals::{locate_into, position_points_into};
use key_equation_engine::keyeq::{
    BerlekampMassey, Euclidean, KeyEqScratch, KeyEquation, KeyEquationSolver,
};
use key_equation_engine::params::RsParams;
use key_equation_engine::syndrome::syndromes;
use poly_ring::poly::Polynomial;
use poly_ring::roots::{ChienScratch, chien_roots_into};

/// The Rijndael quadratic tower over the AES GF(2^8) row.
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

fn generator<F: FieldBuffer + HasGenerator>(params: &RsParams<F>) -> Polynomial<F> {
    let alpha = Elem::<F>::GENERATOR;
    let mut polynomial = Polynomial::one().expect("one");
    let mut root = alpha.pow(params.b() as u128);
    for _ in 0..params.redundancy() {
        polynomial = polynomial.multiply_x_plus(root.neg()).expect("generator");
        root = root.mul(alpha);
    }
    polynomial
}

fn received<F: FieldBuffer + HasGenerator>(
    n: usize,
    k: usize,
    b: usize,
    errors: usize,
) -> (RsParams<F>, Vec<u8>) {
    let params = RsParams::<F>::new(n, k, b);
    let mut state = 0xBEEF_0000 ^ (u64::try_from(n).expect("n")) ^ (u64::try_from(k).expect("k"));
    let message: Vec<Elem<F>> = (0..k)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bytes = state.to_le_bytes();
            F::decode(&bytes[..F::BYTES])
        })
        .collect();
    let codeword = Polynomial::from_coefficients(&message)
        .expect("message")
        .multiply(&generator::<F>(&params))
        .expect("codeword");
    let mut bytes = vec![0_u8; n * F::BYTES];
    for (degree, coefficient) in codeword.coefficients().enumerate() {
        F::encode(
            &mut bytes[degree * F::BYTES..(degree + 1) * F::BYTES],
            coefficient,
        );
    }
    let mut position = 0_usize;
    for _ in 0..errors {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        position = (position + 7 + (state % 31) as usize) % n;
        let start = position * F::BYTES;
        let current = F::decode(&bytes[start..start + F::BYTES]);
        let noise = F::decode(&state.to_le_bytes()[..F::BYTES]);
        F::encode(&mut bytes[start..start + F::BYTES], current.add(noise));
    }
    (params, bytes)
}

fn bench_syndrome(criterion: &mut Criterion) {
    for &(n, k) in &[(255_usize, 223_usize), (1023, 900)] {
        let params = RsParams::<Gf16>::new(n, k, 1);
        let decoder = Decoder::new(params, BerlekampMassey);
        let mut scratch = decoder.scratch().expect("scratch");
        let (_, word) = received::<Gf16>(n, k, 1, 4);
        decoder.syndromes_into(&word, &mut scratch).expect("warm");
        criterion.bench_function(&format!("syndrome/gf16/{n}x{k}"), |bench| {
            bench.iter(|| {
                decoder
                    .syndromes_into(&word, &mut scratch)
                    .expect("syndromes");
            });
        });
    }
}

fn bench_keyeq(criterion: &mut Criterion) {
    for &(n, k) in &[
        (31_usize, 21_usize),
        (48, 32),
        (64, 40),
        (80, 48),
        (96, 56),
        (112, 64),
        (255, 223),
        (1023, 900),
        (4095, 3000),
    ] {
        let (params, word) = received::<Gf16>(n, k, 1, (n - k) / 2);
        let values = syndromes(&params, &word).expect("syndromes");
        let mut bm = KeyEquation::<Gf16>::with_capacity(n - k + 1).expect("bm");
        let mut eea = KeyEquation::<Gf16>::with_capacity(n - k + 1).expect("eea");
        let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
        BerlekampMassey
            .solve(&[&values], &mut bm, &mut scratch)
            .expect("warm bm");
        criterion.bench_function(&format!("keyeq_bm/gf16/{n}x{k}"), |bench| {
            bench.iter(|| {
                BerlekampMassey
                    .solve(&[&values], &mut bm, &mut scratch)
                    .expect("bm");
            });
        });
        Euclidean
            .solve(&[&values], &mut eea, &mut scratch)
            .expect("warm eea");
        criterion.bench_function(&format!("keyeq_euclidean/gf16/{n}x{k}"), |bench| {
            bench.iter(|| {
                Euclidean
                    .solve(&[&values], &mut eea, &mut scratch)
                    .expect("eea");
            });
        });
    }
}

fn bench_locate(criterion: &mut Criterion) {
    let (params, word) = received::<Gf16>(1023, 900, 1, 60);
    let values = syndromes(&params, &word).expect("syndromes");
    let mut out = KeyEquation::<Gf16>::with_capacity(200).expect("out");
    let mut scratch = KeyEqScratch::with_capacity(values.len()).expect("scratch");
    BerlekampMassey
        .solve(&[&values], &mut out, &mut scratch)
        .expect("solve");
    let mut position_points = Vec::new();
    position_points_into(&params, &mut position_points);
    let mut eval = poly_ring::eval::MultipointScratch::<Gf16>::new();
    let mut values_buffer = Vec::new();
    let mut positions = Vec::new();
    locate_into(
        out.locator(),
        &position_points,
        &mut eval,
        &mut values_buffer,
        &mut positions,
    )
    .expect("warm");
    criterion.bench_function("chien/gf16/1023x900", |bench| {
        bench.iter(|| {
            locate_into(
                out.locator(),
                &position_points,
                &mut eval,
                &mut values_buffer,
                &mut positions,
            )
            .expect("locate");
        });
    });

    // The whole-field `poly-ring` Chien scan for reference, same locator.
    let mut chien = ChienScratch::<Gf16>::new();
    let mut roots = Vec::new();
    chien_roots_into(&mut roots, out.locator(), &mut chien).expect("warm");
    criterion.bench_function("chien_field_scan/gf16/1023x900", |bench| {
        bench.iter(|| {
            chien_roots_into(&mut roots, out.locator(), &mut chien).expect("scan");
        });
    });
}

fn bench_decode_e2e(criterion: &mut Criterion) {
    for &(n, k) in &[(255_usize, 223_usize), (1023, 900)] {
        let (params, sent) = received::<Gf16>(n, k, 1, 0);
        let decoder = Decoder::new(params, BerlekampMassey);
        let mut scratch = decoder.scratch().expect("scratch");
        let errors = (n - k) / 2;
        let (_, word) = received::<Gf16>(n, k, 1, errors);
        decoder
            .decode_into(&mut word.clone(), &mut scratch)
            .expect("warm");
        criterion.bench_function(&format!("decode_e2e/gf16/{n}x{k}/t{errors}"), |bench| {
            bench.iter_batched(
                || word.clone(),
                |mut received| {
                    decoder
                        .decode_into(&mut received, &mut scratch)
                        .expect("decode");
                },
                criterion::BatchSize::SmallInput,
            );
        });
        let _ = &sent;
    }
}

criterion_group!(
    benches,
    bench_syndrome,
    bench_keyeq,
    bench_locate,
    bench_decode_e2e
);
criterion_main!(benches);
