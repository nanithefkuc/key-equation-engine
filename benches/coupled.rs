//! Coupled multi-sequence key-equation and simultaneous rational
//! reconstruction benchmarks across `l in {1, 2, 4, 8}`.
//!
//! Baselines are deliberately not committed.

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem as _, FiniteField};
use key_equation_engine::decoder::CoupledDecoder;
use key_equation_engine::keyeq::{MultiSequenceBm, SimultaneousPade};
use key_equation_engine::params::CoupledParams;
use key_equation_engine::reconstruct::{
    SimultaneousReconstruction, SimultaneousScratch, reconstruct_simultaneous_into,
};
use poly_ring::eval::interpolate_lagrange;
use poly_ring::poly::Polynomial;

type Gf8B = FiniteField<2, 8, BinaryPoly<{ AES }>>;

fn advance(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn nonzero_elem<F: FieldBuffer>(state: &mut u64) -> Elem<F> {
    loop {
        let bytes = advance(state).to_le_bytes();
        let value = F::decode(&bytes[..F::BYTES]);
        if !value.is_zero() {
            return value;
        }
    }
}

fn noise_elem<F: FieldBuffer>(state: &mut u64) -> Elem<F> {
    let bytes = advance(state).to_le_bytes();
    F::decode(&bytes[..F::BYTES])
}

fn build_corrupted_rows(
    n: usize,
    k: usize,
    rows: usize,
    errors: usize,
    seed: u64,
) -> (CoupledParams<Gf8B>, Vec<Vec<u8>>) {
    let dims = vec![k; rows];
    let params = CoupledParams::<Gf8B>::new(n, &dims, 1);
    let mut state = seed;
    let mut words: Vec<Vec<u8>> = (0..rows).map(|_| vec![0_u8; n * Gf8B::BYTES]).collect();
    for pos in 0..errors {
        let idx = (pos * 3 + 1) % n;
        for word in &mut words {
            let val = nonzero_elem::<Gf8B>(&mut state);
            Gf8B::encode(&mut word[idx * Gf8B::BYTES..(idx + 1) * Gf8B::BYTES], val);
        }
    }
    (params, words)
}

fn bench_coupled_syndromes(c: &mut Criterion) {
    let (n, k) = (63, 47);
    for &rows in &[1_usize, 2, 4, 8] {
        let errors = ((rows * (n - k)) / (rows + 1)).min(n - k);
        let (params, words) = build_corrupted_rows(n, k, rows, errors, 0xC000 + rows as u64);
        let bm = CoupledDecoder::new(params.clone(), MultiSequenceBm);
        let mut bm_scratch = bm.scratch().expect("bm scratch");
        let pade = CoupledDecoder::new(params, SimultaneousPade);
        let mut pade_scratch = pade.scratch().expect("pade scratch");

        let mut refs: Vec<&[u8]> = words.iter().map(Vec::as_slice).collect();
        let syn = bm
            .syndromes_into(&refs, &mut bm_scratch)
            .expect("syndromes")
            .to_vec();
        let syn_refs: Vec<&[Elem<Gf8B>]> = syn.iter().map(Vec::as_slice).collect();
        let _ = &mut refs;

        bm.decode_syndromes_into(&syn_refs, &mut bm_scratch)
            .expect("warm bm");
        c.bench_function(&format!("coupled/bm_syndromes/l{rows}_n{n}_k{k}"), |b| {
            b.iter(|| {
                bm.decode_syndromes_into(&syn_refs, &mut bm_scratch)
                    .expect("bm decode");
            });
        });

        pade.decode_syndromes_into(&syn_refs, &mut pade_scratch)
            .expect("warm pade");
        c.bench_function(&format!("coupled/pade_syndromes/l{rows}_n{n}_k{k}"), |b| {
            b.iter(|| {
                pade.decode_syndromes_into(&syn_refs, &mut pade_scratch)
                    .expect("pade decode");
            });
        });
    }
}

fn bench_simultaneous_reconstruct(c: &mut Criterion) {
    let (m, k) = (24_usize, 10_usize);
    let points: Vec<Elem<Gf8B>> = (0..m)
        .map(|i| Elem::<Gf8B>::from_index(i as u128).expect("support point"))
        .collect();
    let mut modulus = Polynomial::<Gf8B>::one().expect("one");
    for &pt in &points {
        modulus = modulus.multiply_x_plus(pt.neg()).expect("factor");
    }
    for &rows in &[1_usize, 2, 4, 8] {
        let t = (rows * (m - k)) / (rows + 1);
        let mut state = 0xD000 + rows as u64;
        let moduli = vec![modulus.clone(); rows];
        let dims = vec![k; rows];
        let mut interps = Vec::with_capacity(rows);
        let err_positions: Vec<usize> = (0..t).map(|i| (i * 2) % m).collect();
        for _ in 0..rows {
            let coeffs: Vec<Elem<Gf8B>> = (0..k).map(|_| noise_elem::<Gf8B>(&mut state)).collect();
            let msg = Polynomial::from_coefficients(&coeffs).expect("msg");
            let mut vals: Vec<Elem<Gf8B>> = points.iter().map(|&pt| msg.evaluate(pt)).collect();
            for &pos in &err_positions {
                vals[pos] = vals[pos].add(nonzero_elem::<Gf8B>(&mut state));
            }
            interps.push(interpolate_lagrange::<Gf8B>(&points, &vals).expect("interp"));
        }
        let mut out = SimultaneousReconstruction::<Gf8B>::with_capacity(rows, m).expect("out");
        let mut scratch = SimultaneousScratch::<Gf8B>::with_capacity(rows, m).expect("scratch");
        reconstruct_simultaneous_into(&moduli, &interps, &dims, t, &mut out, &mut scratch)
            .expect("warm");
        reconstruct_simultaneous_into(&moduli, &interps, &dims, t, &mut out, &mut scratch)
            .expect("warm 2");
        c.bench_function(&format!("coupled/reconstruct_sim/l{rows}_m{m}_k{k}"), |b| {
            b.iter(|| {
                reconstruct_simultaneous_into(&moduli, &interps, &dims, t, &mut out, &mut scratch)
                    .expect("reconstruct");
            });
        });
    }
}

criterion_group!(
    benches,
    bench_coupled_syndromes,
    bench_simultaneous_reconstruct
);
criterion_main!(benches);
