//! Shared test-side oracles: a generator-polynomial encoder, an independent
//! per-point Horner syndrome computation, and the fixed-seed LCG convention
//! from `fgf`'s test suite. Deliberately slow and deliberately structurally
//! different from the production paths.
//!
//! Field rows are the current `fgf` presentations, aliased locally: the AES
//! `0x11B` and classical `0x11D` GF(2^8) rows, the Rijndael quadratic towers
//! for GF(2^16)/GF(2^32)/GF(2^64), and the odd-characteristic Mersenne
//! prime row for odd-prime corrections.

#![allow(dead_code)]

use fgf::{
    Elem, FieldBuffer, FieldElem as _, FiniteField, HasGenerator, binary, extension::Extension,
    prime,
};

use key_equation_engine::params::RsParams;
use poly_ring::poly::Polynomial;
use wchannel::pattern::PatternSampler;
use wchannel::rng::Seed;
use wchannel::symbol::SymbolChannel;

/// The AES `0x11B` GF(2^8) row: derived generator `0x03`.
pub type Gf8B = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;
/// The classical `0x11D` GF(2^8) row.
pub type Gf8D = FiniteField<2, 8, binary::Polynomial<{ binary::RS }>>;
/// The Rijndael quadratic tower over the AES row.
pub type Gf16 = FiniteField<2, 16, Extension<binary::Rijndael16, 2>>;
/// The Rijndael quadratic tower over [`Gf16`].
pub type Gf32 = FiniteField<2, 32, Extension<binary::Rijndael32, 2>>;
/// The Rijndael quadratic tower over [`Gf32`].
pub type Gf64 = FiniteField<2, 64, Extension<binary::Rijndael64, 2>>;
/// The Mersenne prime row `GF(2^31 − 1)`: odd characteristic.
pub type Mersenne31 = prime::Mersenne31;

/// One LCG step, matching `fgf`'s `noise(len, seed)` convention.
pub fn advance(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

/// A random field element from the LCG stream.
pub fn noise_elem<F: FieldBuffer>(state: &mut u64) -> Elem<F> {
    let bytes = advance(state).to_le_bytes();
    F::decode(&bytes[..F::BYTES])
}

/// A nonzero random field element (rejection sampling), for error
/// magnitudes and erasure values.
pub fn nonzero_elem<F: FieldBuffer>(state: &mut u64) -> Elem<F> {
    loop {
        let element = noise_elem::<F>(state);
        if !element.is_zero() {
            return element;
        }
    }
}

/// The generator polynomial `Π_{j<n-k} (x − α^{b+j})`: multiplying any
/// message of degree `< k` by it produces a codeword, since every
/// `α^{b+j}` is a root of the product. The subtraction is exact in every
/// characteristic and is the additive form in characteristic two.
pub fn generator<F: FieldBuffer + HasGenerator>(params: &RsParams<F>) -> Polynomial<F> {
    let alpha = Elem::<F>::GENERATOR;
    let mut polynomial = Polynomial::one().expect("one");
    let mut root = alpha.pow(params.b() as u128);
    for _ in 0..params.redundancy() {
        // Multiply by (x − root), so g vanishes at every consecutive root.
        polynomial = polynomial
            .multiply_x_plus(root.neg())
            .expect("generator product");
        root = root.mul(alpha);
    }
    polynomial
}

/// A random codeword packed into `n` field elements.
pub fn random_codeword<F: FieldBuffer + HasGenerator>(params: &RsParams<F>, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let message: Vec<Elem<F>> = (0..params.k())
        .map(|_| noise_elem::<F>(&mut state))
        .collect();
    let message = Polynomial::from_coefficients(&message).expect("message");
    let codeword = message.multiply(&generator::<F>(params)).expect("codeword");
    let mut bytes = vec![0_u8; params.n() * F::BYTES];
    for (degree, coefficient) in codeword.coefficients().enumerate() {
        F::encode(
            &mut bytes[degree * F::BYTES..(degree + 1) * F::BYTES],
            coefficient,
        );
    }
    bytes
}

/// Per-point Horner syndrome oracle: evaluates `R(x)` at each `α^{b+j}` by
/// an explicit high-to-low coefficient sweep, sharing no code with the
/// subproduct-tree production path.
#[allow(clippy::chunks_exact_to_as_chunks)] // `as_chunks` cannot take a generic parameter's associated const
pub fn horner_syndromes<F: FieldBuffer + HasGenerator>(
    params: &RsParams<F>,
    received: &[u8],
) -> Vec<Elem<F>> {
    let coefficients: Vec<Elem<F>> = received.chunks_exact(F::BYTES).map(F::decode).collect();
    let alpha = Elem::<F>::GENERATOR;
    let mut point = alpha.pow(params.b() as u128);
    let mut values = Vec::with_capacity(params.syndrome_count());
    for _ in 0..params.syndrome_count() {
        let mut accumulator = Elem::<F>::ZERO;
        for coefficient in coefficients.iter().rev() {
            accumulator = accumulator.mul(point).add(*coefficient);
        }
        values.push(accumulator);
        point = point.mul(alpha);
    }
    values
}

/// `count` distinct positions below `n` via `wchannel::pattern::PatternSampler`.
pub fn distinct_positions(n: usize, count: usize, seed: u64) -> Vec<usize> {
    PatternSampler::new(Seed::new(seed).stream(0)).support(n, count)
}

/// Flip `positions.len()` symbols of a packed word by random nonzero
/// magnitudes drawn via `wchannel::symbol::SymbolChannel`, returning the magnitudes.
pub fn inject<F: FieldBuffer>(
    word: &mut [u8],
    positions: &[usize],
    state: &mut u64,
) -> Vec<Elem<F>> {
    let key = Seed::new(advance(state)).stream(0);
    let mut ch = SymbolChannel::qsc(key, F::ORDER, 0.0).expect("symbol channel");
    let mut offsets = vec![0u128; positions.len()];
    let idx: Vec<usize> = (0..positions.len()).collect();
    ch.substitute_at_in_place(&mut offsets, &idx)
        .expect("nonzero offsets");
    let mut magnitudes = Vec::with_capacity(positions.len());
    for (&position, &offset) in positions.iter().zip(&offsets) {
        let magnitude = Elem::<F>::from_index(offset).expect("valid field element");
        let start = position * F::BYTES;
        let current = F::decode(&word[start..start + F::BYTES]);
        F::encode(&mut word[start..start + F::BYTES], current.add(magnitude));
        magnitudes.push(magnitude);
    }
    magnitudes
}

/// Solve a small dense system by Gauss–Jordan elimination. Returns `None`
/// when the system is singular.
pub fn gaussian_solve<F: FieldBuffer>(
    mut matrix: Vec<Vec<Elem<F>>>,
    mut rhs: Vec<Elem<F>>,
) -> Option<Vec<Elem<F>>> {
    let size = rhs.len();
    for column in 0..size {
        let pivot = (column..size).find(|row| !matrix[*row][column].is_zero())?;
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        let inverse = matrix[column][column].inv();
        for coefficient in &mut matrix[column] {
            *coefficient = coefficient.mul(inverse);
        }
        rhs[column] = rhs[column].mul(inverse);
        let pivot_row = matrix[column].clone();
        for row in 0..size {
            if row != column && !matrix[row][column].is_zero() {
                let factor = matrix[row][column];
                for (target, source) in matrix[row].iter_mut().zip(&pivot_row) {
                    *target = target.sub(factor.mul(*source));
                }
                let source = rhs[column];
                rhs[row] = rhs[row].sub(factor.mul(source));
            }
        }
    }
    Some(rhs)
}

/// Textbook Peterson–Gorenstein–Zierler locator: for `ν = t` down to `1`,
/// solve the Hankel system `Σ_{i=1..ν} Λ_i·S_{ν-i+j} = −S_{ν+j}` for the
/// locator coefficients of `Λ(x) = 1 + Λ_1 x + …` (whose roots are the
/// inverse error locators); the largest nonsingular `ν` wins. The right
/// side carries the recurrence's minus sign, exact in every characteristic.
pub fn pgz_locator<F: FieldBuffer>(syndromes: &[Elem<F>], radius: usize) -> Vec<Elem<F>> {
    for errors in (1..=radius).rev() {
        let mut matrix = Vec::with_capacity(errors);
        for row in 0..errors {
            // Unknown Λ_i at column i-1: coefficient S_{row + errors - i}.
            let coefficients: Vec<Elem<F>> =
                (1..=errors).map(|i| syndromes[row + errors - i]).collect();
            matrix.push(coefficients);
        }
        let rhs: Vec<Elem<F>> = (0..errors)
            .map(|row| syndromes[errors + row].neg())
            .collect();
        if let Some(mut locator) = gaussian_solve::<F>(matrix, rhs) {
            locator.insert(0, Elem::<F>::ONE);
            return locator;
        }
    }
    vec![Elem::<F>::ONE]
}

/// Brute-force magnitudes for `ν ≤ 2` errors: solve the Vandermonde system
/// `Σ_i e_i·X_i^{b+j} = S_j`, `j = 0..ν-1`, directly.
pub fn brute_force_magnitudes<F: FieldBuffer + HasGenerator>(
    params: &RsParams<F>,
    positions: &[usize],
    syndromes: &[Elem<F>],
) -> Vec<Elem<F>> {
    let alpha = Elem::<F>::GENERATOR;
    let count = positions.len();
    let mut matrix = Vec::with_capacity(count);
    for row in 0..count {
        let coefficients: Vec<Elem<F>> = positions
            .iter()
            .map(|&position| {
                let exponent = (position * (params.b() + row)) as u128;
                alpha.pow(exponent)
            })
            .collect();
        matrix.push(coefficients);
    }
    let rhs: Vec<Elem<F>> = syndromes[..count].to_vec();
    gaussian_solve::<F>(matrix, rhs).expect("distinct positions give a nonsingular Vandermonde")
}
