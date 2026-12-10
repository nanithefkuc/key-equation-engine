//! Berlekamp–Massey: LFSR synthesis over the scalar syndrome sequence.
//!
//! The one algorithm this crate owns outright rather than composing
//! `poly-ring` (settled decision #2): its input is a *sequence* — a
//! decoder concept — not a polynomial. The algorithm runs `N` iterations,
//! each computing a discrepancy `δ = S_r + Σ_{i≥1} Λ_i S_{r-i}` with an
//! explicit `is_zero()` test (S7), and on a nonzero discrepancy updates the
//! connection polynomial by a scaled-shifted copy of the previous one,
//! extending the register length only when forced. Massey's update
//! *subtracts*: `Λ ← Λ − (δ/b)·x^shift·B`. In characteristic two the
//! negation is the identity and the update is the additive form the binary
//! fixtures pin; in every characteristic the synthesized locator is
//! `Π(1 − X_i x)`, normalized to `Λ(0) = 1` by construction, whose roots
//! are the inverse error locators the Chien scan visits. The evaluator is
//! the truncated product `Λ·S mod x^{N}`, the same normalization the
//! Euclidean backend produces, so the two agree exactly on every decodable
//! input (Dornstetter 1987; invariant S3).
//!
//! O(N²) field operations with a tiny constant, entirely over caller-owned
//! scratch: the steady-state solve allocates nothing.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem as _, ops};

use crate::error::DecodeError;
use crate::keyeq::euclidean::validate;
use crate::keyeq::{KeyEqScratch, KeyEquation, KeyEquationSolver};

/// The Berlekamp–Massey key-equation backend: LFSR synthesis over the
/// syndrome sequence, allocation-free in its steady state. This is the hot
/// path; [`crate::keyeq::Euclidean`] is its Dornstetter cross-check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BerlekampMassey;

impl crate::keyeq::sealed::Sealed for BerlekampMassey {}

impl<F: FieldBuffer> KeyEquationSolver<F> for BerlekampMassey {
    fn solve(
        &self,
        sequences: &[&[Elem<F>]],
        out: &mut KeyEquation<F>,
        scratch: &mut KeyEqScratch<F>,
    ) -> Result<(), DecodeError> {
        assert_eq!(sequences.len(), 1, "BerlekampMassey::solve: sequence count");
        let sequence = sequences[0];
        let count = sequence.len();

        // Registers over pre-reserved buffers, managed by explicit lengths
        // so nothing allocates or reallocates: the connection polynomial
        // `connection` (index = degree, constant term always one), the
        // snapshot `previous` from before the last register-length change,
        // and the syndrome series operand.
        let capacity = scratch.bm.capacity;
        assert!(
            count <= capacity,
            "BerlekampMassey::solve: scratch capacity {capacity} below sequence length {count}"
        );
        scratch.bm.reset(count);
        let BmScratch {
            connection,
            previous,
            swap,
            ..
        } = &mut scratch.bm;
        let width = F::BYTES;

        let mut connection_len = 1_usize;
        let mut previous_len = 1_usize;
        let mut length = 0_usize; // LFSR register length L
        let mut shift = 1_usize; // steps since `previous` was captured
        let mut last_discrepancy_inv = Elem::<F>::ONE;

        for (r, symptom) in sequence.iter().enumerate() {
            // Discrepancy: δ = S_r + Σ_{i=1..min(L, r)} Λ_i·S_{r-i}.
            let mut discrepancy = *symptom;
            let terms = length.min(r);
            for i in 1..=terms {
                let coeff = F::decode(&connection[i * width..(i + 1) * width]);
                discrepancy = discrepancy.add(coeff.mul(sequence[r - i]));
            }
            if discrepancy.is_zero() {
                shift += 1;
                continue;
            }
            let factor = discrepancy.mul(last_discrepancy_inv).neg();
            let length_change = 2 * length <= r;
            let mut swap_len = 0_usize;
            if length_change {
                let bytes = connection_len * width;
                swap[..bytes].copy_from_slice(&connection[..bytes]);
                swap_len = connection_len;
            }
            // Λ ← Λ − factor·x^shift·B with the factor already negated:
            // zero the widened gap, fold the update in, then trim trailing zeros.
            let target = (shift + previous_len).min(capacity);
            if target > connection_len {
                connection[connection_len * width..target * width].fill(0);
                connection_len = target;
            }
            let dst_start = shift * width;
            let update_len = previous_len.min(capacity - shift);
            let update_bytes = update_len * width;
            if update_bytes < 32 {
                for j in 0..update_len {
                    let src_off = j * width;
                    let dst_off = dst_start + src_off;
                    let prev_val = F::decode(&previous[src_off..src_off + width]);
                    if !prev_val.is_zero() {
                        let cur = F::decode(&connection[dst_off..dst_off + width]);
                        F::encode(
                            &mut connection[dst_off..dst_off + width],
                            cur.add(factor.mul(prev_val)),
                        );
                    }
                }
            } else {
                ops::mul_add::<F>(
                    &mut connection[dst_start..dst_start + update_bytes],
                    factor,
                    &previous[..update_bytes],
                );
            }
            while connection_len > 1
                && F::decode(&connection[(connection_len - 1) * width..connection_len * width])
                    .is_zero()
            {
                connection_len -= 1;
            }
            if length_change {
                let bytes = swap_len * width;
                previous[..bytes].copy_from_slice(&swap[..bytes]);
                previous_len = swap_len;
                last_discrepancy_inv = discrepancy.inv();
                length = r + 1 - length;
                shift = 1;
            } else {
                shift += 1;
            }
            if connection_len <= length {
                connection[connection_len * width..(length + 1) * width].fill(0);
            }
        }

        let locator_bytes = connection_len * width;
        ops::canonicalize_assign::<F>(&mut connection[..locator_bytes]);
        out.locator.assign_packed(&connection[..locator_bytes])?;
        scratch.series.assign_coefficients(sequence)?;
        out.locator
            .multiply_truncated_into(&scratch.series, count, &mut out.evaluator)?;
        validate(out, count)
    }
}

/// Caller-owned Berlekamp–Massey registers in packed `fgf` byte lanes,
/// pre-reserved once and reused by explicit lengths.
#[derive(Debug)]
pub struct BmScratch<F: FieldBuffer> {
    connection: Vec<u8>,
    previous: Vec<u8>,
    swap: Vec<u8>,
    capacity: usize,
    field: core::marker::PhantomData<F>,
}

impl<F: FieldBuffer> BmScratch<F> {
    /// Registers reserved for sequences up to `capacity` syndromes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::ConfigError::AllocationFailed`] when a register
    /// cannot be reserved.
    pub(crate) fn with_capacity(capacity: usize) -> Result<Self, crate::error::ConfigError> {
        let slots = capacity + 1;
        let bytes =
            slots
                .checked_mul(F::BYTES)
                .ok_or(crate::error::ConfigError::AllocationFailed {
                    context: "berlekamp-massey register geometry",
                    elements: slots,
                    element_size: F::BYTES,
                })?;
        let reserve = |context: &'static str| -> Result<Vec<u8>, crate::error::ConfigError> {
            let mut values = Vec::new();
            values.try_reserve_exact(bytes).map_err(|_| {
                crate::error::ConfigError::AllocationFailed {
                    context,
                    elements: slots,
                    element_size: F::BYTES,
                }
            })?;
            values.resize(bytes, 0);
            Ok(values)
        };
        Ok(Self {
            connection: reserve("berlekamp-massey connection register")?,
            previous: reserve("berlekamp-massey snapshot register")?,
            swap: reserve("berlekamp-massey swap register")?,
            capacity: slots,
            field: core::marker::PhantomData,
        })
    }

    fn reset(&mut self, count: usize) {
        let active_bytes = (count + 1).min(self.capacity) * F::BYTES;
        self.connection[..active_bytes].fill(0);
        self.previous[..active_bytes].fill(0);
        F::encode(&mut self.connection[..F::BYTES], Elem::<F>::ONE);
        F::encode(&mut self.previous[..F::BYTES], Elem::<F>::ONE);
    }
}
