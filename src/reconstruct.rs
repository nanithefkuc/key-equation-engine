//! Evaluation-domain rational reconstruction: the key equation for
//! arbitrary (non-cyclic) Reed–Solomon decoding.
//!
//! The cyclic pipeline solves `Λ·S ≡ Ω (mod x^{n-k})` against the power
//! modulus `x^{n-k}`. A generalized-RS codec instead interpolates the
//! received word over an arbitrary distinct point set and reconciles it
//! against the message through a general modulus: solve
//!
//! ```text
//! N ≡ E·R (mod M),   E ≠ 0,  deg E ≤ t,  deg N < k + deg E,  E monic,
//! ```
//!
//! where `M` is the codec's plan modulus (degree `m`; either square-free
//! `Π(x − α_i)` or non-square-free `Π(x − α_i)^s` for multiplicity-code
//! unique decoding — never factored or root-checked here), `R` the
//! interpolant, `k` the dimension, and `t` the error budget. When a message
//! polynomial `f` of degree `< k` disagrees with `R` modulo `M` up to a
//! divisor `E` of degree `≤ t`, the stopped extended Euclid on `(M, R)` lands
//! on an admissible pair whose ratio `N/E` is that `f`; the exact division
//! `N/E → f` and the GRS multipliers stay in the codec. `E` is not promised
//! minimal: any locator covering the disagreement set within the budget is
//! admissible, and the codec re-evaluates for the actual error positions.
//!
//! For syndrome-form decoding (such as zero-shift Alternant, Goppa,
//! Wild-Goppa, and Srivastava codes including full-field support containing
//! `0`), [`reconstruct_proper`] and [`reconstruct_proper_into`] solve
//! `ω(x) ≡ σ(x)·S(x) (mod M(x))` with `deg σ ≤ t` and `deg ω < deg σ`
//! (`2t ≤ deg M`).
//!
//! Behind the optional `coupled` feature, [`reconstruct_simultaneous`] and
//! [`reconstruct_simultaneous_into`] generalize rational reconstruction to
//! `l` rows with possibly heterogeneous moduli `M_r` and dimensions `k_r` via
//! `polymat` shifted weak Popov reduction.
//!
//! The engine owns the decision and the bounds: it composes
//! `poly_ring::poly::truncated_eea_right(M, R, k + t)` (omitting the unused
//! left cofactor), uses its cofactor identity
//! and validates the admissibility bounds, normalizes
//! `E` to monic by its *leading* coefficient (so `E(0) = 0` is a legal
//! locator), and scales `N` identically. Mis-shaped geometry is a
//! precondition panic; undecodable data is [`ReconstructionError`].

use fgf::{Elem, FieldBuffer, FieldElem as _};
use poly_ring::poly::{
    Polynomial, TruncatedEeaRight, truncated_eea_right, truncated_eea_right_into,
};

use crate::error::ReconstructionError;
use crate::keyeq::KeyEqScratch;

/// The solved reconstruction: numerator `N` and denominator `E` of the
/// rational form the key equation admits.
///
/// Both are owned `poly-ring` polynomials in the crate-wide low-degree-first
/// coefficient order. `N ≡ E·R (mod M)`, `E` is monic by its leading
/// coefficient (possibly with `E(0) = 0`), `deg E ≤ max_errors`, and
/// `deg N < dimension + deg E`. The rational value `N/E` is the message the
/// codec recovers by exact division — the pair itself is not promised a
/// minimal locator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reconstruction<F: FieldBuffer> {
    /// The numerator `N` of the reconstructed rational form.
    pub numerator: Polynomial<F>,
    /// The monic denominator `E` of the reconstructed rational form.
    pub denominator: Polynomial<F>,
}

/// Solve `N ≡ E·R (mod M)` within the bounded-degree constraints.
///
/// Inputs, all borrowed and left untouched: `modulus` `M` of degree
/// `m > 0` (the codec's plan modulus — either square-free `Π(x − α_i)` or
/// non-square-free `Π(x − α_i)^s` for multiplicity-code unique decoding;
/// never validated here beyond its degree),
/// `interpolant` `R` of degree `< m`, the message `dimension` `k` with
/// `1 ≤ k ≤ m`, and the error budget `max_errors` `t` with `2t ≤ m − k`.
///
/// Returns the admissible pair: `N ≡ E·R (mod M)` with `E ≠ 0`, `deg E ≤ t`,
/// `deg N < k + deg E`, and `E` monic by its leading coefficient. `R = 0`
/// returns the zero numerator over the unit denominator; `t = 0` returns
/// `(R, 1)` exactly when `deg R < k` and fails otherwise. Success is
/// guaranteed whenever a polynomial of degree `< k` disagrees with `R` on
/// at most `t` support points of `M`; the ratio is then unique, and its
/// exact division into the message polynomial happens in the codec.
///
/// # Panics
///
/// Panics on mis-shaped geometry — the operation and the offending operand
/// are named: a zero or constant modulus, an interpolant whose degree is
/// not below the modulus degree, a zero dimension or one above the modulus
/// degree, or a `max_errors` violating `2·max_errors ≤ m − k`.
///
/// # Errors
///
/// Returns [`ReconstructionError::Undecodable`] for valid-geometry data the
/// key equation cannot reconcile within the bounds, and
/// [`ReconstructionError::AllocationFailed`] when an upstream polynomial buffer
/// cannot be reserved.
pub fn reconstruct<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    interpolant: &Polynomial<F>,
    dimension: usize,
    max_errors: usize,
) -> Result<Reconstruction<F>, ReconstructionError> {
    let m = validate_geometry(modulus, dimension, max_errors);

    // `R = 0`: the zero message over the unit locator.
    if interpolant.is_zero() {
        return Ok(Reconstruction {
            numerator: Polynomial::zero(),
            denominator: Polynomial::one()?,
        });
    }
    let degree_r = interpolant
        .degree()
        .expect("nonzero interpolant has a degree");
    assert!(
        degree_r < m,
        "reconstruct: interpolant degree {degree_r} is not below the modulus degree {m}"
    );

    // `t = 0`: the locator is forced to the unit, so the pair exists
    // exactly when the interpolant is already below the dimension.
    if max_errors == 0 {
        if degree_r < dimension {
            return Ok(Reconstruction {
                numerator: interpolant.clone(),
                denominator: Polynomial::one()?,
            });
        }
        return Err(ReconstructionError::Undecodable);
    }

    // The stopped right-cofactor Euclid on `(M, R)`: its `remainder ≡
    // b_cofactor·R (mod M)` is the key-equation shape, without computing the
    // unused left cofactor. The stop bound `k + t` is the largest numerator
    // degree an admissible pair can need.
    let mut stopped = truncated_eea_right(modulus, interpolant, dimension + max_errors)?;
    let scale = validate_stopped(&stopped, dimension, max_errors)?;
    stopped.numerator_and_denominator_scale(scale);
    Ok(Reconstruction {
        numerator: stopped.remainder,
        denominator: stopped.b_cofactor,
    })
}

/// Allocation-free (when warmed) form of [`reconstruct`], writing the solved
/// `(numerator, denominator)` pair into `out` and reusing `scratch`.
///
/// Same mathematical contract, geometry panics, and error classification as
/// [`reconstruct`]. On [`ReconstructionError::Undecodable`] `out` is left
/// untouched.
///
/// # Panics
///
/// Panics on mis-shaped geometry — identical to [`reconstruct`].
///
/// # Errors
///
/// Returns [`ReconstructionError::Undecodable`] for valid-geometry data the
/// key equation cannot reconcile within the bounds, and
/// [`ReconstructionError::AllocationFailed`] when an upstream polynomial buffer
/// cannot be reserved.
pub fn reconstruct_into<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    interpolant: &Polynomial<F>,
    dimension: usize,
    max_errors: usize,
    out: &mut Reconstruction<F>,
    scratch: &mut KeyEqScratch<F>,
) -> Result<(), ReconstructionError> {
    let m = validate_geometry(modulus, dimension, max_errors);

    // `R = 0`: the zero message over the unit locator.
    if interpolant.is_zero() {
        out.numerator.set_zero();
        out.denominator.set_zero();
        out.denominator.set_coefficient(0, Elem::<F>::ONE)?;
        return Ok(());
    }
    let degree_r = interpolant
        .degree()
        .expect("nonzero interpolant has a degree");
    assert!(
        degree_r < m,
        "reconstruct: interpolant degree {degree_r} is not below the modulus degree {m}"
    );

    // `t = 0`: the locator is forced to the unit, so the pair exists
    // exactly when the interpolant is already below the dimension.
    if max_errors == 0 {
        if degree_r < dimension {
            out.numerator.assign_packed(interpolant.as_packed())?;
            out.denominator.set_zero();
            out.denominator.set_coefficient(0, Elem::<F>::ONE)?;
            return Ok(());
        }
        return Err(ReconstructionError::Undecodable);
    }

    truncated_eea_right_into(
        modulus,
        interpolant,
        dimension + max_errors,
        &mut scratch.eea,
        &mut scratch.eea_out,
    )?;
    let scale = validate_stopped(&scratch.eea_out, dimension, max_errors)?;
    out.numerator
        .assign_packed(scratch.eea_out.remainder.as_packed())?;
    out.denominator
        .assign_packed(scratch.eea_out.b_cofactor.as_packed())?;
    out.numerator.scale_assign(scale);
    out.denominator.scale_assign(scale);
    Ok(())
}

#[track_caller]
fn validate_geometry<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    dimension: usize,
    max_errors: usize,
) -> usize {
    let Some(m) = modulus.degree() else {
        panic!("reconstruct: modulus must have positive degree, got the zero polynomial");
    };
    assert!(
        m != 0,
        "reconstruct: modulus degree must be positive, got {m}"
    );
    assert!(
        dimension != 0,
        "reconstruct: dimension must be at least 1, got {dimension}"
    );
    assert!(
        dimension <= m,
        "reconstruct: dimension {dimension} exceeds the modulus degree {m}"
    );
    // `2·max_errors ≤ m − dimension` without overflow on either side: the
    // budget halves the checked difference `m − dimension`.
    let budget = m - dimension;
    assert!(
        max_errors <= budget / 2,
        "reconstruct: max_errors {max_errors} violates 2·max_errors ≤ {budget} \
         (modulus degree {m}, dimension {dimension})"
    );
    m
}

fn validate_stopped<F: FieldBuffer>(
    stopped: &TruncatedEeaRight<F>,
    dimension: usize,
    max_errors: usize,
) -> Result<Elem<F>, ReconstructionError> {
    let locator = &stopped.b_cofactor;
    let numerator = &stopped.remainder;
    // `E ≠ 0` names the contract and guards the normalization; the stopped
    // cofactor of a nonzero divisor is provably nonzero, so this reject is
    // the data-shaped reading of an unusable triple.
    if locator.is_zero() {
        return Err(ReconstructionError::Undecodable);
    }
    let locator_degree = locator
        .degree()
        .expect("nonzero locator has a leading degree");
    if locator_degree > max_errors {
        return Err(ReconstructionError::Undecodable);
    }
    if !numerator.is_zero() {
        let numerator_degree = numerator
            .degree()
            .expect("nonzero numerator has a leading degree");
        if numerator_degree >= dimension + locator_degree {
            return Err(ReconstructionError::Undecodable);
        }
    }
    // Monic by the leading coefficient — never the constant term, so
    // `E(0) = 0` stays a legal locator — with `N` scaled identically.
    Ok(locator
        .leading_coefficient()
        .expect("nonzero locator has a leading coefficient")
        .inv())
}

trait ScalePair<F: FieldBuffer> {
    fn numerator_and_denominator_scale(&mut self, scale: Elem<F>);
}

impl<F: FieldBuffer> ScalePair<F> for TruncatedEeaRight<F> {
    #[inline]
    fn numerator_and_denominator_scale(&mut self, scale: Elem<F>) {
        self.remainder.scale_assign(scale);
        self.b_cofactor.scale_assign(scale);
    }
}

/// Solve the proper rational reconstruction `ω ≡ σ·S (mod M)` with monic
/// `σ ≠ 0`, `deg σ ≤ max_errors`, and `deg ω < deg σ` (`2·max_errors ≤ deg M`).
///
/// Designed for syndrome-form Alternant, Goppa, Wild-Goppa, and Srivastava
/// decoding, including full-field supports where `σ(0) = 0` is legal because
/// `σ` is normalized by its leading coefficient. Returns
/// [`Reconstruction`] with `numerator = ω` and `denominator = σ`.
///
/// # Panics
///
/// Panics with context on mis-shaped geometry: zero or constant modulus,
/// `2·max_errors > deg M`, or a nonzero syndrome with degree `≥ deg M`.
///
/// # Errors
///
/// Returns [`ReconstructionError::Undecodable`] when no admissible proper
/// pair exists within `max_errors`, and
/// [`ReconstructionError::AllocationFailed`] when an upstream polynomial
/// buffer cannot be reserved.
#[track_caller]
pub fn reconstruct_proper<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    syndrome: &Polynomial<F>,
    max_errors: usize,
) -> Result<Reconstruction<F>, ReconstructionError> {
    let m = validate_proper_geometry(modulus, syndrome, max_errors);
    if syndrome.is_zero() {
        return Ok(Reconstruction {
            numerator: Polynomial::zero(),
            denominator: Polynomial::one()?,
        });
    }
    let _ = m;
    if max_errors == 0 {
        return Err(ReconstructionError::Undecodable);
    }
    let mut stopped = truncated_eea_right(modulus, syndrome, max_errors)?;
    let scale = validate_proper_stopped(&stopped, max_errors)?;
    stopped.numerator_and_denominator_scale(scale);
    Ok(Reconstruction {
        numerator: stopped.remainder,
        denominator: stopped.b_cofactor,
    })
}

/// Allocation-free (when warmed) form of [`reconstruct_proper`], writing
/// `(ω, σ)` into `out` and reusing `scratch`.
///
/// Leaves `out` untouched on [`ReconstructionError::Undecodable`].
///
/// # Panics
///
/// Panics with context on mis-shaped geometry — identical to
/// [`reconstruct_proper`].
///
/// # Errors
///
/// Returns [`ReconstructionError::Undecodable`] when no admissible proper
/// pair exists within `max_errors`, and
/// [`ReconstructionError::AllocationFailed`] when an upstream polynomial
/// buffer cannot be reserved.
#[track_caller]
pub fn reconstruct_proper_into<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    syndrome: &Polynomial<F>,
    max_errors: usize,
    out: &mut Reconstruction<F>,
    scratch: &mut KeyEqScratch<F>,
) -> Result<(), ReconstructionError> {
    let _m = validate_proper_geometry(modulus, syndrome, max_errors);
    if syndrome.is_zero() {
        out.numerator.set_zero();
        out.denominator.set_zero();
        out.denominator.set_coefficient(0, Elem::<F>::ONE)?;
        return Ok(());
    }
    if max_errors == 0 {
        return Err(ReconstructionError::Undecodable);
    }
    truncated_eea_right_into(
        modulus,
        syndrome,
        max_errors,
        &mut scratch.eea,
        &mut scratch.eea_out,
    )?;
    let scale = validate_proper_stopped(&scratch.eea_out, max_errors)?;
    out.numerator
        .assign_packed(scratch.eea_out.remainder.as_packed())?;
    out.denominator
        .assign_packed(scratch.eea_out.b_cofactor.as_packed())?;
    out.numerator.scale_assign(scale);
    out.denominator.scale_assign(scale);
    Ok(())
}

#[track_caller]
fn validate_proper_geometry<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    syndrome: &Polynomial<F>,
    max_errors: usize,
) -> usize {
    let Some(m) = modulus.degree() else {
        panic!("reconstruct_proper: modulus must have positive degree, got the zero polynomial");
    };
    assert!(
        m != 0,
        "reconstruct_proper: modulus degree must be positive, got {m}"
    );
    assert!(
        max_errors <= m / 2,
        "reconstruct_proper: max_errors {max_errors} violates 2·max_errors ≤ {m}"
    );
    if let Some(deg_s) = syndrome.degree() {
        assert!(
            deg_s < m,
            "reconstruct_proper: syndrome degree {deg_s} is not below modulus degree {m}"
        );
    }
    m
}

fn validate_proper_stopped<F: FieldBuffer>(
    stopped: &TruncatedEeaRight<F>,
    max_errors: usize,
) -> Result<Elem<F>, ReconstructionError> {
    let locator = &stopped.b_cofactor;
    let numerator = &stopped.remainder;
    if locator.is_zero() {
        return Err(ReconstructionError::Undecodable);
    }
    let locator_degree = locator
        .degree()
        .expect("nonzero locator has a leading degree");
    if locator_degree > max_errors {
        return Err(ReconstructionError::Undecodable);
    }
    if let Some(numerator_degree) = numerator.degree()
        && numerator_degree >= locator_degree
    {
        return Err(ReconstructionError::Undecodable);
    }
    Ok(locator
        .leading_coefficient()
        .expect("nonzero locator has a leading coefficient")
        .inv())
}

#[cfg(feature = "coupled")]
mod simultaneous {
    use alloc::vec::Vec;

    use fgf::{FieldBuffer, FieldElem as _};
    use poly_ring::poly::Polynomial;
    use polymat::{MatrixError, PolynomialMatrix, ReductionWorkspace};

    use crate::error::{ConfigError, ReconstructionError};
    use crate::keyeq::find_unique_col0_row;

    /// Solved simultaneous evaluation-domain reconstruction: a shared monic
    /// denominator `E` and one numerator `N_r` per row, satisfying
    /// `N_r ≡ E·R_r (mod M_r)`, `deg E ≤ max_errors`, and
    /// `deg N_r < k_r + deg E`.
    #[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SimultaneousReconstruction<F: FieldBuffer> {
        /// Shared monic denominator `E` (normalized by its leading coefficient).
        pub denominator: Polynomial<F>,
        /// Row numerators `N_0, …, N_{l-1}` scaled identically to `E`.
        pub numerators: Vec<Polynomial<F>>,
    }

    impl<F: FieldBuffer> SimultaneousReconstruction<F> {
        /// Pre-allocate denominator and `rows` numerator buffers for degrees up
        /// to `max_degree`.
        ///
        /// # Errors
        ///
        /// Returns [`ConfigError::AllocationFailed`] when a buffer cannot be
        /// reserved.
        pub fn with_capacity(rows: usize, max_degree: usize) -> Result<Self, ConfigError> {
            let denominator = crate::decoder::reserved_polynomial(
                max_degree + 1,
                "simultaneous reconstruction denominator",
            )?;
            let mut numerators =
                crate::decoder::reserve_list(rows, "simultaneous reconstruction numerator list")?;
            for _ in 0..rows {
                numerators.push(crate::decoder::reserved_polynomial(
                    max_degree + 1,
                    "simultaneous reconstruction numerator",
                )?);
            }
            Ok(Self {
                denominator,
                numerators,
            })
        }
    }

    /// Reusable workspace for [`reconstruct_simultaneous_into`].
    #[cfg_attr(docsrs, doc(cfg(feature = "coupled")))]
    #[derive(Debug)]
    pub struct SimultaneousScratch<F: FieldBuffer> {
        rows: usize,
        matrix: PolynomialMatrix<F>,
        workspace: ReductionWorkspace<F>,
        shifts: Vec<usize>,
        one: Polynomial<F>,
    }

    impl<F: FieldBuffer> SimultaneousScratch<F> {
        /// Pre-allocate a workspace for `rows` moduli of degree up to
        /// `max_modulus_degree`.
        ///
        /// # Panics
        ///
        /// Panics if `rows == 0`.
        ///
        /// # Errors
        ///
        /// Returns [`ConfigError::AllocationFailed`] when a buffer cannot be
        /// reserved.
        pub fn with_capacity(rows: usize, max_modulus_degree: usize) -> Result<Self, ConfigError> {
            assert!(
                rows > 0,
                "SimultaneousScratch::with_capacity: rows must be at least 1"
            );
            let dim = rows + 1;
            let matrix =
                PolynomialMatrix::zeros(dim, dim).map_err(|_| ConfigError::AllocationFailed {
                    context: "simultaneous reconstruction matrix",
                    elements: dim.saturating_mul(dim),
                    element_size: core::mem::size_of::<Polynomial<F>>(),
                })?;
            let mut shifts =
                crate::decoder::reserve_list(dim, "simultaneous reconstruction shifts")?;
            shifts.resize(dim, 0);
            let one = Polynomial::one().map_err(|_| ConfigError::AllocationFailed {
                context: "simultaneous reconstruction unit polynomial",
                elements: 1,
                element_size: F::BYTES,
            })?;
            Ok(Self {
                rows,
                matrix,
                workspace: ReductionWorkspace::with_initial_width(max_modulus_degree + 2),
                shifts,
                one,
            })
        }
    }

    /// Solve `N_r ≡ E·R_r (mod M_r)` simultaneously across `l` rows with
    /// possibly heterogeneous moduli `M_r` and dimensions `k_r`.
    ///
    /// Reduces the `(l + 1) × (l + 1)` module basis
    /// `[1, R_0..R_{l-1}; 0, diag(M_r)]` under column shifts
    /// `s_0 = K_max`, `s_{r+1} = K_max - k_r` via `polymat`'s shifted weak
    /// Popov reduction. Under `polymat`'s tie-breaking (ties go to the greater
    /// column), leading position `0` enforces strict `deg N_r < k_r + deg E`.
    /// Returns [`ReconstructionError::Ambiguous`] when another reduced row has
    /// strictly smaller shifted degree `sdeg(v^(j)) < sdeg(v^(0))`.
    ///
    /// # Panics
    ///
    /// Panics with context if row counts disagree or are empty, any modulus
    /// has non-positive degree, any interpolant degree is not below its
    /// modulus degree, any dimension lies outside `1..=deg(M_r)`, or
    /// `(l + 1)·max_errors > Σ_r (deg(M_r) - k_r)`.
    ///
    /// # Errors
    ///
    /// Returns [`ReconstructionError::Undecodable`] when `deg E > max_errors`
    /// or no admissible leading-position-`0` row exists,
    /// [`ReconstructionError::Ambiguous`] when another row has strictly
    /// smaller shifted degree, and [`ReconstructionError::AllocationFailed`]
    /// on reservation failure.
    #[track_caller]
    pub fn reconstruct_simultaneous<F: FieldBuffer>(
        moduli: &[Polynomial<F>],
        interpolants: &[Polynomial<F>],
        dimensions: &[usize],
        max_errors: usize,
    ) -> Result<SimultaneousReconstruction<F>, ReconstructionError> {
        let (_rows, k_max) =
            validate_simultaneous_geometry(moduli, interpolants, dimensions, max_errors);
        let max_mod = moduli
            .iter()
            .filter_map(Polynomial::degree)
            .max()
            .unwrap_or(0);
        let mut scratch =
            SimultaneousScratch::with_capacity(moduli.len(), max_mod).map_err(|_| {
                ReconstructionError::AllocationFailed {
                    context: "simultaneous reconstruction scratch",
                }
            })?;
        let mut out = SimultaneousReconstruction {
            denominator: Polynomial::zero(),
            numerators: alloc::vec![Polynomial::zero(); moduli.len()],
        };
        let _ = k_max;
        reconstruct_simultaneous_into(
            moduli,
            interpolants,
            dimensions,
            max_errors,
            &mut out,
            &mut scratch,
        )?;
        Ok(out)
    }

    /// Allocation-free (when warmed) form of [`reconstruct_simultaneous`],
    /// writing into `out` and reusing `scratch`.
    ///
    /// Leaves `out` untouched on [`ReconstructionError::Undecodable`] or
    /// [`ReconstructionError::Ambiguous`].
    ///
    /// # Panics
    ///
    /// Panics with context on invalid geometry (identical to
    /// [`reconstruct_simultaneous`]) or mismatched `scratch`/`out` row count.
    ///
    /// # Errors
    ///
    /// Same error classification as [`reconstruct_simultaneous`].
    #[track_caller]
    pub fn reconstruct_simultaneous_into<F: FieldBuffer>(
        moduli: &[Polynomial<F>],
        interpolants: &[Polynomial<F>],
        dimensions: &[usize],
        max_errors: usize,
        out: &mut SimultaneousReconstruction<F>,
        scratch: &mut SimultaneousScratch<F>,
    ) -> Result<(), ReconstructionError> {
        let (rows, k_max) =
            validate_simultaneous_geometry(moduli, interpolants, dimensions, max_errors);
        assert_eq!(
            scratch.rows, rows,
            "reconstruct_simultaneous_into: scratch row count {} does not match {rows}",
            scratch.rows
        );
        assert_eq!(
            out.numerators.len(),
            rows,
            "reconstruct_simultaneous_into: output row count {} does not match {rows}",
            out.numerators.len()
        );

        if interpolants.iter().all(Polynomial::is_zero) {
            out.denominator.assign_packed(scratch.one.as_packed())?;
            for num in &mut out.numerators {
                num.set_zero();
            }
            return Ok(());
        }

        if max_errors == 0 {
            let all_low = interpolants
                .iter()
                .zip(dimensions.iter())
                .all(|(r, &k)| r.degree().is_none_or(|d| d < k));
            if all_low {
                out.denominator.assign_packed(scratch.one.as_packed())?;
                for (dst, src) in out.numerators.iter_mut().zip(interpolants.iter()) {
                    dst.assign_packed(src.as_packed())?;
                }
                return Ok(());
            }
            return Err(ReconstructionError::Undecodable);
        }

        let dim = rows + 1;
        scratch.matrix.clear_entries();
        scratch
            .matrix
            .assign_entry(0, 0, &scratch.one)
            .map_err(|err| matrix_err_to_reconstruct(&err))?;
        scratch.shifts[0] = k_max;
        for row in 0..rows {
            scratch
                .matrix
                .assign_entry(0, row + 1, &interpolants[row])
                .map_err(|err| matrix_err_to_reconstruct(&err))?;
            scratch
                .matrix
                .assign_entry(row + 1, row + 1, &moduli[row])
                .map_err(|err| matrix_err_to_reconstruct(&err))?;
            scratch.shifts[row + 1] = k_max - dimensions[row];
        }

        scratch
            .matrix
            .reduce_weak_popov_scratch(&scratch.shifts[..dim], &mut scratch.workspace)
            .map_err(|err| matrix_err_to_reconstruct(&err))?;

        let (lead_row, sdeg0, min_other) =
            find_unique_col0_row(&scratch.matrix, &scratch.shifts[..dim])
                .ok_or(ReconstructionError::Undecodable)?;
        let denom = scratch
            .matrix
            .entry(lead_row, 0)
            .ok_or(ReconstructionError::Undecodable)?;
        let Some(deg_e) = denom.degree() else {
            return Err(ReconstructionError::Undecodable);
        };
        if deg_e > max_errors {
            return Err(ReconstructionError::Undecodable);
        }
        // Under polymat's tie-breaking (ties go to the greater column),
        // `LP(v^(0)) = 0` already enforces strict `deg N_r < k_r + deg E`.
        // Reject strictly smaller competing rows (`sdeg_j < sdeg_0`).
        if min_other.is_some_and(|other| other < sdeg0) {
            return Err(ReconstructionError::Ambiguous);
        }
        let scale = denom
            .leading_coefficient()
            .expect("nonzero denominator has a leading coefficient")
            .inv();

        // Write `out` only after all admissibility and uniqueness checks pass.
        out.denominator.assign_packed(denom.as_packed())?;
        out.denominator.scale_assign(scale);
        for (row, out_num) in out.numerators.iter_mut().enumerate().take(rows) {
            let num = scratch
                .matrix
                .entry(lead_row, row + 1)
                .ok_or(ReconstructionError::Undecodable)?;
            out_num.assign_packed(num.as_packed())?;
            out_num.scale_assign(scale);
        }
        Ok(())
    }

    #[track_caller]
    fn validate_simultaneous_geometry<F: FieldBuffer>(
        moduli: &[Polynomial<F>],
        interpolants: &[Polynomial<F>],
        dimensions: &[usize],
        max_errors: usize,
    ) -> (usize, usize) {
        let rows = moduli.len();
        assert!(
            rows > 0,
            "reconstruct_simultaneous: moduli must be non-empty"
        );
        assert_eq!(
            interpolants.len(),
            rows,
            "reconstruct_simultaneous: interpolant count {} does not match moduli count {rows}",
            interpolants.len()
        );
        assert_eq!(
            dimensions.len(),
            rows,
            "reconstruct_simultaneous: dimension count {} does not match moduli count {rows}",
            dimensions.len()
        );
        let mut total_redundancy = 0_usize;
        let mut k_max = 0_usize;
        for row in 0..rows {
            let Some(m) = moduli[row].degree() else {
                panic!("reconstruct_simultaneous: row {row} modulus is zero");
            };
            assert!(
                m > 0,
                "reconstruct_simultaneous: row {row} modulus degree must be positive, got {m}"
            );
            let k = dimensions[row];
            assert!(
                k > 0 && k <= m,
                "reconstruct_simultaneous: row {row} dimension {k} outside 1..={m}"
            );
            if let Some(deg_r) = interpolants[row].degree() {
                assert!(
                    deg_r < m,
                    "reconstruct_simultaneous: row {row} interpolant degree {deg_r} is not below modulus degree {m}"
                );
            }
            k_max = k_max.max(k);
            total_redundancy = total_redundancy
                .checked_add(m - k)
                .expect("reconstruct_simultaneous: total redundancy overflows");
        }
        let budget = total_redundancy / (rows + 1);
        assert!(
            max_errors <= budget,
            "reconstruct_simultaneous: max_errors {max_errors} violates ({rows} + 1)·max_errors ≤ {total_redundancy}"
        );
        (rows, k_max)
    }

    fn matrix_err_to_reconstruct(err: &MatrixError) -> ReconstructionError {
        match err {
            MatrixError::AllocationFailed { .. } | MatrixError::Polynomial(_) => {
                ReconstructionError::AllocationFailed {
                    context: "simultaneous reconstruction",
                }
            }
            _ => ReconstructionError::Undecodable,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn matrix_error_mapping_covers_allocation_and_other() {
            let alloc_err = MatrixError::AllocationFailed { entries: 1 };
            assert!(matches!(
                matrix_err_to_reconstruct(&alloc_err),
                ReconstructionError::AllocationFailed { .. }
            ));
            let other = MatrixError::GeometryOverflow { context: "test" };
            assert_eq!(
                matrix_err_to_reconstruct(&other),
                ReconstructionError::Undecodable
            );
        }
    }
}

#[cfg(feature = "coupled")]
pub use simultaneous::{
    SimultaneousReconstruction, SimultaneousScratch, reconstruct_simultaneous,
    reconstruct_simultaneous_into,
};
