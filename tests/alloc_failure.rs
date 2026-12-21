//! Workspace construction reports reservation failures as typed
//! [`ConfigError`] outcomes instead of aborting: a test-only allocator
//! refuses the `n`-th allocation of the gated thread, for every `n` past the
//! infallible evaluation-point tables up to the first construction that
//! needs no refused reservation.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use common::{Gf16, Mersenne31};
use fgf::{FieldBuffer, HasGenerator};
use key_equation_engine::decoder::Decoder;
use key_equation_engine::error::ConfigError;
use key_equation_engine::keyeq::{Adaptive, BerlekampMassey, Euclidean, KeyEquationSolver};
use key_equation_engine::params::RsParams;

struct FailingAllocator;

thread_local! {
    /// Allocations still permitted before the gate refuses one; `None`
    /// leaves the thread ungated.
    static REMAINING: Cell<Option<usize>> = const { Cell::new(None) };
    static REFUSED: Cell<bool> = const { Cell::new(false) };
}

fn refuse_now() -> bool {
    if std::thread::panicking() {
        return false;
    }
    REMAINING
        .try_with(|remaining| match remaining.get() {
            Some(0) => {
                remaining.set(None);
                let _ = REFUSED.try_with(|refused| refused.set(true));
                true
            }
            Some(left) => {
                remaining.set(Some(left - 1));
                false
            }
            None => false,
        })
        .unwrap_or(false)
}

/// Allocations made by growing a `Vec` of `len` field elements one push at a
/// time: the shape of the infallible syndrome/position point tables that
/// workspace construction builds before its first fallible reservation.
fn push_allocations<F: FieldBuffer>(len: usize) -> usize {
    REMAINING.with(|remaining| remaining.set(Some(usize::MAX)));
    let mut table = Vec::new();
    for _ in 0..len {
        table.push(<fgf::Elem<F> as fgf::FieldElem>::ONE);
    }
    let left = REMAINING.with(|remaining| remaining.replace(None));
    drop(table);
    usize::MAX - left.expect("ungated during measurement")
}

// SINCE `GlobalAlloc` is an unsafe trait whose contract is to return either
// null or a block valid for `layout`, and every non-refused call forwards the
// caller's unchanged `layout` (and, for `dealloc`, the unchanged pointer it
// was handed) to `System`, which upholds that contract;
// THUS this allocator upholds it too, returning null only as a refusal.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for FailingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuse_now() {
            return core::ptr::null_mut();
        }
        // SINCE `layout` is the caller's, valid by the `alloc` contract;
        // THUS forwarding it to `System` is sound.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SINCE `ptr` came from `System.alloc` with this `layout` (refused
        // calls return null and are never deallocated);
        // THUS `System.dealloc` receives a pointer it issued.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: FailingAllocator = FailingAllocator;

/// Build the decoder workspace with the `refuse`-th allocation refused.
/// Returns `None` once construction completes without reaching the gate.
fn build_refusing<F, S>(decoder: &Decoder<F, S>, refuse: usize) -> Option<ConfigError>
where
    F: FieldBuffer + HasGenerator,
    S: KeyEquationSolver<F>,
{
    REFUSED.with(|refused| refused.set(false));
    REMAINING.with(|remaining| remaining.set(Some(refuse)));
    let built = decoder.scratch();
    REMAINING.with(|remaining| remaining.set(None));
    let refused = REFUSED.with(Cell::get);
    match built {
        Ok(_) => None,
        Err(error) => {
            assert!(refused, "construction failed without a refused allocation");
            Some(error)
        }
    }
}

fn every_reservation_failure_is_typed<F, S>(params: RsParams<F>, solver: S)
where
    F: FieldBuffer + HasGenerator,
    S: KeyEquationSolver<F>,
{
    let decoder = Decoder::new(params, solver);
    // Initialize `fgf`'s one-time backend `LazyLock` (which reads `SIMD_BACKEND`
    // via `std::env::var`) before refusing allocations on this thread.
    let _ = decoder.scratch().expect("warm backend cache");
    let mut failures = 0;
    let infallible =
        push_allocations::<F>(params.syndrome_count()) + push_allocations::<F>(params.n());
    for refuse in infallible.. {
        let Some(error) = build_refusing(&decoder, refuse) else {
            break;
        };
        let ConfigError::AllocationFailed {
            context,
            elements,
            element_size,
        } = error
        else {
            panic!("unexpected {error:?}");
        };
        assert!(!context.is_empty());
        assert!(elements > 0 && element_size > 0, "{error:?}");
        failures += 1;
    }
    assert!(failures > 0, "workspace construction reserved nothing");
    // The refusal leaves nothing behind: an ungated build still succeeds.
    assert!(decoder.scratch().is_ok());
}

#[test]
fn workspace_reservation_failures_are_typed() {
    every_reservation_failure_is_typed(RsParams::<Gf16>::new(40, 28, 1), BerlekampMassey);
    every_reservation_failure_is_typed(RsParams::<Gf16>::new(200, 100, 1), Adaptive);
    every_reservation_failure_is_typed(RsParams::<Mersenne31>::new(40, 28, 1), Euclidean);
}

/// Decode a corrupted word on a fresh workspace with the `refuse`-th decode
/// allocation refused. Returns `false` once decoding completes without
/// reaching the gate.
fn decode_refusing<F, S>(
    decoder: &Decoder<F, S>,
    erased: &[usize],
    refuse: usize,
    seed: u64,
) -> bool
where
    F: FieldBuffer + HasGenerator,
    S: KeyEquationSolver<F>,
{
    let params = *decoder.params();
    let mut scratch = decoder.scratch().expect("ungated workspace");
    let sent = common::random_codeword(&params, seed);
    let mut received = sent.clone();
    let budget = (params.syndrome_count() - erased.len()) / 2;
    let mut errors = common::distinct_positions(params.n(), budget + erased.len(), seed ^ 0x55);
    errors.retain(|position| !erased.contains(position));
    errors.truncate(budget);
    let mut state = seed ^ 0xAA;
    common::inject::<F>(&mut received, &errors, &mut state);
    common::inject::<F>(&mut received, erased, &mut state);
    let before = received.clone();

    REFUSED.with(|refused| refused.set(false));
    REMAINING.with(|remaining| remaining.set(Some(refuse)));
    let decoded = if erased.is_empty() {
        decoder.decode_into(&mut received, &mut scratch).map(|_| ())
    } else {
        decoder
            .decode_with_erasures_into(&mut received, erased, &mut scratch)
            .map(|_| ())
    };
    REMAINING.with(|remaining| remaining.set(None));
    let refused = REFUSED.with(Cell::get);
    match decoded {
        Ok(()) => {
            assert_eq!(
                received, sent,
                "an accepted decode must restore the codeword"
            );
            refused
        }
        Err(error) => {
            assert!(
                refused,
                "decode failed without a refused allocation: {error:?}"
            );
            assert!(
                matches!(
                    error,
                    key_equation_engine::error::DecodeError::AllocationFailed { .. }
                ),
                "a refused reservation must surface as AllocationFailed, got {error:?}"
            );
            assert_eq!(received, before, "a failed decode must not touch the word");
            true
        }
    }
}

fn every_decode_reservation_failure_is_typed<F, S>(params: RsParams<F>, solver: S, erased: &[usize])
where
    F: FieldBuffer + HasGenerator,
    S: KeyEquationSolver<F>,
{
    let decoder = Decoder::new(params, solver);
    let mut refuse = 0;
    while decode_refusing(&decoder, erased, refuse, 0x9100) {
        refuse += 1;
    }
}

#[test]
fn decode_reservation_failures_are_typed_and_leave_the_word() {
    for erased in [&[][..], &[2, 9, 30][..]] {
        every_decode_reservation_failure_is_typed(
            RsParams::<Gf16>::new(40, 28, 1),
            BerlekampMassey,
            erased,
        );
        every_decode_reservation_failure_is_typed(
            RsParams::<Gf16>::new(40, 28, 1),
            Euclidean,
            erased,
        );
        every_decode_reservation_failure_is_typed(
            RsParams::<Mersenne31>::new(40, 28, 1),
            Adaptive,
            erased,
        );
    }
}
