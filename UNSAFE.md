# `key-equation-engine` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root and
owns zero `unsafe`: architecture-specific kernels live upstream in `fgf` and
`poly-ring`. The attribute covers `src/` and its in-module tests; `benches/`
contains no `unsafe` either.

The sole surviving `unsafe` residue in the repository is the trait-mandated
`GlobalAlloc` surface of test-only allocators used to prove steady-state
zero-allocation guarantees and typed reservation-failure handling. Each
forwards unchanged pointers and layouts to `std::alloc::System`, gates only
the test's own thread, and never refuses while unwinding. Any new `unsafe`
requires a per-item `#[allow(unsafe_code)]`, an adjacent `SINCE–THUS` safety
proof, and an entry here.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `CountingAllocator` (`GlobalAlloc`) | Test-only allocation counter proving steady-state zero allocation for warmed decode paths. Unchanged pointers and layouts forward to `std::alloc::System`. |
| `tests/alloc_failure.rs`: `FailingAllocator` (`GlobalAlloc`) | Test-only refusal gate proving workspace construction reports every failed reservation as a typed `ConfigError`. Refuses exactly one counted allocation on the gated thread and never while unwinding; otherwise forwards unchanged to `std::alloc::System`. |

`MIRI` is empty: the library owns no `unsafe`, so `just validate miri` reports
and skips.
