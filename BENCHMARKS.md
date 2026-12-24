# Benchmarks

Measured records only: a crossover or dispatch decision changed without a
re-measurement of this file is a regression with a green test suite. Doc
comments in the source state the decision and the mechanism and point here;
numbers live in this file and nowhere else.

## How to Read These Results

- Host order: `Golden Cove / Willow Cove` (`-` means not measured).
- Direction: lower latency is better.
- All values are 3-round interleaved medians (`base/cand`, `cand/base`,
  `base/cand`) collected in one session per host under `etale-bench` with
  `RAYON_NUM_THREADS=1`, `setarch -R`, and isolated-core pinning.
- Warm-up `0.4 s`, measurement `1.2 s` per cell.

## Hosts & Provenance

| Host | CPU / Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Golden Cove | 12th Gen Intel Core i7-12700K | `v3_gfni_crypto` | Linux 7.2.6-1-cachyos | `rustc 1.100.1 (20ddd0171 2026-11-25)` | Wave 3 candidate (`fgf 4.5.1`, `gfm 2.3.0`, `poly-ring 2.5.0`, `funcfield 0.1.1`) |
| Willow Cove | 11th Gen Intel Core i5-1135G7 | `v4x` | Linux 7.2.7-arch1-1 | `rustc 1.100.1 (20ddd0171 2026-11-25)` | Wave 3 candidate (`fgf 4.5.1`, `gfm 2.3.0`, `poly-ring 2.5.0`, `funcfield 0.1.1`) |

Paired baseline is `v0` (`fgf 4.5.0`, `gfm 2.2.4`, `poly-ring 2.4.0`,
`funcfield`/`order-domain`/`fengrao-engine` `v0.1.0`). Baselines are
deliberately not committed.

## Berlekamp–Massey vs Euclidean (`cost::BM_EUCLIDEAN_CROSSOVER`)

Key-equation solve of a full-radius error pattern over `GF(2^16)`, by
syndrome-sequence length `N = n - k`. Berlekamp–Massey uses packed reversed
syndromes, `dot_product_fast`, and ping-pong buffer swaps; Euclidean uses
`poly-ring 2.5.0`'s right-cofactor-only `truncated_eea_right_into`.

| Geometry | `N` | BM base (`ns/op`) | BM cand (`ns/op`) | EEA base (`ns/op`) | EEA cand (`ns/op`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31×21 | 10 | 478.5 / 939.3 | 435.7 / 869.4 | 887.1 / 1770 | 602.6 / 1170 |
| 48×32 | 16 | 895.4 / 1800 | 759.4 / 1450 | 1470 / 2970 | 837.0 / 1600 |
| 64×40 | 24 | 1770 / 3420 | 1440 / 2740 | 2620 / 5270 | 1380 / 2600 |
| 80×48 | 32 | 2530 / 4880 | 1990 / 3790 | 3400 / 6820 | 1720 / 3270 |
| 96×56 | 40 | 3370 / 6510 | 2400 / 4520 | 3930 / 7830 | 2110 / 3900 |
| 112×64\* | 48 | 4570 / 8790 | 3040 / 5650 | 5000 / 9690 | 2730 / 5230 |
| 255×223 | 32 | 2660 / 5100 | 2080 / 4010 | 3550 / 7110 | 1810 / 3460 |
| 1023×900 | 123 | 19990 / 38620 | 7580 / 13260 | 11880 / 22080 | 7220 / 13490 |
| 4095×3000 | 1095 | 1238000 / 2460000 | 93690 / 168210 | 163490 / 297090 | 119510 / 210890 |

After packing BM discrepancies with reversed syndromes and SIMD `dot_product` /
`mul_add`, BM–EEA parity sits around `N ≈ 16–24` in the middle band and BM is
faster again at `N = 1095`. `cost::BM_EUCLIDEAN_CROSSOVER = 48` is retained
unchanged in `0.1.x` so every default decode through `N <= 48` remains
steady-state allocation-free (`tests/zero_alloc.rs`).

## Chien Position Scan vs Whole-Field Scan

Locating a degree-60 locator over the 1023 code positions (`GF(2^16)`),
measured via `benches/decode.rs` (`internals::locate_into` calling
`poly_ring::eval::evaluate_multipoint_into` vs `poly_ring::roots::chien_roots_into`):

| Path | Base (`µs/op`) | Cand (`µs/op`) |
| --- | ---: | ---: |
| Position scan (`locate_into`)\* | 5.50 / 10.51 | 6.98 / 10.77 |
| Whole-field Chien scan\* | 1602 / 3535 | 1617 / 3418 |

The `position scan` change between `v0` and candidate comes from upstream
`poly-ring 2.5.0` routing lane-parallel Horner through `fgf 4.5.1`'s fused
`horner_lanes_gfni` instead of separate `mul_elementwise_assign_gfni` +
`xor_broadcast_avx2` passes (confirmed via `perf` on Golden Cove). The same
kernel accelerates the 32-point and 123-point syndrome evaluations below.

## Stage and End-to-End Reference Points

`GF(2^16)`, full-radius error patterns, warmed scratch:

| Case | Base (`µs/op`) | Cand (`µs/op`) |
| --- | ---: | ---: |
| Syndrome pass, 255×223 | 3.85 / 9.72 | 0.92 / 1.36 |
| Syndrome pass, 1023×900 | 20.99 / 50.87 | 14.62 / 21.48 |
| End-to-end decode, 255×223 (`t = 16`, BM) | 8.25 / 18.22 | 4.11 / 7.44 |
| End-to-end decode, 1023×900 (`t = 61`, EEA) | 51.34 / 106.14 | 31.90 / 50.47 |

The end-to-end numbers include both miscorrection guards (root count and
syndrome verification).

## Algebraic-Geometry Curve Decoding (`curve` feature)

Warmed `curve::Workspace` (zero steady-state heap allocations), paired 3-round
interleaved run with `SolveLadder` (`Ple::redecompose_rect` +
`Ple::right_kernel_column_into`), packed `gamma` contraction buffers,
contiguous row-wise evaluation/verification, and `dot_product_fast` (`< 16 B`
inline scalar workaround for `nanithefkuc/fgf#242`, plus zero-skipping inline
scalar loop for `F::ORDER < 256` where `fgf 4.5.1` falls back to
non-zero-skipping `scalar::dot_product`):

| Benchmark | Code & Pattern | Base (`µs/op`) | Cand (`µs/op`) |
| --- | --- | ---: | ---: |
| `curve/hermitian_gf16_eval/n64_t16` | Hermitian `GF(16)` primal `C_L(D, 24 P_inf)`, `n = 64`, `t = 16` | 385.42 / 813.84 | 239.11 / 500.57 |
| `curve/hermitian_gf16_diff_syndromes/n64_t9` | Hermitian `GF(16)` dual `C_Omega(D, 36 P_inf)`, `n = 64`, `t = 9` (syndrome-only) | 85.51 / 180.24 | 45.85 / 96.01 |
| `curve/rational_gf256_erasure/n32_e4_t6` | Rational `GF(256)` primal `C_L(D, 15 P_inf)`, `n = 32`, `e = 4`, `t = 6` | 7.78 / 15.18 | 5.73 / 11.30 |

## Coupled / Simultaneous Decoding (`coupled` Feature)

Warmed `CoupledDecodeScratch` and `SimultaneousScratch`, 3-round medians under
`etale-bench` (`precision`, `RAYON_NUM_THREADS=1`, `setarch -R`,
`--warm-up-time 0.4 --measurement-time 1.2 --sample-size 30`; `<= 2.18%` spread
on Golden Cove and `<= 4.46%` spread on Willow Cove across all cells):

### Collaborative Syndrome Decoding (`RS(63, 47)` over `GF(2^8)`)

| Rows `l` | `MultiSequenceBm` (`ns/op`) | `SimultaneousPade` (`ns/op`) |
| ---: | ---: | ---: |
| 1 | 1154.1 / 2350.7 | 1334.8 / 2760.6 |
| 2 | 2857.2 / 5758.8 | 2914.2 / 6628.4 |
| 4 | 7680.7 / 15519 | 7374.6 / 16595 |
| 8 | 23100 / 46411 | 21174 / 45870 |

### Simultaneous Rational Reconstruction (`m = 24, k = 10` over `GF(2^8)`)

| Rows `l` | `reconstruct_simultaneous_into` (`ns/op`) |
| ---: | ---: |
| 1 | 569.32 / 1156.3 |
| 2 | 1361.7 / 2697.9 |
| 4 | 3856.4 / 7309.9 |
| 8 | 10945 / 20438 |

## Unstable Cells

| Cell | Host | Observed Spread | Note |
| --- | --- | --- | --- |
| `keyeq_euclidean/gf16/112x64` | Golden Cove | 7.30% base / 8.34% cand | Round 1 cand `2.96 µs`, rounds 2–3 `2.73 µs`; base round 2 `5.36 µs` vs `5.00 µs`. |
| `chien/gf16/1023x900` | Golden Cove / Willow Cove | 7.57% base / 10.66% base | Baseline bimodal across rounds (`5.47–5.89 µs` Golden Cove, `9.76–10.88 µs` Willow Cove); candidate spread `< 0.6%`. |
| `chien_field_scan/gf16/1023x900` | Golden Cove | 20.74% cand | Candidate rounds 1–2 `1.60–1.62 ms`, round 3 `1.94 ms`. |

## Competitors

None. The `decode` and `curve` targets measure this crate's own stages and
solver crossovers; no external decoder is a dev-dependency.

## Caveats & Measurement Details

- `dot_product_fast` carries an inline `< 16 B` scalar fast path for
  `nanithefkuc/fgf#242` (`fgf 4.5.1` short-slice `gf8::dot_product` SIMD setup
  regression) and an inline zero-skipping scalar loop for `F::ORDER < 256`
  (`GF(2^4)` lacks a SIMD `dot_product` kernel in `fgf 4.5.1`, and `word_mul`
  dominates Hermitian `GF(16)` curves).
- The `decode` bench suite (`syndrome`, `keyeq_*`, `chien*`, `decode_e2e`) was
  measured prior to adding the compile-time `const { F::ORDER < 256 }` branch
  to `dot_product_fast`, which is dead-code eliminated for `GF(2^16)`.
- The `curve` bench suite was re-measured in its own 3-round interleaved
  session after adding the `F::ORDER < 256` branch.
- Reproduction on a compute node under `etale-bench`:

```sh
etale-bench --wait --cwd <repo> --label "kee bench" --sh \
  'RAYON_NUM_THREADS=1 setarch -R cargo bench --features internals --bench decode -- --warm-up-time 0.4 --measurement-time 1.2 --noplot'
etale-bench --wait --cwd <repo> --label "kee curve" --sh \
  'RAYON_NUM_THREADS=1 setarch -R cargo bench --features curve --bench curve -- --warm-up-time 0.4 --measurement-time 1.2 --noplot'
```
