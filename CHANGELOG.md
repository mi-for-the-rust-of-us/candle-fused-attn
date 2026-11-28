# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **No multiply-add pair is left to the driver's compiler, not even one it declines to fuse
  today.** 0.5.0 pinned every pair today's `ptxas` fuses; one more stayed open in the forward
  (`expf`'s final multiply by a power of two, then the row sum's `psum += p`: 16 per thread), which
  `ptxas` does not fuse today but a future driver could. It is now an explicitly rounded add
  (`__fadd_rn`). The SASS and `ptxas -v` are identical to 0.5.0's on sm_80, 86, 89 and 120a,
  natively and in the below-8.0 variant, so every output bit is unchanged. New
  `scripts/check-contraction.py` (run by `scripts/check-fmad.sh`) scans the PTX for any unrounded
  f32 multiply feeding an unrounded add or subtract.

### Changed

- `bench/box.sh` and `bench/remote_box.sh` measure against `BASE=v0.5.0` by default.
- `bench/remote_box.sh send` checks the box's network before sending anything: a request to
  crates.io padded to 3 kB, which fails fast where full-size packets are dropped (a path-MTU black
  hole: cargo's TLS handshake then hangs, as on a rented RTX 5090 in devlog FA19). Its header
  names the fallback when vast's ssh proxy refuses the key: the box's direct address.

## [0.5.0] - 2026-11-28

**A dependency release that also closes the 2026-10-07 audit's High findings**, measured on five
cards (RTX 5060 Ti, 3090, 4090, 5090 and an A100): outputs bitwise identical to 0.4.0 on every
one; this crate's kernels unchanged on the consumer cards, the A100's forward −1.3 %; the canvas
training step 0.54 % faster than with 0.4.0, at 0.88× PyTorch's time. Every number and its
report: `RESULTS.md`; the plan and its status: `docs/roadmap-v0.5.0.md`.

### Changed

- **MSRV 1.88 → 1.94, and candle-core 0.11.1** (`candle-core = "0.11.1"`). candle-core 0.11.1
  needs Rust 1.94 on x86_64 without declaring a `rust-version`, so a fresh resolve of 0.4.0 below
  1.94 already failed inside candle: the MSRV now says so. It also takes `zip` 9, which clears the
  eight RustSec advisories against `zip` 8.6.0 (none was reachable from this crate or from candle;
  `deny.toml` no longer ignores them). The `cudarc` under the launches is unchanged (0.19.10).
  candle 0.11.1's own kernels move a whole training call by card, while this crate's do not
  (alternated against 0.4.0, 2026-11-28): −1.5 % on an A100, −1.4 % on an RTX 5090, +1.2 % on a
  4090, +1.7 % on a 5060 Ti, +3.9 % on a 3090 (its elementwise `badd`/`bmul` slower there; reports
  `bench/results/2026-11-28-*-ab-v0.4.0-vs-v0.5.md`, devlog FA19).
- **The A100's forward is compiled for two blocks per SM** (`__launch_bounds__(NT, 2)`, on sm_80
  only): ptxas gives it 128 registers instead of 80, and the forward kernel is 1.3 % faster on an
  A100-SXM4-40GB, outputs bitwise identical (6 alternated rounds, not overlapping;
  `bench/results/2026-11-28-a100-ab-caac4a4-vs-v0.5.md`). Every other target's code is unchanged.

### Fixed

- **The hardware floor is compute capability 8.0, not 7.0.** Turing (7.5: T4, RTX 20xx) allows
  65,536 bytes of shared memory per block, below the forward's 69,632 and the backward's 87,552,
  so it never could run the kernels, though every document said 7.0+. The first call on such a
  GPU now fails with an error naming the bytes needed and allowed, instead of a bare
  `CUDA_ERROR_INVALID_VALUE`. Volta (7.0) still fits, with a CUDA 12 toolkit. Found by the
  2026-10-07 audit (B1).
- **The backward's bits no longer depend on the installed driver.** The crate ships PTX, and the
  driver compiles it at load: an unrounded multiply followed by an add may be fused into one FMA
  by that compiler, or not. The backward had 16 such pairs per thread and tile, which today's
  compiler fuses, so a driver update could change every gradient bit of an unchanged build; the
  forward had one more it was free to fuse later. Each is now written as the form today's
  compiler produces (`fmaf`, `__fsub_rn`; the D kernel is spelled as nvcc already emitted it).
  On an RTX 5060 Ti (2026-11-28): outputs bitwise identical to 0.4.0, natively and in the
  below-8.0 variant (`bench/results/2026-11-28-rtx5060ti-bitwise-p1.md`), and the speed unchanged
  (training call −0.1 %, not separated; `ab.py`, 6 alternated rounds,
  `bench/results/2026-11-28-rtx5060ti-ab-step2-vs-p1.md`); bitwise identical to 0.4.0 too on an
  RTX 3090, 4090, 5090 and an A100 (`bench/results/2026-11-28-*-bitwise-v0.5.md`, the backward
  kernel within ±0.5 % on each). New `scripts/check-fmad.sh` (run by
  `scripts/ci-local.sh`) fails if a pair today's compiler fuses comes back. The determinism scope
  is now stated: bit-identical reruns on one machine (build, driver, card), not across GPU
  architectures. Found by the 2026-10-07 audit (P1).
- **Empty inputs no longer fail.** With batch or sequence 0, `fused_attention_qkv` panicked inside
  `cudarc` on CUDA and `fused_attention` returned `CUDA_ERROR_INVALID_VALUE`; on the CPU both
  returned candle's `empty tensor for reduce` error. Both devices now give an empty output and an
  empty gradient, as candle's own ops do, without launching a kernel (on CUDA, after the usual
  `head_dim` check); and the launchers no longer call `cudarc`'s panicking `slice` anywhere.
  Found by the 2026-10-07 audit (B2).

## [0.4.0] - 2026-10-05

**Measured on five cards** (RTX 5060 Ti, 3090, 4090, 5090 and a first A100), 0.3.0 against 0.4.0
alternated in one session, outputs bit-identical: backward kernel −5.6 to −6.9 % on the consumer
cards, −0.5 % on the A100. Against PyTorch's fp32 SDPA, this crate stays faster on the consumer
cards; **on the A100, SDPA is 1.7× faster** (3xTF32 on tensor cores), and the README says so.
Every number and its report: `RESULTS.md`.

### Changed

- **The backward splits each paired product across the two halves of the block** (devlog FA14):
  in phase 1 half the threads compute S, the other half dP; in phase 2 half accumulate dV, the
  other half dK. Each thread now computes twice the outputs of one product for half the operand
  loads: shared-load instructions −20.9 %, same tiles, shared memory and occupancy. Outputs are
  **bitwise identical** to 0.3.0. Backward kernel against 0.3.0, alternated: RTX 5060 Ti −6.9 %,
  RTX 5090 −5.7 %, RTX 3090 −5.7 %, RTX 4090 −5.6 %, A100 −0.5 % (devlog FA17).
- `bench/box.sh` measures a released version (`BASE`, default `v0.3.0`) against the checkout,
  with `ab.py` at `ROUNDS` rounds (default 6).

### Added

- `bench/remote_box.sh`: runs `box.sh` on a rented machine from yours — the repository travels as
  a git bundle (nothing published), the run is detached, the results come home without the bulky
  bitwise dumps.
- The RTX 3090 and the A100 in `RESULTS.md` and the README, and a Limits line in the crate docs and the tutorial:
  on A100-class cards PyTorch's fp32 SDPA is the faster attention today.

## [0.3.0] - 2026-10-04

**Measured on three cards** (RTX 5060 Ti, 4090, 5090), 0.2.0 against 0.3.0 alternated in one
session, outputs bit-identical: forward kernel −37 to −44 % inside training calls, backward −9 to
−16 %, an attention training call −13 to −16 %; forward and forward + backward faster than PyTorch's
fp32 SDPA in kernel time on all three. Every number and its report: `RESULTS.md`.

### Changed

- **The forward overlaps its loads with its math** (devlog FA7). K and V tiles are copied with
  `cp.async` (compute capability 8.0+) in FlashAttention-2's order: V(n) arrives while QKᵀ is
  computed, K(n+1) while PV is. Outputs are **bitwise identical** to 0.2.0. RTX 5060 Ti, canvas
  shape, alternated with 0.2.0 in one session: forward kernel 1.480 → 0.850 ms (−42.6 %), now
  below PyTorch's fp32 SDPA forward (0.859 against 0.964 ms in one session). Below 8.0 the
  ordinary loads remain.
- **The backward overlaps its loads with its math too** (devlog FA9): the next query tile's Q, dO,
  L and D are copied with `cp.async` while the current one computes (Q and dO double-buffered;
  shared memory 87,552 B per block). Outputs bitwise identical; backward kernel −14.3 % against
  the forward-only change, alternated, RTX 5060 Ti.

### Added

- `bench/bitwise.py` (a bit-for-bit gate between two builds over a fixed set of shapes) and
  `bench/ab.py` (two builds' kernel times, alternated in one session).
- A Machine section in every `bench/compare.py` report: the crate commit, the `nvcc` that built
  the PTX, candle-core's source, OS and driver model, CPU, GPU limits and states.
- Build switch `CANDLE_FUSED_ATTN_SYNC_LOADS`: compiles the pre-8.0 load path on any card, to test it.
- `bench/box.sh`: one card's whole measurement (0.2.0 against the checkout, bit for bit and in
  time, and against PyTorch), as run on the three cards.
- `RESULTS.md`: every published number, per card and date, with its report; `docs/devlog.md`: every
  measurement registered before it ran, its result, and the rejected ideas.

### Documentation

- Limits: CUDA 13 toolkits no longer compile for Volta (compute capability 7.0); on a V100, build
  with CUDA 12. The code still supports it (ordinary loads below 8.0).

## [0.2.0] - 2026-10-03

### Changed

- **The backward is one kernel per key block, and still deterministic.** v0.1 computed dK/dV and
  dQ in two kernels that each recomputed S and dP (7 matmuls per tile). Each key block now computes
  dK, dV and a dQ partial in one pass (5 matmuls), and the key blocks add their dQ partials in
  key-block order under a turn counter per query tile (acquire/release at GPU scope, the ordered
  semaphore of CUTLASS's serial split-K). Every dQ is ((p0 + p1) + p2) + ... whatever the schedule,
  so reruns stay bit-identical; PyTorch's fp32 backward adds the same partials under a spin lock in
  arrival order. Backward kernels at b 64 · h 6 · s 240 · d 64: 4.19 -> 2.93 ms on an RTX 5060 Ti.
  The D kernel also zeroes the turn counters, so the backward is still two launches.
- dQ's error against fp64 dropped from 4.65e-7 to 4.01e-7 (normwise): the scale is now applied
  once, to the full sum.
- **The CUDA path now needs compute capability 7.0 (Volta) or newer** (`ld.acquire` /
  `st.release` at GPU scope). Tested on sm_120: RTX 5060 Ti and RTX 5090.
- MSRV 1.88, the floor candle-core 0.11 sets (`zip` 8.6), and the org's leaf-library MSRV.

### Added

- `bench/compare.py` + `examples/compare.rs`: the crate against PyTorch's fp32 attentions
  (`scaled_dot_product_attention`'s memory-efficient backend and a composed attention), speed AND
  accuracy, one method on both sides: shared seeded inputs, errors against an fp64 reference,
  bitwise-rerun checks, wall time measured identically in both languages over alternating rounds,
  and nsys kernel time per call.
- `docs/tutorial.md` and `examples/tutorial.rs`: the drop-in, checking the op on your own shapes,
  checking determinism, a training step, measuring, and when not to use it. CI runs the example and
  `scripts/check-tutorial.py` fails it if a tutorial code block stops matching the example.
- A runnable crate-level example (a doctest on the CPU path) and `# Shapes` sections on both
  public functions.
- `CONVENTIONS.md` (Grit + Grit-FA): the organisation's conventions, plus rules for CUDA kernels,
  the determinism contract and published claims; `bench/results/`, the reports behind the README's
  numbers. Applied to the code: `#![deny(warnings)]` with the MSRV lint guard, `REFERENCE` /
  `ORDER` / `DETERMINISM` annotations in the kernels, `__launch_bounds__` on every kernel,
  shared-memory sizes derived from `TWIN` tile constants, and the determinism tests comparing
  `to_bits()`.
- CI (CPU path, MSRV 1.88 and stable; rustdoc with private items; cargo-deny) and a Trusted
  Publishing release workflow. Its `verify` job checks that the tag names `Cargo.toml`'s version
  and that `CHANGELOG.md` has its section; a manual run is a dry run by default (the Trusted
  Publishing token exchange, then `cargo publish --dry-run`; no upload, no GitHub Release).
- `scripts/ci-local.sh`: both workflows' commands run locally before pushing, verbatim, on 1.88 and
  stable, plus what GitHub's runners cannot run (clippy and the tests with `--features cuda`, and
  `cargo publish --dry-run`). It refuses to run if a workflow has a command it does not.

## [0.1.0] - 2026-10-02

**Not published** — an internal milestone (commit `c9400e6`), recorded because the organisation's
notes and `bench/results/` call this version "v0.1". 0.2.0 is the first functional release on
crates.io.

### Added

- `fused_attention` (`CustomOp3` over `[batch, heads, seq, 64]` q, k, v with any strides,
  head_dim contiguous) and `fused_attention_qkv` (`CustomOp1` straight from a fused
  `[batch, seq, 3·heads·64]` projection, one interleaved gradient, no head split or merge).
- CUDA: the FlashAttention-2 algorithm in plain fp32 FFMA (online softmax, the `[seq, seq]`
  scores never written, only O and the row log-sum-exp saved), register micro-tiled; a
  deterministic backward in separate dK/dV and dQ kernels. CPU: the composed reference.
- The log-sum-exp saved in the op instance: candle hands `bwd` the op that ran the forward, so
  the forward is not re-run in `bwd`.

## [0.0.1] - 2026-10-03

**A name reservation, with no functionality**, published so that crates.io Trusted Publishing could
be configured before the first functional release (0.2.0), as for candle-mi and hypomnesis.
