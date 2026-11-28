# candle-fused-attn — Roadmap

> *fp32 attention for candle that trains, measured. Status snapshot — updated as plans change.*

Shipped history lives in [`CHANGELOG.md`](CHANGELOG.md). How a release is cut lives in
[`CLAUDE.md`](CLAUDE.md) § *Releasing*; how a claim is backed, in
[`CONVENTIONS.md`](CONVENTIONS.md) § *Grit-FA: Claims and Their Evidence*.

**Who this crate serves.** Its main user is the *planner-inside-a-model* project: masked-diffusion
planners trained from scratch with candle, in fp32, where runs must be reproducible and
comparable across seeds, cards and days. Everything below is ranked by what that work needs.

---

## Current state

**v0.5.0** shipped 2026-11-28. *The backward's bits no longer depend on the driver.* Every
multiply-add pair the driver's JIT could fuse or not is written in the form today's compiler
produces, guarded by `scripts/check-fmad.sh`; candle-core 0.11.1 and MSRV 1.94 (the eight `zip`
advisories cleared); the floor stated as compute capability 8.0 (B1); empty inputs no longer fail
(B2); the A100's forward −1.3 % with a register budget for two blocks per SM (P2). Measured on five
cards: outputs bitwise identical to 0.4.0 on every one; the canvas training step 0.54 % faster, at
0.88× PyTorch's time (candle patched 0.11.1). Plan, done criteria and status:
[`docs/roadmap-v0.5.0.md`](docs/roadmap-v0.5.0.md); measurements: [`docs/devlog.md`](docs/devlog.md)
FA18–FA19; every number: [`RESULTS.md`](RESULTS.md).

**v0.4.0** shipped 2026-10-05. *The backward splits each product pair across the block's two
halves, outputs unchanged bit for bit.* Half the threads compute S, the other half dP; then half
accumulate dV, half dK: −21 % shared loads at the same tiles, shared memory and occupancy.
Measured against 0.3.0, alternated, on five cards: backward kernel −5.6 to −6.9 % on the consumer
cards (RTX 5060 Ti, 3090, 4090, 5090), −0.5 % on an A100 (arithmetic-bound, not shared-memory-bound).
**On the A100, PyTorch's fp32 SDPA is 1.7× faster than this crate** (its 3xTF32 tensor-core path
runs there at 8× the fp32 rate); on the consumer cards this crate stays faster. Two further
bitwise levers were measured and rejected (FA15: skipping the tail tiles' dead work, +14 %;
FA16: letting the dV half skip the dS wait, +1.4 %). [`docs/devlog.md`](docs/devlog.md) FA14–FA17.

**v0.3.0** shipped 2026-10-04. *Loads overlap the math, outputs unchanged bit for bit.* Both
kernels copy their next tiles with asynchronous loads (`cp.async`) while the current tile
computes — FlashAttention-2's load schedule in the forward, double-buffered query tiles in the
backward. Measured on three cards, 0.2.0 against 0.3.0 alternated in one session: forward kernel
−37 to −44 % inside training calls, backward −9 to −16 %, an attention training call −13 to −16 %;
against PyTorch's fp32 SDPA in the same session, forward and forward + backward are faster on the
RTX 5060 Ti, 4090 and 5090 (kernel time). In the canvas training step on an RTX 5090: +1.8 %
throughput, ≈ 0.90× PyTorch. Plan and measurements:
[`docs/roadmap-v0.3.0.md`](docs/roadmap-v0.3.0.md), [`docs/devlog.md`](docs/devlog.md) FA1–FA13;
every number: [`RESULTS.md`](RESULTS.md).

**v0.2.0** shipped 2026-10-03. *The backward in one kernel, still deterministic*: each key block
computes dK, dV and a dQ partial in one pass, the dQ partials added in key-block order.

---

## Right after 0.5.0 (chosen 2026-11-28)

- **File-level lint allowances in `tests/` and `examples/` as `#![expect(...)]`**, so an
  allowance nobody triggers any more fails the build by itself instead of waiting for an audit
  (the 2026-10-07 audit's A4 suggestion; stable since 1.81, inside the MSRV). It changes
  CONVENTIONS § *Test-module lint allowances*, which today asks for `allow` checked by a
  temporary `expect`; first commit after the 0.5.0 tag, so 0.6.0 ships with it. Check every file
  on 1.94 and stable, with and without `--features cuda` (some lints fire on one only).

- **A static contraction check, then the last pair pinned.** `scripts/check-fmad.sh` compares
  `ptxas --fmad=true` with `--fmad=false`, so it sees only the pairs today's ptxas fuses. Add a
  PTX check: no unrounded `mul.f32` whose result feeds an unrounded `add` / `sub`. It will flag
  the one left today (found by the pre-0.5.0 review): `expf`'s final multiply by a power of two,
  then `psum += p` in the forward, harmless (the product is exact unless `p` is subnormal); pin
  it (`__fadd_rn`), check the SASS and the bits are unchanged, and the README can then say "no
  pair left" without qualification.

- **candle 0.11.1's elementwise regression, reported upstream.** In 0.11.0 → 0.11.1, inside our
  training call, `badd` / `bmul` went +19 / +25 % on an RTX 3090, +5 / +14 % on a 4090, +8 / +7 %
  on a 5060 Ti (devlog FA19; `fast_sum` −28 to −38 % everywhere, the 5090 and A100 net faster). A
  minimal reproduction (the two ops alone at our shapes, 0.11.0 against 0.11.1, alternated, nsys
  kernel time), the candle commit that moved them if it can be found, then an issue on
  huggingface/candle. Our D kernel's +10 % after candle 0.11.1's kernels (code unchanged, FA19)
  goes in the same note if the reproduction explains it.

- **The D kernel's control on a 4090 or an A100.** FA19 separated it on the 5060 Ti only (candle
  alone). On the next rental: v0.4.0's kernels built against candle 0.11.1, alternated with 0.5.0,
  so that only our code differs.

- **A network check in `bench/remote_box.sh send`**, before anything is built: a padded request
  to crates.io (a 3 kB header), failing fast on a path-MTU black hole (FA19's first 5090: cargo's
  TLS handshake never completed, two runs lost); and the box's direct address as the documented
  fallback when vast's ssh proxy refuses the key (FA19's 4090).

## Next: candidates (not yet chosen)

- **The A100 (and datacenter cards), in two steps.** First, *why* it is slower: a profile with
  counters (not available on vast.ai's containers), and the occupancy lever — with the
  backward's dO single-buffered (as FlashAttention-2 does) it needs ~77 KB, so cards with 164 KB
  per SM run two blocks, 16 warps, while 100 KB cards keep today's code; bitwise-safe. Only
  query-side tiles may adapt to the card: key-side tiles set the summation order, which must stay
  a function of the shape alone. Second, if the gap remains, an **opt-in 3xTF32 path** for
  sm_80 / sm_90: deterministic, but not bitwise equal to the FFMA path, so gated on accuracy
  against fp64, as SDPA is.
- **Larger tiles at 8 warps per SM** (consumer cards). FA14 cut shared loads by splitting product
  pairs at today's tiles; the remaining route keeps 256 threads with larger tiles, which needs
  swizzled, unpadded shared memory to fit 99 KB per block (FA10). Tail-tile specialisation is
  a few percent at best (FA15: runtime bounds on the hot loops cost +14 %).
- **The L2 question, to settle.** FA13 found the 5090's smaller no-grad forward gain follows L2
  capacity; a profiler-free test (flush L2 between calls) would confirm it.
- **The training step's other costs.** The canvas step gains +1.8 % for −13 % on the attention
  call: the step is partly host-bound — candle and candle-mi territory, not this crate's.

## Later (speculative)

- **head_dim 32 and 128.** The CUDA path takes 64 only; the CPU path takes any. 128 is the
  Llama / Qwen / Mistral head size and doubles the shared memory per tile, so it needs its own
  tiling, and is best designed after v0.4.0's. The tile constants are already named and derived,
  so the kernels can be templated on them.
- **Upstream to candle.** The plan since the start (crate first, upstream second): candle has no
  fused attention that trains, and none in fp32 on CUDA. [kaio-candle](https://github.com/dmriding/kaio/tree/main/kaio-candle) 0.2.0 is the
  prior art to cite.
  A first, smaller report stands apart from our kernels: built with CUDA 13.1 for compute
  capability 7.5, candle-kernels' `compatibility.cuh` redefines `__hmax_nan` / `__hmin_nan`, which
  CUDA 13.1's `cuda_fp16.hpp` now provides, so candle itself does not compile there (devlog FA7).

---

## Deliberately out of scope

- **bf16 / f16.** fp32 is the point of this crate: reproducible, comparable training runs.
  `candle-flash-attn` already covers half precision for inference.
- **Dropout on the attention weights.** The planner models do not use it.
- **Arbitrary additive masks.** Only `causal` is supported. The planners train on fixed-length
  blocks; a key-padding mask becomes a candidate if variable-length batches ever appear.

---

## Principles

- **fp32 and bitwise determinism**, both proven by tests, never assumed.
- **Every speed or accuracy claim has a committed report** naming its card, shape, instrument and
  protocol; comparisons are alternated within one session, never across hours or boxes.
- **C++ first**: the reference a kernel follows is read before the kernel is written, and cited
  in a `// REFERENCE:` comment.
- **Measure before optimising**: a lever is priced by a pilot measurement before it is built.
