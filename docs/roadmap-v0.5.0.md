# v0.5.0 — candle-core 0.11.1 and the audit's fixes: plan and log

The release's *why* is in [`ROADMAP.md`](../ROADMAP.md) § *Next*. This file holds its plan and
its status; every measurement (P1's and P2's gates, the rental round) is registered in
[`devlog.md`](devlog.md) before it runs, then its result. The work happens on the `v0.5.0`
branch, one commit per step, in a draft pull request whose description links here; it merges
into `main` with a merge commit, and the release is cut from `main` by `CLAUDE.md` § *Releasing*.

## Plan (agreed 2026-11-28)

A dependency release that also closes the
[2026-10-07 audit](audits/2026-10-07-v0.4.0-audit.md)'s two High findings and its quick ones.
The audit was re-checked on 2026-11-28: no code had changed since it, every finding spot-checked
still holds. Every kernel-side step goes through `bench/bitwise.py` against v0.4.0 and an `ab.py`
A/B on the local RTX 5060 Ti before the next step starts.

1. **candle-core 0.11.1, MSRV 1.88 → 1.94, the eight `zip` exceptions dropped.** candle-core
   0.11.1 needs Rust 1.94 on x86_64 (AVX-512/AMX intrinsics, a safe `__cpuid_count`) without
   declaring a `rust-version`, so a fresh resolve of 0.4.0 below 1.94 already fails inside candle;
   it takes `zip` 9, past the eight RustSec advisories against 8.6.0
   ([note](audits/2026-11-28-zip-advisories.md)). `candle-core = "0.11.1"` and
   `rust-version = "1.94"` in `Cargo.toml`; the MSRV in `ci.yml`, `scripts/ci-local.sh`, CLAUDE.md,
   CONVENTIONS.md and the README; `deny.toml` down to the `paste` ignore; CHANGELOG *Changed*.
   The `cudarc` under the launches stays 0.19.10.
   *Done when* `scripts/ci-local.sh` is green on 1.94 and stable, CUDA tests included, and
   `cargo deny check` prints no `advisory-not-detected`.
2. **B1: the hardware floor.** "8.0 or newer; 7.0 (Volta) with a CUDA 12 toolkit; not 7.5
   (Turing: 64 KB of shared memory per block)" wherever the floor is stated: README badge and
   Limits, `src/lib.rs`, the tutorial (twice). Before `set_attribute`, read
   `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` and refuse with an error that names the
   bytes the kernel needs and the bytes the GPU allows.
   *Done when* no document says 7.0+ alone, and a unit test shows the refusal for a 65,536-byte
   limit (the check factored so it runs without a Turing card).
3. **P1: nothing left to the driver's JIT.** The PTX's unrounded `mul` / `add` / `sub` may be
   fused into an FMA by whichever driver loads it: today 16 operations per thread per tile in the
   backward (`fused_attn.cu:309`), and the same pattern, legal to fuse, at `:538` and `:55`. Each
   pinned to what ptxas does today (`fmaf`, `__fmul_rn`), read from the PTX and the SASS rather
   than guessed; a tripwire that compiles the PTX with `ptxas --fmad=true` and `--fmad=false` and
   requires identical SASS for all three kernels; the determinism scope stated in the README and
   the tutorial: bit-identical reruns on one machine (build, driver, card), not across
   architectures (`expf` lowers to `ex2.approx`).
   *Done when* the tripwire passes, `bench/bitwise.py` reads identical against v0.4.0 (native and
   `CANDLE_FUSED_ATTN_SYNC_LOADS`), and an `ab.py` A/B shows no change beyond the rounds' spread.
4. **B2: no panic on empty inputs.** `try_slice` with a prefixed error in place of cudarc's
   panicking `slice` (`src/cuda.rs`, `src/lib.rs`), and one behaviour for batch 0 or sequence 0 on
   both devices.
   *Done when* a test runs empty inputs on CPU and CUDA and both behave the same, without a panic.
5. **Quick fixes.** P8: `bench/box.sh` defaults to `BASE=v0.4.0`. E1: `ci-local.sh` also runs
   `cargo doc` with `--features cuda` and the `bench/*.py` doctests, as CLAUDE.md says it does.
   E2: `deny.toml` loses the `colored`, `option-ext` and `webpki-root-certs` exceptions and `0BSD`.
   A4: `tests/parity.rs` and `examples/bench.rs` lose the four lint allowances they never trigger.
   And `Cargo.toml` drops `homepage`, which stable cargo now warns is redundant with `repository`
   (as done for the organisation's other crates; asked 2026-11-28).
   *Done when* `cargo deny check` prints no warning at all and `ci-local.sh` is green.
6. **P2, last and separable: `__launch_bounds__(NT, 2)` on the forward.** On sm_80 ptxas gives
   the forward 80 registers (114–122 elsewhere), sized for an occupancy the 68 KB block cannot
   reach; the hint states the real one, two blocks per SM, and frees 48 registers. No arithmetic
   changes. Its own commit, registered in the devlog.
   *Done when* the SASS for sm_86, 89 and 120a is compared before and after on the CPU (identical:
   nothing to measure on those cards; different: measured on the 5060 Ti, or the hint restricted to
   sm_80), and the A100 has decided (step 7).
7. **The rental round**, once steps 1–6 are green locally and the round is registered in the
   devlog with its decision rule. On vast.ai, one box at a time, as FA17: `bench/box.sh` with
   `BASE=v0.4.0` on an RTX 5090, 4090, 3090 and an A100-SXM4-40GB; on the A100 also
   `BASE=<the commit before P2>`, to isolate P2; on the 5090 the canvas training step against
   PyTorch (askesis `torch_vs_candle.sh`), which replaces the README's 0.90× line, still 0.3.0's.
   The trainer needs candle-mi to accept 0.5 (it asks `candle-fused-attn = "0.4"`): a `[patch]` in
   the askesis build, checked locally before renting. October's A100 (vast.ai machine 151295) was
   not on offer on 2026-11-28; any A100-SXM4-40GB will do, each comparison staying within one box.
   Budget: about $0.5–1 and 1.5 h.
   *Decision rule*: a card not bitwise identical to v0.4.0 stops the release; P2 stays only if the
   A100's forward gains beyond the rounds' spread, bitwise identical. *Done when* the reports are
   under `bench/results/`, and the README, RESULTS.md and the CHANGELOG cite them.
8. **The release**, from `main` after the merge: `CLAUDE.md` § *Releasing*, rc rehearsal included.
   Before tagging, delete the `v0.5.0` branch, locally and on `origin`: a branch and a tag with the
   same name make `git push origin v0.5.0` ambiguous (found by the pre-rental review). If FA19
   keeps P2, its CHANGELOG bullet (*Changed*, citing the A100 report) is written with step 7's
   results.

**Left for later** (the audit's § 6 and the ROADMAP's candidates): P3–P4 beyond P1's tripwire,
the convention cleanups (A1, A2, A5…), P5–P7 and D1's claim hygiene, the A100 and larger-tile
levers, the L2 question.

---

## Status

| step | what | commit / devlog | state |
|---|---|---|---|
| 0 | this plan | — | done |
| 1 | candle-core 0.11.1, MSRV 1.94, `zip` exceptions dropped | `617a1d2` | done — `ci-local.sh` 19/19 on 1.94 and stable (CUDA tests included); `cargo deny` clean of `zip`; `cudarc` still 0.19.10; on the 5060 Ti candle's own kernels make the training call +1.7 % ([FA18](devlog.md#fa18--nothing-left-to-the-drivers-jit-v050-step-3)), to re-measure in step 7 |
| 2 | B1: the hardware floor | `032cee2` | done — `check_smem` before `set_attribute`, unit-tested at Turing's 65,536 bytes; floor 8.0 in README, crate docs, tutorial; `ci-local.sh` 19/19 |
| 3 | P1: nothing left to the JIT | `e4d67a3`, [FA18](devlog.md#fa18--nothing-left-to-the-drivers-jit-v050-step-3) | done on the 5060 Ti — tripwire green (4 targets × 2 variants, fails on v0.4.0); bitwise identical to v0.4.0 native and below-8.0; training call −0.1 % (not separated); sm_80–89 bits to step 7 |
| 4 | B2: no panic on empty inputs | `29b94fc` | done — empty output and gradient on CPU and CUDA, as candle's ops (chosen over an error: candle's convention, defined, autograd-consistent); `try_slice` everywhere; tests `cpu_` / `cuda_empty_inputs_give_empty_outputs` |
| 5 | quick fixes: P8, E1, E2, A4, `homepage` | `caac4a4` | done — `box.sh` / `remote_box.sh` default `BASE=v0.4.0`; `ci-local.sh` runs rustdoc `--features cuda` and the `bench/*.py` doctests; `cargo deny check` without a single warning; the four allowances dropped (checked with `#![expect]` on 1.94 and stable, with and without `cuda`); `homepage` gone |
| 6 | P2: `__launch_bounds__(NT, 2)` on the forward | `5a7d4cf`, [FA19](devlog.md#fa19--v050-on-four-rented-cards-and-p2-on-the-a100) | code done, **sm_80 only** — (NT, 2) on every target changed the forward on sm_86/89/120a too (122/114 → 128 registers, no occupancy reason), so restricted (`FW_BOUNDS`): sm_86/89/120a modules identical to step 5, sm_80 forward 80 → 128 registers, no spill, FP counts unchanged; kept only if the A100 says so (step 7) |
| 6b | fresh-eyes review before the rental | `e468259`, FA19 amendment | done — 8 findings and 10 nits checked one by one and fixed: FA19 amended (A100 attribution of a failed gate, `bitwise.txt` committed per card, the trainer at `fa050` `67e044b`), the 5060 Ti bitwise verdicts committed, the tripwire's claim narrowed (one harmless pair ptxas declines to fuse), CHANGELOG corrected, `# Errors` completed, `head_dim` checked on the empty CUDA path; no kernel arithmetic changed (PTX byte-identical) |
| 7 | the rental round | `822f587`, `28ec8ba` (the 5060 Ti), [FA19](devlog.md#fa19--v050-on-four-rented-cards-and-p2-on-the-a100) (result) | done, 2026-11-28 — bitwise identical to 0.4.0 on an RTX 5090, 4090, 3090 and an A100 (and v0.4.0 = `caac4a4` there); our kernels within ±0.5 % on the consumer cards; **P2 kept** (A100 forward −1.3 %, rounds not overlapping; its predicted range missed); trainer A/B on the 5090 (askesis `fa050` `3f4cf4a`, candle `patched-0.11.1-r1`) `e468259` 0.54 % faster, 0.88× PyTorch; README, RESULTS, CHANGELOG updated; deviations (overlapping rentals, one overlapped 5090 run rerun, power caps) in FA19 |
| 8 | release 0.5.0 | PR #1 merged as `fc79ee7` (branch `v0.5.0` deleted), bump `7538812`, tags `v0.5.0-rc.1` and `v0.5.0` on it | done, 2026-11-28 — rehearsal green (token retrieved, upload aborted by the dry run, token revoked, publish and Release skipped); crates.io lists 0.5.0, docs.rs built it, the GitHub Release carries the CHANGELOG section; README banner added (🆕 0.5.0, 🚀 0.4.0, 🚀 0.3.0) and its rotation written into CLAUDE.md |
