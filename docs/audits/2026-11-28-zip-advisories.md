# Note: four new `zip` advisories fail the scheduled cargo-deny job

2026-11-28 · commit `6665a5b` (`main`, clean) · Claude Code (Opus 5.5), at the maintainer's request.

A working note, written so the fix can be picked up cold. It covers one failure only, the
`Dependencies (cargo-deny)` job of the scheduled CI run
[45232366297](https://github.com/mi-for-the-rust-of-us/candle-fused-attn/actions/runs/45232366297/job/137895004409)
(2026-11-23, 17:52 UTC). Nothing in the repository was modified except this file; the simulations
below ran in a scratch copy made with `git archive HEAD`.

## Summary

- **What failed.** Only `cargo deny check`, and only its `advisories` section: `bans ok, licenses ok,
  sources ok`. The other three jobs of the same run (Docs, Stable, MSRV 1.88) passed. The previous
  scheduled run (2026-11-16) was green, and no commit landed in between: the advisories are new, not
  the code.
- **Why.** Four RustSec advisories against `zip` 8.6.0, which reaches this crate only through
  candle-core 0.11.0 (`zip = "8.6.0"`, i.e. `^8.6.0`).
- **Exposure.** None of the four is reachable from this crate or from candle (§ 2). This is the same
  situation as RUSTSEC-2026-0367/0368/0369 (`3821772`) and 0429 (`6665a5b`).
- **Fix.** The planned 0.5.0 move to candle-core 0.11.1 clears all eight `zip` advisories, which was
  checked by simulation (§ 4). Until it ships, four more `ignore` entries turn the job green again
  (§ 5).
- **Deadline.** The cron is `0 6 * * 1`, so the next scheduled run is Monday 2026-11-30 and will fail
  the same way until one of the two lands.

## 1. The advisories

Reproduced locally on 2026-11-28 with `cargo deny check` (cargo-deny 0.21.0, fresh advisory
database): exactly these four errors, and nothing else.

| id | `zip` code concerned | fixed in | reachable here? |
|---|---|---|---|
| [RUSTSEC-2026-0545](https://rustsec.org/advisories/RUSTSEC-2026-0545) | WinZip AES (AE-1/AE-2) reader: the HMAC is not checked when the data ends early or is empty | >= 9.0.0 | **No.** The `aes-crypto` feature is not compiled. |
| [RUSTSEC-2026-0546](https://rustsec.org/advisories/RUSTSEC-2026-0546) | `ZipArchive::extract`: chained or absolute symlink targets can write outside the destination | >= 9.0.0 | **No.** `extract` is never called. |
| [RUSTSEC-2026-0547](https://rustsec.org/advisories/RUSTSEC-2026-0547) | Legacy Shrink / Reduce / Implode decoders preallocate the declared size (panic or huge allocation) | >= 9.0.0 | **No.** The `legacy-zip` feature is not compiled. |
| [RUSTSEC-2026-0548](https://rustsec.org/advisories/RUSTSEC-2026-0548) | `ZipStreamReader::visit` / `extract`: uses local-header names without comparing them with the central directory | >= 9.0.5 | **No.** `ZipStreamReader` is never used. |

Dependency path, as cargo-deny prints it: `zip v8.6.0 └── candle-core v0.11.0 └── candle-fused-attn
v0.4.0`.

## 2. Why none of them is reachable

**Features.** candle-core 0.11.0 declares `zip` with `default-features = false` and no feature list.
`deny.toml` sets `[graph] all-features = true`, and in that graph
`cargo tree -e features -i zip --all-features --target all` shows no `zip` feature enabled at all. So
the AES reader (0545) and the legacy decoders (0547) are not even in the build.

**Calls.** Every use of `zip` in candle-core 0.11.0 (`src/npy.rs`, `src/pickle.rs`, `src/error.rs`):

| file | calls |
|---|---|
| `npy.rs:284–424` | `ZipArchive::new`, `by_index`, `by_name` (reading `.npz`); `ZipWriter::new` with `CompressionMethod::Stored` (`:357`, writing `.npz`) |
| `pickle.rs:677–774` | `ZipArchive::new`, `by_name` (reading `.pth`) |
| `error.rs:189` | `Zip(#[from] zip::result::ZipError)` |

There is no `extract` (0546) and no `ZipStreamReader` (0548). This crate itself never touches `zip`
or candle's `.npz` / `.pth` loaders: the only `zip` matches in `src/`, `examples/` and `tests/` are
`Iterator::zip` (`examples/compare.rs:212`, `examples/tutorial.rs:96`).

**Downstream users.** `Cargo.toml` asks for `candle-core = "0.11"`, so a user who resolves fresh on
Rust 1.94 or newer already gets candle-core 0.11.1 and `zip` 9. Below 1.94, a fresh resolve fails
inside candle anyway (the ROADMAP 0.5.0 item). The 8.6.0 pin lives in this repository's
`Cargo.lock`, which is what CI checks.

## 3. Collateral: the four licence warnings

The same log shows `license-exception-not-encountered` for `colored`, `option-ext` and
`webpki-root-certs`, and `license-not-encountered` for `0BSD`. These are **warnings**, not part of the
failure. They are the [2026-10-07 audit's E2](2026-10-07-v0.4.0-audit.md#e2--low--denytoml-carries-another-crates-exceptions)
("`deny.toml` carries another crate's exceptions"), still open: the three exceptions have been there
since the first CI commit (`4b9bc15`), and none of those crates is in the graph, before or after
candle-core 0.11.1 (§ 4 shows them still unmatched there). They can be fixed in the same `deny.toml`
commit as § 5 or § 6, or separately; either way they do not affect the job's result.

## 4. The real fix: candle-core 0.11.1 (verified)

The [ROADMAP 0.5.0 item](../../ROADMAP.md) ("move to candle-core 0.11.1, MSRV 1.88 → 1.94, drop the
four `zip` exceptions") also covers the four new advisories. candle-core 0.11.1 declares
`zip = "9.1.3"` (`default-features = false`), which is above 9.0.5, the highest fix any of the four
needs.

**Simulation** (scratch copy of `6665a5b`, 2026-11-28):

1. `cargo update -p candle-core --precise 0.11.1` gave `candle-core v0.11.0 -> v0.11.1`,
   `zip v8.6.0 -> v9.7.3`, and removed `cudarc v0.17.8`. The resolver is MSRV-aware: it picks 9.7.3
   because 9.9.0 requires Rust 1.89 and `rust-version` is still 1.88. Once `rust-version` is 1.94 it
   will pick the newest 9.x. Either version is past every fix.
2. `cargo deny check` with `deny.toml` unchanged: `advisories ok, bans ok, licenses ok, sources ok`,
   plus four `advisory-not-detected` warnings for the old `zip` ignores (0367/0368/0369/0429).
3. The same check with those four ignores deleted: `advisories ok`, no `advisory-not-detected`
   warnings. Only the § 3 licence warnings remain. RUSTSEC-2024-0436 (`paste`, via `gemm`) is still
   matched, so its ignore stays.

Not re-run in the simulation: the build, clippy, the tests and the bitwise backward check on 0.11.1.
The ROADMAP records them as passing on stable on 2026-11-06 (and 1.88–1.93 as not building). The
README figures still need re-measuring, because 0.11.1 also moves `cudarc` 0.17 → 0.19 under the
launches. *(Wrong: see [Correction, 2026-11-28](#correction-2026-11-28).)*

## 5. Stopgap until 0.5.0: four more ignores

This follows the precedent of `3821772` and `6665a5b`. Append to `[advisories] ignore` in
`deny.toml`, after the 0429 line, and extend the comment block above the `zip` entries from "All
four" to cover all eight. The new four are not all in `extract()`: 0545 is the AES reader, 0547 the
legacy decoders, both behind features that are not compiled, and 0548 is `ZipStreamReader`.

```toml
    { id = "RUSTSEC-2026-0545", reason = "zip AES entries' HMAC unchecked on short data; aes-crypto feature not compiled, transitive via candle-core 0.11.0; the upgrade needs Rust 1.94" },
    { id = "RUSTSEC-2026-0546", reason = "zip extract() chained/absolute symlink escape; never called, transitive via candle-core 0.11.0; the upgrade needs Rust 1.94" },
    { id = "RUSTSEC-2026-0547", reason = "zip legacy Shrink/Reduce/Implode preallocation; legacy-zip feature not compiled, transitive via candle-core 0.11.0; the upgrade needs Rust 1.94" },
    { id = "RUSTSEC-2026-0548", reason = "zip ZipStreamReader trusts local-header names; never used, transitive via candle-core 0.11.0; the upgrade needs Rust 1.94" },
```

In the same commit, update the ROADMAP 0.5.0 item so the reminder stays complete: "drop the
**eight** `zip` exceptions", and list 0545/0546/0547/0548 (published between the 2026-11-16 and
2026-11-23 scheduled runs) beside 0367/0368/0369/0429. A stale ignore only warns
(`advisory-not-detected`), so the ROADMAP is the only thing that will make anyone remove them.

No CHANGELOG entry: nothing user-visible changes, which is how `3821772` and `6665a5b` shipped.

## 6. Checklist

**Stopgap (now, before Monday 2026-11-30):**

- [x] `deny.toml`: the four ignores of § 5, and the comment rewritten for eight advisories.
- [ ] Optionally in the same commit: E2 (remove the `colored`, `option-ext`, `webpki-root-certs`
      exceptions and `0BSD`), then confirm `cargo deny check` prints no warnings at all.
- [x] `ROADMAP.md`: the 0.5.0 item says eight `zip` exceptions and lists all eight ids.
- [x] `cargo deny check` locally: `advisories ok, bans ok, licenses ok, sources ok`.
- [x] Commit on `main` (a `deny.toml` + ROADMAP change, no `.rs`), push, then trigger the CI
      workflow with `workflow_dispatch` (or wait for Monday) and confirm the `deny` job is green.

**The 0.5.0 move (as the ROADMAP item describes, plus):**

- [ ] All **eight** `zip` ignores removed (not four); `cargo deny check` with no
      `advisory-not-detected` warning.
- [ ] Release gauntlet as usual, including the bitwise backward test and the README re-measurement
      the ROADMAP item asks for.

## Commands used

```powershell
cargo deny check                                                   # the failure, reproduced
cargo tree -e features -i zip --all-features --target all          # no zip feature enabled
# scratch copy: git archive HEAD | tar -x -C <dir>, then in <dir>:
cargo update -p candle-core --precise 0.11.1
cargo deny check                                                   # ignores kept: ok + 4 not-detected
cargo deny check                                                   # zip ignores deleted: ok
```

## Correction, 2026-11-28

§ 4 says candle-core 0.11.1 "moves `cudarc` 0.17 → 0.19 under the launches". It does not. In this
repository's `Cargo.lock`, candle-core 0.11.0 already depends on `cudarc` 0.19.10, and candle-core
0.11.1's manifest asks for 0.19.10 too: the `cudarc` our launches go through does not change. The
`cudarc v0.17.8` the simulation saw removed is `ug-cuda`'s, reached through `candle-ug` (candle's
kernel code generator), not the launch path. Re-measuring the README figures at 0.5.0 still stands,
for a different reason: a candle release can move the host-side cost around the launches (the
2026-10-07 audit's P6 measures part of it). The ROADMAP's 0.5.0 item was corrected in the same
commit.
