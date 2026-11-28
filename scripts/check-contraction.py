# SPDX-License-Identifier: MIT OR Apache-2.0
"""The static half of the JIT tripwire: no unrounded f32 multiply may feed an unrounded add or
subtract in the PTX the crate ships.

A PTX `mul.f32` / `add.f32` / `sub.f32` without a rounding modifier (`.rn`, `.rz`, `.rm`, `.rp`)
may be fused into an FMA by the driver's compiler at load, or not, so a result's bits would
follow the installed driver. `scripts/check-fmad.sh` compares `ptxas --fmad=true` with
`--fmad=false`, which sees only the pairs today's ptxas fuses; this scan sees every pair the PTX
leaves open, fused today or not (0.5.0's last one: `expf`'s final multiply by a power of two,
then `psum += p`, which ptxas declined to fuse; pinned with `__fadd_rn` after 0.5.0).

Usage: python3 scripts/check-contraction.py <file.ptx> ...   (check-fmad.sh runs it on the PTX it
builds: sm_80, 86, 89 and 120a, natively and with FATTN_SYNC_LOADS). Exit 1 if any pair is found.

Limits, stated: it follows a multiply's result register straight into an add or subtract (as
operand); a value passed through a `mov` or a `neg` first is not followed. nvcc emits neither
between the two today.
"""

from __future__ import annotations

import re
import sys

ROUNDED = {"rn", "rz", "rm", "rp"}
INSN = re.compile(r"^\s*(?:@!?%\w+\s+)?([a-z][\w.]*)\s+([^;]*);")
ENTRY = re.compile(r"\.(?:entry|func)\s+(?:\([^)]*\)\s*)?(\w+)")


def contractible(op: str, kinds: tuple[str, ...]) -> bool:
    """Whether `op` is an f32 instruction of one of `kinds` the JIT may contract.

    >>> contractible("mul.f32", ("mul",))
    True
    >>> contractible("mul.rn.f32", ("mul",))
    False
    >>> contractible("add.ftz.f32", ("add", "sub"))
    True
    >>> contractible("add.f64", ("add", "sub"))
    False
    >>> contractible("fma.rn.f32", ("mul",))
    False
    """
    parts = op.split(".")
    return parts[0] in kinds and parts[-1] == "f32" and not ROUNDED.intersection(parts)


def pairs(ptx: str) -> list[tuple[str, int, int]]:
    """`(function, mul line, add/sub line)` for each unrounded multiply feeding an unrounded add
    or subtract, line numbers 1-based.

    >>> pairs('''.visible .entry k(
    ... )
    ... {
    ...     mul.f32 %f3, %f1, %f2;
    ...     add.f32 %f4, %f3, %f5;
    ...     mul.rn.f32 %f6, %f1, %f2;
    ...     sub.f32 %f7, %f6, %f5;
    ...     mul.f32 %f8, %f1, %f2;
    ...     add.rn.f32 %f9, %f8, %f5;
    ...     mul.f32 %f10, %f1, %f2;
    ...     mov.f32 %f10, %f5;
    ...     @%p1 sub.f32 %f11, %f5, %f10;
    ... }''')
    [('k', 4, 5)]
    """
    found = []
    function = "?"
    muls: dict[str, int] = {}
    for number, line in enumerate(ptx.splitlines(), start=1):
        entry = ENTRY.search(line)
        if entry:
            function, muls = entry.group(1), {}
            continue
        insn = INSN.match(line)
        if not insn:
            continue
        op = insn.group(1)
        args = [a.strip() for a in insn.group(2).split(",")]
        if contractible(op, ("add", "sub")):
            found.extend((function, muls[a], number) for a in args[1:] if a in muls)
        # A register redefined by anything else no longer holds the product.
        if args and args[0] in muls:
            del muls[args[0]]
        if contractible(op, ("mul",)):
            muls[args[0]] = number
    return found


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__.split("\n\n")[2], file=sys.stderr)
        return 2
    failed = 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            found = pairs(f.read())
        for function, mul, add in found:
            print(f"FAIL  {path}: {function}: unrounded mul (line {mul}) feeds an unrounded "
                  f"add/sub (line {add})")
        if found:
            failed = 1
        else:
            print(f"ok    {path}: no unrounded f32 multiply feeds an add or subtract")
    return failed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
