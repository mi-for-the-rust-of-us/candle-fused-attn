#!/usr/bin/env bash
# The JIT tripwire (audit 2026-10-07, P1): the crate ships PTX, and the driver compiles it at load.
# A PTX mul / add / sub without a rounding modifier may be fused into an FMA by that compiler, or
# not, so a result's bits would follow the installed driver. Every pair today's ptxas fuses is
# pinned in the source (fmaf, __fsub_rn, __fadd_rn); this script checks that none comes back: for
# each target, the SASS of `ptxas --fmad=true` and `--fmad=false` must be identical, kernel for
# kernel. That sees only the pairs today's ptxas fuses, so each PTX also goes through
# scripts/check-contraction.py, which finds any unrounded f32 multiply feeding an unrounded add or
# subtract, fused today or not (none since the forward's `psum += p` was pinned, after 0.5.0).
#
# Usage: scripts/check-fmad.sh   (needs nvcc, ptxas, cuobjdump and Python 3 on PATH; no GPU; ~1 min)
#
# The PTX is built with build.rs's flags (cudaforge's: -gencode compute_<cc>, --ptx,
# --default-stream per-thread, -std=c++17 -O3), natively and with FATTN_SYNC_LOADS (the code built
# for cards below 8.0), for sm_80, 86, 89 and 120a: the A100, the RTX 3090, 4090 and 50xx.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for tool in nvcc ptxas cuobjdump; do
  "$tool" --version > /dev/null 2>&1 || { echo "check-fmad: $tool not found" >&2; exit 2; }
done
# A Python that RUNS, found by running it: on Windows `python3` may be the Microsoft Store stub,
# which exists on PATH and executes nothing.
py=""
for p in python3 python py; do
  if "$p" -c 'import sys; sys.exit(sys.version_info < (3, 8))' > /dev/null 2>&1; then py="$p"; break; fi
done
[ -n "$py" ] || { echo "check-fmad: no working Python 3 found" >&2; exit 2; }
work=target/check-fmad
rm -rf "$work" && mkdir -p "$work"

# The SASS of one cubin, without the `/*0000*/` addresses; the encodings stay (a stricter check).
sass() { cuobjdump -sass "$1" | sed -E 's@/\*[0-9a-f]*\*/@@g; s/[[:space:]]+/ /g'; }

failed=0
for variant in native sync; do
  defines=""
  [ "$variant" = sync ] && defines="-DFATTN_SYNC_LOADS"
  for cc in 80 86 89 120a; do
    base="$work/$variant-$cc"
    # shellcheck disable=SC2086  # $defines is empty or one flag
    nvcc -gencode "arch=compute_$cc,code=sm_$cc" --ptx --default-stream per-thread \
      -std=c++17 -O3 $defines -o "$base.ptx" kernels/fused_attn.cu > "$base.nvcc.log" 2>&1 \
      || { cat "$base.nvcc.log" >&2; exit 2; }
    "$py" scripts/check-contraction.py "$base.ptx" || failed=1
    for fmad in true false; do
      ptxas -arch="sm_$cc" -O3 --fmad="$fmad" -o "$base.$fmad.cubin" "$base.ptx"
      sass "$base.$fmad.cubin" > "$base.$fmad.sass"
    done
    if cmp -s "$base.true.sass" "$base.false.sass"; then
      echo "ok    sm_$cc ($variant): the SASS does not depend on --fmad"
    else
      echo "FAIL  sm_$cc ($variant): --fmad=true and --fmad=false give different SASS" \
        "(diff $base.true.sass $base.false.sass)"
      failed=1
    fi
  done
done
if [ "$failed" -ne 0 ]; then
  echo "check-fmad: a mul/add pair is left to the driver's JIT; pin it (fmaf, __fmul_rn, __fsub_rn, __fadd_rn)"
  exit 1
fi
echo "check-fmad: no contraction left to the JIT"
