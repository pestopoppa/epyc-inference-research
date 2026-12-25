#!/usr/bin/env bash
# run_abba.sh - portable, credential-free G1 (Q8_0 SET_ROWS lane kernel) ABBA x4 runner for AMD Instinct.
#
# Builds ONE llama.cpp tree twice (baseline, then + G1 patch; only set-rows.cu differs), builds the
# set_rows_cell harness against each, then runs ABBA x4 per shape in separate processes with a thermal
# pre-gate and rocm-smi telemetry, and checks the Q8_0 output bytes are bit-identical (SHA-256).
#
# usage: ./run_abba.sh --src <llama.cpp checkout at PINS.llama_cpp_commit> [--work DIR] [--arch gfx90a]
#                      [--hip-device 0] [--smi-device 0] [--cpus 0-3] [--jobs 6] [--hbm-gate 62]
#                      [--patch g1.diff] [--harness set_rows_cell.cpp] [--allow-version-confounded]
# Inputs: PINS.json; default patch g1_set_rows_compat_dd099a6bf.diff (ROCm 6.2 pin) - use
#         g1_set_rows_upstream_head.diff with a HEAD checkout on ROCm >= 6.3; harness tools/set_rows_cell.cpp.
# No network access, tokens, or host-specific paths are used. Outputs go to --work (default ./abba_work).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=""; WORK="$PWD/abba_work"; ARCH="gfx90a"; HIPDEV=0; SMIDEV=0; CPUS=""; JOBS=6; GATE=62
ALLOW_CONFOUNDED=0
PATCH="$HERE/g1_set_rows_compat_dd099a6bf.diff"; HARNESS="$HERE/tools/set_rows_cell.cpp"
SHAPES=("128 2 1" "128 8 1" "128 8 8" "128 4 64" "128 8 64" "128 4 384" "128 4 512" "128 8 256" "128 8 512" "256 4 512")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src) SRC=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --arch) ARCH=$2; shift 2;;
    --hip-device) HIPDEV=$2; shift 2;;
    --smi-device) SMIDEV=$2; shift 2;;
    --cpus) CPUS=$2; shift 2;;
    --jobs) JOBS=$2; shift 2;;
    --patch) PATCH=$2; shift 2;;
    --harness) HARNESS=$2; shift 2;;
    --hbm-gate) GATE=$2; shift 2;;
    --allow-version-confounded) ALLOW_CONFOUNDED=1; shift;;
    -h|--help) sed -n 2,14p "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done
[[ -n "$SRC" && -d "$SRC/ggml" ]] || { echo "--src must point at a llama.cpp checkout" >&2; exit 2; }
PIN=() ; [[ -n "$CPUS" ]] && PIN=(taskset -c "$CPUS")
mkdir -p "$WORK"; LOG="$WORK/abba.jsonl"; : > "$LOG"

pin() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$HERE/PINS.json" "$1"; }

# ---- 1. compiler / ROCm pin verification -------------------------------------------------------
CONFOUNDED=()
have_rocm=$(cat /opt/rocm/.info/version 2>/dev/null || echo missing)
have_hip=$(hipcc --version 2>/dev/null | sed -n 's/^HIP version: //p')
have_arch=$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]+' | sort -u | tr '\n' ' ')
have_commit=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo unknown)
[[ "$have_rocm"   == "$(pin rocm)" ]]            || CONFOUNDED+=("rocm=$have_rocm")
[[ "$have_hip"    == "$(pin hip)" ]]             || CONFOUNDED+=("hip=$have_hip")
[[ "$have_commit" == "$(pin llama_cpp_commit)" ]] || CONFOUNDED+=("llama_cpp=$have_commit")
[[ " $have_arch " == *" $ARCH "* ]]              || { echo "arch $ARCH not present (found: $have_arch)" >&2; exit 3; }
if [[ ${#CONFOUNDED[@]} -gt 0 ]]; then
  if [[ $ALLOW_CONFOUNDED -eq 1 ]]; then
    echo "WARNING: version-confounded run: ${CONFOUNDED[*]}" >&2
  else
    echo "pin mismatch: ${CONFOUNDED[*]} (re-run with --allow-version-confounded to label and continue)" >&2
    exit 4
  fi
fi
printf '{"kind":"pins","rocm":"%s","hip":"%s","arch":"%s","llama_cpp":"%s","version_confounded":%s}\n' \
  "$have_rocm" "$have_hip" "$ARCH" "$have_commit" "$([[ ${#CONFOUNDED[@]} -gt 0 ]] && echo true || echo false)" >> "$LOG"

# ---- 2. build baseline and G1 from the same tree (only set-rows.cu differs) --------------------
BLD="$WORK/build"
build_variant() {  # $1 = name
  "${PIN[@]}" cmake -S "$SRC" -B "$BLD" -DGGML_HIP=ON -DAMDGPU_TARGETS="$ARCH" -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=ON > "$WORK/cmake_$1.log" 2>&1
  local t0; t0=$(date +%s)
  "${PIN[@]}" cmake --build "$BLD" --target test-backend-ops -j "$JOBS" > "$WORK/build_$1.log" 2>&1
  echo "{\"kind\":\"build\",\"variant\":\"$1\",\"wall_s\":$(( $(date +%s) - t0 ))}" >> "$LOG"
  mkdir -p "$WORK/$1"; cp -a "$BLD/bin/." "$WORK/$1/"
  "${PIN[@]}" g++ -O2 -std=c++17 "$HARNESS" -I"$SRC/ggml/include" -L"$WORK/$1" \
      -lggml -lggml-base -Wl,-rpath,'$ORIGIN' -o "$WORK/$1/set_rows_cell"
}
git -C "$SRC" diff --quiet -- ggml/src/ggml-cuda/set-rows.cu || { echo "set-rows.cu not pristine" >&2; exit 5; }
build_variant base
git -C "$SRC" apply "$PATCH"
trap 'git -C "$SRC" apply -R "$PATCH" 2>/dev/null || true' EXIT
build_variant g1

# ---- 3. G0: upstream op test for both variants --------------------------------------------------
for v in base g1; do
  HIP_VISIBLE_DEVICES=$HIPDEV "${PIN[@]}" "$WORK/$v/test-backend-ops" test -o SET_ROWS > "$WORK/g0_$v.log" 2>&1 \
    && r=pass || r=fail
  echo "{\"kind\":\"g0\",\"variant\":\"$v\",\"result\":\"$r\",\"summary\":\"$(grep -E 'tests passed' "$WORK/g0_$v.log" | tail -1)\"}" >> "$LOG"
done

# ---- 4. ABBA x4 with thermal pre-gate + telemetry -----------------------------------------------
telem() {  # -> "hbm_max sclk mclk power vram_used"
  rocm-smi -d "$SMIDEV" --showtemp --showpower --showclocks --showmeminfo vram --json 2>/dev/null | python3 -c '
import json,sys
c=next(iter(json.load(sys.stdin).values()))
h=max(float(v) for k,v in c.items() if "Sensor HBM" in k)
f=lambda s: float(str(s).strip("()").replace("Mhz",""))
p=next(float(v) for k,v in c.items() if "Power" in k)
print(h, f(c["sclk clock speed:"]), f(c["mclk clock speed:"]), p, int(c["VRAM Total Used Memory (B)"]))'
}
gate() { while :; do read -r h _ < <(telem); python3 -c "import sys;sys.exit(0 if float('$h')<=float('$GATE') else 1)" && return; sleep 5; done; }

for seq in 1 2 3 4; do
  for shp in "${SHAPES[@]}"; do
    pos=0
    for arm in A B B A; do
      v=$([[ $arm == A ]] && echo base || echo g1)
      gate; read -r h0 s0 m0 p0 vr0 < <(telem)
      t0=$(date +%s.%N)
      res=$(HIP_VISIBLE_DEVICES=$HIPDEV "${PIN[@]}" "$WORK/$v/set_rows_cell" $shp 200 "$WORK/dst.bin" | tail -1)
      t1=$(date +%s.%N)
      read -r h1 s1 m1 p1 vr1 < <(telem)
      sha=$(sha256sum "$WORK/dst.bin" | cut -d' ' -f1); rm -f "$WORK/dst.bin"
      printf '{"kind":"cell","seq":%d,"pos":%d,"arm":"%s","shape":"%s","wall_s":%s,"sha256":"%s","pre":[%s,%s,%s,%s,%s],"post":[%s,%s,%s,%s,%s],"result":%s}\n' \
        "$seq" "$pos" "$arm" "$shp" "$(python3 -c "print($t1-$t0)")" "$sha" \
        "$h0" "$s0" "$m0" "$p0" "$vr0" "$h1" "$s1" "$m1" "$p1" "$vr1" "$res" >> "$LOG"
      pos=$((pos+1))
    done
  done
done

# ---- 5. bit-exact check: every shape must have exactly one output hash across all 16 runs ------------
python3 - "$LOG" <<'PY'
import json,sys,collections
cells=[json.loads(l) for l in open(sys.argv[1]) if '"kind":"cell"' in l]
h=collections.defaultdict(set); t=collections.defaultdict(lambda: {"A":[], "B":[]})
for c in cells:
    h[c["shape"]].add(c["sha256"]); t[c["shape"]][c["arm"]].append(c["result"]["median_us"])
bad=[s for s,v in h.items() if len(v)!=1]
for s,v in t.items():
    a=sum(v["A"])/len(v["A"]); b=sum(v["B"])/len(v["B"])
    print(f"{s:>12}  base {a:8.2f} us  g1 {b:8.2f} us  {100*(b-a)/a:+6.2f}%  bit_exact={len(h[s])==1}")
print("BIT-EXACT: PASS" if not bad else f"BIT-EXACT: FAIL {bad}")
sys.exit(1 if bad else 0)
PY
