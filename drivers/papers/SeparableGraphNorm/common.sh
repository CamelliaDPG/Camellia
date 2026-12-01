# Shared settings for the SeparableGraphNorm reproducer scripts (sourced, not run).
#   EXE   path to SeparableNormTransport2D (default: next to this script's build directory, or on PATH)
#   OUT   output directory for logs and summaries (default: ./results-<script name>)
#   JOBS  concurrent serial runs (default 4)
set -euo pipefail
EXE=${EXE:-$(command -v SeparableNormTransport2D || true)}
if [ -z "$EXE" ] || [ ! -x "$EXE" ]; then
  echo "set EXE to the SeparableNormTransport2D executable" >&2; exit 1
fi
JOBS=${JOBS:-4}
OUT=${OUT:-$PWD/results-$(basename "$0" .sh)}
mkdir -p "$OUT"

# run TAG ARGS...: one serial run, log in $OUT/TAG.log; skipped if the log is complete; at most $JOBS at a time
run () {
  local tag=$1; shift
  if [ -f "$OUT/$tag.log" ] && grep -q "^done" "$OUT/$tag.log"; then return; fi
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  ( "$EXE" "$@" > "$OUT/$tag.log" 2>&1 && echo done >> "$OUT/$tag.log" ) &
}

# value KEY TAG: the value of key=... in $OUT/TAG.log (last occurrence)
value () { grep -o "$1=[^ ]*" "$OUT/$2.log" | tail -1 | cut -d= -f2; }
