#!/bin/bash
# usage: run_perturb.sh PY PYTHONPATH CODE_DIR WEIGHTS_BASE LIST OUT_DIR WORKERS
PY=$1; PP=$2; CODE=$3; WB=$4; LIST=$5; OUT=$6; NW=$7
mkdir -p "$OUT"; cd "$CODE" || exit 1
while read -r e; do
  e=${e//$'\r'/}; [ -z "$e" ] && continue
  [ -s "$OUT/$e.json" ] && continue
  d=${e%%_*}; s=$(echo "$e" | sed -E 's/^(3d|aero)_R[0-9]+_(direct|pn_residual)_s[0-9]$/\2/')
  PYTHONNOUSERSITE=1 PYTHONPATH="$PP" "$PY" eval_perturb.py --domain "$d" --structure "$s" --model-dir "$WB/$e/selected" --out "$OUT/$e.json" --workers "$NW" >> "$OUT/run.log" 2>&1
done < "$LIST"
echo DONE >> "$OUT/run.log"
