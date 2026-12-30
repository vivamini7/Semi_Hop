#!/usr/bin/env bash
# C3 feedback runs on the E2h 250 questions with the trained 3B filler.
cd "$(dirname "$0")/.."
PY="../.venv-lora/Scripts/python.exe -X utf8 -W ignore"
F="--filler hf:runs/j2_filler_3b/adapter"
$PY scripts/e2g_end_to_end.py $F --feedback t1 --out runs/c3_fb_t1 > runs/c3_fb_t1.log 2>&1; echo "[c3] t1 exit $? $(date)"
RATE=$($PY -c "import json;print(json.load(open('runs/c3_fb_t1/summary.json',encoding='utf8'))['feedback']['slot_rate'])")
echo "[c3] t1 slot rate $RATE"
$PY scripts/e2g_end_to_end.py $F --feedback random --fb_rate $RATE --out runs/c3_fb_random > runs/c3_fb_random.log 2>&1; echo "[c3] random exit $? $(date)"
for A in fill query replan; do
  $PY scripts/e2g_end_to_end.py $F --feedback t1 --fb_actions $A --out runs/c3_fb_t1_$A > runs/c3_fb_t1_$A.log 2>&1; echo "[c3] t1 $A exit $? $(date)"
done
echo "[c3] all done $(date)"
