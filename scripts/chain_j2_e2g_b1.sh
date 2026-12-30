#!/usr/bin/env bash
# Runs after J1 (data/fill_train/summary.json appears): J2 training -> E2g reruns (4 fillers) -> IRCoT-14B.
# Each step logs to runs/<name>.log; a failed step does not stop the later ones.
cd "$(dirname "$0")/.."
PY="../.venv-lora/Scripts/python.exe -X utf8 -W ignore"
while [ ! -f data/fill_train/summary.json ]; do sleep 60; done
echo "[chain] J1 done $(date)"
$PY scripts/j2_train_filler.py > runs/j2_filler_3b.log 2>&1; echo "[chain] J2 exit $? $(date)"
$PY scripts/e2g_end_to_end.py --filler hf:runs/j2_filler_3b/adapter --out runs/e2g_filler_3b_trained > runs/e2g_filler_3b_trained.log 2>&1; echo "[chain] e2g 3b trained exit $? $(date)"
$PY scripts/e2g_end_to_end.py --filler hf:base --out runs/e2g_filler_3b_base > runs/e2g_filler_3b_base.log 2>&1; echo "[chain] e2g 3b base exit $? $(date)"
$PY scripts/e2g_end_to_end.py --filler qwen2.5:7b-instruct --out runs/e2g_filler_7b > runs/e2g_filler_7b.log 2>&1; echo "[chain] e2g 7b exit $? $(date)"
$PY scripts/e2g_end_to_end.py --filler qwen2.5:14b-instruct --out runs/e2g_filler_14b > runs/e2g_filler_14b.log 2>&1; echo "[chain] e2g 14b exit $? $(date)"
$PY scripts/b1_ircot.py > runs/b1_ircot_14b.log 2>&1; echo "[chain] ircot 14b exit $? $(date)"
echo "[chain] all done $(date)"
