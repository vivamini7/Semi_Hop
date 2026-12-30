#!/usr/bin/env bash
# After the first chain (IRCoT-14B) ends: J2 training with resume-on-crash (up to 6 attempts), then E2g with the trained 3B filler.
cd "$(dirname "$0")/.."
PY="../.venv-lora/Scripts/python.exe -X utf8 -W ignore"
while ! grep -q "all done" runs/chain.log; do sleep 60; done
for a in 1 2 3 4 5 6; do
  $PY scripts/j2_train_filler.py >> runs/j2_filler_3b.log 2>&1; rc=$?
  echo "[chain2] J2 attempt $a exit $rc $(date)"
  [ $rc -eq 0 ] && break
done
$PY scripts/e2g_end_to_end.py --filler hf:runs/j2_filler_3b/adapter --out runs/e2g_filler_3b_trained > runs/e2g_filler_3b_trained.log 2>&1
echo "[chain2] e2g 3b trained exit $? $(date)"
