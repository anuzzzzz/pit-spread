#!/usr/bin/env bash
# Laptop test: runs every script once on 90 real sample tasks with a tiny untrained model.
# No GPU and no download needed. Scores are 0 by design. It only proves the scripts run.
set -e
cd "$(dirname "$0")"
OUT=dryrun_out
PY=$(command -v python || command -v python3)
rm -rf "$OUT"
echo "== 1. checker checks";            $PY test_checker.py sample/tasks_test.jsonl
echo "== 2. build a tiny model";        $PY make_tiny_model.py --tasks sample/tasks_train.jsonl --out $OUT/tiny_model
echo "== 3. score it";                  $PY eval_model.py --model $OUT/tiny_model --tasks sample/tasks_test.jsonl --max-new-tokens 40 --out $OUT/results/base.json
echo "== 4. supervised training";       $PY train_sft.py --model $OUT/tiny_model --tasks sample/tasks_train.jsonl --out $OUT/runs/sft --lr 2e-3 --accum 1
echo "== 5. score the trained weights"; $PY eval_model.py --model $OUT/tiny_model --adapter $OUT/runs/sft --tasks sample/tasks_test.jsonl --max-new-tokens 40 --out $OUT/results/sft.json
echo "== 6. RL training";               $PY train_rl.py --model $OUT/tiny_model --tasks sample/tasks_train.jsonl --out $OUT/runs/rl --steps 4 --prompts-per-step 2 --samples 4 --max-new-tokens 24 --log-every 1
echo "== 7. RL control";                $PY train_rl.py --model $OUT/tiny_model --tasks sample/tasks_train.jsonl --out $OUT/runs/rl_control --control shuffle_within --steps 2 --prompts-per-step 2 --samples 4 --max-new-tokens 24 --log-every 1
echo "== 8. score the RL weights";      $PY eval_model.py --model $OUT/tiny_model --adapter $OUT/runs/rl --tasks sample/tasks_test.jsonl --max-new-tokens 40 --out $OUT/results/rl.json
echo "== 9. compare";                   $PY compare.py $OUT/results/base.json $OUT/results/sft.json
echo "DRY RUN OK"
