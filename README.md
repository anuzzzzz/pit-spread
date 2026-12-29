# PIT-Spread

I trained a small open model (Qwen3-1.7B) to read the financial statements in SEC annual reports and fill in a data sheet. First with supervised training, then with RL (GRPO), where the model only sees a score and never the right answer.

"PIT" is point in time: every answer comes from the same filing, never from a later one.

## Results

600 test statements from 2026 filings, all from companies that are not in the training set.

| Run | Right answers shown | Items right | Statements fully right |
|---|---|---|---|
| Untrained | 0 | 15.6% | 10.8% |
| **Supervised, 2,000 examples** | 2,000 | **98.4%** | **90.3%** |
| Short supervised run ("the start") | 192 | 84.8% | 60.7% |
| **The start + RL** | 192 | **95.8%** | **82.3%** |
| The start + RL, second seed | 192 | 94.9% | 81.8% |
| The start + RL, half the learning rate | 192 | 89.7% | 73.2% |
| Same 192 examples, trained longer, no RL (48 updates) | 192 | 94.8% | 80.8% |
| Same 192 examples, trained longer, no RL (162 updates) | 192 | 96.4% | 85.2% |
| Control: rewards mixed between answers to the same task | 192 | 84.5% | 59.0% |
| Control: rewards mixed across tasks | 192 | 2.5% | 0.0% |

What I take from it:

- **RL learned from scores alone.** It took the start from 60.7% to 82.3%, and a second seed gave 81.8%. With the rewards mixed up inside each task it stayed flat at 59.0%.
- **It did not beat more supervised training.** Training longer on the same 192 examples got 85.2%. The gap to RL is inside the error, so I count it as level.
- **RL from the untrained model learned nothing.** For 90% to 100% of tasks, all 8 sampled answers got the same score, so there was nothing to learn from. The average score of the starting model doesn't tell you whether RL can work. What matters is whether its answers to one task get different scores.
- **Most of what RL fixed was one mistake.** The start had learned to multiply by 1,000 and did it even when the statement was already in dollars. Those errors (right number, times 1,000 or 1,000,000) fell from 401 to 42.

## The task

The model gets one balance sheet, income statement or cash flow statement and 3 to 12 items to fill in as JSON.

```
what the model sees                             the answer key (hidden)
(In thousands of US dollars)
| Total revenues                 | 1,022,422 |  revenue           1022422000
| Operating (losses) earnings    |   (5,747) |  operating_income    -5747000
| Interest expense               |     (444) |  interest_expense      444000
| Income tax benefit (provision) |     6,530 |  income_tax          -6530000
| Net earnings                   |       995 |  net_income            995000
```

Copying the printed numbers gets none of these right. The model has to find the line, pick this year's column, and fix the unit and the sign.

## Can the model cheat?

| Way to score without doing the task | What stops it |
|---|---|
| see the answer key | the model only gets the task text; the key goes to `reward.py` alone |
| trick the checker with lists, two guesses or a near miss | one JSON object, one number per item, every digit has to match |
| remember the company | no company is in both training and test, and the test filings came out after the model did |

`python test_checker.py sample/tasks_test.jsonl` runs five checks on the checker.

## Run it

Try the whole pipeline on a laptop first. It uses 90 real sample tasks and a tiny untrained model, takes about a minute, and needs no GPU or download:

```
pip install -r requirements.txt
bash dryrun.sh
```

The real runs, on one GPU:

```
# data: training filings from 2025 Q1, test filings from 2026 Q1
python get_data.py --quarters 2025q1 2026q1 --contact "Your Name you@example.com"
python build_tasks.py --train-src data/2025q1.zip --test-src data/2026q1.zip --max-test 600 --out tasks

M="--model Qwen/Qwen3-1.7B"; TRAIN="$M --tasks tasks/tasks_train.jsonl"; TEST="$M --tasks tasks/tasks_test.jsonl"

python eval_model.py $TEST --out results/base.json                                       # untrained

python train_sft.py $TRAIN --out runs/sft                                                # supervised, 2,000 examples
python eval_model.py $TEST --adapter runs/sft --out results/sft.json

python train_sft.py $TRAIN --max-tasks 192 --out runs/sft_weak                           # the start
python eval_model.py $TEST --adapter runs/sft_weak --out results/weak.json

python train_rl.py $TRAIN --init-adapter runs/sft_weak --out runs/rl_weak                # RL from the start
python eval_model.py $TEST --adapter runs/rl_weak/update_150 --out results/rl_weak.json

python train_rl.py $TRAIN --init-adapter runs/sft_weak --control shuffle_within --out runs/rl_control
python eval_model.py $TEST --adapter runs/rl_control/update_150 --out results/rl_control.json

python compare.py results/weak.json results/rl_weak.json                                 # change, with its error
```

I used one H100 80GB. RL peaked at about 19 GB of memory and 150 updates took 45 to 55 minutes. For the longer supervised runs on the same 192 examples, add `--epochs 4` (48 updates) or `--epochs 13.5` (162 updates).

## Files

| File | What it does |
|---|---|
| `get_data.py` | downloads the SEC quarter files |
| `build_tasks.py` | turns filings into tasks and hidden keys, split by company |
| `fields.py` | the 30 items and the SEC tags that define each key |
| `checker.py` | scores one answer: items right / items asked |
| `reward.py` | the RL reward and the two shuffled controls |
| `train_sft.py` | supervised training (LoRA) |
| `train_rl.py` | RL training (GRPO with TRL, LoRA) |
| `eval_model.py`, `compare.py` | score a model; compare two runs with an error bar |
| `test_checker.py`, `dryrun.sh`, `make_tiny_model.py`, `show_task.py` | checks and the laptop test |
| `results/` | logs from the GPU runs: picking the start, RL, scoring and the first control |

## Limits

- The task is easy to learn once you have labels. This shows the method works end to end. It isn't a hard benchmark.
- RL was unstable. The first run was planned for 300 updates and crashed on a numerical error near update 192, so all RL results use 150 updates.
- The GPU runs used a slightly later copy of the scripts, with a stop when all answers score the same, a `--stop-at` option and skipping of broken updates (you'll see them in the logs). `shuffle_within` in this repo is a rewrite of the control I ran.
- The statement text is rebuilt from the SEC's Financial Statement Data Sets, so section headings and lines split by segment are missing.
- The key is what each company tagged itself, and a small share of tags carry the wrong sign.
- Banks, insurers and other financial companies are left out.
