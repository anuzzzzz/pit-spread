#!/usr/bin/env python3
"""Score a model on held-out tasks.

    python eval_model.py --model Qwen/Qwen3-1.7B --tasks tasks/tasks_test.jsonl --out results/base.json
    python eval_model.py --model Qwen/Qwen3-1.7B --adapter runs/sft --tasks tasks/tasks_test.jsonl --out results/sft.json

Two numbers come out:
    field accuracy   = fields right / fields asked
    all-right rate   = tasks with every field right / tasks
each with its error  = sqrt(p * (1 - p) / n)

By default the model answers with no randomness (same run, same result).
--sample uses the sampling values from the Qwen3 model card instead.
"""
import argparse
import collections
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checker  # noqa: E402
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="folder with trained LoRA weights")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="score only this many tasks (0 = all)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--max-prompt-tokens", type=int, default=6000, help="longer tasks are skipped and counted")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    tok = common.load_tokenizer(a.model)
    model = common.load_model(a.model, a.adapter)
    tasks = common.load_tasks(a.tasks, a.limit, a.seed)
    items = []
    skipped = 0
    for t in tasks:
        text = common.prompt_text(tok, t)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        if n > a.max_prompt_tokens:
            skipped += 1
            continue
        items.append((n, t, text))
    items.sort(key=lambda x: -x[0])                   # longest first: memory problems show at once
    lens = sorted(n for n, _, _ in items)
    print(f"{len(items)} tasks ({skipped} skipped as too long). prompt tokens: "
          f"median {lens[len(lens) // 2]}, max {lens[-1]}", flush=True)

    rows = []
    t0 = time.time()
    for i in range(0, len(items), a.batch):
        chunk = items[i:i + a.batch]
        outs = common.generate(model, tok, [x[2] for x in chunk], a.max_new_tokens, a.sample)
        for (n, t, _), o in zip(chunk, outs):
            s = checker.score(o, t["answer"])
            rows.append(dict(id=t["id"], statement=t["statement"], prompt_tokens=n, output=o, **s))
        done = len(rows)
        if (i // a.batch) % 10 == 0 or done == len(items):
            fr = sum(r["n_right"] for r in rows) / max(sum(r["n_fields"] for r in rows), 1)
            print(f"  {done}/{len(items)} tasks, field accuracy so far {fr:.1%}, "
                  f"{(time.time() - t0) / done:.2f} s per task", flush=True)

    n_tasks = len(rows)
    n_fields = sum(r["n_fields"] for r in rows)
    fa, fa_err = common.rate(sum(r["n_right"] for r in rows), n_fields)
    ar, ar_err = common.rate(sum(r["all_right"] for r in rows), n_tasks)
    by_field = collections.defaultdict(lambda: [0, 0])
    by_stmt = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_stmt[r["statement"]][0] += r["n_right"]
        by_stmt[r["statement"]][1] += r["n_fields"]
        for k, ok in r["per_field"].items():
            by_field[k][0] += ok
            by_field[k][1] += 1
    result = dict(
        model=a.model, adapter=a.adapter, tasks_file=a.tasks, sample=a.sample, seed=a.seed,
        tasks=n_tasks, fields=n_fields, skipped_too_long=skipped,
        field_accuracy=fa, field_accuracy_error=fa_err,
        all_right_rate=ar, all_right_error=ar_err,
        answers_with_json=sum(r["parsed"] for r in rows) / max(n_tasks, 1),
        by_statement={k: v[0] / v[1] for k, v in sorted(by_stmt.items())},
        by_field={k: dict(right=v[0], asked=v[1], accuracy=v[0] / v[1]) for k, v in sorted(by_field.items())},
        seconds=round(time.time() - t0, 1),
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1)
    with open(os.path.splitext(a.out)[0] + ".answers.jsonl", "w") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")

    print(f"\nmodel: {a.model}" + (f" + {a.adapter}" if a.adapter else ""))
    print(f"field accuracy : {fa:6.1%}  +/- {fa_err:.1%}   ({n_fields} fields)")
    print(f"all-right rate : {ar:6.1%}  +/- {ar_err:.1%}   ({n_tasks} tasks)")
    print(f"answers with a JSON object: {result['answers_with_json']:.1%}")
    print("by statement  : " + ", ".join(f"{k} {v:.1%}" for k, v in result["by_statement"].items()))
    worst = sorted(result["by_field"].items(), key=lambda kv: kv[1]["accuracy"])[:6]
    print("weakest fields: " + ", ".join(f"{k} {v['accuracy']:.0%}" for k, v in worst))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
