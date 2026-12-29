#!/usr/bin/env python3
"""Supervised training: show the model the task and the right answer.

    python train_sft.py --model Qwen/Qwen3-1.7B --tasks tasks/tasks_train.jsonl --out runs/sft

What is trained: small extra weights (LoRA) on top of the frozen model.
Loss: the usual next-token loss, counted only on the answer, not on the task text.

    text  = [task in chat format][answer JSON][end-of-turn]
    loss  = -mean log p(answer token | everything before it)
"""
import argparse
import json
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tasks", type=int, default=2000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4, help="batches per weight update")
    ap.add_argument("--max-prompt-tokens", type=int, default=3000)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = common.load_tokenizer(a.model)
    eot = common.end_of_turn(tok)
    examples = []
    for t in common.load_tasks(a.tasks, a.max_tasks, a.seed):
        p = tok(common.prompt_text(tok, t), add_special_tokens=False)["input_ids"]
        y = tok(json.dumps(t["answer"]) + eot, add_special_tokens=False)["input_ids"]
        if len(p) <= a.max_prompt_tokens:
            examples.append((p, y))
    print(f"{len(examples)} training tasks, end-of-turn text {eot!r}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.to(device).train()

    # batches of similar length waste less memory on padding
    examples.sort(key=lambda e: len(e[0]) + len(e[1]))
    batches = [examples[i:i + a.batch] for i in range(0, len(examples), a.batch)]
    n_batches = int(len(batches) * a.epochs)
    order = []
    while len(order) < n_batches:
        ep = list(range(len(batches)))
        random.shuffle(ep)
        order += ep
    order = order[:n_batches]
    updates = max(n_batches // a.accum, 1)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, max(updates // 20, 1), updates)

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    t0, run_loss, run_n, step = time.time(), 0.0, 0, 0
    for bi, b in enumerate(order, 1):
        batch = batches[b]
        width = max(len(p) + len(y) for p, y in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, (p, y) in enumerate(batch):
            n = len(p) + len(y)
            ids[i, :n] = torch.tensor(p + y)
            labels[i, len(p):n] = torch.tensor(y)        # loss only on the answer
            mask[i, :n] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
        (loss / a.accum).backward()
        run_loss += loss.item()
        run_n += 1
        if bi % a.accum == 0 or bi == len(order):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or bi == len(order):
                rec = dict(update=step, of=updates, loss=round(run_loss / run_n, 4),
                           minutes=round((time.time() - t0) / 60, 1))
                print(rec, flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                run_loss, run_n = 0.0, 0
    model.save_pretrained(a.out)
    json.dump(vars(a), open(os.path.join(a.out, "run_args.json"), "w"), indent=1)
    print(f"saved LoRA weights to {a.out}")


if __name__ == "__main__":
    main()
