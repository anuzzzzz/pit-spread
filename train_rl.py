#!/usr/bin/env python3
"""RL training (GRPO). The model never sees the right answer, only the checker's score.

    python train_rl.py --model Qwen/Qwen3-1.7B --tasks tasks/tasks_train.jsonl --out runs/rl

One weight update:
    take P tasks                              (--prompts-per-step, default 4)
    the model writes S answers to each task   (--samples, default 8)
    reward_i = checker score of answer i      (fields right / fields asked)
    adv_i    = (reward_i - mean of its task's S rewards) / their spread
    push up the probability of answers with adv_i > 0, push down the others

Control run (must NOT improve; if it does, the gain is not from the reward):
    python train_rl.py ... --control shuffle_within --out runs/rl_control
    -> each answer is given the reward of another answer to the same task, picked at random
    (--control shuffle mixes rewards across the tasks of a batch, a much rougher control)

Uses the GRPO trainer from the TRL library (version pinned in requirements.txt).

Files written to --out
    train_log.jsonl        reward after every few updates, with minutes since the start
    rewarded_answers.jsonl a few answers per update with the reward each earned: read it
    update_50/, update_100/, ...   LoRA weights saved during the run (--save-every),
                           so a job that is killed does not lose everything.
                           Score one:    eval_model.py --adapter runs/rl/update_100 ...
                           Continue one: train_rl.py --init-adapter runs/rl/update_100 ...
"""
import argparse
import json
import os
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, PrinterCallback, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import reward  # noqa: E402

KEEP = ("reward", "reward_std", "frac_reward_zero_std", "completions/mean_length",
        "completions/clipped_ratio", "loss", "learning_rate")


class LogToFile(TrainerCallback):
    def __init__(self, path):
        self.h = open(path, "w")
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        rec = {k: round(v, 5) if isinstance(v, float) else v for k, v in (logs or {}).items() if k in KEEP}
        if "reward" not in rec:
            return
        rec = dict(update=state.global_step, minutes=round((time.time() - self.t0) / 60, 1), **rec)
        self.h.write(json.dumps(rec) + "\n")
        self.h.flush()
        print(rec, flush=True)


class SaveWeights(TrainerCallback):
    """Save the LoRA weights every few updates, the same way the end of the run saves them."""

    def __init__(self, out, every):
        self.out, self.every, self.trainer = out, every, None

    def on_step_end(self, args, state, control, **kwargs):
        n = state.global_step
        if self.every and self.trainer is not None and n % self.every == 0 and n < state.max_steps:
            path = os.path.join(self.out, f"update_{n}")
            self.trainer.model.save_pretrained(path)
            print(f"saved LoRA weights to {path}", flush=True)


def build_trainer(a, tok, rows, reward_fn):
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if cuda else torch.float32)
    peft_config = None
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        peft_config = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0,
                                 target_modules="all-linear", task_type="CAUSAL_LM")
    os.makedirs(a.out, exist_ok=True)
    cfg = GRPOConfig(
        output_dir=a.out,
        max_steps=a.steps,
        learning_rate=a.lr,
        per_device_train_batch_size=a.samples,          # one task's answers per batch
        gradient_accumulation_steps=a.prompts_per_step,  # P tasks per weight update
        num_generations=a.samples,
        max_completion_length=a.max_new_tokens,
        temperature=a.temperature,
        chat_template_kwargs={"enable_thinking": False},
        logging_steps=a.log_every,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        bf16=cuda,
        use_cpu=not cuda,
        seed=a.seed,
    )
    saver = SaveWeights(a.out, a.save_every)
    trainer = GRPOTrainer(model=model, reward_funcs=reward_fn, args=cfg,
                          train_dataset=Dataset.from_list(rows), processing_class=tok,
                          peft_config=peft_config,
                          callbacks=[LogToFile(os.path.join(a.out, "train_log.jsonl")), saver])
    saver.trainer = trainer
    trainer.remove_callback(PrinterCallback)        # LogToFile prints one short line instead
    return trainer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", default=None, help="start from LoRA weights of an earlier run")
    ap.add_argument("--control", choices=["none", "shuffle", "shuffle_within"], default="none")
    ap.add_argument("--max-tasks", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=300, help="number of weight updates")
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--samples", type=int, default=8, help="answers per task")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--max-prompt-tokens", type=int, default=2500)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=50, help="save LoRA weights every N updates (0 = only at the end)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tok = common.load_tokenizer(a.model)
    rows = []
    for t in common.load_tasks(a.tasks, a.max_tasks, a.seed):
        ids = tok(common.prompt_text(tok, t), add_special_tokens=False)["input_ids"]
        if len(ids) <= a.max_prompt_tokens:
            rows.append(dict(prompt=[{"role": "user", "content": t["prompt"]}],
                             answer_json=json.dumps(t["answer"])))
    print(f"{len(rows)} training tasks", flush=True)

    # the trainer must build the same prompt as eval_model.py and train_sft.py
    mine = tok(common.prompt_text(tok, dict(prompt=rows[0]["prompt"][0]["content"])), add_special_tokens=False)["input_ids"]
    theirs = tok.apply_chat_template(rows[0]["prompt"], add_generation_prompt=True, tokenize=True,
                                     return_dict=True, enable_thinking=False)["input_ids"]
    if list(mine) != list(theirs):
        print("WARNING: the trainer's prompt differs from the prompt used in eval_model.py", flush=True)

    os.makedirs(a.out, exist_ok=True)
    reward_fn = reward.make_reward(a.control, a.seed, os.path.join(a.out, "rewarded_answers.jsonl"))
    trainer = build_trainer(a, tok, rows, reward_fn)
    trainer.train()
    trainer.model.save_pretrained(a.out)
    if reward_fn.stats["checker_errors"]:
        print(f"{reward_fn.stats['checker_errors']} answers made the checker fail and got reward 0", flush=True)
    json.dump(vars(a), open(os.path.join(a.out, "run_args.json"), "w"), indent=1)
    print(f"saved LoRA weights to {a.out}")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
