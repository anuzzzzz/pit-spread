"""Small helpers shared by the model scripts."""
import json
import math
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# The model card for Qwen3 gives these values for answering without "thinking".
CARD_SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)


def load_tasks(path, limit=0, seed=0):
    tasks = [json.loads(line) for line in open(path)]
    if limit and limit < len(tasks):
        random.Random(seed).shuffle(tasks)
        tasks = tasks[:limit]
    return tasks


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"                  # needed when a batch of prompts is continued
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name, adapter=None, device=None):
    """Load a model. adapter = folder written by train_sft.py or train_rl.py (LoRA weights)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.to(device).eval()


def prompt_text(tok, task):
    """The exact text the model continues from: the task, in the model's chat format,
    with 'thinking' switched off (models without that switch ignore it)."""
    return tok.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def end_of_turn(tok):
    """The text this model's chat format puts after an answer (for Qwen: <|im_end|>)."""
    mark = "ANSWERMARK"
    full = tok.apply_chat_template([{"role": "user", "content": "q"}, {"role": "assistant", "content": mark}],
                                   tokenize=False, add_generation_prompt=False, enable_thinking=False)
    tail = full.split(mark)[-1].strip()
    return tail or tok.eos_token


@torch.no_grad()
def generate(model, tok, texts, max_new_tokens, sample=False):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kw = dict(CARD_SAMPLING) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def rate(k, n):
    """Share and its error:  p = k/n,  error = sqrt(p*(1-p)/n)."""
    p = k / n if n else 0.0
    return p, (math.sqrt(p * (1 - p) / n) if n else 0.0)
