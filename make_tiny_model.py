#!/usr/bin/env python3
"""Build a tiny untrained model, only to test that the scripts run on a laptop (no GPU, no download).

    python make_tiny_model.py --tasks tasks/tasks_train.jsonl --out tiny_model

It has the Qwen3 layout with random weights, so its answers are garbage and its score is 0.
It proves the plumbing, nothing else.
"""
import argparse
import json

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

CHAT = (
    "{%- for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}"
    "{%- endif %}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", default="tiny_model")
    a = ap.parse_args()
    texts = []
    for i, line in enumerate(open(a.tasks)):
        t = json.loads(line)
        texts += [t["prompt"], json.dumps(t["answer"])]
        if i >= 300:
            break
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=3000, special_tokens=special,
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = CHAT
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None)
    model = Qwen3ForCausalLM(cfg)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"saved {a.out}: {sum(p.numel() for p in model.parameters()):,} weights, vocabulary {len(tok)}")


if __name__ == "__main__":
    main()
