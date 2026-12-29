"""The RL reward: the checker's score of each answer.

Kept apart from train_rl.py so it needs no GPU and no torch.

    reward_i = checker score of answer i  = fields right / fields asked

Two safety features:
  - an answer that makes the checker fail gets reward 0 and is counted,
    so one odd answer cannot stop a run that has been going for hours
  - a few answers per update are written to a file with the reward they
    earned, so you can read what the model is being paid for
"""
import json
import random

import checker


def answer_text(completion):
    """TRL gives a plain string, or a chat message list. Return the answer text."""
    if isinstance(completion, str):
        return completion
    last = completion[-1] if isinstance(completion, (list, tuple)) and completion else completion
    text = last.get("content") if isinstance(last, dict) else last
    return text if isinstance(text, str) else ""


def make_reward(control="none", seed=0, sample_path=None, samples_per_call=4):
    """control (the reward no longer says which answer was good):
        "shuffle"         rewards are mixed across all tasks in the batch
        "shuffle_within"  rewards are mixed only between the answers to one task
    sample_path: file that receives a few scored answers per call (None = do not write)."""
    rng = random.Random(seed)
    pick = random.Random(seed + 1)
    stats = dict(calls=0, checker_errors=0)
    out = open(sample_path, "w") if sample_path else None

    def spread_reward(prompts, completions, answer_json, **kwargs):
        texts = [answer_text(c) for c in completions]
        earned = []
        for text, key in zip(texts, answer_json):
            try:
                earned.append(checker.score(text, json.loads(key))["reward"])
            except Exception as e:                       # never let one answer end the run
                stats["checker_errors"] += 1
                print(f"checker error #{stats['checker_errors']} ({type(e).__name__}), reward set to 0: "
                      f"{text[:120]!r}", flush=True)
                earned.append(0.0)
        given = list(earned)
        if control == "shuffle":
            rng.shuffle(given)                           # same numbers, handed to the wrong answers
        elif control == "shuffle_within":
            by_task = {}
            for i, p in enumerate(prompts):              # answers to one task share one prompt
                by_task.setdefault(json.dumps(p, sort_keys=True), []).append(i)
            for idx in by_task.values():
                mixed = [earned[i] for i in idx]
                rng.shuffle(mixed)
                for i, x in zip(idx, mixed):
                    given[i] = x
        stats["calls"] += 1
        if out and texts:
            state = kwargs.get("trainer_state")
            best = max(range(len(texts)), key=lambda i: earned[i])
            rows = {best} | set(pick.sample(range(len(texts)), min(samples_per_call - 1, len(texts))))
            for i in sorted(rows):
                out.write(json.dumps(dict(update=getattr(state, "global_step", stats["calls"]),
                                          reward_earned=earned[i], reward_given=given[i],
                                          answer=texts[i], key=json.loads(answer_json[i]))) + "\n")
            out.flush()
        return given

    spread_reward.stats = stats
    return spread_reward
