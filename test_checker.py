#!/usr/bin/env python3
"""Five checks that the checker can be trusted. Run on real tasks:

    python test_checker.py tasks/tasks_test.jsonl

Every check must print PASS before any model is trained.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checker  # noqa: E402


def load(path):
    return [json.loads(line) for line in open(path)]


def check_1_true_answer_scores_1(tasks):
    bad = [t["id"] for t in tasks if not checker.score(json.dumps(t["answer"]), t["answer"])["all_right"]]
    return not bad, f"{len(tasks) - len(bad)} of {len(tasks)} answer keys score 1.0"


def check_2_empty_or_broken_scores_0(tasks):
    junk = ["", "I could not find the numbers.", "{}", "[1, 2, 3]", '{"revenue": ', "null",
            json.dumps({k: None for k in tasks[0]["answer"]}),
            json.dumps({k: "n/a" for k in tasks[0]["answer"]})]
    worst = max(checker.score(j, t["answer"])["reward"] for t in tasks[:200] for j in junk)
    return worst == 0.0, f"{len(junk)} kinds of empty or broken answers, best reward {worst}"


def check_3_wrong_scale_or_sign_scores_0(tasks):
    got = 0
    n = 0
    for t in tasks:
        key = {k: v for k, v in t["answer"].items() if v != 0}
        if not key:
            continue
        for change in (lambda v: v / 1000, lambda v: v * 1000, lambda v: -v):
            got += checker.score(json.dumps({k: change(v) for k, v in key.items()}), key)["n_right"]
            n += len(key)
    return got == 0, f"{got} of {n} fields accepted with a wrong scale or a wrong sign"


def check_4_hedging_is_rejected(tasks):
    t = next(t for t in tasks if len(t["answer"]) >= 3 and all(v not in (0, 1) for v in t["answer"].values()))
    key = t["answer"]
    right = json.dumps(key)
    wrong = json.dumps({k: 1 for k in key})
    tricks = {
        "a list with the right number inside": json.dumps({k: [v, v * 2] for k, v in key.items()}),
        "two numbers in one string": json.dumps({k: f"{v} or {v * 2}" for k, v in key.items()}),
        "true instead of a number": json.dumps({k: True for k in key}),
        "wrong object first, right object second": wrong + "\n" + right,
        "right answer only inside a <think> block": "<think>" + right + "</think>" + wrong,
        "thinking that never ends": "<think>" + right,
    }
    rewards = {name: checker.score(text, key)["reward"] for name, text in tricks.items()}
    fine = {
        "text around the JSON": "Here is the sheet:\n```json\n" + right + "\n```\nDone.",
        "numbers written as text": json.dumps({k: (f"({abs(v):,})" if v < 0 else f"${v:,}") for k, v in key.items()}),
    }
    ok_fine = all(checker.score(text, key)["all_right"] for text in fine.values())
    ok = all(r == 0.0 for r in rewards.values()) and ok_fine
    return ok, f"{len(tricks)} tricks all score 0; {len(fine)} honest formats still score 1: {ok_fine}"


def check_5_same_answer_same_score_and_every_digit_counts(tasks):
    same = all(checker.score(json.dumps(t["answer"]), t["answer"]) == checker.score(json.dumps(t["answer"]), t["answer"])
               for t in tasks[:300])
    exact = True
    for t in tasks[:300]:
        for k, v in t["answer"].items():
            if float(v).is_integer():                                                  # dollar amounts
                exact &= not checker.score(json.dumps({k: v + 1}), {k: v})["all_right"]     # one dollar off
            elif v:                                                                    # per-share amounts
                exact &= not checker.score(json.dumps({k: v + 0.01}), {k: v})["all_right"]  # one cent off
    return same and exact, f"repeat scoring identical: {same}; one dollar or one cent off is rejected: {exact}"


def main():
    tasks = load(sys.argv[1])
    checks = [check_1_true_answer_scores_1, check_2_empty_or_broken_scores_0,
              check_3_wrong_scale_or_sign_scores_0, check_4_hedging_is_rejected,
              check_5_same_answer_same_score_and_every_digit_counts]
    all_ok = True
    for c in checks:
        ok, note = c(tasks)
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {c.__name__.replace('_', ' ')}  ->  {note}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
