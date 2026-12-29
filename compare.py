#!/usr/bin/env python3
"""Compare two result files from eval_model.py (same test tasks).

    python compare.py results/base.json results/sft.json

A gain counts as real when it is bigger than twice its error:
    p1 - p0 > 2 * sqrt( p0*(1-p0)/n + p1*(1-p1)/n )
"""
import json
import math
import os
import sys


def answers(path):
    return {r["id"]: r for r in map(json.loads, open(os.path.splitext(path)[0] + ".answers.jsonl"))}


def line(name, p0, p1, n0, n1):
    err = math.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    gain = p1 - p0
    verdict = "real gain" if gain > 2 * err else "real drop" if gain < -2 * err else "not clear (inside the noise)"
    print(f"{name:15s} {p0:6.1%} -> {p1:6.1%}   change {gain:+.1%}   2 x error {2 * err:.1%}   {verdict}")


def main():
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    print(f"before: {a['model']} {a['adapter'] or ''}   after: {b['model']} {b['adapter'] or ''}")
    line("field accuracy", a["field_accuracy"], b["field_accuracy"], a["fields"], b["fields"])
    line("all-right rate", a["all_right_rate"], b["all_right_rate"], a["tasks"], b["tasks"])
    ra, rb = answers(sys.argv[1]), answers(sys.argv[2])
    both = sorted(set(ra) & set(rb))
    fixed = sum(1 for i in both if not ra[i]["all_right"] and rb[i]["all_right"])
    broken = sum(1 for i in both if ra[i]["all_right"] and not rb[i]["all_right"])
    print(f"same {len(both)} tasks: {fixed} went from wrong to all right, {broken} went from all right to wrong")
    print("per field (before -> after):")
    for k in sorted(set(a["by_field"]) & set(b["by_field"]), key=lambda k: a["by_field"][k]["accuracy"]):
        print(f"  {k:28s} {a['by_field'][k]['accuracy']:6.1%} -> {b['by_field'][k]['accuracy']:6.1%}"
              f"   ({a['by_field'][k]['asked']} asked)")


if __name__ == "__main__":
    main()
