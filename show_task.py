"""Print one task: what the model sees, the hidden key, and where to check it."""
import json, sys
path, needle = sys.argv[1], sys.argv[2]
for line in open(path):
    t = json.loads(line)
    if needle in t["id"] or needle.lower() in t["company"].lower():
        if len(sys.argv) > 3 and t["statement"] != sys.argv[3]:
            continue
        print("=" * 30, t["id"], "|", t["company"], "| filed", t["filed"])
        print(t["prompt"])
        print("-" * 30, "hidden answer key")
        print(json.dumps(t["answer"], indent=1))
        print("-" * 30, "check against:", *t["source"])
        break
