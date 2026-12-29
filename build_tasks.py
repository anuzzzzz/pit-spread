#!/usr/bin/env python3
"""Turn real SEC annual reports (Form 10-K) into tasks.

    SEC quarter file (.zip)
        sub.txt   one row per filing
        pre.txt   one row per line of each statement (the company's own label)
        num.txt   one row per number
              |
              v
    for every 10-K of a non-financial company, for every statement:
        prompt  = instruction + the statement's lines and numbers as text
        answer  = hidden key: the same filing's own tagged numbers
              |
              v
    out/tasks_train.jsonl   out/tasks_test.jsonl   out/report.json

Point in time: every number in a task comes from that one filing
(same accession number). Nothing from a later filing is used.

Usage
    python build_tasks.py --src data/2026q1.zip --out tasks
    python build_tasks.py --train-src data/2025q1.zip --test-src data/2026q1.zip --out tasks

Companies are split 80/20 by a hash of their SEC number (CIK), so a company
is never in both train and test.
"""
import argparse
import calendar
import collections
import csv
import hashlib
import json
import os
import random
import re
import statistics
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fields import FIELDS, STATEMENT_NAME  # noqa: E402
import checker  # noqa: E402

SUB_COLS = ["adsh", "cik", "name", "sic", "form", "period", "fy", "fp", "filed"]
PRE_COLS = ["adsh", "report", "line", "stmt", "inpth", "tag", "version", "plabel", "negating"]
NUM_COLS = ["adsh", "tag", "version", "ddate", "qtrs", "uom", "segments", "coreg", "value"]
STMTS = ["BS", "IS", "CF"]
MONTHS = ["Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun.", "Jul.", "Aug.", "Sep.", "Oct.", "Nov.", "Dec."]
# The SEC files store per-share numbers with the unit "USD". Standard tag names
# say when a number is per share (EarningsPerShareDiluted, ...PerBasicShare, ...).
PER_SHARE = re.compile(r"Per\w*(Share|Unit)")
LONG_MONTHS = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]


# ----------------------------------------------------------------- reading

def _read_txt(handle, cols, keep=None, chunksize=500_000):
    """Read one tab-separated SEC table, keeping only wanted rows."""
    parts = []
    reader = pd.read_csv(
        handle, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE,
        encoding="utf-8", encoding_errors="replace",
        usecols=lambda c: c in cols, chunksize=chunksize, on_bad_lines="skip")
    for chunk in reader:
        if keep is not None:
            chunk = keep(chunk)
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def _read_table(src, name, cols, keep=None):
    """src: a .zip from the SEC, or a folder holding sub.txt / pre.txt / num.txt
    (or the same tables as <name>.txt.parquet)."""
    if os.path.isfile(src) and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            with z.open(f"{name}.txt") as h:
                return _read_txt(h, cols, keep)
    txt = os.path.join(src, f"{name}.txt")
    if os.path.isfile(txt):
        return _read_txt(txt, cols, keep)
    pq = os.path.join(src, f"{name}.txt.parquet")
    if os.path.isfile(pq):
        df = pd.read_parquet(pq)
        df = df[[c for c in cols if c in df.columns]]
        df = df.astype(object).where(df.notna(), "").astype(str)
        return keep(df) if keep is not None else df
    raise FileNotFoundError(f"no {name}.txt in {src}")


def _to_int(series):
    return pd.to_numeric(series, errors="coerce").fillna(-1).astype("int64")


def load_quarter(src):
    """Return (filings, pre rows, num rows) for the 10-K filings we can use."""
    sub = _read_table(src, "sub", SUB_COLS)
    sub["sic_n"] = pd.to_numeric(sub["sic"], errors="coerce")
    sub["period"] = _to_int(sub["period"])
    sub["cik"] = _to_int(sub["cik"])
    stats = collections.Counter()
    stats["filings in file"] = len(sub)
    k = sub[sub["form"] == "10-K"]
    stats["10-K filings"] = len(k)
    k = k[(k["fp"] == "FY") & (k["period"] > 0)]
    fin = (k["sic_n"] >= 6000) & (k["sic_n"] <= 6999)
    stats["dropped: financial company (SIC 6000-6999)"] = int(fin.sum())
    stats["dropped: no industry code"] = int(k["sic_n"].isna().sum())
    k = k[~fin & k["sic_n"].notna()].drop_duplicates("adsh")
    stats["10-K filings kept"] = len(k)
    adsh = set(k["adsh"])

    pre = _read_table(
        src, "pre", PRE_COLS,
        keep=lambda d: d[d["adsh"].isin(adsh) & d["stmt"].isin(STMTS) & (d["inpth"].astype(str).isin(["0", "0.0"]))])
    for c in ("report", "line", "negating"):
        pre[c] = _to_int(pre[c])

    def keep_num(d):
        m = d["adsh"].isin(adsh) & (d["coreg"] == "") & (d["value"] != "")
        if "segments" in d.columns:
            m &= d["segments"] == ""
        return d[m]

    num = _read_table(src, "num", NUM_COLS, keep=keep_num)
    num["ddate"] = _to_int(num["ddate"])
    num["qtrs"] = _to_int(num["qtrs"])
    num["value"] = pd.to_numeric(num["value"], errors="coerce")
    num = num[num["value"].notna()]
    return k, pre, num, stats


# ----------------------------------------------------------------- helpers

def year_before(d):
    """Month-end date one year before d (both as yyyymmdd integers)."""
    y, m = d // 10000 - 1, (d // 100) % 100
    return y * 10000 + m * 100 + calendar.monthrange(y, m)[1]


def fmt_date(d, long=False):
    y, m, day = d // 10000, (d // 100) % 100, d % 100
    return f"{LONG_MONTHS[m - 1]} {day}, {y}" if long else f"{MONTHS[m - 1]} {day}, {y}"


def fmt_int(x):
    n = int(round(x))
    return f"({abs(n):,})" if n < 0 else f"{n:,}"


def fmt_dec(x):
    s = f"{abs(x):,.4f}".rstrip("0")
    if "." not in s:
        s += "."
    while len(s.split(".")[1]) < 2:
        s += "0"
    return f"({s})" if x < 0 else s


def clean(label):
    return " ".join(str(label).replace("|", "/").split())


def is_whole(x):
    return abs(x - round(x)) < 1e-6


def split_of(cik, test_pct):
    h = int(hashlib.sha256(str(cik).encode()).hexdigest(), 16) % 100
    return "test" if h < test_pct else "train"


# ----------------------------------------------------------------- one statement

def build_statement(rows, vals, period, st):
    """rows: the statement's lines in order. vals: (tag, version) -> {(date, quarters): (value, unit)}.
    Returns (statement dict, None) or (None, reason it was skipped)."""
    q = 0 if st == "BS" else 4
    count = collections.Counter()
    for r in rows:
        for (d, qq) in vals.get((r["tag"], r["version"]), {}):
            if qq == q:
                count[d] += 1
    if count[period] == 0:
        return None, "no numbers for the report's own year"
    dates = [d for d in sorted(count, reverse=True)
             if d <= period and count[d] >= 0.3 * count[period]][: (2 if st == "BS" else 3)]

    seen = collections.Counter((r["tag"], r["version"]) for r in rows)
    used = collections.Counter()
    out = []
    for r in rows:
        key = (r["tag"], r["version"])
        v = vals.get(key, {})
        used[key] += 1
        if any((d, q) in v for d in dates):
            cells = [v.get((d, q)) for d in dates]
        elif st != "BS" and any(qq == 0 for (_, qq) in v):
            # a balance (like cash) shown on a statement that covers a year:
            # "beginning of year" line uses the date one year earlier
            label = r["plabel"].lower()
            if seen[key] >= 2:
                begin = used[key] == 1
            else:
                begin = any(w in label for w in ("beginning", "start of", "opening"))
            cells = [v.get((year_before(d) if begin else d, 0)) for d in dates]
            if all(c is None for c in cells):
                continue
        else:
            continue                      # heading, or a line split by segment
        units = {c[1] for c in cells if c is not None}
        if len(units) != 1:
            continue
        unit = units.pop()
        if unit == "USD" and PER_SHARE.search(r["tag"]):
            unit = "USD/shares"
        if unit not in ("USD", "USD/shares", "shares", "pure"):
            continue                      # another currency
        sign = -1 if r["negating"] == 1 else 1
        out.append(dict(tag=r["tag"], version=r["version"], label=clean(r["plabel"]), unit=unit,
                        negating=r["negating"], raw=[None if c is None else c[0] for c in cells],
                        shown=[None if c is None else sign * c[0] for c in cells]))

    money = [x for r in out if r["unit"] == "USD" for x in r["shown"] if x is not None and x != 0]
    if len(money) < 5:
        return None, "too few US-dollar lines"
    if not all(is_whole(x) for x in money):
        return None, "amounts with cents"
    whole = [int(round(x)) for x in money]
    scale = 1_000_000 if all(x % 1_000_000 == 0 for x in whole) else 1_000 if all(x % 1_000 == 0 for x in whole) else 1

    for r in out:
        cells = []
        for x in r["shown"]:
            if x is None:
                cells.append("")
            elif r["unit"] == "USD":
                cells.append(fmt_int(x / scale))
            elif r["unit"] == "shares":
                cells.append(fmt_int(x))
            else:
                cells.append(fmt_dec(x))
        r["cells"] = cells

    head = [fmt_date(d) if st == "BS" else "Year ended " + fmt_date(d) for d in dates]
    unit_line = {1_000_000: "(In millions of US dollars, except per-share amounts and share counts)",
                 1_000: "(In thousands of US dollars, except per-share amounts and share counts)",
                 1: "(In US dollars)"}[scale]
    lines = [unit_line, "| Line item | " + " | ".join(head) + " |"]
    lines += ["| " + r["label"] + " | " + " | ".join(r["cells"]) + " |" for r in out]
    return dict(st=st, rows=out, scale=scale, dates=dates, text="\n".join(lines)), None


def pick_fields(stmt, counters):
    """Choose the fields we can ask, with a key we are sure of."""
    answer, detail = {}, {}
    rows = stmt["rows"]
    if stmt["st"] == "BS":
        a = {r["raw"][0] for r in rows if r["tag"] == "Assets" and r["version"].startswith("us-gaap") and r["raw"][0] is not None}
        le = {r["raw"][0] for r in rows if r["tag"] == "LiabilitiesAndStockholdersEquity"
              and r["version"].startswith("us-gaap") and r["raw"][0] is not None}
        if a and le and a != le:
            counters["dropped statement: assets != liabilities + equity"] += 1
            return None, None
    # the section headings are not in the SEC files, so two lines can carry the
    # same label (basic and diluted EPS, for example). Such a line is never asked.
    label_values = collections.defaultdict(set)
    for r in rows:
        if r["shown"][0] is not None:
            label_values[r["label"].lower()].add(r["shown"][0])
    for f in FIELDS:
        if f["stmt"] != stmt["st"]:
            continue
        want_unit = "USD/shares" if f["name"] == "eps_diluted" else "USD"
        cand = [r for r in rows if r["tag"] in f["tags"] and r["version"].startswith("us-gaap")
                and r["raw"][0] is not None and r["unit"] == want_unit]
        distinct = {r["raw"][0] for r in cand}
        if len(distinct) == 0:
            continue
        if len(distinct) > 1:
            counters[f"field not asked, two different matching lines: {f['name']}"] += 1
            continue
        value = distinct.pop()
        if any(len(label_values[r["label"].lower()]) > 1 for r in cand):
            counters[f"field not asked, same label on two lines: {f['name']}"] += 1
            continue
        if f["sign"] == "positive" and value < 0:
            counters[f"field not asked, unexpected sign in the filing: {f['name']}"] += 1
            continue
        r = cand[0]
        answer[f["name"]] = int(round(value)) if is_whole(value) else round(value, 4)
        detail[f["name"]] = dict(label=r["label"], tag=r["tag"], shown=r["cells"][0],
                                 shown_value=r["shown"][0] / (stmt["scale"] if r["unit"] == "USD" else 1),
                                 prior=r["raw"][1] if len(r["raw"]) > 1 else None,
                                 unit=stmt["scale"] if r["unit"] == "USD" else 1,
                                 sign_flipped_on_page=bool(r["negating"] == 1))
    # accounting identity: income before tax - tax = net income.
    # If only "+ tax" fits, the company tagged its tax number with the wrong sign.
    if all(k in answer for k in ("pretax_income", "income_tax", "net_income")) and answer["income_tax"] != 0:
        p, t, n = answer["pretax_income"], answer["income_tax"], answer["net_income"]
        slack = 1e-6 * max(1, abs(n))
        if abs(p + t - n) <= slack < abs(p - t - n):
            counters["field not asked, tax sign fails 'pretax - tax = net income': income_tax"] += 1
            del answer["income_tax"], detail["income_tax"]
    return answer, detail


def make_prompt(company, period, stmts, names):
    by_name = {f["name"]: f for f in FIELDS}
    kinds = [STATEMENT_NAME[s["st"]] for s in stmts]
    what = kinds[0] if len(kinds) == 1 else ", ".join(kinds[:-1]) + " and " + kinds[-1]
    year = fmt_date(period, long=True)
    p = [
        "You are filling in a data sheet from a company's annual report (SEC Form 10-K).",
        "",
        f"Company: {company}",
        f"Fiscal year ended: {year}",
        "",
        f"Below are the lines of the company's {what}. "
        f"Give the value of each item in the list for the fiscal year ended {year}.",
        "",
        "The lines are in the order the company printed them. Section headings are left out.",
        "",
        "Rules:",
        "- Give money amounts in full US dollars. If the statement is in thousands, multiply by 1,000. "
        "If it is in millions, multiply by 1,000,000.",
        "- Per-share amounts stay in dollars per share.",
        "- A number in parentheses is negative.",
        "- Use the sign that the item asks for.",
        "- Answer with one JSON object and nothing else. The keys are the item names. "
        "Each value is one plain number, with no commas and no units.",
        "",
        "Items:",
    ]
    p += [f"- {n}: {by_name[n]['text']}" for n in names]
    for s in stmts:
        p += ["", f"{STATEMENT_NAME[s['st']].capitalize()}:", s["text"]]
    return "\n".join(p)


# ----------------------------------------------------------------- all filings

def build_from_source(src, unit, min_fields, counters):
    filings, pre, num, stats = load_quarter(src)
    counters.update(stats)
    vals = collections.defaultdict(dict)
    for adsh, tag, version, ddate, qtrs, uom, value in zip(
            num["adsh"], num["tag"], num["version"], num["ddate"], num["qtrs"], num["uom"], num["value"]):
        vals[(adsh, tag, version)][(ddate, qtrs)] = (value, uom)
    by_filing = collections.defaultdict(dict)
    pre = pre.sort_values(["adsh", "stmt", "report", "line"])
    for (adsh, st), g in pre.groupby(["adsh", "stmt"], sort=False):
        report = g["report"].min()        # the main statement comes before any extra one
        by_filing[adsh][st] = (int(report), g[g["report"] == report].to_dict("records"))

    tasks = []
    for f in filings.itertuples(index=False):
        built = []
        for st in STMTS:
            if st not in by_filing.get(f.adsh, {}):
                counters[f"statement missing from the data: {st}"] += 1
                continue
            report, rows = by_filing[f.adsh][st]
            fvals = {(r["tag"], r["version"]): vals.get((f.adsh, r["tag"], r["version"]), {}) for r in rows}
            stmt, why = build_statement(rows, fvals, f.period, st)
            if stmt is None:
                counters[f"dropped statement: {why}"] += 1
                continue
            answer, detail = pick_fields(stmt, counters)
            if answer is None:
                continue
            stmt.update(answer=answer, detail=detail, report=report)
            built.append(stmt)
        base = dict(cik=int(f.cik), company=clean(f.name), accession=f.adsh, form=f.form,
                    fiscal_year_end=int(f.period), filed=str(f.filed), sic=int(f.sic_n))
        url = "https://www.sec.gov/Archives/edgar/data/{}/{}/R{}.htm"
        groups = [[s] for s in built] if unit == "statement" else ([built] if len(built) == 3 else [])
        for grp in groups:
            answer = {k: v for s in grp for k, v in s["answer"].items()}
            if len(answer) < min_fields:
                counters["dropped task: fewer fields than --min-fields"] += 1
                continue
            detail = {k: v for s in grp for k, v in s["detail"].items()}
            tasks.append(dict(
                base,
                id=f"{f.adsh}:{grp[0]['st'] if len(grp) == 1 else 'ALL'}",
                statement=grp[0]["st"] if len(grp) == 1 else "ALL",
                prompt=make_prompt(base["company"], f.period, grp, list(answer)),
                answer=answer,
                detail=detail,
                scale=[s["scale"] for s in grp],
                source=[url.format(int(f.cik), f.adsh.replace("-", ""), s["report"]) for s in grp],
            ))
    return tasks


def baseline(tasks, how):
    """Score a 'lazy' answer on every task. Shows what the task needs beyond copying."""
    rewards, alls = [], []
    for t in tasks:
        if how == "copy the number as shown":
            ans = {k: d["shown_value"] for k, d in t["detail"].items()}
        elif how == "right line, last year's column":
            ans = {k: d["prior"] for k, d in t["detail"].items()}
        elif how == "read the shown number, apply unit and sign":
            ans = {k: checker.to_number(d["shown"]) * d["unit"] * (-1 if d["sign_flipped_on_page"] else 1)
                   for k, d in t["detail"].items()}
        elif how == "the answer key itself":
            ans = t["answer"]
        s = checker.score(json.dumps(ans), t["answer"])
        rewards.append(s["reward"])
        alls.append(s["all_right"])
    n = max(len(tasks), 1)
    return dict(field_accuracy=round(sum(r * len(t["answer"]) for r, t in zip(rewards, tasks))
                                     / max(sum(len(t["answer"]) for t in tasks), 1), 4),
                all_right_rate=round(sum(alls) / n, 4))


def describe(tasks):
    rep = {}
    rep["tasks"] = len(tasks)
    rep["companies"] = len({t["cik"] for t in tasks})
    rep["by statement"] = dict(collections.Counter(t["statement"] for t in tasks))
    nf = [len(t["answer"]) for t in tasks]
    rep["fields per task (min / median / max)"] = [min(nf), statistics.median(nf), max(nf)] if nf else []
    rep["fields in total"] = sum(nf)
    ch = sorted(len(t["prompt"]) for t in tasks)
    if ch:
        rep["prompt characters (median / 95% / max)"] = [ch[len(ch) // 2], ch[int(len(ch) * 0.95)], ch[-1]]
    rep["statement units"] = dict(collections.Counter(
        {1: "dollars", 1000: "thousands", 1000000: "millions"}[s] for t in tasks for s in t["scale"]))
    cov = collections.Counter(k for t in tasks for k in t["answer"])
    labels = collections.defaultdict(collections.Counter)
    for t in tasks:
        for k, d in t["detail"].items():
            labels[k][d["label"].lower()] += 1
    rep["fields"] = {
        f["name"]: dict(asked=cov[f["name"]], different_labels=len(labels[f["name"]]),
                        most_common_label=(labels[f["name"]].most_common(1)[0][0] if labels[f["name"]] else ""),
                        most_common_label_share=round(labels[f["name"]].most_common(1)[0][1] / cov[f["name"]], 3)
                        if cov[f["name"]] else 0)
        for f in FIELDS}
    rep["lazy answers"] = {h: baseline(tasks, h) for h in
                           ("the answer key itself", "read the shown number, apply unit and sign",
                            "copy the number as shown", "right line, last year's column")}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="*", default=[], help="SEC quarter .zip or folder, used for both train and test")
    ap.add_argument("--train-src", nargs="*", default=[])
    ap.add_argument("--test-src", nargs="*", default=[])
    ap.add_argument("--out", default="tasks")
    ap.add_argument("--unit", choices=["statement", "filing"], default="statement",
                    help="statement: one task per statement (default). filing: one task with all three statements.")
    ap.add_argument("--test-pct", type=int, default=20, help="share of companies held out for testing")
    ap.add_argument("--min-fields", type=int, default=3)
    ap.add_argument("--max-train", type=int, default=0, help="0 = keep all")
    ap.add_argument("--max-test", type=int, default=0, help="0 = keep all")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train_src = a.train_src or a.src
    test_src = a.test_src or a.src
    if not train_src or not test_src:
        ap.error("give --src, or both --train-src and --test-src")

    counters = collections.Counter()
    cache = {}
    def tasks_of(src):
        if src not in cache:
            print(f"reading {src} ...", flush=True)
            cache[src] = build_from_source(src, a.unit, a.min_fields, counters)
        return cache[src]

    train = [t for s in train_src for t in tasks_of(s) if split_of(t["cik"], a.test_pct) == "train"]
    test = [t for s in test_src for t in tasks_of(s) if split_of(t["cik"], a.test_pct) == "test"]
    rng = random.Random(a.seed)
    for name, lst, cap in (("train", train, a.max_train), ("test", test, a.max_test)):
        lst.sort(key=lambda t: t["id"])
        rng.shuffle(lst)
        if cap:
            del lst[cap:]
    assert not ({t["cik"] for t in train} & {t["cik"] for t in test}), "a company is in both train and test"

    for lst in (train, test):       # every key must be readable from the text the model gets
        r = baseline(lst, "read the shown number, apply unit and sign")
        assert not lst or r["all_right_rate"] == 1.0, "a key cannot be read from its statement text"

    os.makedirs(a.out, exist_ok=True)
    for name, lst in (("train", train), ("test", test)):
        with open(os.path.join(a.out, f"tasks_{name}.jsonl"), "w") as h:
            for t in lst:
                h.write(json.dumps(dict(t, split=name)) + "\n")
    report = dict(sources=dict(train=train_src, test=test_src), unit=a.unit,
                  counts=dict(counters), train=describe(train), test=describe(test))
    with open(os.path.join(a.out, "report.json"), "w") as h:
        json.dump(report, h, indent=1)

    print("\n--- what happened to the filings")
    for k, v in counters.items():
        print(f"{v:>8}  {k}")
    for name in ("train", "test"):
        r = report[name]
        print(f"\n--- {name}: {r['tasks']} tasks from {r['companies']} companies, {r['fields in total']} fields")
        for k in ("by statement", "fields per task (min / median / max)",
                  "prompt characters (median / 95% / max)", "statement units"):
            print(f"  {k}: {r.get(k)}")
        for h, s in r["lazy answers"].items():
            print(f"  lazy answer '{h}': field accuracy {s['field_accuracy']:.1%}, all right {s['all_right_rate']:.1%}")
    print(f"\nwrote {a.out}/tasks_train.jsonl, {a.out}/tasks_test.jsonl, {a.out}/report.json")


if __name__ == "__main__":
    main()
