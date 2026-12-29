#!/usr/bin/env python3
"""Download SEC "Financial Statement Data Sets" quarter files.

    python get_data.py --quarters 2025q1 2026q1 --contact "Your Name you@example.com"

Each quarter is one zip (about 60 to 120 MB) holding sub.txt, pre.txt, num.txt, tag.txt.
Most annual reports (10-K) for a fiscal year are filed in the first quarter of the next year,
so 2026q1 holds mostly fiscal-year-2025 reports.

SEC rules for scripts (sec.gov "Accessing EDGAR Data"):
  - say who you are in the User-Agent header  -> that is what --contact is for
  - at most 10 requests per second            -> this script makes one request per quarter

If a download is blocked on your network, open the same link in a browser and
save the zip into the data folder by hand. build_tasks.py only needs the zip.
"""
import argparse
import os
import sys
import time
import urllib.request
import zipfile

URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip"


def download(url, path, contact):
    req = urllib.request.Request(url, headers={"User-Agent": contact, "Accept-Encoding": "identity"})
    tmp = path + ".part"
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as out:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            out.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:6.1f} of {total / 1e6:.1f} MB", end="", flush=True)
    print()
    os.replace(tmp, path)


def check(path):
    """A good file is a zip that holds the three tables we need."""
    if not zipfile.is_zipfile(path):
        return False
    names = set(zipfile.ZipFile(path).namelist())
    return {"sub.txt", "pre.txt", "num.txt"} <= names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quarters", nargs="+", required=True, help="for example 2025q1 2026q1")
    ap.add_argument("--contact", required=True, help='your name and email, e.g. "Jane Doe jane@school.edu"')
    ap.add_argument("--out", default="data")
    ap.add_argument("--url", default=URL, help="link pattern, {q} is replaced by the quarter")
    a = ap.parse_args()
    if "@" not in a.contact:
        sys.exit("--contact must hold an email address (SEC asks scripts to say who they are)")
    os.makedirs(a.out, exist_ok=True)
    for q in a.quarters:
        path = os.path.join(a.out, f"{q}.zip")
        if os.path.exists(path) and check(path):
            print(f"{q}: already here ({os.path.getsize(path) / 1e6:.1f} MB)")
            continue
        url = a.url.format(q=q)
        print(f"{q}: downloading {url}")
        download(url, path, a.contact)
        if not check(path):
            sys.exit(f"{q}: the file is not a zip with sub.txt, pre.txt and num.txt. "
                     f"Open {url} in a browser and save it as {path}.")
        print(f"{q}: ok ({os.path.getsize(path) / 1e6:.1f} MB)")
        time.sleep(1)


if __name__ == "__main__":
    main()
