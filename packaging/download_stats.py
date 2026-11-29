#!/usr/bin/env python3
"""📈 Protoart Studio download numbers, kept for good.

GitHub keeps a download count on each release file, and loses it if the release is deleted; Hugging Face shows
the repo's downloads (last 30 days, and all time). This adds today's numbers to download-stats.csv (one row per
release per run, plus the Hugging Face totals), so the history stays even if old releases go.

Run it any time:  python3 packaging/download_stats.py   (or double-click "Download stats.command")
Nothing is sent anywhere; it only reads the public numbers. No account or token needed."""
import csv
import datetime as dt
import json
import sys
import urllib.request
from pathlib import Path

REPO = "theprotoart/protoart-studio"
HF_REPO = "brushpenbob/protoart-studio"
OUT = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "download-stats.csv"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "protoart-download-stats", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def github():
    rows, page = [], 1
    while True:
        rel = get(f"https://api.github.com/repos/{REPO}/releases?per_page=100&page={page}")
        if not rel:
            return rows
        for r in rel:
            dmg = sum(a.get("download_count", 0) for a in r.get("assets", []) if a["name"].endswith(".dmg"))
            rows.append((r["tag_name"], dmg))
        page += 1


def huggingface():
    try:
        d = get(f"https://huggingface.co/api/models/{HF_REPO}?expand[]=downloads&expand[]=downloadsAllTime")
        return d.get("downloads"), d.get("downloadsAllTime")
    except Exception as e:  # noqa: BLE001 (no network, or Hugging Face busy: GitHub's numbers are still kept)
        print(f"  (Hugging Face numbers not read: {e})")
        return None, None


def main():
    today = dt.date.today().isoformat()
    last = {}
    if OUT.exists():  # the previous numbers, to show what's new since then
        with OUT.open(newline="") as f:
            for row in csv.DictReader(f):
                last[(row["source"], row["version"])] = int(row["downloads"] or 0)
    gh = github()
    month, alltime = huggingface()
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "source", "version", "downloads"])
        for tag, n in gh:
            w.writerow([today, "github", tag, n])
        if month is not None:
            w.writerow([today, "huggingface", "last 30 days", month])
        if alltime is not None:
            w.writerow([today, "huggingface", "all time", alltime])
    total = sum(n for _, n in gh)
    print(f"📈 Protoart Studio downloads on {today}")
    print(f"  GitHub installers: {total} in all, across {len(gh)} releases")
    for tag, n in gh[:5]:
        was = last.get(("github", tag))
        print(f"    {tag}: {n}" + (f"  (+{n - was} since last time)" if was is not None and n > was else ""))
    if month is not None:
        print(f"  Hugging Face: {month} in the last 30 days" + (f", {alltime} all time" if alltime is not None else ""))
    print(f"  Saved to {OUT}")


if __name__ == "__main__":
    main()
