"""
09_phase2_collect_5y_reddit.py
==============================
Phase 2 Data Collection: Full 5-Year Seasonal Reddit Archive (60 months: Dec 2021 - Nov 2026)
via Arctic Shift API across 5 fragrance subreddits.

Automatically reuses any already-collected months from `data/phase2/reddit_12m_seasonal.csv`
or `data/phase2/reddit_5y_seasonal.csv` (resumable checkpointing every 6 months).
All Phase 1 files remain untouched.
"""

from __future__ import annotations

import collections
import csv
import datetime
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SUBREDDITS = [
    "fragrance",
    "Perfumes",
    "DesiFragranceAddicts",
    "FemFragLab",
    "Colognes",
]

API_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
HEADERS = {"User-Agent": "FindMeAPerfume-Phase2-5Y/1.0 (McGill MMA)"}
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
WS_RE = re.compile(r"\s+")

FIELDNAMES = [
    "source", "community", "item_id", "author_id", "created_at",
    "year_month", "season", "engagement", "num_replies", "text_clean",
]


def season_for_month(m: int) -> str:
    if m in (12, 1, 2): return "Winter"
    if m in (3, 4, 5): return "Spring"
    if m in (6, 7, 8): return "Summer"
    return "Fall"


def build_60_months() -> list[tuple[str, str, str, str]]:
    """Returns 60 (year_month, after, before, season) tuples from 2021-12 through 2026-11."""
    windows = []
    y, m = 2021, 12
    for _ in range(60):
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        ym = f"{y:04d}-{m:02d}"
        windows.append((ym, f"{y:04d}-{m:02d}-01", f"{ny:04d}-{nm:02d}-01", season_for_month(m)))
        y, m = ny, nm
    return windows


def hash_author(name: str) -> str:
    return hashlib.sha256((name or "unknown").strip().lower().encode("utf-8")).hexdigest()[:16]


def clean_text(title: str, selftext: str) -> str:
    body = (selftext or "").strip()
    if body in ("[removed]", "[deleted]"):
        body = ""
    combined = f"{(title or '').strip()}. {body}".strip(" .")
    combined = WS_RE.sub(" ", URL_RE.sub("", combined)).strip()
    return combined


def fetch_month(subreddit: str, after: str, before: str, limit: int = 100) -> list[dict]:
    params = urllib.parse.urlencode({
        "subreddit": subreddit,
        "after": after,
        "before": before,
        "limit": limit,
        "sort": "desc",
    })
    url = f"{API_URL}?{params}"
    for attempt in range(4):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("data", []) if isinstance(data, dict) else []
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if attempt == 3:
                print(f"  [WARN] {subreddit} {after}..{before} failed: {e}", flush=True)
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def save_csv(path: Path, rows: list[dict]):
    rows.sort(key=lambda r: r["created_at"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)


def main():
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "reddit_5y_seasonal.csv"
    out_summary = out_dir / "reddit_5y_summary.json"

    rows: list[dict] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    completed_months: set[str] = set()

    # Pre-load any existing Phase 2 data (12m or prior 5y checkpoint) to avoid duplicate API calls
    for seed_file in (out_csv, out_dir / "reddit_12m_seasonal.csv"):
        if seed_file.exists():
            with open(seed_file, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    pid = r["item_id"]
                    key = r["text_clean"].lower()
                    if pid in seen_ids or key in seen_texts:
                        continue
                    seen_ids.add(pid)
                    seen_texts.add(key)
                    rows.append(r)
                    completed_months.add(r["year_month"])

    print(f"Loaded {len(rows):,} existing posts across {len(completed_months)} already-collected months.", flush=True)

    windows = build_60_months()
    pending = [w for w in windows if w[0] not in completed_months]
    print(f"Fetching {len(pending)} remaining months × {len(SUBREDDITS)} subreddits...", flush=True)
    t0 = time.time()

    for idx, (ym, after, before, season) in enumerate(pending, 1):
        mo_added = 0
        for sub in SUBREDDITS:
            posts = fetch_month(sub, after, before, limit=100)
            for p in posts:
                pid = str(p.get("id", ""))
                if not pid or pid in seen_ids:
                    continue
                author = str(p.get("author", "") or "")
                if author.lower() in ("[deleted]", "automoderator"):
                    continue
                txt = clean_text(p.get("title", ""), p.get("selftext", ""))
                if len(txt) < 25:
                    continue
                key = txt.lower()
                if key in seen_texts:
                    continue
                seen_ids.add(pid)
                seen_texts.add(key)

                ts = p.get("created_utc")
                iso_dt = (
                    datetime.datetime.fromtimestamp(int(ts), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if ts else f"{after}T00:00:00Z"
                )
                rows.append({
                    "source": "reddit_arctic_shift_p2",
                    "community": sub,
                    "item_id": pid,
                    "author_id": hash_author(author),
                    "created_at": iso_dt,
                    "year_month": ym,
                    "season": season,
                    "engagement": int(p.get("score") or 0),
                    "num_replies": int(p.get("num_comments") or 0),
                    "text_clean": txt,
                })
                mo_added += 1
            time.sleep(0.18)
        print(f"  [{idx:02d}/{len(pending):02d}] {ym} ({season:6s}): +{mo_added:4d} posts (total: {len(rows):,})", flush=True)
        if idx % 6 == 0:
            save_csv(out_csv, rows)

    save_csv(out_csv, rows)

    by_year = collections.Counter(r["year_month"][:4] for r in rows)
    summary = {
        "total_clean_posts": len(rows),
        "unique_authors": len({r["author_id"] for r in rows}),
        "date_range": [rows[0]["created_at"][:10], rows[-1]["created_at"][:10]] if rows else [],
        "months_covered": len({r["year_month"] for r in rows}),
        "by_year": dict(sorted(by_year.items())),
        "by_season": dict(collections.Counter(r["season"] for r in rows)),
        "by_subreddit": dict(collections.Counter(r["community"] for r in rows)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PHASE 2 5-YEAR REDDIT COLLECTION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
