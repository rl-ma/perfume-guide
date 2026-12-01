"""
10_phase2_collect_35k_youtube.py
================================
Phase 2 Data Collection: Scale YouTube Fragrance Comments to 35,000 Clean Unique Rows
via Official YouTube Data API v3.

Requires `YOUTUBE_API_KEY` set in the environment or in `perfume-guide/.env` (gitignored).
Reuses existing `data/raw/youtube_comments.csv` (~10,802 rows) so zero quota is wasted,
then discovers ~240 balanced seasonal & retail fragrance videos across 6 buckets
(~600 search quota units + ~300 commentThreads units = ~900 units total, well inside the
10,000 units/day free tier).
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TARGET_COMMENTS = 35_000
MAX_COMMENTS_PER_VIDEO = 150

SEARCH_BUCKETS = [
    ("summer_fresh", "best summer fresh fragrances perfumes review"),
    ("winter_warm", "best winter fall warm vanilla oud fragrances review"),
    ("spring_office", "best spring everyday office safe perfumes review"),
    ("blind_buy_regret", "fragrance blind buy regrets worst overrated perfumes"),
    ("clones_budget", "best affordable clone fragrances lattafa armaf afnan review"),
    ("special_occasions", "best date night compliment getter fragrances perfumes"),
    ("niche_luxury", "best niche luxury perfumes creed xerjoff pdm tom ford review"),
    ("most_complimented", "most complimented fragrances men women perfume haul"),
]

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
WS_RE = re.compile(r"\s+")

FIELDNAMES = [
    "source", "community", "video_id", "item_id", "author_id",
    "created_at", "year_month", "season", "engagement", "num_replies", "text_clean",
]


def load_api_key(root: Path) -> str:
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if key:
        return key
    for env_path in (root / ".env", root.parent / ".env"):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("YOUTUBE_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    print("ERROR: YOUTUBE_API_KEY is not set. Export it or add YOUTUBE_API_KEY=... to perfume-guide/.env", file=sys.stderr)
    sys.exit(1)


def season_from_iso(iso_str: str) -> tuple[str, str]:
    ym = (iso_str or "")[:7]
    try:
        m = int(ym.split("-")[1])
    except Exception:
        return ym, "Unknown"
    if m in (12, 1, 2): return ym, "Winter"
    if m in (3, 4, 5): return ym, "Spring"
    if m in (6, 7, 8): return ym, "Summer"
    return ym, "Fall"


def hash_author(name: str) -> str:
    return hashlib.sha256((name or "unknown").strip().lower().encode("utf-8")).hexdigest()[:16]


def clean_comment(text: str) -> str:
    return WS_RE.sub(" ", URL_RE.sub("", text or "")).strip()


def yt_get(endpoint: str, params: dict, api_key: str) -> dict:
    q = dict(params)
    q["key"] = api_key
    url = f"https://www.googleapis.com/youtube/v3/{endpoint}?{urllib.parse.urlencode(q)}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            if e.code == 403 and "commentsDisabled" in body:
                return {"items": []}
            if e.code == 403 and "quotaExceeded" in body:
                raise RuntimeError("YouTube Data API daily quota exceeded.")
            if attempt == 2:
                return {"items": []}
            time.sleep(1.0 * (attempt + 1))
        except Exception:
            if attempt == 2:
                return {"items": []}
            time.sleep(1.0 * (attempt + 1))
    return {"items": []}


def save_csv(path: Path, rows: list[dict]):
    rows.sort(key=lambda r: r["created_at"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)


def main():
    root = Path(__file__).resolve().parent.parent
    api_key = load_api_key(root)
    out_dir = root / "data" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "youtube_35k_seasonal.csv"
    out_summary = out_dir / "youtube_35k_summary.json"

    rows: list[dict] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    seen_vids: set[str] = set()

    # 1. Seed from existing Phase 1 YouTube comments & any prior Phase 2 checkpoint
    for seed in (out_csv, root / "data" / "raw" / "youtube_comments.csv"):
        if not seed.exists():
            continue
        with open(seed, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = str(r.get("item_id") or r.get("comment_id") or "")
                txt = clean_comment(r.get("text_clean") or r.get("text") or "")
                if len(txt) < 20 or cid in seen_ids or txt.lower() in seen_texts:
                    continue
                dt = str(r.get("created_at") or r.get("published_at") or "")
                ym, season = season_from_iso(dt)
                vid = str(r.get("video_id") or "")
                seen_ids.add(cid)
                seen_texts.add(txt.lower())
                if vid:
                    seen_vids.add(vid)
                rows.append({
                    "source": "youtube_p2",
                    "community": r.get("community") or r.get("bucket") or "phase1_seed",
                    "video_id": vid,
                    "item_id": cid,
                    "author_id": r.get("author_id") or hash_author(r.get("author", "")),
                    "created_at": dt,
                    "year_month": ym,
                    "season": season,
                    "engagement": int(float(r.get("engagement") or r.get("like_count") or 0)),
                    "num_replies": int(float(r.get("num_replies") or r.get("reply_count") or 0)),
                    "text_clean": txt,
                })

    print(f"Seeded {len(rows):,} clean unique YouTube comments from {len(seen_vids)} existing videos. Target: {TARGET_COMMENTS:,}", flush=True)
    if len(rows) >= TARGET_COMMENTS:
        save_csv(out_csv, rows)
        print("Already at target!")
        return

    # 2. Discover new seasonal/retail fragrance videos (50 per bucket = 300 candidates, only 600 quota units)
    t0 = time.time()
    new_videos: list[tuple[str, str]] = []
    for bucket, query in SEARCH_BUCKETS:
        res = yt_get("search", {
            "part": "id", "type": "video", "q": query, "maxResults": 50,
            "order": "relevance", "relevanceLanguage": "en",
        }, api_key)
        added_b = 0
        for item in res.get("items", []):
            vid = item.get("id", {}).get("videoId")
            if vid and vid not in seen_vids:
                seen_vids.add(vid)
                new_videos.append((bucket, vid))
                added_b += 1
        print(f"  Search bucket '{bucket}': +{added_b} new videos", flush=True)

    # 3. Pull up to MAX_COMMENTS_PER_VIDEO per video until reaching TARGET_COMMENTS
    for vi, (bucket, vid) in enumerate(new_videos, 1):
        if len(rows) >= TARGET_COMMENTS:
            break
        page_token = None
        pulled_v = 0
        while pulled_v < MAX_COMMENTS_PER_VIDEO and len(rows) < TARGET_COMMENTS:
            params = {
                "part": "snippet", "videoId": vid, "maxResults": 100,
                "order": "relevance", "textFormat": "plainText",
            }
            if page_token:
                params["pageToken"] = page_token
            data = yt_get("commentThreads", params, api_key)
            items = data.get("items", [])
            if not items:
                break
            for it in items:
                sn = it.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                cid = it.get("id", "")
                txt = clean_comment(sn.get("textDisplay", ""))
                if len(txt) < 20 or cid in seen_ids or txt.lower() in seen_texts:
                    continue
                dt = sn.get("publishedAt", "")
                ym, season = season_from_iso(dt)
                seen_ids.add(cid)
                seen_texts.add(txt.lower())
                rows.append({
                    "source": "youtube_p2",
                    "community": bucket,
                    "video_id": vid,
                    "item_id": cid,
                    "author_id": hash_author(sn.get("authorDisplayName", "")),
                    "created_at": dt,
                    "year_month": ym,
                    "season": season,
                    "engagement": int(sn.get("likeCount") or 0),
                    "num_replies": int(it.get("snippet", {}).get("totalReplyCount") or 0),
                    "text_clean": txt,
                })
                pulled_v += 1
                if len(rows) >= TARGET_COMMENTS:
                    break
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        if vi % 20 == 0 or len(rows) >= TARGET_COMMENTS:
            save_csv(out_csv, rows)
            print(f"  Processed {vi}/{len(new_videos)} videos -> {len(rows):,}/{TARGET_COMMENTS:,} clean comments", flush=True)

    save_csv(out_csv, rows)
    summary = {
        "total_clean_comments": len(rows),
        "unique_authors": len({r["author_id"] for r in rows}),
        "unique_videos": len({r["video_id"] for r in rows if r["video_id"]}),
        "date_range": [rows[0]["created_at"][:10], rows[-1]["created_at"][:10]] if rows else [],
        "by_season": dict(collections.Counter(r["season"] for r in rows)),
        "by_bucket": dict(collections.Counter(r["community"] for r in rows)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PHASE 2 35K YOUTUBE COLLECTION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
