"""
13_phase2_recover_metadata.py
=============================
Step 1 of Phase 2B (Entity-Linked Review RAG):
Recovers missing parent-context metadata for the 57,700 locked Phase 2 rows
WITHOUT modifying train_thru_2024.csv, val_2025.csv, or test_2026.csv:

1. YouTube comments (~32.8k rows):
   - Uses YouTube Data API v3 `commentThreads.list?part=snippet&id=...` (50 IDs/call,
     ~660 quota units total) to recover `video_id` for each `item_id`.
   - Uses `videos.list?part=snippet,statistics&id=...` (50 IDs/call, ~8 quota units)
     to fetch video `title`, `channel`, `tags`, `published_at`, and `description`.
2. Reddit posts (~24.9k rows):
   - Uses Arctic Shift `GET /api/posts/ids?ids=...` (100 IDs/call, free, no key)
     to recover structured `title`, `link_flair_text`, `subreddit`, and `url`.

Outputs (saved under data/phase2/metadata/, resumable across runs):
  - youtube_comment_to_video.json
  - youtube_videos_meta.json
  - reddit_posts_meta.json
  - item_metadata.csv  (keyed by source, item_id -> video_id, parent_title, channel_or_sub, flair_or_tags)
  - recovery_summary.json

Usage:
  python3 scripts/13_phase2_recover_metadata.py
  python3 scripts/13_phase2_recover_metadata.py --only-reddit
  python3 scripts/13_phase2_recover_metadata.py --only-youtube
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "phase2" / "splits"
META_DIR = ROOT / "data" / "phase2" / "metadata"
SPLIT_FILES = ("train_thru_2024.csv", "val_2025.csv", "test_2026.csv")


def load_env_key(env_path: Path, key_name: str = "YOUTUBE_API_KEY") -> str:
    if os.environ.get(key_name):
        return os.environ[key_name].strip()
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                return v.strip().strip('"').strip("'")
    return ""


def http_get_json(url: str, retries: int = 3, timeout: int = 25) -> dict[str, Any]:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PerfumePedia-Phase2/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")[:300]
            if e.code in (403, 429):
                raise RuntimeError(f"HTTP {e.code} (rate limit/quota): {body}") from e
            last_err = RuntimeError(f"HTTP {e.code}: {body}")
        except Exception as e:
            last_err = e
        time.sleep(1.5 * (attempt + 1))
    raise last_err


def load_split_item_ids() -> tuple[list[str], list[str], list[tuple[str, str, str]]]:
    yt_ids, rd_ids = [], []
    all_keys = []
    seen_yt, seen_rd = set(), set()
    for fname in SPLIT_FILES:
        path = SPLITS_DIR / fname
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                src = (r.get("source") or "").strip().lower()
                iid = (r.get("item_id") or "").strip()
                comm = (r.get("community") or "").strip()
                if not iid:
                    continue
                all_keys.append((src, iid, comm))
                if "youtube" in src:
                    if iid not in seen_yt:
                        seen_yt.add(iid)
                        yt_ids.append(iid)
                elif "reddit" in src:
                    if iid not in seen_rd:
                        seen_rd.add(iid)
                        rd_ids.append(iid)
    return yt_ids, rd_ids, all_keys


def recover_youtube_metadata(yt_ids: list[str], api_key: str, max_batches: int = 0) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    c2v_path = META_DIR / "youtube_comment_to_video.json"
    vmeta_path = META_DIR / "youtube_videos_meta.json"
    c2v: dict[str, str] = json.loads(c2v_path.read_text(encoding="utf-8")) if c2v_path.is_file() else {}
    vmeta: dict[str, dict[str, Any]] = json.loads(vmeta_path.read_text(encoding="utf-8")) if vmeta_path.is_file() else {}

    if not api_key:
        print("[YouTube] No YOUTUBE_API_KEY found in environment or .env — skipping YouTube API recovery.")
        return c2v, vmeta

    missing_cids = [cid for cid in yt_ids if cid not in c2v]
    print(f"[YouTube] Total comment IDs: {len(yt_ids):,} | Cached: {len(c2v):,} | To fetch: {len(missing_cids):,}")

    batch_size = 50
    batches = [missing_cids[i:i + batch_size] for i in range(0, len(missing_cids), batch_size)]
    if max_batches > 0:
        batches = batches[:max_batches]

    for b_idx, batch in enumerate(batches, 1):
        params = urllib.parse.urlencode({"part": "snippet", "id": ",".join(batch), "key": api_key})
        url = f"https://www.googleapis.com/youtube/v3/commentThreads?{params}"
        try:
            data = http_get_json(url)
        except Exception as e:
            print(f"[YouTube] Stopped at batch {b_idx}/{len(batches)}: {e}")
            break
        returned_ids = set()
        for item in data.get("items", []):
            cid = item.get("id", "")
            vid = (item.get("snippet") or {}).get("videoId", "")
            if cid:
                c2v[cid] = vid
                returned_ids.add(cid)
        # Mark missing/deleted comments as empty string so we don't re-query them
        for cid in batch:
            if cid not in returned_ids:
                c2v[cid] = ""
        if b_idx % 25 == 0 or b_idx == len(batches):
            c2v_path.write_text(json.dumps(c2v), encoding="utf-8")
            print(f"  [YouTube commentThreads] {b_idx}/{len(batches)} batches saved ({sum(bool(v) for v in c2v.values()):,} linked)")
        time.sleep(0.05)

    unique_vids = sorted({v for v in c2v.values() if v})
    missing_vids = [v for v in unique_vids if v not in vmeta]
    print(f"[YouTube] Unique videos discovered: {len(unique_vids):,} | Missing video metadata: {len(missing_vids):,}")

    for i in range(0, len(missing_vids), 50):
        batch = missing_vids[i:i + 50]
        params = urllib.parse.urlencode({"part": "snippet,statistics", "id": ",".join(batch), "key": api_key})
        url = f"https://www.googleapis.com/youtube/v3/videos?{params}"
        try:
            data = http_get_json(url)
        except Exception as e:
            print(f"[YouTube videos.list] Error: {e}")
            break
        for item in data.get("items", []):
            vid = item.get("id", "")
            sn = item.get("snippet") or {}
            st = item.get("statistics") or {}
            vmeta[vid] = {
                "title": (sn.get("title") or "").strip(),
                "channel": (sn.get("channelTitle") or "").strip(),
                "published_at": (sn.get("publishedAt") or "").strip(),
                "tags": (sn.get("tags") or [])[:15],
                "description": (sn.get("description") or "").replace("\n", " ").strip()[:300],
                "view_count": int(st.get("viewCount") or 0),
            }
        vmeta_path.write_text(json.dumps(vmeta, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(0.05)

    return c2v, vmeta


def recover_reddit_metadata(rd_ids: list[str], max_batches: int = 0) -> dict[str, dict[str, Any]]:
    rmeta_path = META_DIR / "reddit_posts_meta.json"
    rmeta: dict[str, dict[str, Any]] = json.loads(rmeta_path.read_text(encoding="utf-8")) if rmeta_path.is_file() else {}

    missing_rids = [rid for rid in rd_ids if rid not in rmeta]
    print(f"[Reddit] Total post IDs: {len(rd_ids):,} | Cached: {len(rmeta):,} | To fetch: {len(missing_rids):,}")

    batch_size = 100
    batches = [missing_rids[i:i + batch_size] for i in range(0, len(missing_rids), batch_size)]
    if max_batches > 0:
        batches = batches[:max_batches]

    for b_idx, batch in enumerate(batches, 1):
        params = urllib.parse.urlencode({"ids": ",".join(batch)})
        url = f"https://arctic-shift.photon-reddit.com/api/posts/ids?{params}"
        try:
            data = http_get_json(url)
        except Exception as e:
            print(f"[Reddit] Stopped at batch {b_idx}/{len(batches)}: {e}")
            break
        returned = set()
        for post in data.get("data", []):
            pid = str(post.get("id") or "").strip()
            if not pid:
                continue
            returned.add(pid)
            rmeta[pid] = {
                "title": str(post.get("title") or "").strip(),
                "subreddit": str(post.get("subreddit") or "").strip(),
                "flair": str(post.get("link_flair_text") or "").strip(),
                "url": str(post.get("url") or "").strip()[:200],
            }
        for pid in batch:
            if pid not in returned:
                rmeta[pid] = {"title": "", "subreddit": "", "flair": "", "url": ""}
        if b_idx % 25 == 0 or b_idx == len(batches):
            rmeta_path.write_text(json.dumps(rmeta, ensure_ascii=False), encoding="utf-8")
            print(f"  [Reddit Arctic Shift] {b_idx}/{len(batches)} batches saved ({sum(bool(v.get('title')) for v in rmeta.values()):,} titles)")
        time.sleep(0.15)

    return rmeta


def export_sidecar_csv(
    all_keys: list[tuple[str, str, str]],
    c2v: dict[str, str],
    vmeta: dict[str, dict[str, Any]],
    rmeta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out_csv = META_DIR / "item_metadata.csv"
    fields = ["source", "item_id", "video_id", "parent_title", "channel_or_sub", "flair_or_tags"]
    yt_ok = rd_ok = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for src, iid, comm in all_keys:
            if "youtube" in src:
                vid = c2v.get(iid, "")
                vm = vmeta.get(vid, {})
                title = vm.get("title", "")
                if vid and title:
                    yt_ok += 1
                w.writerow({
                    "source": src,
                    "item_id": iid,
                    "video_id": vid,
                    "parent_title": title,
                    "channel_or_sub": vm.get("channel", comm),
                    "flair_or_tags": ", ".join(vm.get("tags", [])[:8]),
                })
            else:
                rm = rmeta.get(iid, {})
                title = rm.get("title", "")
                if title:
                    rd_ok += 1
                w.writerow({
                    "source": src,
                    "item_id": iid,
                    "video_id": "",
                    "parent_title": title,
                    "channel_or_sub": rm.get("subreddit", comm),
                    "flair_or_tags": rm.get("flair", ""),
                })

    summary = {
        "total_rows": len(all_keys),
        "youtube_comments_with_video_title": yt_ok,
        "youtube_unique_videos": len(vmeta),
        "reddit_posts_with_structured_title": rd_ok,
        "output_csv": str(out_csv.relative_to(ROOT)),
    }
    (META_DIR / "recovery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover YouTube video metadata & Reddit titles for Phase 2 splits.")
    parser.add_argument("--only-youtube", action="store_true")
    parser.add_argument("--only-reddit", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0, help="Limit batches per source for smoke testing (0 = all)")
    args = parser.parse_args()

    META_DIR.mkdir(parents=True, exist_ok=True)
    yt_ids, rd_ids, all_keys = load_split_item_ids()
    print(f"[Phase 2 Metadata Recovery] Loaded {len(all_keys):,} split rows ({len(yt_ids):,} YT, {len(rd_ids):,} Reddit).")

    c2v_path = META_DIR / "youtube_comment_to_video.json"
    vmeta_path = META_DIR / "youtube_videos_meta.json"
    rmeta_path = META_DIR / "reddit_posts_meta.json"

    c2v = json.loads(c2v_path.read_text(encoding="utf-8")) if c2v_path.is_file() else {}
    vmeta = json.loads(vmeta_path.read_text(encoding="utf-8")) if vmeta_path.is_file() else {}
    rmeta = json.loads(rmeta_path.read_text(encoding="utf-8")) if rmeta_path.is_file() else {}

    if not args.only_reddit:
        api_key = load_env_key(ROOT / ".env", "YOUTUBE_API_KEY")
        c2v, vmeta = recover_youtube_metadata(yt_ids, api_key, max_batches=args.max_batches)
    if not args.only_youtube:
        rmeta = recover_reddit_metadata(rd_ids, max_batches=args.max_batches)

    summary = export_sidecar_csv(all_keys, c2v, vmeta, rmeta)
    print("\n=== METADATA RECOVERY SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
