"""
11_phase2_build_seasonal_splits.py
==================================
Merges Phase 2 5-Year Reddit (25,603 rows) + 35k YouTube (35,000 rows) into
3 strictly chronological, user-disjoint, duplicate-free Multi-Season CSVs
where TRAIN, VAL, and TEST each span all 4 retail seasons (with `season` column
for per-season evaluation via groupby):

  - train_thru_2024.csv : created_at <  2024-12-01 (3+ full annual cycles)
  - val_2025.csv        : 2024-12-01 .. 2025-11-30 (Full Year 2025 — all 4 seasons)
  - test_2026.csv       : 2025-12-01 .. 2026-12-01 (Held-out Year 2026 — all 4 seasons)

Guarantees 0 text overlap and 0 author_id overlap across TRAIN, VAL, and TEST.
"""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

FIELDNAMES = [
    "source", "community", "item_id", "author_id", "created_at",
    "year_month", "season", "engagement", "num_replies", "text_clean",
]


def assign_bucket(iso_dt: str) -> str:
    d = (iso_dt or "")[:10]
    if d < "2024-12-01":
        return "train_thru_2024"
    if d < "2025-12-01":
        return "val_2025"
    return "test_2026"


def main():
    root = Path(__file__).resolve().parent.parent
    p2_dir = root / "data" / "phase2"
    out_dir = p2_dir / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    for old in out_dir.glob("*.csv"):
        old.unlink()

    all_rows = []
    seen_texts = set()
    for fname in ("reddit_5y_seasonal.csv", "youtube_35k_seasonal.csv"):
        with open(p2_dir / fname, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                txt = (r.get("text_clean") or "").strip()
                key = txt.lower()
                if len(txt) < 20 or key in seen_texts:
                    continue
                seen_texts.add(key)
                all_rows.append({k: r.get(k, "") for k in FIELDNAMES})

    all_rows.sort(key=lambda r: r["created_at"])

    order = ["train_thru_2024", "val_2025", "test_2026"]
    raw_buckets = {k: [] for k in order}
    for r in all_rows:
        raw_buckets[assign_bucket(r["created_at"])].append(r)

    clean_splits = {}
    used_authors: set[str] = set()
    pruned_counts = {}

    for split_name in order:
        kept, pruned, split_authors = [], 0, set()
        for r in raw_buckets[split_name]:
            aid = r["author_id"]
            if aid in used_authors:
                pruned += 1
                continue
            kept.append(r)
            split_authors.add(aid)
        used_authors.update(split_authors)
        clean_splits[split_name] = kept
        pruned_counts[split_name] = pruned

        with open(out_dir / f"{split_name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            w.writeheader()
            w.writerows(kept)

    # Hard leakage assertions across TRAIN / VAL / TEST
    for i, a in enumerate(order):
        a_auth = {r["author_id"] for r in clean_splits[a]}
        a_txt = {r["text_clean"].lower() for r in clean_splits[a]}
        for b in order[i + 1:]:
            b_auth = {r["author_id"] for r in clean_splits[b]}
            b_txt = {r["text_clean"].lower() for r in clean_splits[b]}
            assert len(a_auth & b_auth) == 0, f"Author overlap between {a} and {b}!"
            assert len(a_txt & b_txt) == 0, f"Text overlap between {a} and {b}!"

    manifest = {
        "total_deduped_rows": len(all_rows),
        "total_kept_user_disjoint": sum(len(v) for v in clean_splits.values()),
        "total_repeat_author_rows_pruned": sum(pruned_counts.values()),
        "zero_text_overlap_verified": True,
        "zero_author_overlap_verified": True,
        "splits": {},
    }
    for name in order:
        rows = clean_splits[name]
        manifest["splits"][name] = {
            "rows": len(rows),
            "unique_authors": len({r["author_id"] for r in rows}),
            "pruned_repeat_authors": pruned_counts[name],
            "date_range": [rows[0]["created_at"][:10], rows[-1]["created_at"][:10]] if rows else [],
            "by_source": dict(collections.Counter(r["source"] for r in rows)),
            "by_season": dict(collections.Counter(r["season"] for r in rows)),
        }

    (out_dir / "splits_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("=== PHASE 2 3-FILE MULTI-SEASON SPLITS ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
