#!/usr/bin/env python3
"""
Step 3 of Phase 2B: Target-Aware ABSA & Time-Scoped Community Review Cards.

Reads:
  - data/phase2/linking/phase2_entity_links.csv (from Step 2)
  - data/phase2/splits/{train_thru_2024,val_2025,test_2026}.csv
  - data/perfumes_corpus.json
  - Optional external GPU labels via --labels-csv (e.g., SetFit BGE-large / Qwen3 ABSA export)

Produces:
  - data/phase2/cards/phase2_aspect_labels.csv
  - data/phase2/cards/review_cards_2025_11_30.json   (as-of 2025-11-30, zero test_2026 leakage)
  - data/phase2/cards/review_cards_2026_12_01.json   (full corpus for live serving)
  - data/phase2/cards/brand_cards_2026_12_01.json    (v0 fallback for n < 3 perfumes)
  - docs/review_cards.json                           (compact serving payload for Colab + GitHub Pages)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "phase2" / "splits"
LINKS_CSV = ROOT / "data" / "phase2" / "linking" / "phase2_entity_links.csv"
CORPUS_PATH = ROOT / "data" / "perfumes_corpus.json"
OUT_DIR = ROOT / "data" / "phase2" / "cards"
DOCS_OUT = ROOT / "docs" / "review_cards.json"

SPLIT_FILES = ["train_thru_2024.csv", "val_2025.csv", "test_2026.csv"]

# ── Target-aware aspect & sentiment lexicons (used when no GPU ABSA CSV is supplied) ──
POS_WORDS = {
    "love", "loved", "loving", "amazing", "great", "awesome", "incredible", "masterpiece",
    "favorite", "favourite", "fav", "best", "gorgeous", "beautiful", "stunning", "fantastic",
    "compliment", "compliments", "beast", "nuclear", "eternal", "worth", "solid", "smooth",
    "addictive", "classy", "elegant", "divine", "heavenly", "obsessed", "recommend", "recommended",
    "signature", "10/10", "9/10", "goat", "banger", "fire", "phenomenal", "unreal", "crisp",
    "clean", "refreshing", "rich", "delicious", "cozy", "sophisticated", "impressive", "perfect",
}
NEG_WORDS = {
    "hate", "hated", "awful", "terrible", "horrible", "worst", "disgusting", "gross", "nasty",
    "cloying", "headache", "headaches", "migraine", "nauseous", "synthetic", "cheap", "harsh",
    "screechy", "chemical", "overhyped", "overrated", "overpriced", "weak", "watery", "disappears",
    "gone", "skin", "regret", "regretted", "scrub", "scrubber", "unwearable", "boring", "generic",
    "meh", "disappointed", "disappointing", "pass", "skip", "waste", "trash", "garbage", "bad",
    "stinks", "piss", "cat", "bug", "spray", "sour", "bitter", "burnt", "choking", "suffocating",
    "reformulated", "watered", "fades", "fleeting", "poor", "mid", "underwhelming",
}
NEGATORS = {"not", "no", "never", "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
            "isnt", "isn't", "wasnt", "wasn't", "cant", "can't", "wont", "won't", "hardly", "barely"}

ASPECT_PATTERNS = {
    "longevity": re.compile(
        r"\b(longevity|lasts?|lasting|hours?|hrs?|all day|fades?|disappears?|weak|watery|"
        r"skin scent|eternal|performance|staying power|wear time|fleeting|gone in)\b", re.I
    ),
    "projection": re.compile(
        r"\b(projection|projects?|sillage|beast mode|nuclear|room filler|loud|strong|soft|"
        r"intimate|trail|bubble|radiates?|choking|cloying|overpowering|subtle)\b", re.I
    ),
    "price_value": re.compile(
        r"\b(price|priced|overpriced|expensive|cheap|value|worth|money|dollars?|\$\d+|"
        r"affordable|budget|dupe|clone|backup bottle|rip ?off|cost|retail|discounters?)\b", re.I
    ),
    "scent": re.compile(
        r"\b(smells?|scent|opening|dry ?down|notes?|sweet|fresh|woody|vanilla|oud|amber|citrus|"
        r"floral|spicy|leather|tobacco|synthetic|harsh|smooth|creamy|delicious|gorgeous|chemical)\b", re.I
    ),
}

TAG_PATTERNS = {
    "blind_buy": re.compile(r"\b(blind ?buy|blind ?bought|safe blind|regret buying|decant first|sample first)\b", re.I),
    "reformulation": re.compile(r"\b(reformulat\w*|batch\w*|watered down|older bottle|vintage|used to last|new bottle)\b", re.I),
    "compliments": re.compile(r"\b(compliment\w*|people ask|stopped me|head turner|crowd pleaser)\b", re.I),
    "summer_heat": re.compile(r"\b(summer|hot weather|humid|humidity|high heat|heat|beach|warm weather)\b", re.I),
    "winter_cold": re.compile(r"\b(winter|cold weather|fall|autumn|snow|chilly|cozy|date night)\b", re.I),
}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
HANDLE_RE = re.compile(r"(?:^|\s)[@u]/[A-Za-z0-9_\-]+", re.I)
WS_RE = re.compile(r"\s+")


def parse_iso_date(s: str) -> datetime | None:
    if not s:
        return None
    s = s.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return None


def wilson_ci(pos: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = pos / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _short_name(name: str) -> str:
    s = re.sub(r"\b(eau de parfum|eau de toilette|eau de cologne|extrait de parfum|parfum|edp|edt|extrait)\b", "", name, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def extract_target_window(text: str, target_terms: list[str], window_chars: int = 160) -> str:
    """Return the sentence/clause window around the target perfume for multi-entity posts."""
    if len(text) <= 240 or not target_terms:
        return text
    low = text.lower()
    expanded: list[str] = []
    for t in target_terms:
        t_clean = t.strip()
        if len(t_clean) >= 3:
            expanded.append(t_clean)
        short = _short_name(t_clean)
        if len(short) >= 3 and short.lower() != t_clean.lower():
            expanded.append(short)
    for term in expanded:
        idx = low.find(term.lower())
        if idx != -1:
            start = max(0, idx - window_chars)
            end = min(len(text), idx + len(term) + window_chars)
            return text[start:end]
    return text[:280]


def score_clause_sentiment(clause: str) -> tuple[str, float]:
    """Negation-aware lexicon sentiment returning ('positive'|'negative'|'neutral', p_neg)."""
    tokens = re.findall(r"[a-z0-9'/]+", clause.lower())
    pos_score = 0.0
    neg_score = 0.0
    for i, tok in enumerate(tokens):
        negated = any(tokens[j] in NEGATORS for j in range(max(0, i - 3), i))
        if tok in POS_WORDS:
            if negated:
                neg_score += 1.0
            else:
                pos_score += 1.0
        elif tok in NEG_WORDS:
            if negated:
                pos_score += 0.6
            else:
                neg_score += 1.15  # slight boost for complaint recall

    if pos_score == 0 and neg_score == 0:
        return "neutral", 0.35
    total = pos_score + neg_score
    p_neg = round(neg_score / total, 4)
    if neg_score > pos_score:
        return "negative", max(0.55, p_neg)
    if pos_score > neg_score:
        return "positive", min(0.45, p_neg)
    return "neutral", 0.50


def detect_aspects_and_tags(clause: str, sentiment: str) -> tuple[dict[str, str], list[str]]:
    aspects: dict[str, str] = {}
    for asp, pat in ASPECT_PATTERNS.items():
        if pat.search(clause):
            # Score local window around aspect keyword
            m = pat.search(clause)
            s = max(0, m.start() - 55)
            e = min(len(clause), m.end() + 55)
            local_sent, _ = score_clause_sentiment(clause[s:e])
            aspects[asp] = local_sent if local_sent != "neutral" else sentiment
    tags = [t for t, pat in TAG_PATTERNS.items() if pat.search(clause)]
    return aspects, tags


def sanitize_quote(text: str, max_words: int = 24) -> str:
    t = URL_RE.sub("", text)
    t = HANDLE_RE.sub(" ", t)
    t = t.replace("\n", " ").replace("\r", " ").replace('"', "'")
    t = WS_RE.sub(" ", t).strip()
    words = t.split()
    if len(words) > max_words:
        t = " ".join(words[:max_words]).rstrip(",;:") + "..."
    return t


def aggregate_card(
    entity_id: str,
    entity_type: str,
    name: str,
    brand: str,
    records: list[dict[str, Any]],
    as_of_dt: datetime,
    data_through: str,
) -> dict[str, Any] | None:
    if not records:
        return None

    def summarize_window(recs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(recs)
        n_pos = sum(1 for r in recs if r["sentiment"] == "positive")
        n_neg = sum(1 for r in recs if r["sentiment"] == "negative")
        n_neu = n - n_pos - n_neg
        n_polar = n_pos + n_neg
        raw_pos_rate = round(n_pos / n_polar, 4) if n_polar > 0 else round(n_pos / max(1, n), 4)
        ci_low, ci_high = wilson_ci(n_pos, n_polar if n_polar > 0 else n)

        # Source-adjusted positivity rate (50/50 YouTube vs Reddit when both have >=2 polar reviews)
        src_counts: dict[str, dict[str, int]] = {"youtube": {"n": 0, "pos": 0, "polar": 0}, "reddit": {"n": 0, "pos": 0, "polar": 0}}
        for r in recs:
            sk = "youtube" if "youtube" in r["source"] else "reddit"
            src_counts[sk]["n"] += 1
            if r["sentiment"] in ("positive", "negative"):
                src_counts[sk]["polar"] += 1
                if r["sentiment"] == "positive":
                    src_counts[sk]["pos"] += 1

        if src_counts["youtube"]["polar"] >= 2 and src_counts["reddit"]["polar"] >= 2:
            yt_rate = src_counts["youtube"]["pos"] / src_counts["youtube"]["polar"]
            rd_rate = src_counts["reddit"]["pos"] / src_counts["reddit"]["polar"]
            source_adj_pos_rate = round(0.5 * (yt_rate + rd_rate), 4)
            source_adjusted = True
        else:
            source_adj_pos_rate = raw_pos_rate
            source_adjusted = False

        # Support tier
        if n >= 5:
            support_tier = "full"
        elif n >= 3:
            support_tier = "hedged"
        else:
            support_tier = "insufficient"

        # Aspect breakdown
        aspect_stats: dict[str, dict[str, Any]] = {}
        for asp in ("scent", "longevity", "projection", "price_value"):
            asp_recs = [r for r in recs if asp in r["aspects"]]
            if len(asp_recs) >= 2:
                ap = sum(1 for r in asp_recs if r["aspects"][asp] == "positive")
                an = sum(1 for r in asp_recs if r["aspects"][asp] == "negative")
                apolar = ap + an
                aspect_stats[asp] = {
                    "n": len(asp_recs),
                    "pos_rate": round(ap / apolar, 3) if apolar > 0 else None,
                    "neg_count": an,
                }

        # Tag counts
        tag_counts = collections.Counter()
        for r in recs:
            for t in r["tags"]:
                tag_counts[t] += 1
        top_tags = {k: v for k, v in tag_counts.most_common(5) if v >= 2}

        # Pick 2-3 deduplicated verbatim quotes (preferring ones that directly name the perfume)
        short_nm = _short_name(name).lower()
        sorted_recs = sorted(
            recs,
            key=lambda x: (
                bool(short_nm and len(short_nm) >= 3 and short_nm in x["clause"].lower()),
                x["match_source"] == "text",
                len(x["clause"]) <= 220,
                x["engagement"],
            ),
            reverse=True,
        )
        quotes: list[dict[str, Any]] = []
        seen_q: set[str] = set()

        def try_add(r: dict[str, Any]) -> None:
            q = sanitize_quote(r["clause"])
            if len(q) < 25:
                return
            key = q[:40].lower()
            if key in seen_q:
                return
            seen_q.add(key)
            quotes.append({
                "text": q,
                "sentiment": r["sentiment"],
                "source": "YouTube" if "youtube" in r["source"] else "Reddit",
                "season": r["season"],
                "date": r["created_at"][:10],
            })

        for want in ("positive", "negative"):
            for r in sorted_recs:
                if r["sentiment"] == want:
                    try_add(r)
                    if any(q["sentiment"] == want for q in quotes):
                        break
        for r in sorted_recs:
            if len(quotes) >= 3:
                break
            try_add(r)

        return {
            "n": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_neu": n_neu,
            "raw_pos_rate": raw_pos_rate,
            "source_adj_pos_rate": source_adj_pos_rate,
            "source_adjusted": source_adjusted,
            "wilson_95_ci": [ci_low, ci_high],
            "support_tier": support_tier,
            "sources": {"youtube": src_counts["youtube"]["n"], "reddit": src_counts["reddit"]["n"]},
            "aspects": aspect_stats,
            "tags": top_tags,
            "quotes": quotes,
        }

    # Split all_time vs recent_12m
    recent_cutoff_ts = as_of_dt.timestamp() - 365 * 86400
    recent_recs = [r for r in records if r["ts"] >= recent_cutoff_ts]

    all_summary = summarize_window(records)
    recent_summary = summarize_window(recent_recs) if len(recent_recs) >= 3 else None

    prefix = "REV" if entity_type == "perfume" else "BRAND"
    card_num = entity_id.replace("PERF-", "") if entity_type == "perfume" else re.sub(r"[^A-Z0-9]", "", brand.upper())[:8]

    return {
        "card_id": f"{prefix}-{card_num}",
        "entity_id": entity_id,
        "entity_type": entity_type,
        "name": name,
        "brand": brand,
        "data_through": data_through,
        "all_time": all_summary,
        "recent_12m": recent_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-csv", type=str, default="", help="Optional external GPU sentiment/ABSA CSV keyed by (source, item_id)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not LINKS_CSV.is_file():
        raise FileNotFoundError(f"Run Step 2 first: {LINKS_CSV} not found.")

    # Load catalog metadata
    docs = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    perf_meta: dict[str, dict[str, str]] = {}
    for idx, d in enumerate(docs):
        pid = d.get("id") or f"PERF-{idx + 1:04d}"
        perf_meta[pid] = {
            "id": pid,
            "name": (d.get("name") or "").strip(),
            "brand": (d.get("brand") or "").strip(),
        }

    # Load full text + engagement from splits
    split_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for fname in SPLIT_FILES:
        with open(SPLITS_DIR / fname, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = ((r.get("source") or "").strip().lower(), (r.get("item_id") or "").strip())
                try:
                    eng = int(float(r.get("engagement") or 0))
                except ValueError:
                    eng = 0
                split_rows[key] = {
                    "text_clean": (r.get("text_clean") or "").strip(),
                    "engagement": eng,
                    "created_at": (r.get("created_at") or "").strip(),
                    "season": (r.get("season") or "").strip(),
                }

    # Optional external GPU label overrides
    ext_labels: dict[tuple[str, str], dict[str, Any]] = {}
    if args.labels_csv:
        with open(args.labels_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = ((r.get("source") or "").strip().lower(), (r.get("item_id") or "").strip())
                ext_labels[key] = r
        print(f"[Review Cards] Loaded {len(ext_labels):,} external GPU labels from {args.labels_csv}.")

    # Score every linked (review, entity) pair
    perf_records: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    brand_records: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    aspect_rows_out: list[dict[str, Any]] = []

    with open(LINKS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            src = (r.get("source") or "").strip().lower()
            iid = (r.get("item_id") or "").strip()
            split_name = r.get("split", "")
            raw = split_rows.get((src, iid))
            if not raw:
                continue
            dt = parse_iso_date(raw["created_at"])
            if not dt:
                continue
            ts = dt.timestamp()
            full_text = raw["text_clean"]
            match_src = r.get("match_source", "")
            pids = [p for p in (r.get("linked_perfume_ids") or "").split("|") if p]
            brands = [b for b in (r.get("linked_brands") or "").split("|") if b]

            # Perfume-level target-aware ABSA
            for pid in pids:
                pm = perf_meta.get(pid)
                if not pm:
                    continue
                clause = extract_target_window(full_text, [pm["name"], pm["brand"]])
                if (src, iid) in ext_labels:
                    el = ext_labels[(src, iid)]
                    sent = el.get("sentiment") or ("negative" if float(el.get("p_neg", 0.3)) >= 0.5 else "positive")
                    p_neg = float(el.get("p_neg", 0.3))
                else:
                    sent, p_neg = score_clause_sentiment(clause)
                aspects, tags = detect_aspects_and_tags(clause, sent)
                rec = {
                    "split": split_name,
                    "source": src,
                    "item_id": iid,
                    "created_at": raw["created_at"],
                    "ts": ts,
                    "season": raw["season"],
                    "engagement": raw["engagement"],
                    "match_source": match_src,
                    "sentiment": sent,
                    "p_neg": p_neg,
                    "aspects": aspects,
                    "tags": tags,
                    "clause": clause,
                }
                perf_records[pid].append(rec)
                aspect_rows_out.append({
                    "split": split_name,
                    "source": src,
                    "item_id": iid,
                    "created_at": raw["created_at"],
                    "season": raw["season"],
                    "perfume_id": pid,
                    "brand": pm["brand"],
                    "sentiment": sent,
                    "p_neg": p_neg,
                    "aspects_json": json.dumps(aspects),
                    "tags": "|".join(tags),
                })

            # Brand-level records (includes out_of_catalog_perfume rows that mention a catalog brand)
            for b in brands:
                clause = extract_target_window(full_text, [b])
                sent, p_neg = score_clause_sentiment(clause)
                aspects, tags = detect_aspects_and_tags(clause, sent)
                brand_records[b].append({
                    "split": split_name,
                    "source": src,
                    "item_id": iid,
                    "created_at": raw["created_at"],
                    "ts": ts,
                    "season": raw["season"],
                    "engagement": raw["engagement"],
                    "match_source": match_src or "brand_text",
                    "sentiment": sent,
                    "p_neg": p_neg,
                    "aspects": aspects,
                    "tags": tags,
                    "clause": clause,
                })

    # Write persisted aspect labels
    labels_out = OUT_DIR / "phase2_aspect_labels.csv"
    with open(labels_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["split", "source", "item_id", "created_at", "season", "perfume_id", "brand", "sentiment", "p_neg", "aspects_json", "tags"],
        )
        w.writeheader()
        w.writerows(aspect_rows_out)

    # Build two temporal snapshots: as-of 2025-11-30 (no test_2026) and as-of 2026-12-01 (full)
    snapshots = [
        ("2025-11-30", datetime(2025, 11, 30, 23, 59, 59, tzinfo=timezone.utc), "review_cards_2025_11_30.json"),
        ("2026-12-01", datetime(2026, 12, 1, 23, 59, 59, tzinfo=timezone.utc), "review_cards_2026_12_01.json"),
    ]

    latest_perf_cards: dict[str, dict[str, Any]] = {}
    for snap_date, snap_dt, out_name in snapshots:
        snap_ts = snap_dt.timestamp()
        cards: dict[str, dict[str, Any]] = {}
        tier_counts = collections.Counter()
        for pid, recs in perf_records.items():
            valid = [r for r in recs if r["ts"] <= snap_ts and (snap_date != "2025-11-30" or r["split"] != "test_2026")]
            if len(valid) < 3:
                continue  # minimum support rule: n < 3 suppressed at perfume level (uses brand fallback)
            pm = perf_meta[pid]
            card = aggregate_card(pid, "perfume", pm["name"], pm["brand"], valid, snap_dt, snap_date)
            if card:
                cards[pid] = card
                tier_counts[card["all_time"]["support_tier"]] += 1
        (OUT_DIR / out_name).write_text(json.dumps(cards, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Snapshot {snap_date}] Perfumes with cards (n>=3): {len(cards):,} | full(n>=5): {tier_counts['full']:,} | hedged(3-4): {tier_counts['hedged']:,}")
        if snap_date == "2026-12-01":
            latest_perf_cards = cards

    # Build Brand Cards (2026-12-01) for v0 fallback
    snap_dt_latest = datetime(2026, 12, 1, 23, 59, 59, tzinfo=timezone.utc)
    brand_cards: dict[str, dict[str, Any]] = {}
    for b, recs in brand_records.items():
        if len(recs) < 5:
            continue
        card = aggregate_card(b, "brand", b, b, recs, snap_dt_latest, "2026-12-01")
        if card:
            brand_cards[b] = card
    (OUT_DIR / "brand_cards_2026_12_01.json").write_text(json.dumps(brand_cards, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Brand Cards] Brands with cards (n>=5): {len(brand_cards):,}")

    # Compact serving file for docs/review_cards.json (used by both Colab live RAG and static GitHub Pages)
    serving_payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_through": "2026-12-01",
        "scorer": "external_gpu" if args.labels_csv else "target_aware_lexicon_v1",
        "stats": {
            "perfume_cards_total": len(latest_perf_cards),
            "perfume_cards_full": sum(1 for c in latest_perf_cards.values() if c["all_time"]["support_tier"] == "full"),
            "perfume_cards_hedged": sum(1 for c in latest_perf_cards.values() if c["all_time"]["support_tier"] == "hedged"),
            "brand_cards_total": len(brand_cards),
            "total_linked_aspect_rows": len(aspect_rows_out),
        },
        "perfumes": latest_perf_cards,
        "brands": brand_cards,
    }
    DOCS_OUT.write_text(json.dumps(serving_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = DOCS_OUT.stat().st_size / 1024
    print(f"[Done] Wrote {DOCS_OUT} ({size_kb:.1f} KB) and {labels_out}")


if __name__ == "__main__":
    main()
