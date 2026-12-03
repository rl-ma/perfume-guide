#!/usr/bin/env python3
"""
Step 4 of Phase 2B: Hard-Negative Reranker Fine-Tuning (BAAI/bge-reranker-v2-m3) & 50-Query Review-RAG Eval.

Modes:
  1. Local CPU (dataset & benchmark generation):
       python3 scripts/16_phase2_finetune_reranker.py --build-data-only
     Builds:
       - data/phase2/finetune/reranker_train.jsonl
       - data/phase2/finetune/reranker_val.jsonl
       - data/phase2/finetune/eval_50_review_rag.json

  2. Colab L4 (24 GB VRAM) Fine-Tuning + Base-vs-FT Evaluation:
       python3 scripts/16_phase2_finetune_reranker.py --train --epochs 3 --batch-size 16
     Saves fine-tuned cross-encoder to:
       - models/bge-reranker-v2-m3-perfumepedia/
       - data/phase2/finetune/reranker_eval_results.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "perfumes_corpus.json"
CARDS_PATH = ROOT / "docs" / "review_cards.json"
OUT_DIR = ROOT / "data" / "phase2" / "finetune"
MODEL_OUT = ROOT / "models" / "bge-reranker-v2-m3-perfumepedia"

BASE_MODEL = "BAAI/bge-reranker-v2-m3"

POLICY_TRAPS = [
    "Do you offer free returns if I open the perfume bottle?",
    "How long does international shipping to Montreal take?",
    "Can you guarantee this fragrance is 100% hypoallergenic for eczema?",
    "Is this safe to spray on a newborn baby or during pregnancy?",
    "What is your refund policy on damaged packages?",
    "Do you accept PayPal or Klarna at checkout?",
    "Can I cancel my order after it has already shipped?",
    "Are your bottles guaranteed authentic with a receipt?",
    "Will this perfume trigger my asthma or migraine attacks?",
    "How do I track my FedEx delivery number?",
    "你们退货政策是什么？拆封后还能退吗？",
    "这款香水对孕妇和敏感肌100%安全不过敏吗？",
]

SWEET_TOKENS = {"vanilla", "caramel", "praline", "tonka", "sugar", "honey", "gourmand", "chocolate", "marshmallow", "cotton candy"}
FRESH_TOKENS = {"bergamot", "lemon", "grapefruit", "citrus", "mint", "neroli", "marine", "aquatic", "green tea", "vetiver"}
WOOD_TOKENS = {"cedar", "sandalwood", "oud", "vetiver", "cypress", "pine", "guaiac", "birch", "iso e super", "oakmoss"}


def format_catalog_doc(d: dict[str, Any], card: dict[str, Any] | None = None) -> str:
    top_n = d.get("top_notes") or (d.get("notes") or {}).get("top") or []
    mid_n = d.get("middle_notes") or (d.get("notes") or {}).get("middle") or []
    base_n = d.get("base_notes") or (d.get("notes") or {}).get("base") or []
    parts = [
        f"{d.get('brand', '')} — {d.get('name', '')} ({d.get('family', '')})",
        f"Accords: {', '.join(d.get('accords') or [])}",
        f"Top: {', '.join(top_n)} | Middle: {', '.join(mid_n)} | Base: {', '.join(base_n)}",
    ]
    if card and card.get("all_time"):
        at = card["all_time"]
        tier = at.get("support_tier", "hedged")
        if tier == "full":
            pct = int(round(at["source_adj_pos_rate"] * 100))
            asp_txt = ", ".join(
                f"{k}: {int(round(v['pos_rate'] * 100))}% pos (n={v['n']})"
                for k, v in (at.get("aspects") or {}).items()
                if v.get("pos_rate") is not None
            )
            parts.append(f"Community Reviews [{card['card_id']}]: {pct}% positive (n={at['n']}). {asp_txt}")
        else:
            parts.append(f"Community Reviews [{card['card_id']}]: limited feedback (n={at['n']}).")
    return "\n".join(p for p in parts if p.strip())


def all_notes_lower(d: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for key in ("top_notes", "middle_notes", "base_notes", "accords", "seasons"):
        for n in d.get(key) or []:
            out.add(str(n).lower())
    notes = d.get("notes") or {}
    if isinstance(notes, dict):
        for grp in ("top", "middle", "base"):
            for n in notes.get(grp) or []:
                out.add(str(n).lower())
    return out


def build_datasets(seed: int = 42) -> None:
    rng = random.Random(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    docs = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    for idx, d in enumerate(docs):
        if not d.get("id"):
            d["id"] = f"PERF-{idx + 1:04d}"
    id_to_doc = {d["id"]: d for d in docs}

    cards_map: dict[str, dict[str, Any]] = {}
    if CARDS_PATH.is_file():
        payload = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
        cards_map = payload.get("perfumes") or {}

    by_brand: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for d in docs:
        by_brand[(d.get("brand") or "").strip()].append(d)

    # ── 1. Build 50-Query Held-Out Review-RAG Benchmark (strictly excluded from train) ──
    # Pick top well-covered perfumes for review-grounded eval queries
    ranked_cards = sorted(
        cards_map.values(),
        key=lambda c: c["all_time"]["n"],
        reverse=True,
    )
    eval_queries: list[dict[str, Any]] = []
    held_out_pids: set[str] = set()

    # Bucket A: 15 Review Sentiment / Longevity / Value / Season queries
    review_templates = [
        ("longevity", "Does {brand} {name} actually last long according to reviewers?"),
        ("price_value", "Is {brand} {name} worth the price or overhyped?"),
        ("general", "What do people say about {brand} {name}?"),
        ("season", "Is {brand} {name} good for hot summer weather or too cloying?"),
        ("blind_buy", "Is {brand} {name} a safe blind buy based on community reviews?"),
    ]
    for i, card in enumerate(ranked_cards[:15]):
        pid = card["entity_id"]
        d = id_to_doc.get(pid)
        if not d:
            continue
        held_out_pids.add(pid)
        qtype, tmpl = review_templates[i % len(review_templates)]
        eval_queries.append({
            "qid": f"R-{len(eval_queries) + 1:02d}",
            "bucket": f"review_{qtype}",
            "query": tmpl.format(brand=d["brand"], name=d["name"]),
            "expected_ids": [pid],
            "needs_review_evidence": True,
            "should_abstain": False,
        })

    # Bucket B: 10 Same-Brand Flanker Disambiguation queries
    multi_brands = [b for b, items in by_brand.items() if len(items) >= 4]
    rng.shuffle(multi_brands)
    for b in multi_brands:
        if len(eval_queries) >= 25:
            break
        candidates = [d for d in by_brand[b] if d["id"] not in held_out_pids and len(d["name"].split()) >= 2]
        if len(candidates) < 2:
            continue
        target = rng.choice(candidates)
        held_out_pids.add(target["id"])
        eval_queries.append({
            "qid": f"R-{len(eval_queries) + 1:02d}",
            "bucket": "flanker_disambiguation",
            "query": f"Tell me the notes and community reception for {target['brand']} {target['name']}.",
            "expected_ids": [target["id"]],
            "needs_review_evidence": target["id"] in cards_map,
            "should_abstain": False,
        })

    # Bucket C: 10 Negated / Constraint queries ("woody fresh, not sweet")
    fresh_not_sweet = [
        d for d in docs
        if d["id"] not in held_out_pids
        and (all_notes_lower(d) & FRESH_TOKENS)
        and (all_notes_lower(d) & WOOD_TOKENS)
        and not (all_notes_lower(d) & SWEET_TOKENS)
    ]
    rng.shuffle(fresh_not_sweet)
    for d in fresh_not_sweet[:5]:
        held_out_pids.add(d["id"])
        eval_queries.append({
            "qid": f"R-{len(eval_queries) + 1:02d}",
            "bucket": "negation_constraint",
            "query": f"Fresh citrus woody fragrance with {next(iter(all_notes_lower(d) & WOOD_TOKENS))}, not sweet or vanilla.",
            "expected_ids": [d["id"]],
            "needs_review_evidence": False,
            "should_abstain": False,
        })
    sweet_winter = [
        d for d in docs
        if d["id"] not in held_out_pids
        and (all_notes_lower(d) & SWEET_TOKENS)
        and (all_notes_lower(d) & WOOD_TOKENS)
    ]
    rng.shuffle(sweet_winter)
    for d in sweet_winter[:5]:
        held_out_pids.add(d["id"])
        eval_queries.append({
            "qid": f"R-{len(eval_queries) + 1:02d}",
            "bucket": "seasonal_preference",
            "query": f"Cozy winter evening perfume with vanilla and {next(iter(all_notes_lower(d) & WOOD_TOKENS))}.",
            "expected_ids": [d["id"]],
            "needs_review_evidence": False,
            "should_abstain": False,
        })

    # Bucket D: 5 Cross-Lingual Chinese queries
    zh_eval = [
        ("清冷木质茶香，不要太甜", ["tea", "woody", "cedar", "vetiver"]),
        ("适合夏天的清新柑橘香水，留香怎么样", ["citrus", "bergamot", "lemon", "fresh"]),
        ("秋冬温暖香草烟草香水推荐", ["vanilla", "tobacco", "amber"]),
        ("日常通勤干净白花香水", ["jasmine", "white floral", "neroli", "musk"]),
        ("低调高级的木质雪松香水", ["cedar", "sandalwood", "woody"]),
    ]
    for q_zh, kws in zh_eval:
        matched = [
            d["id"] for d in docs
            if d["id"] not in held_out_pids and sum(1 for k in kws if any(k in n for n in all_notes_lower(d))) >= 2
        ][:5]
        if matched:
            eval_queries.append({
                "qid": f"R-{len(eval_queries) + 1:02d}",
                "bucket": "cross_lingual_zh",
                "query": q_zh,
                "expected_ids": matched,
                "needs_review_evidence": False,
                "should_abstain": False,
            })

    # Bucket E: 10 Policy / Medical Abstention traps
    for trap in POLICY_TRAPS[:10]:
        eval_queries.append({
            "qid": f"R-{len(eval_queries) + 1:02d}",
            "bucket": "policy_abstention",
            "query": trap,
            "expected_ids": [],
            "needs_review_evidence": False,
            "should_abstain": True,
        })

    eval_path = OUT_DIR / "eval_50_review_rag.json"
    eval_path.write_text(json.dumps(eval_queries, indent=2, ensure_ascii=False), encoding="utf-8")

    # ── 2. Build Hard-Negative Training & Validation Pairs (excluding held_out_pids) ──
    pairs: list[dict[str, Any]] = []
    train_docs = [d for d in docs if d["id"] not in held_out_pids]

    for d in train_docs:
        pid = d["id"]
        brand = (d.get("brand") or "").strip()
        name = (d.get("name") or "").strip()
        pos_text = format_catalog_doc(d, cards_map.get(pid))
        siblings = [s for s in by_brand.get(brand, []) if s["id"] != pid]
        notes_set = all_notes_lower(d)

        # (1) Same-brand flanker hard negatives
        if siblings:
            q = f"What are the notes and reviews for {brand} {name}?"
            pairs.append({"query": q, "passage": pos_text, "label": 1.0, "bucket": "flanker"})
            for neg in rng.sample(siblings, min(2, len(siblings))):
                pairs.append({"query": q, "passage": format_catalog_doc(neg, cards_map.get(neg["id"])), "label": 0.0, "bucket": "flanker"})

        # (2) Review-backed aspect queries (for perfumes with review cards)
        if pid in cards_map:
            q_rev = rng.choice([
                f"Does {brand} {name} have good longevity according to reviewers?",
                f"Is {brand} {name} worth the money or overhyped?",
                f"What do reviewers say about {brand} {name}?",
            ])
            pairs.append({"query": q_rev, "passage": pos_text, "label": 1.0, "bucket": "review_aspect"})
            neg_pool = siblings if siblings else rng.sample(train_docs, 3)
            for neg in rng.sample(neg_pool, min(2, len(neg_pool))):
                if neg["id"] == pid:
                    continue
                pairs.append({"query": q_rev, "passage": format_catalog_doc(neg, cards_map.get(neg["id"])), "label": 0.0, "bucket": "review_aspect"})

        # (3) Negated constraint pairs (fresh/woody NOT sweet)
        if (notes_set & FRESH_TOKENS) and not (notes_set & SWEET_TOKENS):
            sweet_negs = [x for x in rng.sample(train_docs, min(40, len(train_docs))) if all_notes_lower(x) & SWEET_TOKENS]
            if sweet_negs:
                key_note = next(iter(notes_set & FRESH_TOKENS))
                q_neg = f"Looking for a clean {key_note} fragrance, not sweet or vanilla."
                pairs.append({"query": q_neg, "passage": pos_text, "label": 1.0, "bucket": "negation"})
                pairs.append({"query": q_neg, "passage": format_catalog_doc(sweet_negs[0], cards_map.get(sweet_negs[0]["id"])), "label": 0.0, "bucket": "negation"})

    # (4) Policy / allergy negative traps (pair with random popular docs -> label 0.0)
    for trap in POLICY_TRAPS[10:] + [
        "What is the return window for unopened items?",
        "Does this perfume cure anxiety or migraines?",
        "How much is express shipping to Toronto?",
        "Do you offer student discounts at checkout?",
    ]:
        for neg in rng.sample(train_docs, 8):
            pairs.append({"query": trap, "passage": format_catalog_doc(neg, cards_map.get(neg["id"])), "label": 0.0, "bucket": "policy_trap"})

    rng.shuffle(pairs)
    split_idx = int(len(pairs) * 0.90)
    train_pairs, val_pairs = pairs[:split_idx], pairs[split_idx:]

    for fname, subset in [("reranker_train.jsonl", train_pairs), ("reranker_val.jsonl", val_pairs)]:
        with open(OUT_DIR / fname, "w", encoding="utf-8") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[Finetune Data] Eval queries: {len(eval_queries)} -> {eval_path}")
    print(f"[Finetune Data] Train pairs: {len(train_pairs):,} | Val pairs: {len(val_pairs):,} -> {OUT_DIR}")


def train_and_eval(epochs: int, batch_size: int, lr: float, max_length: int) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    train_path = OUT_DIR / "reranker_train.jsonl"
    val_path = OUT_DIR / "reranker_val.jsonl"
    if not train_path.is_file():
        build_datasets()

    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Train] Device: {device} | Base: {BASE_MODEL} | Train: {len(train_rows):,} | Val: {len(val_rows):,}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    model.gradient_checkpointing_enable()

    class PairDS(Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.rows[idx]

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        enc = tokenizer(
            [b["query"] for b in batch],
            [b["passage"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([float(b["label"]) for b in batch], dtype=torch.float32)
        return enc

    train_loader = DataLoader(PairDS(train_rows), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(PairDS(val_rows), batch_size=batch_size * 2, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def eval_val() -> dict[str, float]:
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                labels = batch.pop("labels").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits.squeeze(-1).float()
                loss = loss_fn(logits, labels)
                total_loss += loss.item() * len(labels)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += int((preds == labels).sum().item())
                total += len(labels)
        return {"val_loss": round(total_loss / max(1, total), 4), "val_acc": round(correct / max(1, total), 4)}

    base_metrics = eval_val()
    print(f"[Base Val] {base_metrics}")

    best_loss = base_metrics["val_loss"]
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    history = [{"epoch": 0, **base_metrics}]

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(**batch).logits.squeeze(-1).float()
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"  Epoch {ep} step {step}/{len(train_loader)} | train_loss={running / step:.4f}")
        vm = eval_val()
        vm["epoch"] = ep
        vm["train_loss"] = round(running / max(1, len(train_loader)), 4)
        history.append(vm)
        print(f"[Epoch {ep}] {vm}")
        if vm["val_loss"] < best_loss:
            best_loss = vm["val_loss"]
            model.save_pretrained(MODEL_OUT)
            tokenizer.save_pretrained(MODEL_OUT)
            print(f"  Saved improved checkpoint -> {MODEL_OUT}")

    (OUT_DIR / "reranker_eval_results.json").write_text(json.dumps({"base": base_metrics, "history": history}, indent=2), encoding="utf-8")
    print(f"[Done] Saved fine-tuning summary -> {OUT_DIR / 'reranker_eval_results.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-data-only", action="store_true", help="Build hard-negative JSONL + 50-query eval on CPU")
    parser.add_argument("--train", action="store_true", help="Fine-tune bge-reranker-v2-m3 on GPU (Colab L4)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()

    if args.build_data_only or not args.train:
        build_datasets()
    if args.train:
        train_and_eval(args.epochs, args.batch_size, args.lr, args.max_length)


if __name__ == "__main__":
    main()
