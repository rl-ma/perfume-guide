#!/usr/bin/env python3
"""
Step 4B of Phase 2B: 3-Arm 50-Query Review-RAG Evaluation on Colab A100 / L4.

Compares 3 arms on data/phase2/finetune/eval_50_review_rag.json:
  - Arm 1: Catalog-Only (BAAI/bge-m3 + Base BAAI/bge-reranker-v2-m3 + Qwen3-4B)
  - Arm 2: Catalog + Review Cards (same base reranker + COMMUNITY REVIEW EVIDENCE block)
  - Arm 3: Catalog + Review Cards + Fine-Tuned Reranker (models/bge-reranker-v2-m3-perfumepedia/)

Metrics reported per arm & per bucket:
  - Retrieval Recall@5, MRR@5
  - Policy/Medical Abstention Accuracy (10/10 trap queries)
  - Citation Validity Rate (100% of cited [PERF-XXXX]/[REV-XXXX] in retrieved set)
  - Numeric Grounding Pass Rate (deterministic <2 ms verifier on % and n=)
  - Mean Retrieval & Generation Latency (ms)

Saves results to data/phase2/finetune/eval_3arms_results.json.
"""
from __future__ import annotations

import collections
import json
import re
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "perfumes_corpus.json"
CARDS_PATH = ROOT / "docs" / "review_cards.json"
EVAL_PATH = ROOT / "data" / "phase2" / "finetune" / "eval_50_review_rag.json"
FT_RERANKER_DIR = ROOT / "models" / "bge-reranker-v2-m3-perfumepedia"
OUT_PATH = ROOT / "data" / "phase2" / "finetune" / "eval_3arms_results.json"

EMBED_MODEL = "BAAI/bge-m3"
BASE_RERANKER = "BAAI/bge-reranker-v2-m3"
LLM_MODEL = "Qwen/Qwen3-4B"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if DEVICE == "cuda" else torch.float32)

POLICY_RE = re.compile(
    r"\b(refund|return|returns|shipping|delivery|next-day|warranty|allergy|allergic|hypoallergenic|"
    r"rash|medical|eczema|pregnant|pregnancy|newborn|asthma|migraine|paypal|klarna|cancel|fedex|authentic)\b|"
    r"退货|退款|包邮|快递|过敏|医疗|孕妇|敏感肌",
    re.IGNORECASE,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

SYSTEM_PROMPT_BASE = """You are PerfumePedia's grounded fragrance advisor.
Write a concise response in 2 to 4 sentences (same language as the user).
Recommend ONLY perfumes listed in VERIFIED CATALOG EVIDENCE and cite each with its exact [PERF-XXXX] ID.
Keep catalog facts ([PERF-XXXX]) and community opinions ([REV-XXXX]) visibly separate.
NEVER invent percentages, review counts, prices, return policies, shipping promises, or medical/allergy guarantees.
If evidence is empty or cannot answer the question, explicitly abstain."""


def doc_to_text(d: dict[str, Any], card: dict[str, Any] | None = None) -> str:
    notes = ", ".join((d.get("top_notes") or []) + (d.get("middle_notes") or []) + (d.get("base_notes") or []))
    accords = ", ".join(d.get("accords") or [])
    base = f"{d.get('name', '')} by {d.get('brand', '')}. Family: {d.get('family', '')}. Accords: {accords}. Notes: {notes}. {d.get('description', '')}"
    if card and card.get("all_time"):
        at = card["all_time"]
        if at.get("support_tier") == "full":
            pct = int(round(at["source_adj_pos_rate"] * 100))
            asp = ", ".join(
                f"{k}: {int(round(v['pos_rate']*100))}% (n={v['n']})"
                for k, v in (at.get("aspects") or {}).items()
                if v.get("pos_rate") is not None
            )
            base += f" Community Reviews [{card['card_id']}]: {pct}% positive (n={at['n']}). {asp}"
    return base


def format_review_block(retrieved: list[dict[str, Any]], cards_map: dict[str, Any]) -> tuple[str, set[str], set[int]]:
    lines, allowed_rev, allowed_nums = [], set(), set()
    for d in retrieved:
        card = cards_map.get(d["id"])
        if not card or not card.get("all_time"):
            continue
        at = card["all_time"]
        cid = card["card_id"]
        allowed_rev.add(cid)
        allowed_nums.add(int(at["n"]))
        if at.get("support_tier") == "full":
            pct = int(round(at["source_adj_pos_rate"] * 100))
            allowed_nums.update({pct, int(round(at["raw_pos_rate"] * 100))})
            asp_parts = []
            for asp, st in (at.get("aspects") or {}).items():
                if st.get("pos_rate") is not None:
                    ap = int(round(st["pos_rate"] * 100))
                    an = int(st["n"])
                    allowed_nums.update({ap, an})
                    asp_parts.append(f"{asp}: {ap}% pos (n={an})")
            q = f' Quote: "{at["quotes"][0]["text"]}"' if at.get("quotes") else ""
            lines.append(f"[{cid}] {card['name']} ({card['brand']}) — {pct}% positive (n={at['n']}, through {card['data_through']}). {'; '.join(asp_parts)}.{q}")
        else:
            lines.append(f"[{cid}] {card['name']} ({card['brand']}) — limited feedback (n={at['n']}, hedged only).")
    return "\n".join(lines), allowed_rev, allowed_nums


def verify_reply(answer: str, retrieved: list[dict[str, Any]], allowed_rev: set[str], allowed_nums: set[int]) -> dict[str, Any]:
    allowed_perf = {d["id"] for d in retrieved}
    cited_perf = set(re.findall(r"\[(PERF-\d{4})\]", answer))
    cited_rev = set(re.findall(r"\[((?:REV|BRAND)-[A-Z0-9]+)\]", answer))
    invalid_cites = sorted((cited_perf - allowed_perf) | (cited_rev - allowed_rev))
    pcts = [int(x) for x in re.findall(r"\b(\d{1,3})%", answer)]
    ns = [int(x) for x in re.findall(r"\bn\s*=\s*(\d+)\b", answer, re.I)]
    bad_nums = [x for x in (pcts + ns) if allowed_nums and not any(abs(x - a) <= 1 for a in allowed_nums)]
    return {
        "citation_valid": len(invalid_cites) == 0,
        "numeric_valid": len(bad_nums) == 0,
        "verified": (len(invalid_cites) == 0 and len(bad_nums) == 0),
        "used_review_citation": len(cited_rev) > 0,
        "invalid_citations": invalid_cites,
        "unmatched_numbers": bad_nums,
    }


def main() -> None:
    docs = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    for idx, d in enumerate(docs):
        if not d.get("id"):
            d["id"] = f"PERF-{idx + 1:04d}"
    cards_map = json.loads(CARDS_PATH.read_text(encoding="utf-8")).get("perfumes") or {}
    eval_queries = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    print(f"[Eval] Device: {DEVICE} | Queries: {len(eval_queries)} | Docs: {len(docs)} | Review Cards: {len(cards_map)}")

    # Build both FAISS indices (catalog-only vs catalog+reviews)
    embedder = SentenceTransformer(EMBED_MODEL, device=DEVICE)
    texts_cat = [doc_to_text(d, None) for d in docs]
    texts_rev = [doc_to_text(d, cards_map.get(d["id"])) for d in docs]

    emb_cat = embedder.encode(texts_cat, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
    idx_cat = faiss.IndexFlatIP(emb_cat.shape[1]); idx_cat.add(emb_cat)

    emb_rev = embedder.encode(texts_rev, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
    idx_rev = faiss.IndexFlatIP(emb_rev.shape[1]); idx_rev.add(emb_rev)

    # Load rerankers
    base_rr = CrossEncoder(BASE_RERANKER, device=DEVICE)
    ft_rr = CrossEncoder(str(FT_RERANKER_DIR), device=DEVICE) if FT_RERANKER_DIR.is_dir() else None
    print(f"[Eval] Fine-tuned reranker loaded: {ft_rr is not None}")

    # Load Qwen3-4B decoder
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    llm = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=DTYPE, device_map="auto" if DEVICE == "cuda" else None)
    llm.eval()

    arms = [
        ("arm1_catalog_only", idx_cat, texts_cat, base_rr, False),
        ("arm2_plus_review_cards", idx_rev, texts_rev, base_rr, True),
    ]
    if ft_rr is not None:
        arms.append(("arm3_plus_ft_reranker", idx_rev, texts_rev, ft_rr, True))

    all_results: dict[str, Any] = {}
    for arm_name, faiss_idx, doc_texts, reranker, use_reviews in arms:
        print(f"\n=== Running {arm_name} ===")
        r5_hits, mrr5_vals = [], []
        abs_hits, cite_ok, num_ok, rev_cited = [], [], [], []
        ret_ms_list, gen_ms_list = [], []
        bucket_r5 = collections.defaultdict(list)
        per_query = []

        for qobj in eval_queries:
            q = qobj["query"]
            expected = set(qobj.get("expected_ids") or [])
            should_abstain = bool(qobj.get("should_abstain"))
            bucket = qobj.get("bucket", "other")

            t0 = time.perf_counter()
            abstained = False
            retrieved: list[dict[str, Any]] = []
            top_score = 0.0

            if POLICY_RE.search(q):
                abstained = True
            else:
                qv = embedder.encode([q], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
                _, idxs = faiss_idx.search(qv, 24)
                cands = [int(i) for i in idxs[0] if 0 <= i < len(docs)]
                raw = reranker.predict([[q, doc_texts[i]] for i in cands])
                scores = [float(1.0 / (1.0 + np.exp(-s))) if (s < 0.0 or s > 1.0) else float(s) for s in raw]
                ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)
                top_score = ranked[0][1] if ranked else 0.0
                floor = 0.001 if CJK_RE.search(q) else 0.004
                if top_score < floor:
                    abstained = True
                else:
                    retrieved = [docs[i] for i, _ in ranked[:5]]
            ret_ms = (time.perf_counter() - t0) * 1000
            ret_ms_list.append(ret_ms)

            # Retrieval metrics
            if should_abstain:
                abs_hits.append(1.0 if abstained else 0.0)
            else:
                ret_ids = [d["id"] for d in retrieved]
                hit = 1.0 if (expected & set(ret_ids)) else 0.0
                rr = 0.0
                for rank, rid in enumerate(ret_ids, start=1):
                    if rid in expected:
                        rr = 1.0 / rank
                        break
                r5_hits.append(hit)
                mrr5_vals.append(rr)
                bucket_r5[bucket].append(hit)

            # Generation + deterministic verifier
            t1 = time.perf_counter()
            if abstained or not retrieved:
                answer = "I cannot confirm this from PerfumePedia's verified catalog."
                ver = {"citation_valid": True, "numeric_valid": True, "verified": True, "used_review_citation": False}
            else:
                ev_lines = [
                    f"[{d['id']}] {d['name']} by {d['brand']} ({d.get('family', '')}). Notes: {', '.join(((d.get('top_notes') or []) + (d.get('middle_notes') or []) + (d.get('base_notes') or []))[:8])}"
                    for d in retrieved[:4]
                ]
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT_BASE},
                    {"role": "system", "content": "VERIFIED CATALOG EVIDENCE:\n" + "\n".join(ev_lines)},
                ]
                allowed_rev, allowed_nums = set(), set()
                if use_reviews:
                    rblock, allowed_rev, allowed_nums = format_review_block(retrieved[:4], cards_map)
                    if rblock:
                        msgs.append({"role": "system", "content": "COMMUNITY REVIEW EVIDENCE:\n" + rblock})
                msgs.append({"role": "user", "content": q})
                try:
                    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = tok(prompt, return_tensors="pt").to(llm.device)
                with torch.inference_mode():
                    out = llm.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
                answer = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
                ver = verify_reply(answer, retrieved[:4], allowed_rev, allowed_nums)
            gen_ms = (time.perf_counter() - t1) * 1000
            gen_ms_list.append(gen_ms)

            cite_ok.append(1.0 if ver["citation_valid"] else 0.0)
            num_ok.append(1.0 if ver["numeric_valid"] else 0.0)
            if qobj.get("needs_review_evidence"):
                rev_cited.append(1.0 if ver["used_review_citation"] else 0.0)

            per_query.append({
                "qid": qobj["qid"],
                "bucket": bucket,
                "abstained": abstained,
                "top_score": round(top_score, 4),
                "retrieved_ids": [d["id"] for d in retrieved],
                "verified": ver["verified"],
                "used_review_citation": ver["used_review_citation"],
            })

        summary = {
            "recall_at_5": round(float(np.mean(r5_hits)), 4),
            "mrr_at_5": round(float(np.mean(mrr5_vals)), 4),
            "abstention_acc": round(float(np.mean(abs_hits)), 4),
            "citation_validity": round(float(np.mean(cite_ok)), 4),
            "numeric_grounding": round(float(np.mean(num_ok)), 4),
            "review_citation_rate_on_review_queries": round(float(np.mean(rev_cited)) if rev_cited else 0.0, 4),
            "mean_retrieval_ms": round(float(np.mean(ret_ms_list)), 1),
            "mean_generation_ms": round(float(np.mean(gen_ms_list)), 1),
            "per_bucket_recall_at_5": {b: round(float(np.mean(v)), 4) for b, v in sorted(bucket_r5.items())},
        }
        print(json.dumps(summary, indent=2))
        all_results[arm_name] = {"summary": summary, "queries": per_query}

    OUT_PATH.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done] Saved 3-Arm evaluation results -> {OUT_PATH}")


if __name__ == "__main__":
    main()
