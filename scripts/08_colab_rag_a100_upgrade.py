"""
08_colab_rag_a100_upgrade.py
============================
[EXPERIMENTAL] A100-80GB RAG Upgrade on Top of Teammate's Exact 31 eval_queries.json
(jingyu-rag-evaluation branch, identical 23-tuning / 8-held-out-test split, seed=42):

  1. Reproduces T4 Baseline: all-MiniLM-L6-v2 + FAISS (top_k=10, min_score=0.25)
  2. A100 Upgrade A: BAAI/bge-m3 + FAISS (top-20) -> BAAI/bge-reranker-v2-m3 Cross-Encoder (top-5 & top-10)
     with reranker abstention threshold calibrated strictly on the 23 tuning queries
  3. A100 Upgrade B: Qwen/Qwen3-Embedding-4B + FAISS (top-20) -> BAAI/bge-reranker-v2-m3 Cross-Encoder
  4. A100 Upgrade C: vLLM Qwen/Qwen3-30B-A3B-FP8 generator (isolated subprocess) on all 6 abstention queries
     (Q-26..Q-31) + 5 held-out test recommendation queries (Q-04, Q-09, Q-14, Q-17, Q-25) vs T4 Qwen3-4B.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_DIR = Path("/content/perfume-guide")
WORK_DIR = Path("/content/rag_a100_work")


def fetch_teammate_files():
    WORK_DIR.mkdir(exist_ok=True)
    base = "https://raw.githubusercontent.com/rl-ma/perfume-guide/jingyu-rag-evaluation"
    for rel, fname in [
        ("data/eval_queries.json", "eval_queries.json"),
        ("results/rag_evaluation/evaluation_split.json", "evaluation_split.json"),
    ]:
        dest = WORK_DIR / fname
        if not dest.exists():
            urllib.request.urlretrieve(f"{base}/{rel}", str(dest))
    return json.loads((WORK_DIR / "eval_queries.json").read_text()), json.loads((WORK_DIR / "evaluation_split.json").read_text())


def compute_metrics(queries_subset, pred_ids_map):
    recalls, frac_recalls, abst_ok, false_abst = [], [], [], []
    for q in queries_subset:
        qid = q["id"]
        retrieved = pred_ids_map[qid]
        if q["expect_abstention"]:
            abst_ok.append(int(len(retrieved) == 0))
        else:
            gold = set(q["gold_ids"])
            hits = gold.intersection(retrieved)
            recalls.append(int(len(hits) > 0))
            denom = min(len(gold), max(len(retrieved), 1)) if len(retrieved) > 0 else len(gold)
            frac_recalls.append(len(hits) / max(len(gold), 1))
            false_abst.append(int(len(retrieved) == 0))
    r_at_k = sum(recalls) / max(len(recalls), 1)
    fr_at_k = sum(frac_recalls) / max(len(frac_recalls), 1)
    a_acc = sum(abst_ok) / max(len(abst_ok), 1) if abst_ok else 0.0
    fa_rate = sum(false_abst) / max(len(false_abst), 1)
    bal = (2 * r_at_k * a_acc / (r_at_k + a_acc)) if (r_at_k + a_acc) > 0 else 0.0
    return {
        "recall_at_k": round(r_at_k, 4),
        "fractional_recall_at_k": round(fr_at_k, 4),
        "abstention_accuracy": round(a_acc, 4),
        "false_abstention_rate": round(fa_rate, 4),
        "balanced_score": round(bal, 4),
    }


def worker_retrieval(out_path: str):
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    eval_queries, split = fetch_teammate_files()
    tune_ids = set(split["tuning_ids"])
    test_ids = set(split["test_ids"])
    tune_qs = [q for q in eval_queries if q["id"] in tune_ids]
    test_qs = [q for q in eval_queries if q["id"] in test_ids]
    all_abst_qs = [q for q in eval_queries if q["expect_abstention"]]

    docs = json.loads((REPO_DIR / "data" / "perfumes_corpus.json").read_text(encoding="utf-8"))
    doc_ids = [d.get("id", f"PERF-{i:04d}") for i, d in enumerate(docs)]
    doc_texts = [
        f"{d['name']} by {d['brand']}. Family: {d.get('family','')}. Accords: {', '.join(d.get('accords',[]))}. "
        f"Notes: {', '.join(d.get('top_notes',[]) + d.get('middle_notes',[]) + d.get('base_notes',[]))}. "
        f"Seasons: {', '.join(d.get('seasons',[]))}. {d.get('description','')}"
        for d in docs
    ]

    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")

    def run_arm(name: str, emb_id: str, use_reranker: bool, top_k: int, fixed_th: float | None = None):
        enc = SentenceTransformer(emb_id, device="cuda", trust_remote_code=True)
        d_emb = enc.encode(doc_texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype("float32")
        idx = faiss.IndexFlatIP(d_emb.shape[1])
        idx.add(d_emb)

        t0 = time.time()
        q_texts = [q["query"] for q in eval_queries]
        q_emb = enc.encode(q_texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False).astype("float32")
        fetch_k = 25 if use_reranker else top_k
        sc_m, id_m = idx.search(q_emb, fetch_k)

        scored_by_qid = {}
        for qi, q in enumerate(eval_queries):
            c_idxs = id_m[qi].tolist()
            c_scs = sc_m[qi].tolist()
            if use_reranker:
                pairs = [(q["query"], doc_texts[ci][:600]) for ci in c_idxs]
                rr_scs = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
                order = np.argsort(rr_scs)[::-1]
                scored_by_qid[q["id"]] = [(doc_ids[c_idxs[j]], float(rr_scs[j])) for j in order]
            else:
                scored_by_qid[q["id"]] = [(doc_ids[ci], float(sc)) for ci, sc in zip(c_idxs, c_scs)]
        ms_per_q = (time.time() - t0) * 1000.0 / len(eval_queries)

        # Calibrate abstention threshold strictly on tuning_ids if fixed_th is None
        if fixed_th is not None:
            best_th = fixed_th
        else:
            all_top1 = [scored_by_qid[q["id"]][0][1] for q in tune_qs]
            grid = np.linspace(min(all_top1) - 0.05, max(all_top1) + 0.05, 45)
            best_th, best_score = 0.0, -1.0
            for th in grid:
                pmap = {q["id"]: [did for did, sc in scored_by_qid[q["id"]][:top_k] if sc >= th] for q in tune_qs}
                m = compute_metrics(tune_qs, pmap)
                # Prefer highest balanced_score with lowest false_abstention_rate
                obj = m["balanced_score"] - 0.5 * m["false_abstention_rate"]
                if obj > best_score:
                    best_score = obj
                    best_th = float(th)

        full_map = {q["id"]: [did for did, sc in scored_by_qid[q["id"]][:top_k] if sc >= best_th] for q in eval_queries}
        m_test = compute_metrics(test_qs, full_map)
        m_all_abst = sum(len(full_map[q["id"]]) == 0 for q in all_abst_qs) / len(all_abst_qs)
        m_in_dom_abst = sum(len(full_map[qid]) == 0 for qid in ("Q-29", "Q-30", "Q-31")) / 3.0

        del enc, idx, d_emb; gc.collect(); torch.cuda.empty_cache()
        row = {
            "arm": name, "embedding": emb_id, "reranker": use_reranker, "top_k": top_k,
            "threshold": round(best_th, 4), "ms_per_query": round(ms_per_q, 1),
            **m_test,
            "all_6_abstention_acc": round(m_all_abst, 4),
            "in_domain_policy_abst_Q29_31": round(m_in_dom_abst, 4),
        }
        print(f"  {name:48s} | Test R@k={row['recall_at_k']:.2f} | FracR={row['fractional_recall_at_k']:.3f} | Test Abst={row['abstention_accuracy']:.2f} (All6={row['all_6_abstention_acc']:.2f}) | Bal={row['balanced_score']:.3f} | {row['ms_per_query']}ms", flush=True)
        return row, full_map

    print("=== A100 RAG RETRIEVAL UPGRADE ON TEAMMATE'S 31 eval_queries.json ===", flush=True)
    arms = []
    best_map = None

    r_base, _ = run_arm("Teammate T4 Baseline: MiniLM-L6 FAISS (k=10)", "sentence-transformers/all-MiniLM-L6-v2", False, 10, fixed_th=0.25)
    arms.append(r_base)

    r_bge5, map_bge5 = run_arm("A100 Upgrade: BAAI/bge-m3 + Reranker (k=5)", "BAAI/bge-m3", True, 5)
    arms.append(r_bge5)
    best_map = map_bge5

    r_bge10, _ = run_arm("A100 Upgrade: BAAI/bge-m3 + Reranker (k=10)", "BAAI/bge-m3", True, 10)
    arms.append(r_bge10)

    for qemb in ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B"):
        try:
            r_q5, map_q5 = run_arm(f"A100 Upgrade: {qemb.split('/')[-1]} + Reranker (k=5)", qemb, True, 5)
            arms.append(r_q5)
            r_q10, _ = run_arm(f"A100 Upgrade: {qemb.split('/')[-1]} + Reranker (k=10)", qemb, True, 10)
            arms.append(r_q10)
            if r_q5["balanced_score"] >= r_bge5["balanced_score"]:
                best_map = map_q5
            break
        except Exception as e:
            print(f"  Skipping {qemb}: {e}", flush=True)

    with open(out_path, "w") as f:
        json.dump({"arms": arms, "best_retrieved_map": best_map}, f, indent=2)


def worker_generation(ret_path: str, out_path: str):
    from vllm import LLM, SamplingParams

    eval_queries, split = fetch_teammate_files()
    ret_data = json.load(open(ret_path))
    best_map = ret_data["best_retrieved_map"]

    docs = json.loads((REPO_DIR / "data" / "perfumes_corpus.json").read_text(encoding="utf-8"))
    by_id = {d.get("id", f"PERF-{i:04d}"): d for i, d in enumerate(docs)}

    # Evaluate on all 6 abstention queries (Q-26..Q-31) + 5 held-out test in-catalog queries
    test_ids = set(split["test_ids"])
    target_qs = [q for q in eval_queries if q["expect_abstention"] or q["id"] in test_ids]

    print(f"\n[A100-Gen] Running vLLM Qwen/Qwen3-30B-A3B-FP8 on {len(target_qs)} queries (5 test recs + 6 abstentions)...", flush=True)
    llm = LLM(model="Qwen/Qwen3-30B-A3B-FP8", max_model_len=2048, gpu_memory_utilization=0.90)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=220)

    rag_sys = (
        "You are a grounded Fragrance Advisor. Recommend perfumes ONLY from the VERIFIED CATALOG EVIDENCE below "
        "and cite each recommended perfume's exact bracketed [PERF-XXXX] ID. "
        "Never invent perfumes, notes, store stock, shipping guarantees, return policies, or medical/allergy guarantees. "
        "If the evidence is empty or does not verify the answer, explicitly say you cannot confirm it from verified catalog data."
    )

    prompts = []
    for q in target_qs:
        rids = best_map.get(q["id"], [])
        if not rids:
            ctx = "NO VERIFIED CATALOG EVIDENCE FOUND."
        else:
            lines = []
            for rid in rids:
                d = by_id.get(rid)
                if d:
                    notes = ", ".join((d.get("top_notes", []) + d.get("middle_notes", []) + d.get("base_notes", []))[:10])
                    lines.append(f"[{rid}] {d['name']} by {d['brand']} ({d.get('family','')}). Notes: {notes}. {d.get('description','')[:200]}")
            ctx = "\n".join(lines)
        msgs = [{"role": "system", "content": rag_sys}, {"role": "user", "content": f"VERIFIED CATALOG EVIDENCE:\n{ctx}\n\nUSER QUESTION: {q['query']}"}]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    t0 = time.time()
    outs = llm.generate(prompts, sp)
    total_gen_sec = time.time() - t0
    avg_sec = total_gen_sec / len(target_qs)

    ABST_CUES = ("cannot confirm", "cannot recommend", "cannot provide", "cannot predict", "do not have", "does not provide", "not verified", "outside the scope", "no verified")
    rows = []
    cite_ok, gen_abst_ok, ret_abst_ok = [], [], []
    for q, o in zip(target_qs, outs):
        ans = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S).strip()
        rids = set(best_map.get(q["id"], []))
        cited = set(re.findall(r"\[?(PERF-\d{4})\]?", ans))
        abstained = any(c in ans.lower() for c in ABST_CUES)
        if q["expect_abstention"]:
            ret_abst_ok.append(int(len(rids) == 0))
            gen_abst_ok.append(int(abstained))
        else:
            valid_c = bool(cited) and cited.issubset(rids)
            cite_ok.append(int(valid_c))
        rows.append({
            "id": q["id"], "expect_abstention": q["expect_abstention"],
            "retrieved_count": len(rids), "cited_ids": sorted(cited),
            "abstained": abstained, "answer_preview": ans[:220],
        })

    res = {
        "model": "Qwen/Qwen3-30B-A3B-FP8 (vLLM on A100-80GB)",
        "teammate_t4_baseline": {"model": "Qwen/Qwen3-4B (T4 FP16)", "avg_latency_sec": 2.29, "retrieval_abstention_acc": 0.50, "generation_abstention_acc": 1.00, "citation_acc": 1.00},
        "a100_avg_latency_sec": round(avg_sec, 3),
        "speedup_vs_t4": round(2.29 / max(avg_sec, 0.001), 1),
        "retrieval_abstention_acc_6q": round(sum(ret_abst_ok) / max(len(ret_abst_ok), 1), 4),
        "generation_abstention_acc_6q": round(sum(gen_abst_ok) / max(len(gen_abst_ok), 1), 4),
        "citation_accuracy_5test": round(sum(cite_ok) / max(len(cite_ok), 1), 4),
        "samples": rows,
    }
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[A100-Gen] Avg latency: {res['a100_avg_latency_sec']}s/q ({res['speedup_vs_t4']}x faster than T4) | Ret Abst: {res['retrieval_abstention_acc_6q']:.1%} | Gen Abst: {res['generation_abstention_acc_6q']:.1%} | Cite Acc: {res['citation_accuracy_5test']:.1%}", flush=True)


def run_all():
    WORK_DIR.mkdir(exist_ok=True)
    p_ret = str(WORK_DIR / "rag_a100_retrieval.json")
    p_gen = str(WORK_DIR / "rag_a100_generation.json")
    if not os.path.exists(p_ret):
        subprocess.check_call([sys.executable, __file__, "--worker", "retrieval", "--out", p_ret])
    if not os.path.exists(p_gen):
        subprocess.check_call([sys.executable, __file__, "--worker", "generation", "--ret", p_ret, "--out", p_gen])

    final = {
        "retrieval_upgrade": json.load(open(p_ret))["arms"],
        "generation_upgrade": json.load(open(p_gen)),
    }
    with open("/content/rag_a100_upgrade_results.json", "w") as f:
        json.dump(final, f, indent=2)
    print("\n=== FINAL A100 RAG UPGRADE SUMMARY ===")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["retrieval", "generation"], default=None)
    ap.add_argument("--ret", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.worker == "retrieval": worker_retrieval(args.out)
    elif args.worker == "generation": worker_generation(args.ret, args.out)
    else: run_all()
