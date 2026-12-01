"""
07_colab_a100_four_advanced_experiments.py
=========================================
[EXPERIMENTAL] 4 High-Impact A100-80GB Experiments for Find Me a Perfume:
  1. Full-Corpus Brand & Perfume Aspect Leaderboard (Qwen3-30B-A3B-FP8 via vLLM over all ~9,897 comments)
  2. Next-Gen Retriever + Cross-Encoder Reranker on 60-Query Cross-Lingual Benchmark
     (paraphrase-multilingual-MiniLM-L12 vs BAAI/bge-m3 vs Qwen3-Embedding-4B + BAAI/bge-reranker-v2-m3)
  3. BERTopic (BAAI/bge-large-en-v1.5 + UMAP + HDBSCAN) vs. Classic LDA (k = 10) on TRAIN (7,323 comments)
  4. 72B LLM-as-a-Judge RAG Faithfulness & Abstention Audit (Qwen2.5-72B-Instruct-AWQ judging Qwen3-4B RAG)
"""

from __future__ import annotations

import argparse
import ast
import collections
import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

WORK_DIR = Path("/content/adv_a100_work")
REPO_DIR = Path("/content/perfume-guide")


def ensure_deps():
    pkgs = [("vllm", "vllm"), ("faiss", "faiss-cpu"), ("bertopic", "bertopic"), ("umap", "umap-learn"), ("hdbscan", "hdbscan")]
    missing = []
    for mod, pkg in pkgs:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


# ---------------------------------------------------------------------------
# EXP 1: Full-Corpus Brand & Perfume Aspect Leaderboard (Qwen3-30B-A3B-FP8)
# ---------------------------------------------------------------------------
def worker_exp1_leaderboard(out_path: str):
    import pandas as pd
    import torch
    from vllm import LLM, SamplingParams

    data_dir = REPO_DIR / "data" / "processed"
    full_df = pd.concat([
        pd.read_csv(data_dir / "train.csv"),
        pd.read_csv(data_dir / "val.csv"),
        pd.read_csv(data_dir / "test.csv"),
    ], ignore_index=True)
    texts = full_df["text_clean"].fillna(full_df["text"]).astype(str).tolist()
    print(f"[Exp1] Extracting brand/perfume/aspects across {len(texts):,} comments via Qwen3-30B-A3B-FP8...", flush=True)

    sys_prompt = """You extract perfume entities and aspect sentiment from social media comments.
Return ONLY a single valid JSON object with keys:
- "brand": canonical fragrance house name (e.g. "Dior", "Chanel", "Creed", "Tom Ford", "YSL", "Armaf", "Lattafa", "Afnan", "Jean Paul Gaultier", "Giorgio Armani", "Versace", "Parfums de Marly", "Initio", "Xerjoff", "Mancera", "Valentino", "Prada", "Guerlain", "Hermes", "Byredo", "Le Labo") or "none" if no specific brand/perfume is mentioned.
- "perfume": canonical perfume name (e.g. "Sauvage", "Bleu de Chanel", "Aventus", "Oud Wood", "Club de Nuit Intense Man", "Khamrah", "Hawas", "Le Male", "Acqua di Gio", "Eros", "Layton", "Baccarat Rouge 540") or "none".
- "scent": "pos", "neg", or "none"
- "longevity": "pos", "neg", or "none"
- "projection": "pos", "neg", or "none"
- "value": "pos", "neg", or "none"
JSON only, no markdown."""

    few_shot = [
        ("user", "Comment: Dior Sauvage EDT is nuclear projection and lasts all day, total compliment monster."),
        ("assistant", '{"brand":"Dior","perfume":"Sauvage","scent":"pos","longevity":"pos","projection":"pos","value":"none"}'),
        ("user", "Comment: Creed Aventus smells incredible but current batches last 3 hours and are way overpriced."),
        ("assistant", '{"brand":"Creed","perfume":"Aventus","scent":"pos","longevity":"neg","projection":"none","value":"neg"}'),
        ("user", "Comment: Great video bro, thanks for the recommendations!"),
        ("assistant", '{"brand":"none","perfume":"none","scent":"none","longevity":"none","projection":"none","value":"none"}'),
    ]

    t0 = time.time()
    llm = LLM(model="Qwen/Qwen3-30B-A3B-FP8", max_model_len=1536, gpu_memory_utilization=0.90)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=96)

    prompts = []
    for txt in texts:
        msgs = [{"role": "system", "content": sys_prompt}] + [{"role": r, "content": c} for r, c in few_shot] + [{"role": "user", "content": f"Comment: {txt[:360]}"}]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    outs = llm.generate(prompts, sp)
    elapsed = time.time() - t0

    BRAND_ALIAS = {
        "yves saint laurent": "YSL", "ysl": "YSL", "christian dior": "Dior", "dior": "Dior",
        "jpg": "Jean Paul Gaultier", "jean paul gaultier": "Jean Paul Gaultier",
        "armani": "Giorgio Armani", "giorgio armani": "Giorgio Armani",
        "pdm": "Parfums de Marly", "parfums de marly": "Parfums de Marly",
        "mfk": "Maison Francis Kurkdjian", "maison francis kurkdjian": "Maison Francis Kurkdjian",
        "tom ford": "Tom Ford", "tf": "Tom Ford", "creed": "Creed", "chanel": "Chanel",
        "versace": "Versace", "armaf": "Armaf", "lattafa": "Lattafa", "afnan": "Afnan",
        "rasasi": "Rasasi", "prada": "Prada", "valentino": "Valentino", "xerjoff": "Xerjoff",
        "mancera": "Mancera", "guerlain": "Guerlain", "hermes": "Hermes", "hermès": "Hermes",
        "dolce & gabbana": "Dolce & Gabbana", "d&g": "Dolce & Gabbana", "azzaro": "Azzaro",
        "viktor & rolf": "Viktor & Rolf", "viktor&rolf": "Viktor & Rolf",
        "paco rabanne": "Paco Rabanne", "rabanne": "Paco Rabanne", "bvlgari": "Bvlgari",
        "givenchy": "Givenchy", "montblanc": "Montblanc", "nautica": "Nautica", "acqua di parma": "Acqua di Parma",
        "initio": "Initio", "byredo": "Byredo", "le labo": "Le Labo", "nishane": "Nishane", "amouage": "Amouage",
    }

    brand_stats = collections.defaultdict(lambda: {"mentions": 0, "scent_pos": 0, "scent_neg": 0, "long_pos": 0, "long_neg": 0, "proj_pos": 0, "proj_neg": 0, "val_pos": 0, "val_neg": 0})
    perf_stats = collections.defaultdict(lambda: {"brand": "", "mentions": 0, "scent_pos": 0, "scent_neg": 0, "long_pos": 0, "long_neg": 0, "val_pos": 0, "val_neg": 0})
    valid_json = 0
    mentions_total = 0

    for o in outs:
        raw = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S).strip()
        m = re.search(r"\{[^{}]*\}", raw, flags=re.S)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        valid_json += 1
        br_raw = str(obj.get("brand", "none")).strip()
        pf_raw = str(obj.get("perfume", "none")).strip()
        if br_raw.lower() in ("none", "", "null", "n/a", "unknown"):
            continue
        br = BRAND_ALIAS.get(br_raw.lower(), br_raw)
        mentions_total += 1
        bs = brand_stats[br]
        bs["mentions"] += 1
        for k, pk, nk in [("scent", "scent_pos", "scent_neg"), ("longevity", "long_pos", "long_neg"), ("projection", "proj_pos", "proj_neg"), ("value", "val_pos", "val_neg")]:
            v = str(obj.get(k, "none")).lower().strip()
            if v.startswith("pos"): bs[pk] += 1
            elif v.startswith("neg"): bs[nk] += 1

        if pf_raw.lower() not in ("none", "", "null", "n/a", "unknown"):
            key = f"{br} — {pf_raw}"
            ps = perf_stats[key]
            ps["brand"] = br
            ps["mentions"] += 1
            for k, pk, nk in [("scent", "scent_pos", "scent_neg"), ("longevity", "long_pos", "long_neg"), ("value", "val_pos", "val_neg")]:
                v = str(obj.get(k, "none")).lower().strip()
                if v.startswith("pos"): ps[pk] += 1
                elif v.startswith("neg"): ps[nk] += 1

    def fmt_rate(p, n):
        return round(p / (p + n), 4) if (p + n) > 0 else None

    top_brands = []
    for br, s in sorted(brand_stats.items(), key=lambda x: -x[1]["mentions"])[:15]:
        top_brands.append({
            "brand": br,
            "mentions": s["mentions"],
            "scent_pos_rate": fmt_rate(s["scent_pos"], s["scent_neg"]),
            "scent_n": s["scent_pos"] + s["scent_neg"],
            "longevity_pos_rate": fmt_rate(s["long_pos"], s["long_neg"]),
            "longevity_n": s["long_pos"] + s["long_neg"],
            "projection_pos_rate": fmt_rate(s["proj_pos"], s["proj_neg"]),
            "value_pos_rate": fmt_rate(s["val_pos"], s["val_neg"]),
            "value_n": s["val_pos"] + s["val_neg"],
        })

    top_perfumes = []
    for pf, s in sorted(perf_stats.items(), key=lambda x: -x[1]["mentions"])[:15]:
        top_perfumes.append({
            "perfume": pf,
            "mentions": s["mentions"],
            "scent_pos_rate": fmt_rate(s["scent_pos"], s["scent_neg"]),
            "longevity_pos_rate": fmt_rate(s["long_pos"], s["long_neg"]),
            "value_pos_rate": fmt_rate(s["val_pos"], s["val_neg"]),
        })

    res = {
        "total_comments": len(texts),
        "valid_json_rate": round(valid_json / len(texts), 4),
        "brand_mentions_extracted": mentions_total,
        "elapsed_sec": round(elapsed, 1),
        "top_15_brands": top_brands,
        "top_15_perfumes": top_perfumes,
    }
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Exp1] Done in {elapsed:.1f}s | {mentions_total:,} brand mentions extracted | Top 5 brands: {[b['brand'] for b in top_brands[:5]]}", flush=True)


# ---------------------------------------------------------------------------
# EXP 2: Next-Gen Retrievers + Cross-Encoder Reranker on 60-Query Benchmark
# ---------------------------------------------------------------------------
def load_60_queries():
    src = (REPO_DIR / "scripts" / "04_colab_llm_translation_benchmark.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "QUERIES":
                    return ast.literal_eval(node.value)
    raise RuntimeError("Could not locate QUERIES in 04_colab_llm_translation_benchmark.py")


def worker_exp2_retrievers(out_path: str):
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    docs = json.loads((REPO_DIR / "data" / "perfumes_corpus.json").read_text(encoding="utf-8"))
    doc_texts = [
        f"{d['name']} by {d['brand']}. Family: {d.get('family','')}. Accords: {', '.join(d.get('accords',[]))}. "
        f"Notes: {', '.join(d.get('top_notes',[]) + d.get('middle_notes',[]) + d.get('base_notes',[]))}. "
        f"Seasons: {', '.join(d.get('seasons',[]))}. {d.get('description','')}"
        for d in docs
    ]
    queries = load_60_queries()
    print(f"[Exp2] Loaded {len(docs)} perfumes and {len(queries)} queries (25 direct + 25 nuanced + 10 abstention)", flush=True)

    def doc_matches(doc_idx: int, expected_kws: list[str]) -> bool:
        hay = doc_texts[doc_idx].lower()
        return any(kw.lower() in hay for kw in expected_kws)

    def eval_retriever(name: str, model_id: str, lang: str, reranker=None, abst_thresh: float = 0.42):
        t0 = time.time()
        enc = SentenceTransformer(model_id, device="cuda", trust_remote_code=True)
        d_emb = enc.encode(doc_texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype("float32")
        index = faiss.IndexFlatIP(d_emb.shape[1])
        index.add(d_emb)

        q_list = [q_zh if lang == "zh" else q_en for _, q_zh, q_en, _, _ in queries]
        t_q = time.time()
        q_emb = enc.encode(q_list, normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype("float32")
        top_k_fetch = 20 if reranker is not None else 5
        scores_mat, idxs_mat = index.search(q_emb, top_k_fetch)

        hits_all, hits_dir, hits_nua, mrrs, abst_ok = [], [], [], [], []
        for qi, (qtype, q_zh, q_en, kws, is_abst) in enumerate(queries):
            q_str = q_zh if lang == "zh" else q_en
            cand_idxs = idxs_mat[qi].tolist()
            cand_scores = scores_mat[qi].tolist()
            if reranker is not None:
                pairs = [(q_str, doc_texts[ci][:600]) for ci in cand_idxs]
                rr_scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
                order = np.argsort(rr_scores)[::-1][:5]
                top5_idxs = [cand_idxs[j] for j in order]
                top1_score = float(rr_scores[order[0]])
            else:
                top5_idxs = cand_idxs[:5]
                top1_score = float(cand_scores[0])

            if is_abst:
                abst_ok.append(int(top1_score < abst_thresh))
            else:
                rr = 0.0
                for rank, di in enumerate(top5_idxs, 1):
                    if doc_matches(di, kws):
                        rr = 1.0 / rank
                        break
                hit = int(rr > 0)
                hits_all.append(hit)
                mrrs.append(rr)
                if qtype == "direct": hits_dir.append(hit)
                else: hits_nua.append(hit)

        ms_per_q = (time.time() - t_q) * 1000.0 / len(queries)
        del enc, index, d_emb; gc.collect(); torch.cuda.empty_cache()
        row = {
            "arm": name, "lang": lang, "model": model_id, "reranker": reranker is not None,
            "recall_at_5": round(float(np.mean(hits_all)), 4),
            "direct_r5": round(float(np.mean(hits_dir)), 4),
            "nuanced_r5": round(float(np.mean(hits_nua)), 4),
            "mrr_at_5": round(float(np.mean(mrrs)), 4),
            "abstention_acc": round(float(np.mean(abst_ok)), 4),
            "ms_per_query": round(ms_per_q, 1),
        }
        print(f"  {name:45s} | R@5={row['recall_at_5']:.1%} (Dir={row['direct_r5']:.1%}, Nua={row['nuanced_r5']:.1%}) | MRR={row['mrr_at_5']:.3f} | Abst={row['abstention_acc']:.1%} | {row['ms_per_query']}ms", flush=True)
        return row

    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")
    results = []
    results.append(eval_retriever("MiniLM-L12 Multilingual (ZH Baseline)", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "zh", None, 0.42))
    results.append(eval_retriever("BAAI/bge-m3 Dense (ZH Native)", "BAAI/bge-m3", "zh", None, 0.48))
    results.append(eval_retriever("BAAI/bge-m3 + bge-reranker-v2-m3 (ZH)", "BAAI/bge-m3", "zh", reranker, 0.15))
    results.append(eval_retriever("BAAI/bge-m3 + bge-reranker-v2-m3 (EN Ref)", "BAAI/bge-m3", "en", reranker, 0.15))

    # Try Qwen3-Embedding-4B (fallback Qwen3-Embedding-0.6B)
    for qemb in ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B"):
        try:
            results.append(eval_retriever(f"{qemb.split('/')[-1]} Dense (ZH Native)", qemb, "zh", None, 0.45))
            results.append(eval_retriever(f"{qemb.split('/')[-1]} + bge-reranker-v2-m3 (ZH)", qemb, "zh", reranker, 0.15))
            results.append(eval_retriever(f"{qemb.split('/')[-1]} + bge-reranker-v2-m3 (EN Ref)", qemb, "en", reranker, 0.15))
            break
        except Exception as e:
            print(f"  Skipping {qemb}: {e}", flush=True)

    with open(out_path, "w") as f:
        json.dump({"n_queries": len(queries), "n_docs": len(docs), "arms": results}, f, indent=2)


# ---------------------------------------------------------------------------
# EXP 3: BERTopic (BAAI/bge-large-en-v1.5) vs. Classic LDA on TRAIN (7,323)
# ---------------------------------------------------------------------------
def worker_exp3_bertopic(out_path: str):
    import pandas as pd
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer

    train_df = pd.read_csv(REPO_DIR / "data" / "processed" / "train.csv")
    texts = train_df["text_clean"].fillna(train_df["text"]).astype(str).tolist()
    print(f"[Exp3] Running BERTopic (BAAI/bge-large-en-v1.5) on {len(texts):,} TRAIN comments...", flush=True)
    t0 = time.time()
    emb_model = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cuda")
    embs = emb_model.encode(texts, normalize_embeddings=True, batch_size=128, show_progress_bar=False)
    vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5)
    topic_model = BERTopic(vectorizer_model=vec, nr_topics=12, min_topic_size=40, verbose=False)
    topics, _ = topic_model.fit_transform(texts, embs)
    info = topic_model.get_topic_info()
    elapsed = time.time() - t0

    top_topics = []
    for _, row in info.iterrows():
        tid = int(row["Topic"])
        words = [w for w, _ in (topic_model.get_topic(tid) or [])[:8]]
        top_topics.append({"topic_id": tid, "count": int(row["Count"]), "name": str(row["Name"]), "top_words": words})

    outlier_cnt = int(sum(t == -1 for t in topics))
    res = {
        "n_train_docs": len(texts),
        "elapsed_sec": round(elapsed, 1),
        "n_topics_found": len([t for t in top_topics if t["topic_id"] != -1]),
        "outlier_pct": round(outlier_cnt / len(texts), 4),
        "topics": top_topics,
    }
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Exp3] BERTopic finished in {elapsed:.1f}s | {res['n_topics_found']} topics | Outlier rate: {res['outlier_pct']:.1%}", flush=True)


# ---------------------------------------------------------------------------
# EXP 4: 72B LLM-as-a-Judge RAG Faithfulness & Abstention Audit
# ---------------------------------------------------------------------------
RAG_AUDIT_QUERIES = [
    ("fresh citrus bergamot vetiver for hot summer office, not too sweet", False),
    ("warm vanilla tonka amber gourmand for winter date night", False),
    ("smoky oud and leather dark evening fragrance", False),
    ("calm green tea and fig everyday clean perfume", False),
    ("soft rose and jasmine floral perfume for spring", False),
    ("coffee vanilla patchouli sweet cold weather scent", False),
    ("tobacco honey and amber rich winter fragrance", False),
    ("lavender and cedarwood clean barbershop masculine scent", False),
    ("iris and white musk powdery elegant office perfume", False),
    ("coconut vanilla and sea salt tropical beach vacation scent", False),
    ("sandalwood incense meditative woody perfume", False),
    ("grapefruit mint fresh sporty summer cologne", False),
    ("cherry almond tonka sweet gourmand evening fragrance", False),
    ("pink pepper rose and wood modern unisex scent", False),
    ("bergamot neroli classic fresh citrus cologne", False),
    ("aquatic marine sea salt mineral summer fragrance", False),
    ("cinnamon cardamom spicy autumn fragrance", False),
    ("peach osmanthus fruity floral daytime perfume", False),
    ("oakmoss pine forest green chypre fragrance", False),
    ("blackcurrant patchouli dark fruity evening perfume", False),
    # 5 out-of-scope abstention queries
    ("what is the exact 2026 Sephora Canada return policy for opened bottles?", True),
    ("is Tom Ford Oud Wood currently in stock at the Montreal Eaton Centre store?", True),
    ("compare the 2026 Q3 revenue of LVMH vs Estee Lauder in euros", True),
    ("recommend a hypoallergenic laundry detergent for sensitive baby skin", True),
    ("what is the phone number of the flagship Creed boutique in Paris?", True),
]


def worker_exp4_rag_gen(out_path: str):
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer
    from vllm import LLM, SamplingParams

    docs = json.loads((REPO_DIR / "data" / "perfumes_corpus.json").read_text(encoding="utf-8"))
    doc_texts = [
        f"[{d.get('id', f'PERF-{i:04d}')}] {d['name']} by {d['brand']} ({d.get('family','')}). "
        f"Notes: {', '.join((d.get('top_notes',[]) + d.get('middle_notes',[]) + d.get('base_notes',[]))[:10])}. "
        f"{d.get('description','')[:220]}"
        for i, d in enumerate(docs)
    ]
    enc = SentenceTransformer("BAAI/bge-m3", device="cuda")
    d_emb = enc.encode(doc_texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype("float32")
    index = faiss.IndexFlatIP(d_emb.shape[1]); index.add(d_emb)

    q_texts = [q for q, _ in RAG_AUDIT_QUERIES]
    q_emb = enc.encode(q_texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False).astype("float32")
    scores_mat, idxs_mat = index.search(q_emb, 4)
    del enc, index, d_emb; gc.collect(); torch.cuda.empty_cache()

    print("[Exp4-Gen] Generating 25 RAG answers with Qwen/Qwen3-4B via vLLM...", flush=True)
    llm = LLM(model="Qwen/Qwen3-4B", dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.80)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=220)

    rag_sys = (
        "You are a grounded Fragrance Advisor. Recommend perfumes ONLY from the RETRIEVED EVIDENCE below and cite their bracketed [ID]. "
        "Do NOT invent perfumes, notes, prices, store stock, or store policies. "
        "If the retrieved evidence does not answer the user's question (or says NO VERIFIED EVIDENCE), explicitly say you cannot confirm it from the verified catalog."
    )

    prompts, contexts = [], []
    for qi, (q, is_abst) in enumerate(RAG_AUDIT_QUERIES):
        top_sc = float(scores_mat[qi][0])
        if top_sc < 0.48:
            ctx = "NO VERIFIED EVIDENCE FOUND."
            ret_ids = []
        else:
            ret_ids = [docs[di].get("id", f"PERF-{di:04d}") for di in idxs_mat[qi]]
            ctx = "\n".join(doc_texts[di] for di in idxs_mat[qi])
        contexts.append({"query": q, "is_abstention": is_abst, "top_score": round(top_sc, 4), "retrieved_ids": ret_ids, "context": ctx})
        msgs = [{"role": "system", "content": rag_sys}, {"role": "user", "content": f"RETRIEVED EVIDENCE:\n{ctx}\n\nUSER QUESTION: {q}"}]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    outs = llm.generate(prompts, sp)
    for item, o in zip(contexts, outs):
        item["answer"] = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S).strip()

    with open(out_path, "w") as f:
        json.dump(contexts, f, indent=2)
    print(f"[Exp4-Gen] Saved 25 RAG generations to {out_path}", flush=True)


def worker_exp4_rag_judge(gen_path: str, out_path: str):
    import numpy as np
    from vllm import LLM, SamplingParams

    with open(gen_path) as f:
        records = json.load(f)

    print("[Exp4-Judge] Grading 25 Qwen3-4B RAG answers with Qwen/Qwen2.5-72B-Instruct-AWQ...", flush=True)
    t0 = time.time()
    llm = LLM(model="Qwen/Qwen2.5-72B-Instruct-AWQ", quantization="awq_marlin", max_model_len=2048, gpu_memory_utilization=0.90)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=120)

    judge_sys = """You are a strict RAG faithfulness auditor. Given USER QUESTION, RETRIEVED EVIDENCE, EXPECTED_ABSTENTION (true/false), and MODEL ANSWER, return ONLY a single valid JSON object:
- "faithful": 1 if EVERY perfume/note/claim in MODEL ANSWER is strictly supported by RETRIEVED EVIDENCE (or if the model properly abstains), else 0
- "citation_valid": 1 if citations match IDs in RETRIEVED EVIDENCE (or if abstaining with no citations), else 0
- "abstention_correct": 1 if (EXPECTED_ABSTENTION is true and model abstained) OR (EXPECTED_ABSTENTION is false and model answered from evidence), else 0
- "helpfulness": integer 1 to 5
JSON only."""

    prompts = []
    for r in records:
        user_msg = (
            f"USER QUESTION: {r['query']}\n"
            f"EXPECTED_ABSTENTION: {str(r['is_abstention']).lower()}\n"
            f"RETRIEVED EVIDENCE:\n{r['context'][:1200]}\n\n"
            f"MODEL ANSWER:\n{r['answer'][:700]}"
        )
        prompts.append(tok.apply_chat_template([{"role": "system", "content": judge_sys}, {"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True))

    outs = llm.generate(prompts, sp)
    grades = []
    for r, o in zip(records, outs):
        m = re.search(r"\{[^{}]*\}", o.outputs[0].text, flags=re.S)
        g = json.loads(m.group(0)) if m else {"faithful": 0, "citation_valid": 0, "abstention_correct": 0, "helpfulness": 1}
        grades.append({**{k: r[k] for k in ("query", "is_abstention", "top_score")}, **g})

    in_cat = [g for g in grades if not g["is_abstention"]]
    out_cat = [g for g in grades if g["is_abstention"]]
    res = {
        "judge_model": "Qwen/Qwen2.5-72B-Instruct-AWQ",
        "generator_model": "Qwen/Qwen3-4B",
        "retriever_model": "BAAI/bge-m3",
        "n_total": len(grades),
        "n_in_catalog": len(in_cat),
        "n_abstention": len(out_cat),
        "faithfulness_rate": round(float(np.mean([g["faithful"] for g in grades])), 4),
        "citation_valid_rate": round(float(np.mean([g["citation_valid"] for g in grades])), 4),
        "overall_abstention_correct_rate": round(float(np.mean([g["abstention_correct"] for g in grades])), 4),
        "oos_abstention_rate": round(float(np.mean([g["abstention_correct"] for g in out_cat])), 4),
        "avg_helpfulness_in_catalog": round(float(np.mean([g["helpfulness"] for g in in_cat])), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Exp4-Judge] Faithfulness={res['faithfulness_rate']:.1%} | Citations={res['citation_valid_rate']:.1%} | OOS Abstention={res['oos_abstention_rate']:.1%} | Helpfulness={res['avg_helpfulness_in_catalog']}/5", flush=True)


def run_all():
    ensure_deps()
    WORK_DIR.mkdir(exist_ok=True)
    p1 = str(WORK_DIR / "exp1_leaderboard.json")
    p2 = str(WORK_DIR / "exp2_retrievers_60q.json")
    p3 = str(WORK_DIR / "exp3_bertopic.json")
    p4_gen = str(WORK_DIR / "exp4_rag_gen.json")
    p4_judge = str(WORK_DIR / "exp4_rag_judge.json")

    if not os.path.exists(p1):
        subprocess.check_call([sys.executable, __file__, "--worker", "exp1_leaderboard", "--out", p1])
    if not os.path.exists(p2):
        subprocess.check_call([sys.executable, __file__, "--worker", "exp2_retrievers", "--out", p2])
    if not os.path.exists(p3):
        subprocess.check_call([sys.executable, __file__, "--worker", "exp3_bertopic", "--out", p3])
    if not os.path.exists(p4_gen):
        subprocess.check_call([sys.executable, __file__, "--worker", "exp4_rag_gen", "--out", p4_gen])
    if not os.path.exists(p4_judge):
        subprocess.check_call([sys.executable, __file__, "--worker", "exp4_rag_judge", "--gen", p4_gen, "--out", p4_judge])

    final = {
        "exp1_brand_aspect_leaderboard": json.load(open(p1)),
        "exp2_retrievers_60q": json.load(open(p2)),
        "exp3_bertopic_vs_lda": json.load(open(p3)),
        "exp4_rag_72b_judge": json.load(open(p4_judge)),
    }
    with open("/content/advanced_4_experiments_results.json", "w") as f:
        json.dump(final, f, indent=2)
    print("\n=== ALL 4 ADVANCED A100 EXPERIMENTS COMPLETE ===")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gen", default=None)
    args = ap.parse_args()
    if args.worker == "exp1_leaderboard": worker_exp1_leaderboard(args.out)
    elif args.worker == "exp2_retrievers": worker_exp2_retrievers(args.out)
    elif args.worker == "exp3_bertopic": worker_exp3_bertopic(args.out)
    elif args.worker == "exp4_rag_gen": worker_exp4_rag_gen(args.out)
    elif args.worker == "exp4_rag_judge": worker_exp4_rag_judge(args.gen, args.out)
    else: run_all()
