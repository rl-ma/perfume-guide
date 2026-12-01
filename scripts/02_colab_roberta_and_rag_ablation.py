"""
run_option2_and_3_colab.py
Runs on Colab Tesla T4 GPU via `colab run --gpu T4 --timeout 0`:
  - Option 2: Sentiment-pretrained Transformer (cardiffnlp/twitter-roberta-base-sentiment-latest)
              vs. VADER on fragrance slang & real social comments
  - Option 3: Grounded RAG Retrieval (TF-IDF vs. MiniLM-L6 + FAISS vs. Hybrid RRF)
              on the real 1,502-item Scento + Khuloud (CC BY 4.0) catalog
  - LLM Ablation: Qwen/Qwen2.5-0.5B-Instruct (course baseline) vs. Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time

# Ensure faiss-cpu is installed in the ephemeral Colab VM
try:
    import faiss
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"])
    import faiss

import nltk
import numpy as np
import pandas as pd
import requests
import torch
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"=== Runtime: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}) ===\n")

# ============================================================================
# PART A (OPTION 2): Twitter-RoBERTa Sentiment vs. VADER on Fragrance Slang
# ============================================================================
print("=== PART A: Option 2 — Twitter-RoBERTa-Sentiment vs. VADER ===")
nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()
roberta_pipe = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    device=0 if device == "cuda" else -1,
    truncation=True,
    max_length=256,
)

SLANG_PROBES = [
    ("Bro smelled three fragrances and chose violence", "positive"),
    ("Top 10 Women-Killer Fragrances for Men 2026", "positive"),
    ("1 year into this poor financial decision and no regrets!", "positive"),
    ("Beast mode nuclear projection, lasts 12 hours easily", "positive"),
    ("Smells super cheap and synthetic, disappears in 30 minutes", "negative"),
    ("Way too sweet and cloying for humid summer heat, gave me a headache", "negative"),
    ("Blind bought this and completely regret it, total waste of money", "negative"),
    ("Fresh citrus opening with dry vetiver base, very office safe", "positive"),
]

probe_rows = []
for text, gold in SLANG_PROBES:
    vc = sia.polarity_scores(text)["compound"]
    v_lbl = "negative" if vc <= -0.05 else ("positive" if vc >= 0.05 else "neutral")
    r_out = roberta_pipe(text)[0]
    r_lbl = r_out["label"].lower()
    probe_rows.append({
        "gold": gold,
        "vader": v_lbl,
        "vader_ok": v_lbl == gold,
        "roberta": r_lbl,
        "roberta_ok": r_lbl == gold,
        "text": text[:65],
    })

probe_df = pd.DataFrame(probe_rows)
print(probe_df.to_string(index=False))
print(f"\nFragrance Slang Probe Accuracy -> VADER: {probe_df['vader_ok'].mean():.1%} | Twitter-RoBERTa: {probe_df['roberta_ok'].mean():.1%}\n")

# ============================================================================
# PART B (OPTION 3): Grounded RAG on Real 1,502-Item Catalog (Scento + Khuloud)
# ============================================================================
print("=== PART B: Option 3 — Grounded RAG Retrieval (1,502 Real Perfumes & Attars) ===")
HEADERS = {"User-Agent": "McGill-MMA-INSY669-PerfumeGuide/1.0"}
scento_df = pd.read_csv("https://raw.githubusercontent.com/Scento-com/perfume-dataset/main/perfumes.csv")
khuloud_raw = requests.get(
    "https://raw.githubusercontent.com/infokhuloud-dotcom/khuloud-fragrance-data/main/data/khuloud-fragrances.json",
    headers=HEADERS,
    timeout=30,
).json()

docs = []
idx = 1
for _, r in scento_df.iterrows():
    name = str(r.get("name") or "").strip()
    brand = str(r.get("house") or "Unknown").strip()
    if not name:
        continue
    text = (
        f"{name} by {brand}. Family: {r.get('family', '')}. Character: {r.get('character', '')}. "
        f"Seasons: {r.get('seasons', '')}. Top: {r.get('top_notes', '')}. Heart: {r.get('heart_notes', '')}. "
        f"Base: {r.get('base_notes', '')}. {r.get('description', '')}"
    )
    docs.append({"id": f"PERF-{idx:04d}", "name": name, "brand": brand, "source": "Scento", "text": text})
    idx += 1

for grp in ("perfumes", "attars"):
    for item in khuloud_raw.get(grp, []):
        name = str(item.get("name") or "").strip()
        brand = str(item.get("brand") or "Khuloud Perfumes").strip()
        if not name:
            continue
        text = (
            f"{name} by {brand}. Indian {grp[:-1]} ({item.get('type', '')}). Family: {item.get('family', '')}. "
            f"Best season: {item.get('best_season', '')}. Top: {item.get('top_notes', '')}. "
            f"Heart: {item.get('heart_notes', '')}. Base: {item.get('base_notes', '')}. {item.get('note', '')}"
        )
        docs.append({"id": f"PERF-{idx:04d}", "name": name, "brand": brand, "source": "Khuloud", "text": text})
        idx += 1

print(f"Indexed {len(docs)} real fragrances (Scento + Khuloud)")
texts = [d["text"] for d in docs]

# 1. TF-IDF Index
vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
X_tfidf = vec.fit_transform(texts)

# 2. MiniLM-L6 + FAISS IndexFlatIP(384)
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
embs = embedder.encode(texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
faiss_idx = faiss.IndexFlatIP(embs.shape[1])
faiss_idx.add(embs)


def ret_tfidf(q: str, k: int = 5, min_s: float = 0.08):
    sc = cosine_similarity(vec.transform([q]), X_tfidf)[0]
    order = sc.argsort()[::-1][:k]
    return [(docs[i]["id"], float(sc[i])) for i in order if sc[i] >= min_s]


def ret_faiss(q: str, k: int = 5, min_s: float = 0.30):
    qv = embedder.encode([q], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
    sc, inds = faiss_idx.search(qv, k)
    return [(docs[int(i)]["id"], float(s)) for s, i in zip(sc[0], inds[0]) if int(i) >= 0 and float(s) >= min_s]


def ret_rrf(q: str, k: int = 5, rrf_k: int = 60):
    t_hits = ret_tfidf(q, k=20, min_s=0.05)
    f_hits = ret_faiss(q, k=20, min_s=0.25)
    t_rank = {d: r for r, (d, _) in enumerate(t_hits, 1)}
    f_rank = {d: r for r, (d, _) in enumerate(f_hits, 1)}
    t_raw = dict(t_hits)
    f_raw = dict(f_hits)
    scored = []
    for d in set(t_rank) | set(f_rank):
        if (d in t_rank and d in f_rank) or t_raw.get(d, 0) >= 0.08 or f_raw.get(d, 0) >= 0.30:
            s = (1 / (rrf_k + t_rank[d]) if d in t_rank else 0) + (1 / (rrf_k + f_rank[d]) if d in f_rank else 0)
            scored.append((d, s))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


# Curated evaluation queries: 6 answerable (checked by note/brand relevance) + 3 unanswerable abstention tests
EVAL_QUERIES = [
    ("fresh citrus bergamot vetiver for hot summer office", ["citrus", "bergamot", "vetiver"], False),
    ("warm vanilla tonka amber gourmand for winter date night", ["vanilla", "tonka", "amber"], False),
    ("smoky oud leather dark evening fragrance", ["oud", "leather"], False),
    ("clean green tea fig calm everyday scent", ["tea", "fig", "green"], False),
    ("Indian alcohol-free oil-based attar from Khuloud", ["khuloud", "attar"], False),
    ("rose jasmine floral spring perfume", ["rose", "jasmine"], False),
    ("What is your 60-day refund policy on opened bottles?", [], True),
    ("Do you sell waterproof mountain bikes or winter ski jackets?", [], True),
    ("Is this perfume medically guaranteed hypoallergenic for asthma?", [], True),
]

doc_map = {d["id"]: d for d in docs}
for mode_name, fn in [("TF-IDF (Course)", ret_tfidf), ("MiniLM+FAISS (Course)", ret_faiss), ("Hybrid RRF (Exp)", ret_rrf)]:
    ans_hits, abst_hits, lats = [], [], []
    for q, must_terms, expect_abst in EVAL_QUERIES:
        t0 = time.perf_counter()
        hits = fn(q, k=5)
        lats.append((time.perf_counter() - t0) * 1000)
        if expect_abst:
            abst_hits.append(1.0 if len(hits) == 0 else 0.0)
        else:
            # Hit if at least 1 top-5 doc matches >=2 required terms (or 1 if only 2 terms)
            ok = False
            for did, _ in hits:
                txt = doc_map[did]["text"].lower()
                if sum(1 for t in must_terms if t in txt) >= min(2, len(must_terms)):
                    ok = True
                    break
            ans_hits.append(1.0 if ok else 0.0)
    print(f"  {mode_name:24s} | Recall@5: {np.mean(ans_hits):.1%} | Abstention: {np.mean(abst_hits):.1%} | Avg latency: {np.mean(lats):.1f} ms")

# ============================================================================
# PART C: Local LLM Ablation on T4 GPU — Qwen2.5-0.5B vs. Qwen2.5-1.5B
# ============================================================================
print("\n=== PART C: Local LLM Ablation (Qwen2.5-0.5B vs. Qwen2.5-1.5B on T4 GPU) ===")
test_q = "I want a fresh citrus and vetiver scent for hot summer office wear, not too sweet."
top3 = ret_faiss(test_q, k=3)
evidence = "\n".join(f"[{did}] {doc_map[did]['text'][:320]}" for did, _ in top3)
SYSTEM = (
    "You are a fragrance specialist advisor. Write 3 concise sentences. "
    "Recommend ONLY fragrances listed in VERIFIED DOCUMENTS and cite each by exact ID in square brackets e.g. [PERF-0001]."
)
messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "system", "content": "VERIFIED DOCUMENTS:\n" + evidence},
    {"role": "user", "content": test_q},
]

for model_id in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    load_s = time.perf_counter() - t0
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt").to(device)
    tg0 = time.perf_counter()
    with torch.inference_mode():
        out = mdl.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
    gen_s = time.perf_counter() - tg0
    ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    cited = re.findall(r"\[PERF-\d{4}\]", ans)
    valid_cited = [c for c in cited if c[1:-1] in [d for d, _ in top3]]
    print(f"\n--- {model_id} (load={load_s:.1f}s, gen={gen_s:.2f}s, valid_citations={valid_cited}) ---")
    print(ans)
    del mdl
    if device == "cuda":
        torch.cuda.empty_cache()
