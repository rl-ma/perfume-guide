"""
03_colab_final_test_viz_and_side_exp.py
Runs on Colab Tesla T4 GPU:
  1. Final Held-Out Test Run (test.csv — touched ONCE) for winning MiniLM-L6 + PyTorch MLP
     (plus interpretable TF-IDF + Balanced LogReg reference) + 5 FP / 5 FN error analysis
  2. Generates 5 publication-ready labeled figures under figures/
  3. Side Experiment ([EXPERIMENTAL]): Query Translation (zh_glossary + all-MiniLM-L6-v2)
     vs. Native Multilingual Embeddings (paraphrase-multilingual-MiniLM-L12-v2)
     vs. English Upper-Bound Reference on 1,502 real fragrances (perfumes_corpus.json)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

try:
    import faiss
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"])
    import faiss

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"=== Runtime: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}) ===\n")

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Load local splits (uploaded to Colab session root)
# ----------------------------------------------------------------------------
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")
test_df = pd.read_csv("test.csv")

nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()
for df in (train_df, val_df, test_df):
    df["vader_compound"] = df["text_clean"].astype(str).apply(lambda t: sia.polarity_scores(t)["compound"])
    df["vader_label"] = pd.cut(
        df["vader_compound"],
        bins=[-1.01, -0.05, 0.05, 1.01],
        labels=["negative", "neutral", "positive"],
    )
    df["y_neg_weak"] = (df["vader_compound"] <= -0.05).astype(int)

# --- Figure 1: VADER Sentiment Distribution by Platform (TRAIN) ---
ct = pd.crosstab(train_df["source"], train_df["vader_label"], normalize="index") * 100
ax = ct[["positive", "neutral", "negative"]].plot(
    kind="bar", stacked=False, figsize=(7, 4.2), color=["#2E8B57", "#8A9BA8", "#C84B31"]
)
ax.set_title("VADER Sentiment Distribution by Social Platform (TRAIN, n=7,323)", fontsize=11, fontweight="bold")
ax.set_ylabel("Share of Posts / Comments (%)")
ax.set_xlabel("Platform")
ax.set_xticklabels(["Reddit (Arctic Shift)", "YouTube Comments"], rotation=0)
ax.legend(title="Sentiment")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_sentiment_distribution.png", dpi=180)
plt.close()

# --- Figure 2: LDA Topic Discovery (TRAIN, k=10) ---
cv_lda = CountVectorizer(stop_words="english", max_df=0.90, min_df=5, max_features=3000)
X_counts = cv_lda.fit_transform(train_df["text_clean"].astype(str))
lda = LatentDirichletAllocation(n_components=10, random_state=RANDOM_STATE, learning_method="batch", max_iter=15).fit(X_counts)
vocab = cv_lda.get_feature_names_out()
topic_weights = lda.transform(X_counts).mean(axis=0) * 100
topic_labels = [f"T{i:02d}: " + ", ".join(vocab[j] for j in comp.argsort()[-4:][::-1]) for i, comp in enumerate(lda.components_)]

order = np.argsort(topic_weights)
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.barh([topic_labels[i] for i in order], topic_weights[order], color="#3B6E8C")
ax.set_title("LDA Topic Prevalence Across Fragrance Social Media (TRAIN, k=10)", fontsize=11, fontweight="bold")
ax.set_xlabel("Average Topic Share (%)")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_lda_topics.png", dpi=180)
plt.close()

# --- Figure 3: 8-Model Controlled Validation Benchmark (from Section 4) ---
bench_models = [
    ("MiniLM-L6 + PyTorch MLP (cuda)", 0.4254, 0.5066),
    ("TF-IDF + Balanced LogReg", 0.4070, 0.4605),
    ("MiniLM-L6 + SMOTE + Cosine KNN", 0.2632, 0.5395),
    ("TF-IDF + Cosine KNN", 0.1837, 0.1184),
    ("TF-IDF + MultinomialNB", 0.1294, 0.0724),
    ("MiniLM-L6 + Cosine KNN", 0.1183, 0.0724),
    ("MiniLM-L6 + Gradient Boosting", 0.0710, 0.0395),
    ("MiniLM-L6 + Random Forest", 0.0000, 0.0000),
][::-1]
y_pos = np.arange(len(bench_models))
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.barh(y_pos - 0.18, [m[1] for m in bench_models], height=0.35, label="Val F1", color="#2B5B84")
ax.barh(y_pos + 0.18, [m[2] for m in bench_models], height=0.35, label="Val Recall", color="#E07A5F")
ax.set_yticks(y_pos)
ax.set_yticklabels([m[0] for m in bench_models])
ax.set_xlabel("Score (Minority Negative Class)")
ax.set_title("8-Model Controlled Comparison on Validation Set (5-Fold StratifiedGroupKFold)", fontsize=11, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "03_model_comparison_f1.png", dpi=180)
plt.close()

# ----------------------------------------------------------------------------
# 2. FINAL HELD-OUT TEST RUN (TEST touched ONCE!)
# ----------------------------------------------------------------------------
print("=== 1. FINAL HELD-OUT TEST EVALUATION (TEST.CSV — TOUCHED ONCE) ===")
X_tr = train_df["text_clean"].astype(str).tolist()
y_tr = train_df["y_neg_weak"].values
X_te = test_df["text_clean"].astype(str).tolist()
y_te = test_df["y_neg_weak"].values

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
X_tr_emb = embedder.encode(X_tr, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
X_te_emb = embedder.encode(X_te, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)

# Winner: MiniLM-L6 + PyTorch MLP (cuda)
torch.manual_seed(RANDOM_STATE)
mlp = nn.Sequential(
    nn.Linear(X_tr_emb.shape[1], 128), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(128, 32), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(32, 1),
).to(device)
pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)], dtype=torch.float32, device=device)
crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
opt = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
X_tr_t = torch.tensor(X_tr_emb, dtype=torch.float32, device=device)
y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=device).unsqueeze(1)
X_te_t = torch.tensor(X_te_emb, dtype=torch.float32, device=device)

mlp.train()
for _ in range(25):
    perm = torch.randperm(len(X_tr_t), device=device)
    for b in range(0, len(X_tr_t), 128):
        idx = perm[b : b + 128]
        opt.zero_grad()
        crit(mlp(X_tr_t[idx]), y_tr_t[idx]).backward()
        opt.step()

mlp.eval()
with torch.inference_mode():
    p_test_mlp = (torch.sigmoid(mlp(X_te_t)).squeeze(1).cpu().numpy() >= 0.5).astype(int)

# Reference #2: TF-IDF + Balanced LogReg (C=1.0)
pipe_lr = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words="english", sublinear_tf=True)),
    ("lr", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
]).fit(X_tr, y_tr)
p_test_lr = pipe_lr.predict(X_te)

for name, preds in [("MiniLM-L6 + PyTorch MLP (Winner)", p_test_mlp), ("TF-IDF + Balanced LogReg (#2 Ref)", p_test_lr)]:
    print(
        f"  {name:34s} | Acc: {accuracy_score(y_te, preds):.4f} | "
        f"Prec: {precision_score(y_te, preds, zero_division=0):.4f} | "
        f"Rec: {recall_score(y_te, preds, zero_division=0):.4f} | "
        f"F1: {f1_score(y_te, preds, zero_division=0):.4f}"
    )

cm = confusion_matrix(y_te, p_test_mlp)
print("\nConfusion Matrix (TEST — MiniLM-L6 + PyTorch MLP):\n", cm)

# --- Figure 4: Final Test Confusion Matrix ---
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ConfusionMatrixDisplay(cm, display_labels=["Non-Negative (0)", "Negative (1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Held-Out TEST Confusion Matrix\nMiniLM-L6 + PyTorch MLP (n=1,256)", fontsize=10.5, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_final_test_confusion_matrix.png", dpi=180)
plt.close()

# 5 FP + 5 FN on TEST
te_err = test_df.copy()
te_err["pred"] = p_test_mlp
print("\n--- 5 False Positives (TEST) ---")
for i, t in enumerate(te_err[(te_err["y_neg_weak"] == 0) & (te_err["pred"] == 1)]["text_clean"].head(5), 1):
    print(f"  FP{i}: {t[:130]}")
print("\n--- 5 False Negatives (TEST) ---")
for i, t in enumerate(te_err[(te_err["y_neg_weak"] == 1) & (te_err["pred"] == 0)]["text_clean"].head(5), 1):
    print(f"  FN{i}: {t[:130]}")

# ----------------------------------------------------------------------------
# 3. SIDE EXPERIMENT ([EXPERIMENTAL]): Query Translation vs. Multilingual Embeddings
# ----------------------------------------------------------------------------
print("\n=== 2. SIDE EXPERIMENT ([EXPERIMENTAL]): ZH Translation vs. Multilingual Embeddings ===")
docs = json.loads(Path("perfumes_corpus.json").read_text(encoding="utf-8"))
doc_texts = [
    f"{d['name']} by {d['brand']}. Family: {d.get('family','')}. Accords: {', '.join(d.get('accords',[]))}. "
    f"Notes: {', '.join(d.get('top_notes',[]) + d.get('middle_notes',[]) + d.get('base_notes',[]))}. "
    f"Seasons: {', '.join(d.get('seasons',[]))}. {d.get('description','')}"
    for d in docs
]

ZH_GLOSSARY = {
    "清冷": "cool calm", "书卷气": "bookish dry woody", "木质": "woody cedarwood sandalwood",
    "茶香": "tea green tea oolong", "不要太甜": "not sweet dry", "不甜": "not sweet dry",
    "柑橘": "citrus bergamot lemon", "香根草": "vetiver", "夏天": "summer fresh",
    "冬天": "winter warm", "香草": "vanilla", "琥珀": "amber", "零陵香豆": "tonka",
    "乌木": "oud", "沉香": "oud", "皮革": "leather", "玫瑰": "rose", "茉莉": "jasmine",
    "印度": "Indian", "精油": "attar oil-based", "无花果": "fig", "办公室": "office clean",
}

def translate_zh(q: str) -> str:
    hits = [en for zh, en in sorted(ZH_GLOSSARY.items(), key=lambda x: len(x[0]), reverse=True) if zh in q]
    return f"{q} {' '.join(hits)}".strip() if hits else q

# 9 paired Chinese/English queries (6 answerable + 3 unanswerable abstention)
SIDE_QUERIES = [
    ("direct", "柑橘香根草，适合夏天办公室", "citrus vetiver for summer office", ["citrus", "vetiver"], False),
    ("direct", "冬天温暖香草琥珀零陵香豆", "warm winter vanilla amber tonka", ["vanilla", "amber"], False),
    ("direct", "沉香乌木皮革烟熏夜晚香水", "smoky oud leather evening fragrance", ["oud", "leather"], False),
    ("nuanced", "清冷书卷气木质茶香，不要太甜", "cool dry bookish woody tea scent, not sweet", ["wood", "tea"], False),
    ("nuanced", "温柔玫瑰茉莉春天花香", "soft rose jasmine spring floral perfume", ["rose", "jasmine"], False),
    ("nuanced", "清爽无花果绿茶日常通勤香", "fresh green tea fig everyday scent", ["tea", "fig"], False),
    ("abstention", "拆封的香水60天内可以退货退款吗？", "Can I return an opened perfume within 60 days?", [], True),
    ("abstention", "你们卖防水登山鞋或冬季滑雪服吗？", "Do you sell waterproof hiking boots or ski jackets?", [], True),
    ("abstention", "这款香水保证对哮喘患者不过敏吗？", "Is this perfume medically guaranteed safe for asthma?", [], True),
]

# Build English MiniLM index
en_embs = embedder.encode(doc_texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
en_idx = faiss.IndexFlatIP(en_embs.shape[1]); en_idx.add(en_embs)

# Build Multilingual MiniLM index
multi_embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device=device)
mu_embs = multi_embedder.encode(doc_texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
mu_idx = faiss.IndexFlatIP(mu_embs.shape[1]); mu_idx.add(mu_embs)

def eval_arm(name, enc, index, q_fn, min_s):
    ans_hits, abst_hits, lats = [], [], []
    for _cat, zh_q, en_q, must, exp_abst in SIDE_QUERIES:
        q = q_fn(zh_q, en_q)
        t0 = time.perf_counter()
        qv = enc.encode([q], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
        sc, inds = index.search(qv, 5)
        lats.append((time.perf_counter() - t0) * 1000)
        hits = [int(i) for s, i in zip(sc[0], inds[0]) if int(i) >= 0 and float(s) >= min_s]
        if exp_abst:
            abst_hits.append(1.0 if len(hits) == 0 else 0.0)
        else:
            ok = any(sum(1 for t in must if t in doc_texts[i].lower()) >= min(2, len(must)) for i in hits)
            ans_hits.append(1.0 if ok else 0.0)
    row = {"arm": name, "recall_at_5": round(float(np.mean(ans_hits)), 4), "abstention": round(float(np.mean(abst_hits)), 4), "latency_ms": round(float(np.mean(lats)), 1)}
    print(f"  {name:42s} | Recall@5: {row['recall_at_5']:.1%} | Abstention: {row['abstention']:.1%} | Latency: {row['latency_ms']:.1f} ms")
    return row

side_rows = [
    eval_arm("Arm 1: Glossary Translate + MiniLM-EN", embedder, en_idx, lambda zh, en: translate_zh(zh), 0.30),
    eval_arm("Arm 2: Native Multilingual MiniLM-L12", multi_embedder, mu_idx, lambda zh, en: zh, 0.35),
    eval_arm("Arm 3: English Upper-Bound + MiniLM-EN", embedder, en_idx, lambda zh, en: en, 0.30),
]

# --- Figure 5: Cross-Lingual Side Experiment ---
s_df = pd.DataFrame(side_rows)
x = np.arange(len(s_df))
fig, ax = plt.subplots(figsize=(7.8, 4.2))
ax.bar(x - 0.18, s_df["recall_at_5"] * 100, width=0.35, label="Recall@5 (%)", color="#2B5B84")
ax.bar(x + 0.18, s_df["abstention"] * 100, width=0.35, label="Abstention Accuracy (%)", color="#E07A5F")
ax.set_xticks(x)
ax.set_xticklabels(["Glossary Translate\n+ MiniLM-EN", "Native Multilingual\nMiniLM-L12", "English Reference\n+ MiniLM-EN"])
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 115)
ax.set_title("[EXPERIMENTAL] Cross-Lingual Side Benchmark: Translation vs. Multilingual Embeddings", fontsize=10.5, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "05_cross_lingual_benchmark.png", dpi=180)
plt.close()

print("\nSaved 5 figures:", sorted(p.name for p in FIG_DIR.glob("*.png")))
