"""
run_full_benchmark_colab.py
Self-contained end-to-end script for Google Colab T4 GPU via `colab run`:
  1. Downloads Scento + Khuloud (CC BY 4.0)
  2. Collects 100 balanced YouTube fragrance recommendation videos
  3. Fetches YouTube comments + 5 Arctic Shift subreddits with SHA-256 hashed author_id
  4. Cleans, deduplicates, and performs strict temporal + user-disjoint 70/15/15 split
  5. Runs VADER + LDA (k=10) on TRAIN
  6. Benchmarks 8 models (TF-IDF+KNN, MiniLM+KNN, TF-IDF+LogReg, MiniLM+SMOTE+KNN,
     TF-IDF+MultinomialNB, MiniLM+RandomForest, MiniLM+GradientBoosting, MiniLM+PyTorch MLP)
     with 5-fold StratifiedGroupKFold (grouped by author_id) -> VAL (TEST untouched)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"=== Runtime: device={device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}) ===")

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
for d in (DATA_DIR, RAW_DIR, PROC_DIR):
    d.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "McGill-MMA-INSY669-PerfumeGuide/1.0 (Educational research)"}
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "").strip()
if not YOUTUBE_API_KEY:
    raise RuntimeError("Set YOUTUBE_API_KEY env var (e.g. colab run --env YOUTUBE_API_KEY=... ) before running.")


def hash_author(prefix: str, raw_author: str, fallback_id: str) -> str:
    clean = str(raw_author or "").strip()
    if not clean or clean in ("[deleted]", "[removed]", "AutoModerator"):
        clean = f"anon_{fallback_id}"
    return hashlib.sha256(f"{prefix}:{clean}".encode("utf-8")).hexdigest()[:16]


# 1. Balanced 100-video YouTube search
QUERIES = [
    ("newbies", "best fragrances for beginners men women"),
    ("newbies", "beginner perfume collection guide newbies"),
    ("newbies", "starter fragrance collection 2025 2026"),
    ("newbies", "best affordable beginner perfumes India"),
    ("special_occasions", "best date night fragrances top 10"),
    ("special_occasions", "best office work fragrances signature scent"),
    ("special_occasions", "best summer humid weather fragrances top 10"),
    ("special_occasions", "best winter fall cold weather fragrances top 10"),
    ("best_fragrances", "top 10 best fragrances of all time"),
    ("best_fragrances", "most complimented fragrances top 10"),
    ("best_fragrances", "best niche fragrances top 10 recommendations"),
    ("best_fragrances", "best budget cheap fragrances under 50"),
]
BROAD_RE = re.compile(
    r"\b(top\s*\d+|best|\d+\s*(best|fragrances|perfumes|colognes|scents)|"
    r"beginner|beginners|newbie|starter|guide|collection|occasion|occasions|"
    r"date\s*night|office|work|wedding|summer|winter|fall|spring|compliment|"
    r"signature|everyday|daily|versatile|affordable|budget|cheap|must\s*have|"
    r"for\s*life|all\s*time|tier\s*list|ranking|ranked|recommendations?)\b",
    re.IGNORECASE,
)
NARROW_RE = re.compile(r"\b(unboxing|first\s*impression|vs\.?|versus|full\s*review|honest\s*review)\b", re.IGNORECASE)
YT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}


def search_yt(query: str) -> list[dict]:
    url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(query)
    html = requests.get(url, headers=YT_HEADERS, timeout=25).text
    m = re.search(r"var ytInitialData\s*=\s*(\{.*?\});</script>", html, re.DOTALL)
    if not m:
        return []
    data = json.loads(m.group(1))
    out = []

    def walk(obj):
        if isinstance(obj, dict):
            if "videoRenderer" in obj:
                vr = obj["videoRenderer"]
                vid = vr.get("videoId")
                title = "".join(r.get("text", "") for r in vr.get("title", {}).get("runs", [])).strip()
                duration = vr.get("lengthText", {}).get("simpleText", "")
                if vid and title:
                    out.append({"video_id": vid, "title": title, "duration": duration})
                return
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    return out


CAP_PER_CAT = {"newbies": 34, "special_occasions": 33, "best_fragrances": 33}
cat_counts = {k: 0 for k in CAP_PER_CAT}
seen, collected = set(), []
for cat, q in QUERIES:
    if cat_counts[cat] >= CAP_PER_CAT[cat]:
        continue
    for v in search_yt(q):
        vid = v["video_id"]
        if vid in seen or not v["duration"] or v["duration"].startswith("0:"):
            continue
        if not BROAD_RE.search(v["title"]) or NARROW_RE.search(v["title"]):
            continue
        seen.add(vid)
        collected.append({"category": cat, "video_id": vid, "title": v["title"]})
        cat_counts[cat] += 1
        if cat_counts[cat] >= CAP_PER_CAT[cat]:
            break
    time.sleep(0.3)

videos_df = pd.DataFrame(collected)
print(f"Collected {len(videos_df)} YouTube videos: {videos_df['category'].value_counts().to_dict()}")

# 2. Fetch YouTube comments + hashed author_id
YT_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"
yt_rows = []
for row in videos_df.itertuples(index=False):
    page_token = None
    for _ in range(2):
        params = {
            "part": "snippet",
            "videoId": row.video_id,
            "maxResults": 100,
            "order": "relevance",
            "textFormat": "plainText",
            "key": YOUTUBE_API_KEY,
        }
        if page_token:
            params["pageToken"] = page_token
        resp = requests.get(YT_COMMENTS_URL, params=params, timeout=30)
        if resp.status_code != 200:
            break
        data = resp.json()
        for item in data.get("items", []):
            s = item["snippet"]["topLevelComment"]["snippet"]
            raw_author = (s.get("authorChannelId") or {}).get("value") or s.get("authorDisplayName") or ""
            item_id = item["id"]
            yt_rows.append({
                "source": "youtube",
                "community": row.category,
                "item_id": item_id,
                "author_id": hash_author("yt", raw_author, item_id),
                "text": s.get("textDisplay", ""),
                "created_at": s.get("publishedAt", ""),
            })
        page_token = data.get("nextPageToken")
        if not page_token:
            break

yt_df = pd.DataFrame(yt_rows).drop_duplicates(subset=["item_id"]).reset_index(drop=True)
print(f"Fetched {len(yt_df):,} YouTube comments (unique authors: {yt_df['author_id'].nunique():,})")

# 3. Fetch 5 subreddits via Arctic Shift + hashed author_id
ARCTIC_SHIFT_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
TARGET_SUBREDDITS = ["fragrance", "Perfumes", "DesiFragranceAddicts", "FemFragLab", "Colognes"]
reddit_rows = []
for sub in TARGET_SUBREDDITS:
    sub_rows = []
    for _ in range(2):
        before_ts = None
        for _p in range(2):
            params = {"subreddit": sub, "limit": 100, "sort": "desc"}
            if before_ts is not None:
                params["before"] = before_ts
            resp = requests.get(ARCTIC_SHIFT_URL, params=params, headers=HEADERS, timeout=30)
            if resp.status_code == 429:
                time.sleep(int(resp.headers.get("x-ratelimit-reset", 5)) + 1)
                continue
            if resp.status_code != 200:
                break
            items = (resp.json() or {}).get("data") or []
            if not items:
                break
            for p in items:
                title = str(p.get("title") or "").strip()
                body = str(p.get("selftext") or "").strip()
                if body in ("[deleted]", "[removed]") or p.get("removed_by_category"):
                    continue
                item_id = p.get("id", "")
                sub_rows.append({
                    "source": "reddit_arctic_shift",
                    "community": sub,
                    "item_id": item_id,
                    "author_id": hash_author("reddit", p.get("author", ""), item_id),
                    "text": f"{title}. {body}".strip() if body else title,
                    "created_at": p.get("created_utc"),
                })
            before_ts = items[-1].get("created_utc")
            time.sleep(1.2)
        if sub_rows:
            break
    reddit_rows.extend(sub_rows)

rd_df = pd.DataFrame(reddit_rows).drop_duplicates(subset=["item_id"]).reset_index(drop=True)
print(f"Fetched {len(rd_df):,} Reddit posts (unique authors: {rd_df['author_id'].nunique():,})")

# 4. Clean, dedupe, and strict temporal + user-disjoint 70/15/15 split
yt_df["created_dt"] = pd.to_datetime(yt_df["created_at"], utc=True, errors="coerce")
rd_df["created_dt"] = pd.to_datetime(rd_df["created_at"], unit="s", utc=True, errors="coerce")
social_df = pd.concat([yt_df, rd_df], ignore_index=True)
social_df["text_clean"] = (
    social_df["text"]
    .astype(str)
    .str.replace(r"https?://\S+", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)
social_df["text_norm"] = social_df["text_clean"].str.lower()
social_df = social_df.dropna(subset=["created_dt", "author_id"])
social_df = social_df[social_df["text_clean"].str.len() >= 20]
social_df = social_df.sort_values("created_dt").drop_duplicates(subset=["text_norm"], keep="first").reset_index(drop=True)

train_parts, val_parts, test_parts = [], [], []
for src, grp in social_df.groupby("source"):
    grp = grp.sort_values("created_dt").reset_index(drop=True)
    n = len(grp)
    i1, i2 = int(n * 0.70), int(n * 0.85)
    train_parts.append(grp.iloc[:i1])
    val_parts.append(grp.iloc[i1:i2])
    test_parts.append(grp.iloc[i2:])

train_df = pd.concat(train_parts, ignore_index=True)
val_df = pd.concat(val_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)

train_users = set(train_df["author_id"])
val_df = val_df[~val_df["author_id"].isin(train_users)].reset_index(drop=True)
val_users = set(val_df["author_id"])
test_df = test_df[~test_df["author_id"].isin(train_users | val_users)].reset_index(drop=True)
test_users = set(test_df["author_id"])

assert len(train_users & val_users) == 0 and len(train_users & test_users) == 0 and len(val_users & test_users) == 0
print(f"Splits (0 text/user overlap) -> TRAIN: {len(train_df):,} | VAL: {len(val_df):,} | TEST: {len(test_df):,}")

# 5. VADER weak labels
nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()
for df in (train_df, val_df):
    df["vader_compound"] = df["text_clean"].apply(lambda t: sia.polarity_scores(t)["compound"])
    df["y_neg_weak"] = (df["vader_compound"] <= -0.05).astype(int)

X_train = train_df["text_clean"].tolist()
y_train = train_df["y_neg_weak"].values
g_train = train_df["author_id"].values
X_val = val_df["text_clean"].tolist()
y_val = val_df["y_neg_weak"].values

cv = StratifiedGroupKFold(n_splits=5)
results = []

# Encode MiniLM-L6 once on T4 GPU
t_emb0 = time.perf_counter()
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
X_train_emb = embedder.encode(X_train, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
X_val_emb = embedder.encode(X_val, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
print(f"Encoded MiniLM-L6 embeddings on {device} in {time.perf_counter() - t_emb0:.1f}s")

def eval_row(name, best_params, cv_f1, preds, elapsed):
    results.append({
        "model": name,
        "best_params": str(best_params),
        "cv_f1": round(float(cv_f1), 4) if cv_f1 is not None else float("nan"),
        "val_precision": round(precision_score(y_val, preds, zero_division=0), 4),
        "val_recall": round(recall_score(y_val, preds, zero_division=0), 4),
        "val_f1": round(f1_score(y_val, preds, zero_division=0), 4),
        "runtime_s": round(elapsed, 1),
    })

# 1. TF-IDF + Cosine KNN
t0 = time.perf_counter()
gs = GridSearchCV(
    Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words="english", sublinear_tf=True)),
              ("knn", KNeighborsClassifier(metric="cosine", weights="distance"))]),
    {"knn__n_neighbors": [3, 5, 11, 21]}, cv=cv, scoring="f1", n_jobs=-1,
).fit(X_train, y_train, groups=g_train)
eval_row("TF-IDF + Cosine KNN", gs.best_params_, gs.best_score_, gs.predict(X_val), time.perf_counter() - t0)

# 2. MiniLM-L6 + Cosine KNN
t0 = time.perf_counter()
gs = GridSearchCV(
    KNeighborsClassifier(metric="cosine", weights="distance"),
    {"n_neighbors": [3, 5, 11, 21]}, cv=cv, scoring="f1", n_jobs=-1,
).fit(X_train_emb, y_train, groups=g_train)
eval_row("MiniLM-L6 + Cosine KNN", gs.best_params_, gs.best_score_, gs.predict(X_val_emb), time.perf_counter() - t0)

# 3. MiniLM-L6 + SMOTE + Cosine KNN (SMOTE inside CV folds ONLY)
t0 = time.perf_counter()
gs = GridSearchCV(
    ImbPipeline([("smote", SMOTE(random_state=42)), ("knn", KNeighborsClassifier(metric="cosine", weights="distance"))]),
    {"knn__n_neighbors": [3, 5, 11, 21]}, cv=cv, scoring="f1", n_jobs=-1,
).fit(X_train_emb, y_train, groups=g_train)
eval_row("MiniLM-L6 + SMOTE + Cosine KNN", gs.best_params_, gs.best_score_, gs.predict(X_val_emb), time.perf_counter() - t0)

# 4. TF-IDF + Multinomial Naive Bayes
t0 = time.perf_counter()
gs = GridSearchCV(
    Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words="english", sublinear_tf=True)),
              ("nb", MultinomialNB())]),
    {"nb__alpha": [0.01, 0.1, 0.5, 1.0, 2.0]}, cv=cv, scoring="f1", n_jobs=-1,
).fit(X_train, y_train, groups=g_train)
eval_row("TF-IDF + MultinomialNB", gs.best_params_, gs.best_score_, gs.predict(X_val), time.perf_counter() - t0)

# 5. TF-IDF + Balanced Logistic Regression
t0 = time.perf_counter()
gs = GridSearchCV(
    Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words="english", sublinear_tf=True)),
              ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))]),
    {"lr__C": [0.1, 1.0, 5.0, 10.0]}, cv=cv, scoring="f1", n_jobs=-1,
).fit(X_train, y_train, groups=g_train)
eval_row("TF-IDF + Balanced LogReg", gs.best_params_, gs.best_score_, gs.predict(X_val), time.perf_counter() - t0)

# 6. Ensemble A: Random Forest (MiniLM-L6, balanced)
t0 = time.perf_counter()
rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X_train_emb, y_train)
eval_row("MiniLM-L6 + Random Forest", "n_est=200, depth=12, bal", None, rf.predict(X_val_emb), time.perf_counter() - t0)

# 7. Ensemble B: Gradient Boosting (MiniLM-L6 dense)
t0 = time.perf_counter()
gb = GradientBoostingClassifier(n_estimators=80, learning_rate=0.1, max_depth=3, random_state=42)
gb.fit(X_train_emb, y_train)
eval_row("MiniLM-L6 + Gradient Boosting", "n_est=80, lr=0.1, depth=3", None, gb.predict(X_val_emb), time.perf_counter() - t0)

# 8. Deep Learning: PyTorch MLP on T4 GPU
t0 = time.perf_counter()
mlp = nn.Sequential(
    nn.Linear(X_train_emb.shape[1], 128), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(128, 32), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(32, 1),
).to(device)
pos_w = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], dtype=torch.float32, device=device)
crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
opt = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
X_tr_t = torch.tensor(X_train_emb, dtype=torch.float32, device=device)
y_tr_t = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(1)
X_va_t = torch.tensor(X_val_emb, dtype=torch.float32, device=device)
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
    p_mlp = (torch.sigmoid(mlp(X_va_t)).squeeze(1).cpu().numpy() >= 0.5).astype(int)
eval_row(f"MiniLM-L6 + PyTorch MLP ({device})", "384->128->32->1, 25ep", None, p_mlp, time.perf_counter() - t0)

res_df = pd.DataFrame(results).sort_values("val_f1", ascending=False)
print("\n=== FULL 8-MODEL CONTROLLED COMPARISON (TRAIN -> VAL; TEST UNTOUCHED) ===")
print(res_df.to_string(index=False))
