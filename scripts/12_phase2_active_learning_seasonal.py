"""
12_phase2_active_learning_seasonal.py
=====================================
Phase 2 Modeling: Active Learning (Uncertainty Sampling) + 4-Season Evaluation
on the 57,700-row Multi-Season Dataset (train_thru_2024 / val_2025 / test_2026).

Pipeline (Zero Leakage, Isolated vLLM Subprocesses):
  1. Seed Round (Round 1):
     - Stratified 4-season sample: 800 TRAIN (200/season), 800 VAL (200/season), 800 TEST (200/season)
     - Dual-Teacher Consensus: Qwen/Qwen3-30B-A3B-FP8 + mistralai/Mistral-Small-24B-Instruct-2501
     - Train Round-1 SetFit (BAAI/bge-large-en-v1.5, num_iterations=5) + VAL-tuned TF-IDF & MiniLM
  2. Active Learning Round (Round 2 — Uncertainty Sampling on full 20,606 TRAIN pool):
     - Score all remaining unlabeled train_thru_2024 rows with Round-1 SetFit `predict_proba`
     - Select 600 highest-uncertainty boundary cases (|p - 0.5| smallest, 150/season)
     - Annotate those 600 hard boundary rows with Dual-Teacher Consensus
     - Retrain SetFit BGE-large, VAL-tuned TF-IDF (word+char_wb, negation-preserving), & MiniLM+MLP
  3. Final Evaluation on Locked test_2026 (Overall + Per-Season: Winter / Spring / Summer / Fall)
     comparing Round 1 (Random Seed) vs Round 2 (+ Active Learning) vs VADER & Twitter-RoBERTa.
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
from pathlib import Path

WORK_DIR = Path("/content/phase2_al_work")
REPO_DIR = Path("/content/perfume-guide")

SYSTEM_PROMPT = """You are an expert fragrance retail analyst performing sentiment classification on social media perfume discussions.
Understand perfume community slang and humor:
- "beast mode", "nuclear projection", "panty dropper", "women-killer", "chose violence", "poor financial decision with no regrets" = POSITIVE.
- "synthetic", "cloying", "screechy", "headache", "skin scent in 30 min", "weak longevity", "blind buy regret", "smells cheap", "overpriced" = NEGATIVE.

Return ONLY a single valid JSON object with key "overall" set to one of "positive", "negative", or "neutral". JSON only."""

FEW_SHOT = [
    ("user", "Text: Beast mode nuclear projection, lasts 12 hours easily and smells amazing!"),
    ("assistant", '{"overall":"positive"}'),
    ("user", "Text: Amazing vanilla drydown, but disappears in 2 hours and way overpriced."),
    ("assistant", '{"overall":"negative"}'),
    ("user", "Text: 1 year into this poor financial decision and no regrets!"),
    ("assistant", '{"overall":"positive"}'),
    ("user", "Text: Where can I buy a decant of Aventus in Canada?"),
    ("assistant", '{"overall":"neutral"}'),
]

VALID_OVR = {"positive", "negative", "neutral"}


def build_messages(text: str):
    return (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + [{"role": r, "content": c} for r, c in FEW_SHOT]
        + [{"role": "user", "content": f"Text: {str(text)[:500]}"}]
    )


def parse_overall(raw: str):
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"\{[^{}]*\}", cleaned, flags=re.S)
    if not m:
        return None
    try:
        v = str(json.loads(m.group(0)).get("overall", "")).lower().strip()
        return v if v in VALID_OVR else None
    except Exception:
        return None


def worker_teacher(role: str, texts_path: str, out_path: str):
    import torch
    from vllm import LLM, SamplingParams

    texts = json.load(open(texts_path))
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if role == "t1_qwen3":
        if vram_gb >= 70:
            cands = [("Qwen/Qwen3-30B-A3B-FP8", dict(max_model_len=1536, gpu_memory_utilization=0.90))]
        else:
            cands = [
                ("Qwen/Qwen3-30B-A3B-GPTQ-Int4", dict(max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
                ("Qwen/Qwen3-14B-AWQ", dict(max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
            ]
    else:
        if vram_gb >= 60:
            cands = [("mistralai/Mistral-Small-24B-Instruct-2501", dict(dtype="bfloat16", max_model_len=1536, gpu_memory_utilization=0.90))]
        else:
            cands = [
                ("casperhansen/mistral-small-24b-instruct-2501-awq", dict(max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
                ("mistralai/Mistral-Small-24B-Instruct-2501", dict(quantization="bitsandbytes", load_format="bitsandbytes", max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
            ]

    llm, chosen = None, None
    t0 = time.time()
    for mid, kw in cands:
        try:
            llm = LLM(model=mid, **kw)
            chosen = mid
            break
        except Exception as e:
            print(f"[{role}] Failed {mid}: {e}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
    if llm is None:
        raise RuntimeError(f"All candidates failed for {role}")

    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=24)
    prompts = []
    for txt in texts:
        try:
            p = tok.apply_chat_template(build_messages(txt), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(build_messages(txt), tokenize=False, add_generation_prompt=True)
        prompts.append(p)
    preds = [parse_overall(o.outputs[0].text) for o in llm.generate(prompts, sp)]
    print(f"[{role}] {chosen} | {len(preds)} rows in {time.time()-t0:.1f}s | valid={sum(x is not None for x in preds)/len(preds):.1%}", flush=True)
    with open(out_path, "w") as f:
        json.dump({"model": chosen, "preds": preds}, f)


def label_with_dual_teachers(tag: str, texts: list[str]) -> list[str | None]:
    tp = str(WORK_DIR / f"{tag}_texts.json")
    p1 = str(WORK_DIR / f"{tag}_t1.json")
    p2 = str(WORK_DIR / f"{tag}_t2.json")
    with open(tp, "w") as f:
        json.dump(texts, f)
    if not os.path.exists(p1):
        subprocess.check_call([sys.executable, __file__, "--worker", "t1_qwen3", "--texts", tp, "--out", p1])
    if not os.path.exists(p2):
        subprocess.check_call([sys.executable, __file__, "--worker", "t2_mistral", "--texts", tp, "--out", p2])
    y1 = json.load(open(p1))["preds"]
    y2 = json.load(open(p2))["preds"]
    return [a if (a is not None and a == b) else None for a, b in zip(y1, y2)]


def stratified_season_sample(df, per_season: int, seed: int = 42):
    parts = []
    for s in ("Winter", "Spring", "Summer", "Fall"):
        sub = df[df["season"] == s]
        parts.append(sub.sample(n=min(per_season, len(sub)), random_state=seed))
    return __import__("pandas").concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def run_pipeline():
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["WANDB_MODE"] = "disabled"
    for mod, pkg in [("vllm", "vllm"), ("setfit", "setfit"), ("nltk", "nltk")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    import nltk
    import numpy as np
    import pandas as pd
    import torch
    from datasets import Dataset
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    from scipy.sparse import hstack
    from setfit import SetFitModel, Trainer, TrainingArguments
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from transformers import pipeline

    WORK_DIR.mkdir(exist_ok=True)
    splits_dir = REPO_DIR / "data" / "phase2" / "splits"
    train_full = pd.read_csv(splits_dir / "train_thru_2024.csv")
    val_full = pd.read_csv(splits_dir / "val_2025.csv")
    test_full = pd.read_csv(splits_dir / "test_2026.csv")

    nltk.download("vader_lexicon", quiet=True)
    sia = SentimentIntensityAnalyzer()

    # Round 1 Seed: 800 TRAIN (200/season), 800 VAL (200/season), 800 TEST (200/season)
    tr_seed = stratified_season_sample(train_full, 200, seed=42)
    va_eval = stratified_season_sample(val_full, 200, seed=42)
    te_eval = stratified_season_sample(test_full, 200, seed=42)

    print("=== ROUND 1: Dual-Teacher Consensus on 2,400 Balanced Seasonal Rows ===", flush=True)
    seed_texts = tr_seed["text_clean"].tolist() + va_eval["text_clean"].tolist() + te_eval["text_clean"].tolist()
    seed_cons = label_with_dual_teachers("round1", seed_texts)

    tr_seed["cons"] = seed_cons[:len(tr_seed)]
    va_eval["cons"] = seed_cons[len(tr_seed):len(tr_seed)+len(va_eval)]
    te_eval["cons"] = seed_cons[len(tr_seed)+len(va_eval):]

    tr_r1 = tr_seed.dropna(subset=["cons"]).copy()
    va_c = va_eval.dropna(subset=["cons"]).copy()
    te_c = te_eval.dropna(subset=["cons"]).copy()
    for d in (tr_r1, va_c, te_c):
        d["y_neg"] = (d["cons"] == "negative").astype(int)

    print(f"Round-1 Consensus -> TRAIN: {len(tr_r1)} (neg={tr_r1['y_neg'].sum()}) | VAL: {len(va_c)} (neg={va_c['y_neg'].sum()}) | TEST: {len(te_c)} (neg={te_c['y_neg'].sum()})", flush=True)

    def train_setfit(df_tr):
        sf = SetFitModel.from_pretrained("BAAI/bge-large-en-v1.5")
        ds = Dataset.from_dict({"text": df_tr["text_clean"].tolist(), "label": df_tr["y_neg"].tolist()})
        args = TrainingArguments(batch_size=32, num_epochs=1, num_iterations=5, eval_strategy="no", save_strategy="no", report_to="none")
        Trainer(model=sf, args=args, train_dataset=ds).train()
        return sf

    def best_val_threshold(probs_va, y_va):
        best_th, best_f1 = 0.5, -1.0
        for th in np.linspace(0.20, 0.80, 25):
            f1 = f1_score(y_va, (probs_va >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_th = f1, float(th)
        return best_th

    def eval_block(name, y_true, y_pred, seasons):
        overall = {
            "model": name,
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        }
        for s in ("Winter", "Spring", "Summer", "Fall"):
            mask = (seasons == s)
            overall[f"f1_{s.lower()}"] = round(float(f1_score(y_true[mask], y_pred[mask], zero_division=0)), 4)
        return overall

    # Train Round-1 SetFit & score full remaining TRAIN pool for Active Learning
    print("\n=== Training Round-1 SetFit (BGE-large, num_iterations=5) ===", flush=True)
    sf_r1 = train_setfit(tr_r1)
    p_va_r1 = sf_r1.predict_proba(va_c["text_clean"].tolist()).numpy()[:, 1]
    p_te_r1 = sf_r1.predict_proba(te_c["text_clean"].tolist()).numpy()[:, 1]
    th_r1 = best_val_threshold(p_va_r1, va_c["y_neg"].values)

    # Round 2 Active Learning: Uncertainty sampling over remaining train_thru_2024
    used_ids = set(tr_seed["item_id"])
    pool = train_full[~train_full["item_id"].isin(used_ids)].copy().reset_index(drop=True)
    print(f"\n=== ROUND 2 ACTIVE LEARNING: Scoring {len(pool):,} Unlabeled TRAIN Rows ===", flush=True)
    pool_probs = sf_r1.predict_proba(pool["text_clean"].tolist()).numpy()[:, 1]
    pool["uncertainty"] = np.abs(pool_probs - 0.5)

    # Select 600 hardest boundary rows (150 per season)
    al_parts = [pool[pool["season"] == s].nsmallest(150, "uncertainty") for s in ("Winter", "Spring", "Summer", "Fall")]
    al_batch = pd.concat(al_parts).sample(frac=1.0, random_state=42).reset_index(drop=True)
    del sf_r1; gc.collect(); torch.cuda.empty_cache()

    al_batch["cons"] = label_with_dual_teachers("round2_al", al_batch["text_clean"].tolist())
    al_c = al_batch.dropna(subset=["cons"]).copy()
    al_c["y_neg"] = (al_c["cons"] == "negative").astype(int)
    tr_r2 = pd.concat([tr_r1, al_c], ignore_index=True)
    print(f"Active Learning Added: +{len(al_c)} hard rows (neg={al_c['y_neg'].sum()}) -> Combined TRAIN: {len(tr_r2)} (neg={tr_r2['y_neg'].sum()})", flush=True)

    # Train Round-2 SetFit (+ Active Learning)
    print("\n=== Training Round-2 SetFit (+ Active Learning) ===", flush=True)
    sf_r2 = train_setfit(tr_r2)
    p_va_r2 = sf_r2.predict_proba(va_c["text_clean"].tolist()).numpy()[:, 1]
    p_te_r2 = sf_r2.predict_proba(te_c["text_clean"].tolist()).numpy()[:, 1]
    th_r2 = best_val_threshold(p_va_r2, va_c["y_neg"].values)
    del sf_r2; gc.collect(); torch.cuda.empty_cache()

    # Upgraded Classic Model: Negation-Preserving Word + Char TF-IDF + Balanced LogReg (VAL-tuned threshold)
    vec_w = TfidfVectorizer(ngram_range=(1, 3), max_features=20000, sublinear_tf=True)
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True)
    X_tr = hstack([vec_w.fit_transform(tr_r2["text_clean"]), vec_c.fit_transform(tr_r2["text_clean"])])
    X_va = hstack([vec_w.transform(va_c["text_clean"]), vec_c.transform(va_c["text_clean"])])
    X_te = hstack([vec_w.transform(te_c["text_clean"]), vec_c.transform(te_c["text_clean"])])
    lr = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000).fit(X_tr, tr_r2["y_neg"])
    th_lr = best_val_threshold(lr.predict_proba(X_va)[:, 1], va_c["y_neg"].values)
    lr_te_pred = (lr.predict_proba(X_te)[:, 1] >= th_lr).astype(int)

    # Baselines: VADER & Twitter-RoBERTa on locked test_2026
    vader_te = np.array([int(sia.polarity_scores(t)["compound"] <= -0.05) for t in te_c["text_clean"]])
    rob = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", device=0, truncation=True, max_length=256, batch_size=32)
    rob_te = np.array([int(o["label"].lower() == "negative") for o in rob(te_c["text_clean"].tolist())])

    y_te, s_te = te_c["y_neg"].values, te_c["season"].values
    results = [
        eval_block("VADER (Lexicon Baseline)", y_te, vader_te, s_te),
        eval_block("Twitter-RoBERTa (Zero-Shot)", y_te, rob_te, s_te),
        eval_block("TF-IDF Word+Char + LogReg (AL + VAL-th)", y_te, lr_te_pred, s_te),
        eval_block("SetFit BGE-large (Round 1: Random Seed)", y_te, (p_te_r1 >= th_r1).astype(int), s_te),
        eval_block("SetFit BGE-large (Round 2: + Active Learning)", y_te, (p_te_r2 >= th_r2).astype(int), s_te),
    ]

    summary = {
        "train_r1_rows": len(tr_r1), "train_r1_neg": int(tr_r1["y_neg"].sum()),
        "train_r2_al_rows": len(tr_r2), "train_r2_al_neg": int(tr_r2["y_neg"].sum()),
        "val_2025_rows": len(va_c), "val_2025_neg": int(va_c["y_neg"].sum()),
        "test_2026_rows": len(te_c), "test_2026_neg": int(te_c["y_neg"].sum()),
        "test_2026_4season_benchmark": results,
    }
    with open("/content/phase2_al_seasonal_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== PHASE 2 LOCKED TEST_2026 BENCHMARK (OVERALL + 4 SEASONS) ===")
    print(pd.DataFrame(results).to_string(index=False))
    print("\n=== FINAL PHASE 2 JSON ===\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["t1_qwen3", "t2_mistral"], default=None)
    ap.add_argument("--texts", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.worker:
        worker_teacher(a.worker, a.texts, a.out)
    else:
        run_pipeline()
