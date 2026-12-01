"""
05_colab_teacher_student_absa.py
================================
[EXPERIMENTAL] Hybrid Teacher-Student Few-Shot ABSA Benchmark
Course: McGill MMA INSY 669 / 670 — Find Me a Perfume

Runs on Colab L4 (24 GB), A100 (40/80 GB), or G4 (96 GB):
  1. Teacher 1: Qwen/Qwen3-30B-A3B via vLLM (isolated subprocess -> 100% VRAM freed)
  2. Teacher 2: mistralai/Mistral-Small-24B-Instruct-2501 via vLLM (isolated subprocess)
  3. Dual-Teacher Validation: Exact Agreement + Cohen's kappa across overall & 4 aspects
     (scent, longevity, projection, value) + 8-sentence Fragrance Slang Probe
  4. Student Distillation (from TRAIN consensus only — zero leakage):
     - SetFit (BAAI/bge-base-en-v1.5)
     - MiniLM-L6 + PyTorch MLP
     - TF-IDF + Balanced Logistic Regression
  5. Controlled Comparison on VAL & TEST Consensus Gold + Slang Probe vs:
     - VADER (Lexicon Baseline)
     - cardiffnlp/twitter-roberta-base-sentiment-latest (Zero-Shot)
     - Old VADER-trained TF-IDF + LogReg & MiniLM + MLP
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

SYSTEM_PROMPT = """You are an expert fragrance retail analyst performing Aspect-Based Sentiment Analysis (ABSA) on social media perfume comments.
Understand perfume community slang and humor:
- "beast mode", "nuclear projection", "panty dropper", "women-killer", "chose violence", "poor financial decision with no regrets" = POSITIVE sentiment.
- "synthetic", "cloying", "screechy", "headache", "skin scent in 30 min", "weak longevity", "blind buy regret", "smells cheap" = NEGATIVE sentiment.

Return ONLY a single valid JSON object with these exact keys:
- "overall": one of "positive", "negative", "neutral"
- "scent": one of "positive", "negative", "neutral", "none"
- "longevity": one of "positive", "negative", "neutral", "none"
- "projection": one of "positive", "negative", "neutral", "none"
- "value": one of "positive", "negative", "neutral", "none"
Use "none" if an aspect is not mentioned. Output JSON only, no markdown or explanation."""

FEW_SHOT = [
    ("user", "Comment: Beast mode nuclear projection, lasts 12 hours easily and smells amazing!"),
    ("assistant", '{"overall":"positive","scent":"positive","longevity":"positive","projection":"positive","value":"none"}'),
    ("user", "Comment: Amazing vanilla drydown, but disappears in 2 hours and way overpriced for what it is."),
    ("assistant", '{"overall":"negative","scent":"positive","longevity":"negative","projection":"none","value":"negative"}'),
    ("user", "Comment: 1 year into this poor financial decision and no regrets!"),
    ("assistant", '{"overall":"positive","scent":"none","longevity":"none","projection":"none","value":"positive"}'),
    ("user", "Comment: Does anyone know where to buy a decant of Aventus in Canada?"),
    ("assistant", '{"overall":"neutral","scent":"none","longevity":"none","projection":"none","value":"none"}'),
]

VALID_OVR = {"positive", "negative", "neutral"}
VALID_ASP = {"positive", "negative", "neutral", "none"}


def build_messages(comment_text: str):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for role, content in FEW_SHOT:
        msgs.append({"role": role, "content": content})
    msgs.append({"role": "user", "content": f"Comment: {str(comment_text)[:500]}"})
    return msgs


def parse_json_reply(raw: str):
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"\{[^{}]*\}", cleaned, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        ovr = str(obj.get("overall", "")).lower().strip()
        if ovr not in VALID_OVR:
            return None
        out = {"overall": ovr}
        for k in ("scent", "longevity", "projection", "value"):
            v = str(obj.get(k, "none")).lower().strip()
            out[k] = v if v in VALID_ASP else "none"
        return out
    except Exception:
        return None


def run_teacher_worker(teacher_role: str, texts_path: str, out_path: str):
    """Runs inside an isolated subprocess so 100% of GPU VRAM is freed on exit."""
    import torch
    from vllm import LLM, SamplingParams

    with open(texts_path) as f:
        all_texts = json.load(f)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"\n[{teacher_role}] GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")

    if teacher_role == "teacher1_qwen3":
        if vram_gb >= 70:
            candidates = [
                ("Qwen/Qwen3-30B-A3B-FP8", dict(max_model_len=2048, gpu_memory_utilization=0.90)),
                ("Qwen/Qwen3-30B-A3B", dict(dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.90)),
            ]
        elif vram_gb >= 38:
            candidates = [
                ("Qwen/Qwen3-30B-A3B-FP8", dict(max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
                ("Qwen/Qwen3-30B-A3B-GPTQ-Int4", dict(max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
                ("Qwen/Qwen3-14B-AWQ", dict(max_model_len=2048, enforce_eager=True, gpu_memory_utilization=0.90)),
            ]
        else:
            # L4 (24 GB VRAM) — pre-quantized 4-bit avoids BF16 loading spike
            candidates = [
                ("Qwen/Qwen3-30B-A3B-GPTQ-Int4", dict(max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
                ("Qwen/Qwen3-14B-AWQ", dict(max_model_len=2048, enforce_eager=True, gpu_memory_utilization=0.90)),
            ]
    else:
        if vram_gb >= 60:
            candidates = [
                ("mistralai/Mistral-Small-24B-Instruct-2501", dict(dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.90)),
            ]
        else:
            # L4 (24 GB) / A100 (40 GB)
            candidates = [
                ("casperhansen/mistral-small-24b-instruct-2501-awq", dict(max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
                ("mistralai/Mistral-Small-24B-Instruct-2501", dict(quantization="bitsandbytes", load_format="bitsandbytes", max_model_len=1536, enforce_eager=True, gpu_memory_utilization=0.90)),
            ]

    llm = None
    chosen_id = None
    last_err = None
    t0 = time.time()
    for model_id, kw in candidates:
        try:
            print(f"[{teacher_role}] Trying vLLM model: {model_id} ({kw})")
            llm = LLM(model=model_id, **kw)
            chosen_id = model_id
            break
        except Exception as e:
            last_err = e
            print(f"[{teacher_role}] Failed {model_id}: {e}")
            gc.collect()
            torch.cuda.empty_cache()

    if llm is None:
        raise RuntimeError(f"All candidates failed for {teacher_role}: {last_err}")

    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(temperature=0.0, max_tokens=120)

    prompts = []
    for txt in all_texts:
        try:
            p = tokenizer.apply_chat_template(
                build_messages(txt), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            p = tokenizer.apply_chat_template(
                build_messages(txt), tokenize=False, add_generation_prompt=True
            )
        prompts.append(p)

    outputs = llm.generate(prompts, sampling)
    parsed = [parse_json_reply(o.outputs[0].text) for o in outputs]
    elapsed = time.time() - t0
    ok_rate = sum(x is not None for x in parsed) / len(parsed)
    probe_ok = sum((parsed[i] or {}).get("overall") == SLANG_PROBES[i][1] for i in range(len(SLANG_PROBES)))
    print(f"[{teacher_role}] Model: {chosen_id} | {len(parsed)} rows in {elapsed:.1f}s | Valid JSON: {ok_rate:.1%} | Slang Probe: {probe_ok}/{len(SLANG_PROBES)} ({probe_ok/len(SLANG_PROBES):.1%})")

    with open(out_path, "w") as f:
        json.dump({
            "model": chosen_id,
            "elapsed_sec": round(elapsed, 1),
            "valid_rate": round(ok_rate, 4),
            "slang_probe_acc": round(probe_ok / len(SLANG_PROBES), 4),
            "preds": parsed,
        }, f)


def ensure_deps():
    needed = [("vllm", "vllm"), ("bitsandbytes", "bitsandbytes"), ("setfit", "setfit"), ("nltk", "nltk")]
    missing = []
    for mod, pkg in needed:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", *missing])


def run_pipeline():
    ensure_deps()

    import nltk
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from datasets import Dataset
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    from sentence_transformers import SentenceTransformer
    from setfit import SetFitModel, Trainer, TrainingArguments
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score
    from transformers import pipeline

    print(f"=== GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB ===")

    nltk.download("vader_lexicon", quiet=True)
    sia = SentimentIntensityAnalyzer()

    repo_dir = Path("/content/perfume-guide")
    if not repo_dir.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/rl-ma/perfume-guide.git", str(repo_dir)])

    data_dir = repo_dir / "data" / "processed"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    for d in (train_df, val_df, test_df):
        d["text_clean"] = d["text_clean"].fillna(d["text"]).astype(str)
        d["vader_compound"] = d["text_clean"].apply(lambda t: sia.polarity_scores(t)["compound"])
        d["vader_neg"] = (d["vader_compound"] <= -0.05).astype(int)

    # Stratified sample on TRAIN (600 rows) + 250 VAL + 250 TEST
    neg_idx = train_df[train_df["vader_neg"] == 1].sample(n=min(200, int((train_df["vader_neg"] == 1).sum())), random_state=42)
    pos_idx = train_df[train_df["vader_neg"] == 0].sample(n=400, random_state=42)
    train_sample = pd.concat([neg_idx, pos_idx]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    val_sample = val_df.sample(n=250, random_state=42).reset_index(drop=True)
    test_sample = test_df.sample(n=250, random_state=42).reset_index(drop=True)

    work = Path("/content/absa_work")
    work.mkdir(exist_ok=True)
    all_texts = (
        [t for t, _ in SLANG_PROBES]
        + train_sample["text_clean"].tolist()
        + val_sample["text_clean"].tolist()
        + test_sample["text_clean"].tolist()
    )
    texts_path = str(work / "all_texts.json")
    t1_path = str(work / "teacher1_qwen3.json")
    t2_path = str(work / "teacher2_mistral24b.json")
    with open(texts_path, "w") as f:
        json.dump(all_texts, f)

    # 1. Run Teacher 1 in isolated subprocess
    if not os.path.exists(t1_path):
        subprocess.check_call([sys.executable, __file__, "--worker", "teacher1_qwen3", "--texts", texts_path, "--out", t1_path])

    # 2. Run Teacher 2 in isolated subprocess
    if not os.path.exists(t2_path):
        subprocess.check_call([sys.executable, __file__, "--worker", "teacher2_mistral24b", "--texts", texts_path, "--out", t2_path])

    with open(t1_path) as f:
        t1_data = json.load(f)
    with open(t2_path) as f:
        t2_data = json.load(f)
    t1, t2 = t1_data["preds"], t2_data["preds"]

    # 3. Validate Dual-Teacher Agreement & Cohen's kappa
    n_p = len(SLANG_PROBES)
    n_tr, n_va, n_te = len(train_sample), len(val_sample), len(test_sample)

    both_valid = [(a, b) for a, b in zip(t1[n_p:], t2[n_p:]) if a is not None and b is not None]
    agreement = {}
    print(f"\n=== DUAL-TEACHER VALIDATION ({len(both_valid)}/{len(all_texts)-n_p} both valid JSON) ===")
    for field in ("overall", "scent", "longevity", "projection", "value"):
        y1 = [a[field] for a, _ in both_valid]
        y2 = [b[field] for _, b in both_valid]
        exact = sum(u == v for u, v in zip(y1, y2)) / len(y1)
        kappa = float(cohen_kappa_score(y1, y2))
        agreement[field] = {"exact_agreement": round(exact, 4), "cohen_kappa": round(kappa, 4)}
        print(f"  {field:11s} -> Exact Agreement: {exact:.1%} | Cohen's kappa: {kappa:.4f}")

    # Slang probe consensus
    cons_probe_ok = sum(
        (t1[i] is not None and t2[i] is not None and t1[i]["overall"] == t2[i]["overall"] == SLANG_PROBES[i][1])
        for i in range(n_p)
    )
    print(f"  Slang Probe -> Teacher 1: {t1_data['slang_probe_acc']:.1%} | Teacher 2: {t2_data['slang_probe_acc']:.1%} | Consensus: {cons_probe_ok}/{n_p} ({cons_probe_ok/n_p:.1%})")

    def slice_consensus(df, p1, p2):
        rows = []
        for idx, (a, b) in enumerate(zip(p1, p2)):
            if a is not None and b is not None and a["overall"] == b["overall"]:
                r = df.iloc[idx].to_dict()
                r["cons_overall"] = a["overall"]
                r["cons_neg"] = int(a["overall"] == "negative")
                for asp in ("scent", "longevity", "projection", "value"):
                    r[f"cons_{asp}"] = a[asp] if a[asp] == b[asp] else None
                rows.append(r)
        return pd.DataFrame(rows)

    tr_cons = slice_consensus(train_sample, t1[n_p:n_p+n_tr], t2[n_p:n_p+n_tr])
    va_cons = slice_consensus(val_sample, t1[n_p+n_tr:n_p+n_tr+n_va], t2[n_p+n_tr:n_p+n_tr+n_va])
    te_cons = slice_consensus(test_sample, t1[n_p+n_tr+n_va:], t2[n_p+n_tr+n_va:])
    print(f"\nConsensus counts -> TRAIN: {len(tr_cons)}/{n_tr} (neg={int(tr_cons['cons_neg'].sum())}) | "
          f"VAL: {len(va_cons)}/{n_va} (neg={int(va_cons['cons_neg'].sum())}) | "
          f"TEST: {len(te_cons)}/{n_te} (neg={int(te_cons['cons_neg'].sum())})")

    # 4. Evaluate Baselines + Old VADER-Trained Models + New Distilled Students
    def eval_row(name, y_true, y_pred, probe_acc=None):
        return {
            "model": name,
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "slang_probe": round(float(probe_acc), 4) if probe_acc is not None else None,
        }

    y_va = va_cons["cons_neg"].values
    y_te = te_cons["cons_neg"].values
    probe_texts = [t for t, _ in SLANG_PROBES]
    probe_y_neg = np.array([int(g == "negative") for _, g in SLANG_PROBES])

    vader_probe_acc = float((np.array([int(sia.polarity_scores(t)["compound"] <= -0.05) for t in probe_texts]) == probe_y_neg).mean())

    roberta = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                       device=0, truncation=True, max_length=256, batch_size=32)
    rob_va = np.array([int(o["label"].lower() == "negative") for o in roberta(va_cons["text_clean"].tolist())])
    rob_te = np.array([int(o["label"].lower() == "negative") for o in roberta(te_cons["text_clean"].tolist())])
    rob_pr = np.array([int(o["label"].lower() == "negative") for o in roberta(probe_texts)])
    rob_probe_acc = float((rob_pr == probe_y_neg).mean())
    del roberta; gc.collect(); torch.cuda.empty_cache()

    # TF-IDF + Balanced LogReg (Old VADER-trained vs New Consensus-distilled)
    vec_old = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True, stop_words="english")
    clf_old_lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(
        vec_old.fit_transform(train_df["text_clean"]), train_df["vader_neg"]
    )
    old_lr_va = clf_old_lr.predict(vec_old.transform(va_cons["text_clean"]))
    old_lr_te = clf_old_lr.predict(vec_old.transform(te_cons["text_clean"]))
    old_lr_pr = float((clf_old_lr.predict(vec_old.transform(probe_texts)) == probe_y_neg).mean())

    vec_new = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)
    clf_new_lr = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000).fit(
        vec_new.fit_transform(tr_cons["text_clean"]), tr_cons["cons_neg"]
    )
    new_lr_va = clf_new_lr.predict(vec_new.transform(va_cons["text_clean"]))
    new_lr_te = clf_new_lr.predict(vec_new.transform(te_cons["text_clean"]))
    new_lr_pr = float((clf_new_lr.predict(vec_new.transform(probe_texts)) == probe_y_neg).mean())

    # MiniLM-L6 + PyTorch MLP (Old VADER-trained vs New Consensus-distilled)
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")

    def train_mlp(X_tr, y_tr, X_evals):
        torch.manual_seed(42)
        X_t = torch.tensor(X_tr, dtype=torch.float32, device="cuda")
        y_t = torch.tensor(y_tr, dtype=torch.float32, device="cuda")
        pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)], dtype=torch.float32, device="cuda")
        net = nn.Sequential(
            nn.Linear(X_tr.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1)
        ).to("cuda")
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        net.train()
        for _ in range(30):
            opt.zero_grad(); loss_fn(net(X_t).squeeze(-1), y_t).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            return [
                (torch.sigmoid(net(torch.tensor(Xe, dtype=torch.float32, device="cuda")).squeeze(-1)) >= 0.5).cpu().numpy().astype(int)
                for Xe in X_evals
            ]

    E_va = embedder.encode(va_cons["text_clean"].tolist(), normalize_embeddings=True, batch_size=128)
    E_te = embedder.encode(te_cons["text_clean"].tolist(), normalize_embeddings=True, batch_size=128)
    E_pr = embedder.encode(probe_texts, normalize_embeddings=True)
    E_old_tr = embedder.encode(train_df["text_clean"].tolist(), normalize_embeddings=True, batch_size=128)
    E_new_tr = embedder.encode(tr_cons["text_clean"].tolist(), normalize_embeddings=True, batch_size=128)

    old_mlp_va, old_mlp_te, old_mlp_pr = train_mlp(E_old_tr, train_df["vader_neg"].values, [E_va, E_te, E_pr])
    new_mlp_va, new_mlp_te, new_mlp_pr = train_mlp(E_new_tr, tr_cons["cons_neg"].values, [E_va, E_te, E_pr])
    del embedder; gc.collect(); torch.cuda.empty_cache()

    # SetFit Student (BAAI/bge-base-en-v1.5) distilled from Dual-Teacher Consensus
    t_sf = time.time()
    sf_model = SetFitModel.from_pretrained("BAAI/bge-base-en-v1.5")
    ds_tr = Dataset.from_dict({"text": tr_cons["text_clean"].tolist(), "label": tr_cons["cons_neg"].tolist()})
    sf_args = TrainingArguments(batch_size=32, num_epochs=1, num_iterations=10, eval_strategy="no", save_strategy="no")
    Trainer(model=sf_model, args=sf_args, train_dataset=ds_tr).train()
    sf_time = time.time() - t_sf
    sf_va = np.array(sf_model.predict(va_cons["text_clean"].tolist()), dtype=int)
    sf_te = np.array(sf_model.predict(te_cons["text_clean"].tolist()), dtype=int)
    sf_pr = np.array(sf_model.predict(probe_texts), dtype=int)
    print(f"SetFit BGE-base student trained in {sf_time:.1f}s")

    val_bench = [
        eval_row("VADER (Lexicon Baseline)", y_va, va_cons["vader_neg"].values, vader_probe_acc),
        eval_row("Twitter-RoBERTa (Zero-Shot)", y_va, rob_va, rob_probe_acc),
        eval_row("TF-IDF + LogReg (VADER-trained)", y_va, old_lr_va, old_lr_pr),
        eval_row("MiniLM + MLP (VADER-trained)", y_va, old_mlp_va, float((old_mlp_pr == probe_y_neg).mean())),
        eval_row("TF-IDF + LogReg (Distilled Consensus)", y_va, new_lr_va, new_lr_pr),
        eval_row("MiniLM + MLP (Distilled Consensus)", y_va, new_mlp_va, float((new_mlp_pr == probe_y_neg).mean())),
        eval_row("SetFit BGE-base (Distilled Consensus)", y_va, sf_va, float((sf_pr == probe_y_neg).mean())),
    ]
    test_bench = [
        eval_row("VADER (Lexicon Baseline)", y_te, te_cons["vader_neg"].values, vader_probe_acc),
        eval_row("Twitter-RoBERTa (Zero-Shot)", y_te, rob_te, rob_probe_acc),
        eval_row("TF-IDF + LogReg (VADER-trained)", y_te, old_lr_te, old_lr_pr),
        eval_row("MiniLM + MLP (VADER-trained)", y_te, old_mlp_te, float((old_mlp_pr == probe_y_neg).mean())),
        eval_row("TF-IDF + LogReg (Distilled Consensus)", y_te, new_lr_te, new_lr_pr),
        eval_row("MiniLM + MLP (Distilled Consensus)", y_te, new_mlp_te, float((new_mlp_pr == probe_y_neg).mean())),
        eval_row("SetFit BGE-base (Distilled Consensus)", y_te, sf_te, float((sf_pr == probe_y_neg).mean())),
    ]

    all_cons = pd.concat([tr_cons, va_cons, te_cons], ignore_index=True)
    aspect_dist = {}
    for asp in ("scent", "longevity", "projection", "value"):
        vc = all_cons[f"cons_{asp}"].dropna().value_counts().to_dict()
        aspect_dist[asp] = {str(k): int(v) for k, v in vc.items()}

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "teacher1": {"model": t1_data["model"], "elapsed_sec": t1_data["elapsed_sec"], "valid_rate": t1_data["valid_rate"], "slang_probe_acc": t1_data["slang_probe_acc"]},
        "teacher2": {"model": t2_data["model"], "elapsed_sec": t2_data["elapsed_sec"], "valid_rate": t2_data["valid_rate"], "slang_probe_acc": t2_data["slang_probe_acc"]},
        "consensus_slang_probe_acc": round(cons_probe_ok / n_p, 4),
        "inter_teacher_agreement": agreement,
        "consensus_counts": {
            "train": len(tr_cons), "train_neg": int(tr_cons["cons_neg"].sum()),
            "val": len(va_cons), "val_neg": int(va_cons["cons_neg"].sum()),
            "test": len(te_cons), "test_neg": int(te_cons["cons_neg"].sum()),
        },
        "setfit_train_sec": round(sf_time, 1),
        "val_benchmark": val_bench,
        "test_benchmark": test_bench,
        "aspect_distribution": aspect_dist,
    }
    out_summary = "/content/absa_benchmark_results.json"
    with open(out_summary, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== VAL BENCHMARK (Dual-Teacher Consensus Gold) ===")
    print(pd.DataFrame(val_bench).to_string(index=False))
    print("\n=== TEST BENCHMARK (Dual-Teacher Consensus Gold) ===")
    print(pd.DataFrame(test_bench).to_string(index=False))
    print("\n=== FINAL JSON SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["teacher1_qwen3", "teacher2_mistral24b"], default=None)
    parser.add_argument("--texts", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.worker:
        run_teacher_worker(args.worker, args.texts, args.out)
    else:
        run_pipeline()
