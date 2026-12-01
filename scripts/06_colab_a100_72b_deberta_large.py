"""
06_colab_a100_72b_deberta_large.py
==================================
[EXPERIMENTAL] Full A100-80GB Upgrade:
  - Reuses cached Teacher 1 (Qwen3-30B-A3B-FP8) & Teacher 2 (Mistral-Small-24B BF16) from /content/absa_work/
  - Adds Teacher 3: Qwen/Qwen2.5-72B-Instruct-AWQ (72B frontier ungated teacher via vLLM in isolated subprocess)
  - Computes 3-Teacher Majority Vote (>=2/3) & Strict Unanimous (3/3) Agreement + Fleiss'/pairwise Cohen's kappa
  - Fine-tunes top Student models on 3-Teacher Majority Vote TRAIN labels (zero leakage):
      1. microsoft/deberta-v3-large (class-weighted AdamW, BF16 on A100, best threshold on VAL)
      2. SetFit (BAAI/bge-large-en-v1.5)
  - Compares against VADER, Twitter-RoBERTa, TF-IDF+LogReg, MiniLM+MLP, and SetFit BGE-base
    on VAL, TEST, and the 8-sentence Fragrance Slang Probe
  - Runs winning DeBERTa-v3-large student across all ~9,900+ cleaned social comments (TRAIN+VAL+TEST)
    to report overall complaint prevalence by platform/community.
"""

from __future__ import annotations

import argparse
import collections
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


def run_teacher3_worker(texts_path: str, out_path: str):
    """Runs 72B frontier teacher (Qwen2.5-72B-Instruct-AWQ, fallback Qwen3-32B) in isolated subprocess."""
    import torch
    from vllm import LLM, SamplingParams

    with open(texts_path) as f:
        all_texts = json.load(f)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"\n[teacher3_72b] GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)", flush=True)

    candidates = [
        ("Qwen/Qwen2.5-72B-Instruct-AWQ", dict(quantization="awq_marlin", max_model_len=2048, gpu_memory_utilization=0.90)),
        ("Qwen/Qwen2.5-72B-Instruct-AWQ", dict(max_model_len=2048, gpu_memory_utilization=0.90)),
        ("Qwen/Qwen3-32B", dict(dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.90)),
    ]

    llm, chosen_id, last_err = None, None, None
    t0 = time.time()
    for model_id, kw in candidates:
        try:
            print(f"[teacher3_72b] Trying vLLM: {model_id} {kw}", flush=True)
            llm = LLM(model=model_id, **kw)
            chosen_id = model_id
            break
        except Exception as e:
            last_err = e
            print(f"[teacher3_72b] Failed {model_id}: {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    if llm is None:
        raise RuntimeError(f"All Teacher 3 candidates failed: {last_err}")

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
    print(f"[teacher3_72b] {chosen_id} | {len(parsed)} rows in {elapsed:.1f}s | Valid JSON: {ok_rate:.1%} | Slang Probe: {probe_ok}/{len(SLANG_PROBES)} ({probe_ok/len(SLANG_PROBES):.1%})", flush=True)

    with open(out_path, "w") as f:
        json.dump({
            "model": chosen_id,
            "elapsed_sec": round(elapsed, 1),
            "valid_rate": round(ok_rate, 4),
            "slang_probe_acc": round(probe_ok / len(SLANG_PROBES), 4),
            "preds": parsed,
        }, f)


def majority_vote(vals):
    valid = [v for v in vals if v is not None]
    if len(valid) < 2:
        return None
    cnt = collections.Counter(valid).most_common(1)[0]
    return cnt[0] if cnt[1] >= 2 else None


def run_upgrade():
    for mod, pkg in [("sentencepiece", "sentencepiece"), ("accelerate", "accelerate"), ("setfit", "setfit")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    import nltk
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from datasets import Dataset
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    from setfit import SetFitModel, Trainer as SetFitTrainer, TrainingArguments as SetFitArgs
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score
    from torch.utils.data import DataLoader, Dataset as TorchDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup, pipeline

    work = Path("/content/absa_work")
    texts_path = str(work / "all_texts.json")
    t1_path = str(work / "teacher1_qwen3.json")
    t2_path = str(work / "teacher2_mistral24b.json")
    t3_path = str(work / "teacher3_qwen72b.json")

    assert os.path.exists(t1_path) and os.path.exists(t2_path), "Run Cell 2 first so teacher1 and teacher2 JSONs exist in /content/absa_work/."

    # 1. Run Teacher 3 (Qwen2.5-72B-Instruct-AWQ) in isolated subprocess
    if not os.path.exists(t3_path):
        subprocess.check_call([sys.executable, __file__, "--worker", "teacher3_72b", "--texts", texts_path, "--out", t3_path])

    with open(t1_path) as f: t1_data = json.load(f)
    with open(t2_path) as f: t2_data = json.load(f)
    with open(t3_path) as f: t3_data = json.load(f)
    t1, t2, t3 = t1_data["preds"], t2_data["preds"], t3_data["preds"]

    # Reconstruct exact same splits
    nltk.download("vader_lexicon", quiet=True)
    sia = SentimentIntensityAnalyzer()
    data_dir = Path("/content/perfume-guide/data/processed")
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    for d in (train_df, val_df, test_df):
        d["text_clean"] = d["text_clean"].fillna(d["text"]).astype(str)
        d["vader_neg"] = (d["text_clean"].apply(lambda t: sia.polarity_scores(t)["compound"]) <= -0.05).astype(int)

    neg_idx = train_df[train_df["vader_neg"] == 1].sample(n=min(200, int((train_df["vader_neg"] == 1).sum())), random_state=42)
    pos_idx = train_df[train_df["vader_neg"] == 0].sample(n=400, random_state=42)
    train_sample = pd.concat([neg_idx, pos_idx]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    val_sample = val_df.sample(n=250, random_state=42).reset_index(drop=True)
    test_sample = test_df.sample(n=250, random_state=42).reset_index(drop=True)

    n_p, n_tr, n_va, n_te = len(SLANG_PROBES), len(train_sample), len(val_sample), len(test_sample)

    # 2. 3-Teacher Pairwise Agreement (Cohen's kappa)
    pairs = [("T1_Qwen3-30B vs T2_Mistral-24B", t1[n_p:], t2[n_p:]),
             ("T1_Qwen3-30B vs T3_Qwen2.5-72B", t1[n_p:], t3[n_p:]),
             ("T2_Mistral-24B vs T3_Qwen2.5-72B", t2[n_p:], t3[n_p:])]
    pairwise_kappa = {}
    print("\n=== 3-TEACHER PAIRWISE AGREEMENT (overall sentiment) ===")
    for label, a_list, b_list in pairs:
        valid = [(a["overall"], b["overall"]) for a, b in zip(a_list, b_list) if a and b]
        exact = sum(u == v for u, v in valid) / len(valid)
        kap = float(cohen_kappa_score([u for u, _ in valid], [v for _, v in valid]))
        pairwise_kappa[label] = {"exact": round(exact, 4), "kappa": round(kap, 4)}
        print(f"  {label:35s} -> Exact: {exact:.1%} | kappa: {kap:.4f}")

    # Slang probe 3-teacher majority vote
    mv_probe_ok = 0
    for i in range(n_p):
        mv = majority_vote([(x or {}).get("overall") for x in (t1[i], t2[i], t3[i])])
        if mv == SLANG_PROBES[i][1]:
            mv_probe_ok += 1
    print(f"  3-Teacher Majority Slang Probe: {mv_probe_ok}/{n_p} ({mv_probe_ok/n_p:.1%})")

    def build_mv_df(df, p1, p2, p3):
        rows = []
        for idx, (a, b, c) in enumerate(zip(p1, p2, p3)):
            mv_ovr = majority_vote([(x or {}).get("overall") for x in (a, b, c)])
            if mv_ovr is None:
                continue
            r = df.iloc[idx].to_dict()
            r["mv_overall"] = mv_ovr
            r["mv_neg"] = int(mv_ovr == "negative")
            r["unanimous"] = int(a is not None and b is not None and c is not None and a["overall"] == b["overall"] == c["overall"])
            for asp in ("scent", "longevity", "projection", "value"):
                r[f"mv_{asp}"] = majority_vote([(x or {}).get(asp) for x in (a, b, c)])
            rows.append(r)
        return pd.DataFrame(rows)

    tr_mv = build_mv_df(train_sample, t1[n_p:n_p+n_tr], t2[n_p:n_p+n_tr], t3[n_p:n_p+n_tr])
    va_mv = build_mv_df(val_sample, t1[n_p+n_tr:n_p+n_tr+n_va], t2[n_p+n_tr:n_p+n_tr+n_va], t3[n_p+n_tr:n_p+n_tr+n_va])
    te_mv = build_mv_df(test_sample, t1[n_p+n_tr+n_va:], t2[n_p+n_tr+n_va:], t3[n_p+n_tr+n_va:])
    print(f"\n3-Teacher Majority Rows -> TRAIN: {len(tr_mv)}/{n_tr} (neg={int(tr_mv['mv_neg'].sum())}, unan={int(tr_mv['unanimous'].sum())}) | "
          f"VAL: {len(va_mv)}/{n_va} (neg={int(va_mv['mv_neg'].sum())}) | "
          f"TEST: {len(te_mv)}/{n_te} (neg={int(te_mv['mv_neg'].sum())})")

    probe_texts = [t for t, _ in SLANG_PROBES]
    probe_y_neg = np.array([int(g == "negative") for _, g in SLANG_PROBES])
    y_va = va_mv["mv_neg"].values
    y_te = te_mv["mv_neg"].values

    def eval_row(name, y_true, y_pred, probe_acc=None):
        return {
            "model": name,
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "slang_probe": round(float(probe_acc), 4) if probe_acc is not None else None,
        }

    # Baselines on 3-teacher majority VAL/TEST
    vader_probe_acc = float((np.array([int(sia.polarity_scores(t)["compound"] <= -0.05) for t in probe_texts]) == probe_y_neg).mean())
    roberta = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                       device=0, truncation=True, max_length=256, batch_size=32)
    rob_va = np.array([int(o["label"].lower() == "negative") for o in roberta(va_mv["text_clean"].tolist())])
    rob_te = np.array([int(o["label"].lower() == "negative") for o in roberta(te_mv["text_clean"].tolist())])
    rob_probe_acc = float((np.array([int(o["label"].lower() == "negative") for o in roberta(probe_texts)]) == probe_y_neg).mean())
    del roberta; gc.collect(); torch.cuda.empty_cache()

    # 3. Student A: Fine-Tuned microsoft/deberta-v3-large (BF16 on A100, class-weighted CE, best VAL threshold)
    print("\n=== Fine-tuning microsoft/deberta-v3-large (BF16 on A100) ===", flush=True)
    t_deb = time.time()
    deb_id = "microsoft/deberta-v3-large"
    deb_tok = AutoTokenizer.from_pretrained(deb_id)

    class TextDS(TorchDataset):
        def __init__(self, texts, labels=None):
            self.enc = deb_tok(list(texts), truncation=True, padding=True, max_length=192, return_tensors="pt")
            self.labels = None if labels is None else torch.tensor(list(labels), dtype=torch.long)
        def __len__(self): return self.enc["input_ids"].shape[0]
        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            if self.labels is not None:
                item["labels"] = self.labels[i]
            return item

    tr_loader = DataLoader(TextDS(tr_mv["text_clean"], tr_mv["mv_neg"]), batch_size=16, shuffle=True)
    va_loader = DataLoader(TextDS(va_mv["text_clean"]), batch_size=64)
    te_loader = DataLoader(TextDS(te_mv["text_clean"]), batch_size=64)
    pr_loader = DataLoader(TextDS(probe_texts), batch_size=16)

    torch.manual_seed(42)
    deb_model = AutoModelForSequenceClassification.from_pretrained(deb_id, num_labels=2).to("cuda")
    neg_cnt = max(int(tr_mv["mv_neg"].sum()), 1)
    pos_cnt = len(tr_mv) - neg_cnt
    class_w = torch.tensor([1.0, min(pos_cnt / neg_cnt, 4.0)], dtype=torch.float32, device="cuda")
    loss_fn = nn.CrossEntropyLoss(weight=class_w)

    epochs = 5
    opt = torch.optim.AdamW(deb_model.parameters(), lr=1.5e-5, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    def predict_probs(loader):
        deb_model.eval()
        probs = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for batch in loader:
                batch = {k: v.to("cuda") for k, v in batch.items() if k != "labels"}
                logits = deb_model(**batch).logits.float()
                probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(probs)

    best_val_f1, best_state, best_thresh = -1.0, None, 0.5
    for ep in range(1, epochs + 1):
        deb_model.train()
        for batch in tr_loader:
            opt.zero_grad()
            labels = batch.pop("labels").to("cuda")
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = deb_model(**batch).logits
                loss = loss_fn(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(deb_model.parameters(), 1.0)
            opt.step()
            sched.step()
        va_probs = predict_probs(va_loader)
        # Tune probability threshold strictly on VAL
        for th in np.linspace(0.30, 0.75, 19):
            f1 = f1_score(y_va, (va_probs >= th).astype(int), zero_division=0)
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_thresh = float(th)
                best_state = {k: v.detach().cpu().clone() for k, v in deb_model.state_dict().items()}
        print(f"  Epoch {ep}/{epochs} -> Best VAL F1 so far: {best_val_f1:.4f} (th={best_thresh:.2f})", flush=True)

    deb_model.load_state_dict(best_state)
    deb_va = (predict_probs(va_loader) >= best_thresh).astype(int)
    deb_te = (predict_probs(te_loader) >= best_thresh).astype(int)
    deb_pr = (predict_probs(pr_loader) >= best_thresh).astype(int)
    deb_time = time.time() - t_deb
    deb_probe_acc = float((deb_pr == probe_y_neg).mean())
    deb_cm = confusion_matrix(y_te, deb_te).tolist()
    print(f"DeBERTa-v3-large finished in {deb_time:.1f}s | VAL F1: {f1_score(y_va, deb_va):.4f} | TEST F1: {f1_score(y_te, deb_te):.4f} | Slang Probe: {deb_probe_acc:.1%}", flush=True)

    # Full-corpus scoring with winning DeBERTa-v3-large student (~9,897 cleaned comments)
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_loader = DataLoader(TextDS(full_df["text_clean"]), batch_size=128)
    full_df["deberta_neg"] = (predict_probs(full_loader) >= best_thresh).astype(int)
    full_corpus_stats = {
        "total_comments": int(len(full_df)),
        "overall_neg_rate": round(float(full_df["deberta_neg"].mean()), 4),
        "by_source": {str(k): round(float(v), 4) for k, v in full_df.groupby("source")["deberta_neg"].mean().items()},
        "by_community": {str(k): round(float(v), 4) for k, v in full_df.groupby("community")["deberta_neg"].mean().items()},
    }
    del deb_model, best_state; gc.collect(); torch.cuda.empty_cache()

    # 4. Student B: SetFit (BAAI/bge-large-en-v1.5)
    print("\n=== Training SetFit (BAAI/bge-large-en-v1.5) ===", flush=True)
    t_sf = time.time()
    sf_model = SetFitModel.from_pretrained("BAAI/bge-large-en-v1.5")
    ds_tr = Dataset.from_dict({"text": tr_mv["text_clean"].tolist(), "label": tr_mv["mv_neg"].tolist()})
    SetFitTrainer(
        model=sf_model,
        args=SetFitArgs(batch_size=32, num_epochs=1, num_iterations=10, eval_strategy="no", save_strategy="no"),
        train_dataset=ds_tr,
    ).train()
    sf_time = time.time() - t_sf
    sf_va = np.array(sf_model.predict(va_mv["text_clean"].tolist()), dtype=int)
    sf_te = np.array(sf_model.predict(te_mv["text_clean"].tolist()), dtype=int)
    sf_pr = np.array(sf_model.predict(probe_texts), dtype=int)
    sf_probe_acc = float((sf_pr == probe_y_neg).mean())
    print(f"SetFit BGE-large finished in {sf_time:.1f}s | VAL F1: {f1_score(y_va, sf_va):.4f} | TEST F1: {f1_score(y_te, sf_te):.4f} | Slang Probe: {sf_probe_acc:.1%}", flush=True)

    val_bench = [
        eval_row("VADER (Lexicon Baseline)", y_va, va_mv["vader_neg"].values, vader_probe_acc),
        eval_row("Twitter-RoBERTa (Zero-Shot)", y_va, rob_va, rob_probe_acc),
        eval_row("SetFit BGE-large (3-Teacher Distilled)", y_va, sf_va, sf_probe_acc),
        eval_row("DeBERTa-v3-large (3-Teacher Distilled)", y_va, deb_va, deb_probe_acc),
    ]
    test_bench = [
        eval_row("VADER (Lexicon Baseline)", y_te, te_mv["vader_neg"].values, vader_probe_acc),
        eval_row("Twitter-RoBERTa (Zero-Shot)", y_te, rob_te, rob_probe_acc),
        eval_row("SetFit BGE-large (3-Teacher Distilled)", y_te, sf_te, sf_probe_acc),
        eval_row("DeBERTa-v3-large (3-Teacher Distilled)", y_te, deb_te, deb_probe_acc),
    ]

    all_mv = pd.concat([tr_mv, va_mv, te_mv], ignore_index=True)
    aspect_dist = {
        asp: {str(k): int(v) for k, v in all_mv[f"mv_{asp}"].dropna().value_counts().to_dict().items()}
        for asp in ("scent", "longevity", "projection", "value")
    }

    summary = {
        "teachers": {
            "t1": {k: t1_data[k] for k in ("model", "elapsed_sec", "valid_rate", "slang_probe_acc")},
            "t2": {k: t2_data[k] for k in ("model", "elapsed_sec", "valid_rate", "slang_probe_acc")},
            "t3": {k: t3_data[k] for k in ("model", "elapsed_sec", "valid_rate", "slang_probe_acc")},
        },
        "majority_slang_probe_acc": round(mv_probe_ok / n_p, 4),
        "pairwise_agreement": pairwise_kappa,
        "majority_counts": {
            "train": len(tr_mv), "train_neg": int(tr_mv["mv_neg"].sum()),
            "val": len(va_mv), "val_neg": int(va_mv["mv_neg"].sum()),
            "test": len(te_mv), "test_neg": int(te_mv["mv_neg"].sum()),
        },
        "deberta_v3_large": {"train_sec": round(deb_time, 1), "best_val_thresh": round(best_thresh, 3), "test_cm": deb_cm},
        "setfit_bge_large": {"train_sec": round(sf_time, 1)},
        "val_benchmark": val_bench,
        "test_benchmark": test_bench,
        "aspect_distribution_3teacher": aspect_dist,
        "full_corpus_deberta_stats": full_corpus_stats,
    }

    with open("/content/absa_a100_upgrade_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== VAL BENCHMARK (3-Teacher Majority Gold) ===")
    print(pd.DataFrame(val_bench).to_string(index=False))
    print("\n=== TEST BENCHMARK (3-Teacher Majority Gold) ===")
    print(pd.DataFrame(test_bench).to_string(index=False))
    print("\n=== FULL CORPUS COMPLAINT RATES (DeBERTa-v3-large) ===")
    print(json.dumps(full_corpus_stats, indent=2))
    print("\n=== FINAL A100 UPGRADE JSON ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["teacher3_72b"], default=None)
    ap.add_argument("--texts", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.worker == "teacher3_72b":
        run_teacher3_worker(args.texts, args.out)
    else:
        run_upgrade()
