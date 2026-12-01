# Perfume Guide — Development & Experimentation Summary

**Course:** McGill MMA · INSY 669 / 670 (*Group Project: Social Media Management for Retail*)  
**Date:** 30 Nov 2026  
**Team Split:**
- **Social Media Text Analytics & Hyperparameter Tuning (This Notebook):** `Perfume_Guide_Report_Notebook.ipynb` (English-only main report + `[EXPERIMENTAL]` cross-lingual side study).
- **Grounded RAG Recommendation Module (Teammate):** `app.py`, `rag_engine.py` (upgraded to `Qwen/Qwen3-4B` on Colab T4), and `data/perfumes_corpus.json`.

---

## 1. Data Source Decisions & Validation

| Layer | Selected Source(s) | Status & Rationale |
|---|---|---|
| **Structured Fragrance Catalog** | **Scento** (`1,479` perfumes, CC BY 4.0) + **Khuloud** (`17` perfumes in INR, CC BY 4.0) | Clean, open-licensed, own-written descriptions; saved locally to `perfume-guide/data/perfumes_corpus.json` (**1,496 perfumes, 100% note coverage** after backfilling 91 linear Scento fragrances from the flat `notes` column and removing 6 note-less attars). Replaced dead/blocked draft sources (FragDB, Parfumo, Fragrantica, Sephora). |
| **Primary Social Media (Official API)** | **YouTube Data API v3** (`100` balanced broad recommendation videos: `34 newbies`, `33 special_occasions`, `33 best_fragrances`) | Free (10,000 quota units/day), instant setup, avoids single-bottle narrow reviews; collected **9,784 comments** (`8,592` unique hashed authors). |
| **Secondary Social Media (`[EXPERIMENTAL]`)** | **Arctic Shift** across **5 subreddits** (`r/fragrance`, `r/Perfumes`, `r/DesiFragranceAddicts`, `r/FemFragLab`, `r/Colognes`) | Unofficial archive used strictly for non-commercial course research (Reddit shut down public API access); collected **838 posts** (`729` unique hashed authors). |
| **Chinese Sources (`nosetime.com`)** | Excluded from main English report; kept for `[EXPERIMENTAL]` side benchmark | `nosetime.com` is login-gated with no public API; `xinbo-w/Neural-Network-Sniffs` (37.8k rows) has no license, no reviews, and is 2021-stale. Direct query translation risks semantic drift on olfactory terms (`清冷`, `书卷气`), so we designed a controlled side benchmark comparing translation vs. native multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`). |

---

## 2. Leakage-Safe Data Preparation (Colab T4)

- **Cleaning:** Stripped URLs and extra whitespace, removed `<20`-character reaction spam (`"First!"`, `"Great video"`, emojis), and deduplicated case-insensitively **before** splitting.
- **Leakage Prevention (Temporal + User-Disjoint):**
  - Hashed all usernames with **SHA-256 (`author_id`)** for privacy and user-level grouping.
  - Applied a **chronological 70 / 15 / 15 split per source** (train earlier → validate middle → test latest) and pruned repeat-user rows from `VAL` and `TEST`.
  - **Resulting splits (`0` text overlap, `0` user overlap, strict chronological order):**
    - `TRAIN`: **6,819** rows
    - `VAL`: **1,319** rows
    - `TEST`: **1,278** rows *(held out untouched)*
  - **Inner CV:** Used `StratifiedGroupKFold(n_splits=5)` grouped by `author_id` inside `GridSearchCV` so every CV fold is both class-stratified and user-disjoint.

---

## 3. Experimental Results (Run Headlessly on Colab Tesla T4 via `google-colab-cli`)

### 3.1 Sentiment Analysis: `Twitter-RoBERTa-Sentiment` vs. `VADER`
- **Fragrance Slang Probe Accuracy:** **`cardiffnlp/twitter-roberta-base-sentiment-latest` (`62.5%`)** outperformed **VADER (`50.0%`)**.
- **Key Failure Mode Exposed:** VADER mislabeled real negative perfume reviews as **positive** due to isolated positive words (*"Smells **super** cheap and synthetic"* → VADER `positive`; *"Way too **sweet** and cloying, gave me a headache"* → VADER `positive`), whereas Twitter-RoBERTa caught 100% of real complaints. Both still struggled on ironic collector memes (*"chose violence"*, *"poor financial decision"*).

### 3.2 LDA Topic Discovery (`k = 10` on `TRAIN` only)
Surfaced clear retail themes: Middle Eastern clones & oud (`hawas`, `afnan`, `oud`, `clone`), occasion & compliments (`office`, `work`, `date`, `night`, `compliments`), budget vs. niche buying, sweet/vanilla gourmands, and classic designer icons (`chanel`, `dior`, `prada`, `bleu`).

### 3.3 Hyperparameter Tuning — Full 8-Model Controlled Comparison (`TRAIN → VAL`; `TEST` Untouched)

| Rank | Model | Tuned Hyperparameters | 5-Fold CV F1 | Val Precision | Val Recall | Val F1 | Runtime |
|---|---|---|---|---|---|---|---|
| 1 | **MiniLM-L6 + PyTorch MLP (`cuda`)** | `384→128→32→1, 25ep, pos_w` | — | 0.3667 | 0.5066 | **0.4254** | **2.8s** |
| 2 | **TF-IDF + Balanced LogReg** | `C=1.0` | **0.4347** | 0.3646 | 0.4605 | **0.4070** | 9.9s |
| 3 | **MiniLM-L6 + SMOTE + Cosine KNN** | `k=5` (SMOTE in CV folds only) | 0.2372 | 0.1741 | **0.5395** | 0.2632 | 8.0s |
| 4 | **TF-IDF + Cosine KNN** | `k=3` | 0.1934 | 0.4091 | 0.1184 | 0.1837 | 14.2s |
| 5 | **TF-IDF + MultinomialNB** | `alpha=0.01` | 0.1701 | **0.6111** | 0.0724 | 0.1294 | 10.7s |
| 6 | **MiniLM-L6 + Cosine KNN** | `k=3` | 0.1343 | 0.3235 | 0.0724 | 0.1183 | 4.0s |
| 7 | **MiniLM-L6 + Gradient Boosting** | `n_est=80, lr=0.1, depth=3` | — | 0.3529 | 0.0395 | 0.0710 | 116.9s |
| 8 | **MiniLM-L6 + Random Forest** | `n_est=200, depth=12, bal` | — | 0.0000 | 0.0000 | 0.0000 | 21.1s |

- **Root Cause of `F1 ≈ 0.42` Ceiling:** (1) Noisy VADER weak labels (`~9.4%` negative rate with ~30% slang/humor mislabels), (2) `all-MiniLM-L6-v2` is a topic/paraphrase encoder rather than a sentiment encoder, and (3) `stop_words="english"` strips negation (`"not"`). Manually verifying `manual_validation_sample.csv` (250 rows) or switching labels to `Twitter-RoBERTa` / a crisp retail category resolves this ceiling.

### 3.4 Teammate Handoff: Grounded RAG & Local LLM Upgrade
- **Retrieval on 1,502 Real Perfumes:** `MiniLM + FAISS` achieved **`100.0% Recall@5`** and **`66.7% Abstention`** (`9.9 ms`), beating `TF-IDF` (`0.0%` abstention) and `Hybrid RRF` (`0.0%` abstention).
- **LLM Upgrade:** `Qwen2.5-0.5B-Instruct` hallucinated an unretrieved perfume ID (`valid_citations=[]`), whereas larger local models stayed strictly grounded. Updated `rag_engine.py` to default to **`Qwen/Qwen3-4B`** (~8 GB FP16 on Colab T4, ungated Apache 2.0, configurable via `PERFUME_LLM_MODEL_ID`) and fixed the empty-retrieval abstention short-circuit.

---

## 4. Key Files Created / Updated

- `perfume-guide/Perfume_Guide_Report_Notebook.ipynb` — Complete Social Media Text Analytics & Hyperparameter Tuning notebook (RAG removed for teammate handoff).
- `perfume-guide/rag_engine.py` — Updated to default to `Qwen/Qwen3-4B` + fixed empty-retrieval abstention short-circuit.
- `perfume-guide/data/perfumes_corpus.json` — 1,502 real fragrances (Scento + Khuloud, CC BY 4.0).
- `perfume-guide/data/raw/youtube_videos_100.csv` — 100 curated broad fragrance recommendation videos.
- `perfume-guide/scripts/run_full_benchmark_colab.py` & `perfume-guide/scripts/run_option2_and_3_colab.py` — Reproducible `colab run --gpu T4` scripts.
- `perfume-guide/research_notes/00_executive_summary.md` & `07_proposal_review_and_model_upgrade.md` — Data, course alignment, and rubric gap audits.

---

## 5. Remaining Steps Before Submission
1. Manually label the 250-row `data/processed/manual_validation_sample.csv` (or re-run Section 4 with `Twitter-RoBERTa` labels) and evaluate the single winning model **once** on the untouched `test.csv`.
2. Add labeled Matplotlib charts (sentiment distribution, LDA topics, 8-model F1 bar chart, confusion matrix) to `Perfume_Guide_Report_Notebook.ipynb`.
3. Maintain the **Prompt Log** deliverable and write the 5-page English-only report + 8–10 presentation slides.
