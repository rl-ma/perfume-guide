# Perfume Guide — Find Me a Perfume

A **Social Media Text Analytics & Grounded RAG** fragrance recommendation project built for **McGill MMA — INSY 669 / 670** (*Group Project: Social Media Management for Retail*).

**Live Static Wiki Demo (GitHub Pages):** https://rl-ma.github.io/perfume-guide/

---

## Team Architecture & Split
1. **Social Media Text Analytics & Hyperparameter Tuning** (`Perfume_Guide_Report_Notebook.ipynb`):
   - Collects consumer fragrance discussions from **YouTube Data API v3** (100 broad recommendation videos, **10,802 comments**) and **5 fragrance subreddits** via Arctic Shift (**738 posts**, `[EXPERIMENTAL]`).
   - Enforces **temporal + user-disjoint** 70/15/15 splits (`SHA-256` hashed `author_id`, zero text/user overlap: `7,323 TRAIN / 1,318 VAL / 1,256 TEST`).
   - Benchmarks **VADER vs. `Twitter-RoBERTa-Sentiment`**, **LDA (`k=10`)**, **8 tuned models** (`StratifiedGroupKFold` + `GridSearchCV` on Colab T4 → Winner `MiniLM-L6 + PyTorch MLP`, **Held-Out Test F1 = 0.4873**), and a **60-Query Cross-Lingual Side Benchmark** (`Qwen3-4B` Translate **78.0% R@5** vs. Glossary `70.0%` vs. Multilingual `MiniLM-L12` `56.0%`).
2. **Advanced A100 Experimental Log (`[EXPERIMENTAL]`)** (`Perfume_Guide_Advanced_A100_Experiments.ipynb`):
   - **Method 1 (2-Teacher Consensus):** `Qwen/Qwen3-30B-A3B-FP8` + `mistralai/Mistral-Small-24B-Instruct-2501` via `vLLM` (Cohen's κ = `0.7356`) → Distilled **`SetFit BGE-base`** reached **Val F1 = 0.7222** (Acc **95.31%**, **100.0% Slang Probe**), lifting `TF-IDF+LogReg` (`0.2800 → 0.5000`) and `MiniLM+MLP` (`0.3789 → 0.4419`).
   - **Method 2 (3-Teacher Majority Vote):** Added `Qwen/Qwen2.5-72B-Instruct-AWQ` (pairwise κ = `0.736–0.750`, `87.5%` Slang Probe) → Distilled **`SetFit BGE-large`** reached **Val F1 = 0.7368** (Prec **93.33%**, Acc **95.98%**, Test F1 **0.4444**, **100.0% Slang Probe**), outperforming standard 435M BF16 `DeBERTa-v3-large` fine-tuning (`F1 = 0.0` majority collapse on 598 rows / 71 negatives).
   - **Aspect-Level Retail Findings (`n = 1,097` consensus rows):** Shoppers praise **Scent (79.4% pos)** and **Projection (78.0% pos)**, while complaining heavily about **Longevity (58.6% pos)** and **Price/Value (44.7% pos — #1 net-negative complaint driver)**.
   - **Phase 2 Backlog:** See `research_notes/08_phase2_roadmap.md` for parked post-course upgrades (multi-season rolling splits, Active Learning, and ready-to-run A100 scripts `07`–`08`).
3. **Grounded RAG Web App & Evaluation (Teammate Module)** (`app.py`, `rag_engine.py`, branch `jingyu-rag-evaluation`):
   - Evaluates **TF-IDF**, **`all-MiniLM-L6-v2` + FAISS**, and **Hybrid RRF** over the **1,496-perfume catalog** (`Recall@10 = 0.80`), with grounded **`Qwen/Qwen3-4B`** generation (**100% citation accuracy**, **100% generation abstention** on T4).
   - **Identified A100 Upgrade (`scripts/08_colab_rag_a100_upgrade.py`):** Adding `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` Cross-Encoder to fix `0%` retrieval abstention on in-domain policy/medical queries (`Q-29/Q-30/Q-31`) and boost fractional recall, paired with `vLLM` `Qwen3-30B-A3B-FP8`.

---

## Local Data Included (`data/`)
All raw and processed datasets are saved locally so teammates can run the notebooks and app **without needing API keys**:
- `data/perfumes_corpus.json` & `docs/perfumes_corpus.json` — **1,496 normalized fragrances** (**1,479 Scento** + **17 Khuloud**, CC BY 4.0, **100% note coverage** after backfilling 91 linear Scento fragrances and removing 6 note-less attars)
- `data/raw/scento_perfumes.csv` & `data/raw/khuloud_fragrances.json` — Raw CC BY 4.0 catalog sources
- `data/raw/youtube_videos_100.csv` — 100 broad fragrance recommendation videos (`newbies`, `special_occasions`, `best_fragrances`)
- `data/raw/youtube_comments.csv` — 10,802 YouTube comments with SHA-256 hashed `author_id`
- `data/raw/reddit_arctic_shift.csv` — 738 Reddit posts across 5 fragrance subreddits (`[EXPERIMENTAL]`)
- `data/processed/train.csv` (7,323), `val.csv` (1,318), `test.csv` (1,256) — Leakage-safe chronological + user-disjoint 70/15/15 splits
- `data/processed/manual_validation_sample.csv` — 250-row validation sample for manual gold labeling

> In `Perfume_Guide_Report_Notebook.ipynb`, Section 1's live API calls are commented out as a **retrieval showcase**; the notebook loads directly from `data/raw/` and `data/processed/`.

---

## Repository Layout
- `Perfume_Guide_Report_Notebook.ipynb` — Main Social Media Text Analytics, Hyperparameter Tuning & 60-Query Cross-Lingual Benchmark notebook
- `Perfume_Guide_Advanced_A100_Experiments.ipynb` — Companion A100 Experimental Log (2-Teacher & 3-Teacher ABSA Distillation, `SetFit` vs. `DeBERTa-v3-large`, Active Learning & RAG Upgrade Plan)
- `docs/` — GitHub Pages static Wiki-style website (`index.html`, `styles.css`, `app.js`, `perfumes_corpus.json`, `figures/`)
- `app.py`, `rag_engine.py`, `templates/`, `static/` — Flask RAG backend & frontend (`Qwen/Qwen3-4B`)
- `scripts/`:
  - `01_colab_social_benchmark.py` — 8-model `StratifiedGroupKFold` + `GridSearchCV` T4 benchmark
  - `02_colab_roberta_and_rag_ablation.py` — `Twitter-RoBERTa` vs. VADER slang probe & RAG ablation
  - `03_colab_final_test_viz_and_side_exp.py` — Held-out `TEST` evaluation & 5 labeled report charts
  - `04_colab_llm_translation_benchmark.py` — 60-query cross-lingual benchmark (`Qwen2.5-1.5B` vs. `Qwen3-4B`)
  - `05_colab_teacher_student_absa.py` — Method 1: Dual-Teacher `vLLM` (`Qwen3-30B-A3B` + `Mistral-Small-24B`) → `SetFit BGE-base`
  - `06_colab_a100_72b_deberta_large.py` — Method 2: 3-Teacher Majority (`+ Qwen2.5-72B-AWQ`) → `SetFit BGE-large` vs. `DeBERTa-v3-large`
  - `07_colab_a100_four_advanced_experiments.py` & `08_colab_rag_a100_upgrade.py` — Parked Phase 2 A100 scripts (documented in `research_notes/08_phase2_roadmap.md`)
- `research_notes/01_development_summary.md` (`01`–`08`, including `08_phase2_roadmap.md` for standalone Phase 2 upgrades: multi-season rolling splits, Active Learning, Cross-Encoder RAG gate, and live brand/aspect intelligence)

---

## Quickstart
```bash
# 1. Activate shared Python 3.13 venv (or install requirements.txt)
source ../.venv/bin/activate

# 2. Run Flask RAG demo locally (skip eager LLM download if testing retrieval only)
PERFUME_SKIP_BG_LLM=1 python app.py
# Open http://127.0.0.1:5050
```
