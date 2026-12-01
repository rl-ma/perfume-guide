# Perfume Guide — Find Me a Perfume

A **Social Media Text Analytics & Grounded RAG** fragrance recommendation project built for **McGill MMA — INSY 669 / 670** (*Group Project: Social Media Management for Retail*).

## Team Architecture & Split
1. **Social Media Text Analytics & Hyperparameter Tuning** (`Perfume_Guide_Report_Notebook.ipynb`):
   - Collects consumer fragrance discussions from **YouTube Data API v3** (100 broad recommendation videos) and **5 fragrance subreddits** via Arctic Shift (`[EXPERIMENTAL]`).
   - Enforces **temporal + user-disjoint** 70/15/15 splits (`SHA-256` hashed `author_id`, zero text/user overlap).
   - Benchmarks **VADER vs. `Twitter-RoBERTa-Sentiment`**, **LDA (`k=10`)**, and **8 tuned models** (`StratifiedGroupKFold` + `GridSearchCV` across KNN, SMOTE+KNN, MultinomialNB, Balanced LogReg, Random Forest, Gradient Boosting, and PyTorch MLP on Colab T4).
2. **Grounded RAG Web App (Teammate Module)** (`app.py`, `rag_engine.py`, `templates/`, `static/`):
   - Flask + vanilla JS 3-tab demo comparing **TF-IDF**, **`all-MiniLM-L6-v2` + FAISS `IndexFlatIP`**, and **`[EXPERIMENTAL]` Hybrid RRF** over the 1,502-item catalog, with grounded local generation defaulting to **`Qwen/Qwen3-4B`** (configurable via `PERFUME_LLM_MODEL_ID`).

## Local Data Included (`data/`)
All raw and processed datasets are already downloaded and committed locally so teammates can run the notebook and Flask app immediately **without needing API keys**:
- `data/perfumes_corpus.json` — 1,502 normalized fragrances (**Scento** + **Khuloud**, CC BY 4.0)
- `data/raw/scento_perfumes.csv` & `data/raw/khuloud_fragrances.json` — Raw CC BY 4.0 catalog sources
- `data/raw/youtube_videos_100.csv` — 100 broad fragrance recommendation videos (`newbies`, `special_occasions`, `best_fragrances`)
- `data/raw/youtube_comments.csv` — YouTube comments with SHA-256 hashed `author_id`
- `data/raw/reddit_arctic_shift.csv` — 5-subreddit Reddit posts (`fragrance`, `Perfumes`, `DesiFragranceAddicts`, `FemFragLab`, `Colognes`, `[EXPERIMENTAL]`)
- `data/processed/train.csv`, `val.csv`, `test.csv` — Leakage-safe chronological + user-disjoint 70/15/15 splits
- `data/processed/manual_validation_sample.csv` — 250-row validation sample for manual gold labeling

> In `Perfume_Guide_Report_Notebook.ipynb`, Section 1's live API calls are commented out as a **retrieval showcase**; the notebook loads directly from `data/raw/` and `data/processed/`.

## Repository Layout
- `Perfume_Guide_Report_Notebook.ipynb` — Main Social Media Text Analytics & Hyperparameter Tuning notebook
- `app.py`, `rag_engine.py`, `templates/`, `static/` — Flask RAG backend & frontend (`Qwen/Qwen3-4B`)
- `scripts/01_colab_social_benchmark.py` & `02_colab_roberta_and_rag_ablation.py` — Reproducible `colab run --gpu T4` scripts
- `research_notes/01_development_summary.md` (`01`–`07`) — Development summary, rubric audit, data source & model-loading notes

## Quickstart
```bash
# 1. Activate shared Python 3.13 venv (or install requirements.txt)
source ../.venv/bin/activate

# 2. Run Flask RAG demo locally (skip eager LLM download if testing retrieval only)
PERFUME_SKIP_BG_LLM=1 python app.py
# Open http://127.0.0.1:5050
```
