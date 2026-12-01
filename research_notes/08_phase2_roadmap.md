# Phase 2 Roadmap — Standalone Project Upgrade Plan

*Captured from Phase 1 (McGill MMA INSY 669/670) diagnostics for turning **Find Me a Perfume** into a standalone production/portfolio project.*

---

## 1. Seasonality-Aware Data & Rolling-Origin Evaluation
- **Fix Single-Week Reddit Bias:** Expand the Arctic Shift Reddit pull from the 6-day Nov 26–Dec 1 window to a **full 12-month historical archive** (~100–200 posts/month across all 5 fragrance subreddits) so Reddit captures full spring/summer/fall/winter seasonality.
- **Multi-Season Walk-Forward Splits:** Replace the single chronological 70/15/15 split (where `VAL` = summer and `TEST` = Q4 holiday hype, shifting complaint prevalence from `9.2% → 4.0%`) with **4 seasonal test windows** (Q1 Winter, Q2 Spring, Q3 Summer, Q4 Holiday) trained on prior periods.
- **Season-Aware Features & Dashboards:** Track complaint rates and scent demand separately by season (e.g., *"cloying in humidity"* in Q3 vs. *"weak longevity / overpriced gift"* in Q4).

## 2. Active Learning & Human-Verified Gold Benchmark
- **Close the `0.7368 Val → 0.4444 Test` Gap:** Use the initial `SetFit BGE-large` student to score all `7,323` `TRAIN` comments, select the **~400–600 most uncertain boundary cases (`p ∈ [0.25, 0.75]`)**, annotate those hard examples via the 3-teacher ensemble (`Qwen3-30B-A3B` + `Mistral-Small-24B` + `Qwen2.5-72B-AWQ`), and retrain `SetFit` (with `num_iterations=5` to prevent mild memorization on small minority counts).
- **Full-Test Evaluation & Human Gold Audit:** Evaluate on all `1,256` `TEST` rows (rather than a 250-row slice with only 10 negatives) alongside a human-verified gold audit of `data/processed/manual_validation_sample.csv`.
- **Classic Model Tuning:** Add VAL probability threshold tuning and negation-preserving word + `char_wb (3,5)` n-grams to `TF-IDF + Balanced LogReg` and unfrozen `MiniLM` baselines.

## 3. Production RAG Upgrade (`scripts/08_colab_rag_a100_upgrade.py`)
- **Cross-Encoder Abstention Gate:** Upgrade retrieval from `all-MiniLM-L6-v2` to **`BAAI/bge-m3`** or **`Qwen/Qwen3-Embedding-4B`** + **`BAAI/bge-reranker-v2-m3`** to fix `0%` in-domain policy/medical retrieval abstention (`Q-29` returns, `Q-30` shipping, `Q-31` allergy guarantees) and lift fractional recall at `top_k = 5`.
- **High-Throughput Local Serving:** Serve `Qwen/Qwen3-14B` or `Qwen/Qwen3-30B-A3B-FP8` via **`vLLM`** (~10–15× faster than T4 `transformers.generate()`), and connect the hosted API endpoint to `LLM_API_ENDPOINT` in `docs/app.js` to turn the GitHub Pages Wiki into a live RAG app.
- **Continuous Faithfulness Auditing:** Run `Qwen/Qwen2.5-72B-Instruct-AWQ` as an automated LLM-as-a-Judge (`scripts/07_colab_a100_four_advanced_experiments.py` Exp 4) for regression testing on every prompt or catalog update.

## 4. Parked / Ready-to-Run A100 Experiments (Phase 2 Compute Backlog)

All four advanced experiments + the teammate RAG upgrade are pre-written and parked in `scripts/` — ready to run in one command whenever A100 / G4 / L4 compute is available (not required for the 10-minute Phase 1 presentation):

| # | Parked Experiment | Script | Models & Goal |
| :--- | :--- | :--- | :--- |
| **1** | **Full-Corpus Brand & Perfume Aspect Leaderboard** | `scripts/07_colab_a100_four_advanced_experiments.py` | `Qwen/Qwen3-30B-A3B-FP8` (`vLLM`) across all `9,897+` cleaned comments to extract `(brand, perfume, scent, longevity, projection, value)` and enrich `perfumes_corpus.json` cards. |
| **2** | **Next-Gen Retriever + Reranker (60-Query Cross-Lingual)** | `scripts/07_colab_a100_four_advanced_experiments.py` | Benchmark `BAAI/bge-m3` & `Qwen/Qwen3-Embedding-4B` + `BAAI/bge-reranker-v2-m3` against `MiniLM-L12` on the exact **60-query** cross-lingual benchmark. |
| **3** | **BERTopic vs. Classic LDA (`k = 10`)** | `scripts/07_colab_a100_four_advanced_experiments.py` | Neural topic modeling (`BAAI/bge-large-en-v1.5` + UMAP + HDBSCAN) on `7,323` `TRAIN` comments vs. Module 4 LDA for sharper pain-point clusters (*reformulations*, *dupes*). |
| **4** | **72B LLM-as-a-Judge RAG Faithfulness Audit** | `scripts/07_colab_a100_four_advanced_experiments.py` | `Qwen/Qwen2.5-72B-Instruct-AWQ` grading `Qwen/Qwen3-4B` RAG outputs on faithfulness, citation validity, helpfulness, and abstention across 25 queries. |
| **5** | **A100 RAG Upgrade on Teammate's 31 `eval_queries.json`** | `scripts/08_colab_rag_a100_upgrade.py` | Head-to-head vs. T4 `MiniLM-L6` + `Qwen3-4B`: adds `bge-m3` / `Qwen3-Embedding-4B` + `bge-reranker-v2-m3` (fixing `0%` in-domain policy abstention on `Q-29/30/31`) + `vLLM` `Qwen3-30B-A3B-FP8`. |

```bash
# Run anytime A100 / G4 / L4 compute is available:
WANDB_DISABLED=true WANDB_MODE=disabled python3 scripts/07_colab_a100_four_advanced_experiments.py
WANDB_DISABLED=true WANDB_MODE=disabled python3 scripts/08_colab_rag_a100_upgrade.py
```
