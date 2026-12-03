# Phase 2 Roadmap — Standalone Project Upgrade Plan

*Captured from Phase 1 (McGill MMA INSY 669/670) diagnostics for turning **PerfumePedia** into a standalone production/portfolio project.*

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

## 4. Completed A100 Benchmarks (Moved from Backlog → Done!)

All 5 A100 experiments (`scripts/07` & `scripts/08`) were executed and logged in `Perfume_Guide_Advanced_A100_Experiments.ipynb`:
- **Full-Corpus Brand & Aspect Leaderboard (`9,897` comments, `2,635` brand mentions):** Luxury houses (Dior `28.6%` value, Chanel `25.0%` value, Creed `12.5%` value) vs. Middle Eastern clone houses (Lattafa `100%` value/longevity, Armaf `90.6%` scent, Afnan `93.6%` scent).
- **60-Query Cross-Lingual Retrieval:** `Qwen3-Embedding-4B + bge-reranker-v2-m3` hit **100.0% R@5 / 0.920 MRR@5 / 100.0% Abstention** in `138.4 ms` on native Chinese queries.
- **BERTopic vs. LDA:** Isolated `26.6%` noise and creator praise spam (`1,118` rows) from product hype clusters in `86.7s`.
- **72B LLM-as-a-Judge RAG Audit:** **96.0% Faithfulness**, **100.0% Citations**, **100.0% OOS Abstention**, **4.15/5 Helpfulness**.
- **Teammate 31-Query RAG Upgrade:** Fixed `Q-29/30/31` in-domain policy retrieval abstention (`0% → 100%`, Balanced Score `0.000 → 0.750`) + `vLLM Qwen3-30B-A3B-FP8` **11.9× faster** than T4 (`0.192s` vs `2.29s`).
- **Phase 2 5-Year Multi-Season Dataset + Active Learning (`scripts/09`–`12`):** Built `57,700` user-disjoint rows (`25,603` 5-year Reddit + `35,000` YouTube) across `train_thru_2024`, `val_2025`, and `test_2026`. Uncertainty sampling enriched minority density `7.4×` (`10.2% → 75.4%`, `70 → 408` TRAIN negatives) and lifted **`SetFit BGE-large`** locked `test_2026` F1 from `0.4444` (Phase 1) → **`0.7547` (Round 1)** → **`0.7939` (Round 2 + Active Learning)** (Summer `0.9286`, Fall `0.8108`, Winter `0.7568`, Spring `0.6897`), beating `Twitter-RoBERTa` (`0.6395`) and `VADER` (`0.3387`).
- **Live Colab L4/T4 3-Stage RAG Website (`scripts/serve_colab_rag_api.py` + `docs/`):** Connected https://rl-ma.github.io/perfume-guide/ to live `BAAI/bge-m3 + BAAI/bge-reranker-v2-m3 + Qwen/Qwen3-4B` via `docs/live_endpoint.json`, with similarity seed-exclusion, seasonal query expansion, clarifying follow-ups, Chinese cross-lingual support, and mobile optimization.

---

## 5. Phase 2B — Entity-Linked Review RAG & RAG Fine-Tuning *(Active Execution Plan)*

*Key audit findings driving this design: naive name matching explodes on generic perfume names ("Elixir", "Signature", "Pour Homme"); only ~446/1,496 catalog perfumes have ≥ 5 brand-scoped mentions; `scripts/11` dropped YouTube `video_id`; and YouTube platform share shifts sharply (`29% → 58% → 79%`) across Train → Val → Test.*

1. **Step 1 — Metadata Recovery (`scripts/13_phase2_recover_metadata.py`):**
   - Recover YouTube `video_id` (`commentThreads.list` by 50 comment IDs/call, ~660 quota units) + video `title`, `channel`, `tags`, `description` (`videos.list`, ~8 calls).
   - Recover structured Reddit `title`, `link_flair_text`, and `subreddit` via Arctic Shift `/api/posts/ids`.
   - Save as a sidecar metadata table keyed by `(source, item_id)` without altering locked splits.
2. **Step 2 — Alias Table, 3-Way Entity Linker & Audit (`scripts/14_phase2_entity_linker.py`):**
   - Generate canonical aliases from Scento slugs/concentrations + Qwen-generated nicknames validated against the `57,700` corpus (`BDC`, `SWY`, `BR540`, `CDNIM`, flanker hierarchy).
   - Classify mentions into 3 classes: `catalog_match`, `out_of_catalog_perfume`, `not_a_perfume` (brand-scoped + video-title context for pronominal YouTube comments).
   - Export a **150-row stratified audit sample** (gate: precision ≥ `0.90` before indexing).
3. **Step 3 — Target-Aware ABSA & Time-Scoped Review Cards (`scripts/15_phase2_review_cards.py`):**
   - Persist `phase2_entity_links.parquet` & `phase2_aspect_labels.parquet` using target-aware `(review, entity)` 4-aspect scoring (`scent`, `longevity`, `projection`, `price/value`) plus tags (`blind_buy`, `reformulation`, `season`).
   - Aggregate time-scoped Review Cards (`all_time`, `recent_12m`, Wilson 95% CI, **source-adjusted rate** to remove YouTube/Reddit shift, **minimum-support rule**: `n ≥ 5` for %, `n = 3–4` hedged, `n < 3` → brand-card fallback).
   - Export two temporal snapshots (`as-of 2025-11-30` and `as-of 2026-12-01`) + precomputed `docs/review_cards.json` for static GitHub Pages fallback.
4. **Step 4 — RAG Fine-Tuning on Colab L4 & Live Integration (`scripts/16_phase2_finetune_reranker.py` + optional `Qwen3-4B` QLoRA):**
   - **Cross-Encoder Reranker Fine-Tuning (`BAAI/bge-reranker-v2-m3`):** Fine-tune on hard negatives (same-brand flankers, generic names, negations `"not sweet"`, similarity/dupes, broad seasons, and policy/allergy traps).
   - **Deterministic Numeric/Citation Verifier (`< 2 ms`):** Verify every `[PERF-XXXX]` / `[REV-XXXX]` ID and `%` / `n=` number against retrieved cards at serving time inside `serve_colab_rag_api.py`.
   - **50-Query Review-RAG Evaluation (3 Arms: Catalog-Only → +Review Cards → +Fine-Tuned RAG):** Run 72B LLM-as-a-Judge + Multi-Turn Memory Recall eval; run **`Qwen3-4B` QLoRA** only if Base `Qwen3-4B` falls below ~90% format/grounding compliance.
