# Deliverable 1 — Data Files & Data Description
**Project:** PerfumePedia — Grounded Fragrance Discovery & Social Buyer Intelligence  
**Course:** McGill MMA — INSY 669 / 670 (Group 15)  
**Team:** Ruilei Ma | Quanlong Jiang | Asad Nadeem | Jingyu Wu | Antonin Laferrière-Mailfait

---

## 1. Overview of Datasets Included in Submission

Our analysis integrates **two core data layers** — a structured fragrance product catalog and a multi-platform, multi-season social media corpus — linked via an audited 3-way entity-linking pipeline and aggregated into time-scoped Community Review Cards.

| # | Dataset File | Source | Rows / Entities | Granularity | Purpose |
|---|---|---|---|---|---|
| 1 | `data/perfumes_corpus.json` | Scento (CC BY 4.0) + Khuloud Perfumes (CC BY 4.0) | **1,496 perfumes** (`161` houses) | 1 row = 1 fragrance SKU | Grounded RAG catalog knowledge base & entity-linking gazetteer |
| 2 | `data/processed/{train,val,test}.csv` | YouTube Data API v3 + Arctic Shift Reddit Archive (`5` subreddits) | **9,897 comments/posts** (`8,038` YT + `1,859` Reddit) | 1 row = 1 comment/post | Phase 1 sentiment classification, hyperparameter tuning, BERTopic/LDA, Brand & Aspect Leaderboard |
| 3 | `data/processed/manual_validation_sample.csv` | Stratified sample of Phase 1 corpus | **250 rows** | 1 row = 1 human/teacher-checked comment | Gold benchmark for Phase 1 complaint-detection evaluation |
| 4 | `data/phase2/splits/{train_thru_2024,val_2025,test_2026}.csv` | 5-Year Arctic Shift Reddit (`25,603`) + YouTube Data API v3 (`35,000`) | **57,700 user-disjoint rows** (`20,606` train / `12,461` val / `24,633` test) | 1 row = 1 timestamped review | Phase 2A 4-season walk-forward Active Learning (`SetFit BGE-large`) & Phase 2B Review-RAG |
| 5 | `data/phase2/metadata/recovery_summary.json` *(sidecar `item_metadata.csv`)* | YouTube `commentThreads.list` + `videos.list`; Arctic Shift `/api/posts/ids` | **57,693 / 57,700 (99.99%)** recovered (`396` YT videos + `24,971` Reddit posts) | 1 row = 1 `(source, item_id)` | Recovers video titles/channels & structured Reddit titles/flairs without altering locked splits |
| 6 | `data/phase2/linking/phase2_entity_links.csv` + `entity_link_audit_150_reviewer.xlsx` | Audited 3-way entity linker (`scripts/14_phase2_entity_linker.py`) | **57,700 rows** (`14,295` catalog matches, `7,786` out-of-catalog, `35,619` non-perfume) + **150-row manual audit** | 1 row = 1 linked review | Maps social reviews to verified `[PERF-XXXX]` IDs and brands with flanker/phrase guards |
| 7 | `docs/review_cards.json` + `data/phase2/cards/review_cards_{2025_11_30,2026_12_01}.json` | Target-aware ABSA aggregation (`scripts/15_phase2_review_cards.py`) | **703 perfume cards** (`584` full `n ≥ 5`, `119` hedged `n = 3–4`) + **148 brand cards** | 1 card = 1 perfume or brand | Dual-snapshot (`2025-11-30` & `2026-12-01`) community evidence with Wilson 95% CI & 50/50 source adjustment |
| 8 | `data/phase2/finetune/{reranker_train,reranker_val}.jsonl` + `eval_50_review_rag.json` | Hard-negative generator (`scripts/16_phase2_finetune_reranker.py`) | **6,653 train / 740 val pairs** + **50 held-out queries** | 1 row = `(query, passage, label)` | Cross-encoder hard-negative fine-tuning (`bge-reranker-v2-m3`) & 3-Arm Review-RAG evaluation |

---

## 2. How Each Dataset Was Collected

1. **Structured Product Catalog (`data/perfumes_corpus.json`, `1,496` SKUs):** Merged two open CC BY 4.0 fragrance catalogs — `scento_perfumes.csv` (`1,479` global designer/niche/clone SKUs) and `khuloud_fragrances.json` (`17` regional SKUs) — into a unified JSON schema with canonical IDs (`PERF-0001`..`PERF-1496`), top/middle/base note pyramids, accords, and seasonal tags.
2. **Reddit Multi-Season Archive (`25,603` posts across 5 subreddits):** Following Reddit's public API shutdown, collected historical submissions via the open **Arctic Shift Archive API** (`/api/posts/search`) across `r/fragrance`, `r/Perfumes`, `r/fragranceclones`, `r/FemFragLab`, and `r/DesiFragranceAddicts`, sampled monthly across 2021–2026 to cover all 4 meteorological seasons.
3. **YouTube Fragrance Review Comments (`35,000` comments across `396` videos):** Collected via the official **YouTube Data API v3** (`search.list` + `commentThreads.list`) targeting blind-buy regrets, summer/winter performance, luxury-vs-clone comparisons, and beginner recommendations, with all author handles SHA-256 hashed into `author_id`.
4. **Phase 1 Manual Validation Gold Sample (`data/processed/manual_validation_sample.csv`, `250` rows):** Stratified across YouTube/Reddit and sentiment boundary cases, then manually checked to separate true product complaints from creator praise and neutral questions — establishing the gold benchmark for Phase 1 evaluation.
5. **Parent Metadata Sidecar Recovery (`57,693 / 57,700` = `99.99%`, `scripts/13`):** Built a resumable 25-batch recovery job querying YouTube `commentThreads.list` (50 IDs/call, 653 batches) + `videos.list` (`32,722/32,729` comment-to-video links across `396` videos) and Arctic Shift `/api/posts/ids` (100 IDs/call, 248 batches, `24,971/24,971` structured Reddit titles & flairs) saved as a sidecar without modifying locked splits.
6. **Audited Entity Links & 150-Row Manual Audit (`scripts/14`):** Built a `2,996`-alias gazetteer, classified all `57,700` rows into 3 classes, exported a stratified 150-row Excel dropdown workbook (`entity_link_audit_150_reviewer.xlsx`) graded manually by a teammate, and patched all 4 error classes (`18/19` audited cases fixed; `2,907` noisy links pruned) to retain `14,295` high-precision matches.
7. **Community Review Cards & Reranker Fine-Tuning Pairs (`scripts/15`–`16`):** Aggregated linked reviews into dual temporal snapshots (`2025-11-30` zero-leakage and `2026-12-01` live) with Wilson 95% CIs and 50/50 source-mix adjustment (`703` perfume + `148` brand cards), and generated `6,653` hard-negative training pairs + `50` held-out evaluation queries with strict `PERF-ID` exclusion.

---

## 3. Key Variables & Schema Summary

### A. Product Catalog (`data/perfumes_corpus.json`)
- `id`: Canonical identifier (`PERF-0001` to `PERF-1496`) used for strict RAG citation verification.
- `brand`, `name`, `family`: Fragrance house (`161` unique), bottle name, and olfactory family.
- `top_notes`, `middle_notes`, `base_notes`, `accords`, `seasons`: Structured note pyramid, main accords, and seasonal suitability.
- `description`, `price_info`: Verified catalog text and pricing tier.

### B. Multi-Season Social Corpus (`data/phase2/splits/*.csv`)
- `source`: Platform identifier (`youtube_p2` or `reddit_arctic_shift_p2`).
- `community`: Subreddit (`r/fragrance`, `r/Perfumes`, `r/fragranceclones`, `r/FemFragLab`, `r/DesiFragranceAddicts`) or YouTube query bucket (`blind_buy_regret`, `summer_performance`, `luxury_vs_clone`, etc.).
- `item_id`, `author_id`: Unique post/comment ID and SHA-256 hashed author ID (privacy-preserving; enables strictly user-disjoint splits).
- `created_at`, `year_month`, `season`: Event timestamp and meteorological season (`Winter`, `Spring`, `Summer`, `Fall`).
- `engagement`, `num_replies`: Upvotes/likes and reply counts.
- `text_clean`: Cleaned review text.

### C. Community Review Cards (`docs/review_cards.json`)
- `card_id`: Citation key (`[REV-XXXX]` for perfume-level, `[BRAND-XXXX]` for brand-level fallback).
- `data_through`: Temporal cutoff (`2025-11-30` or `2026-12-01`).
- `all_time` / `recent_12m`: Windowed statistics containing `n`, `n_pos`, `n_neg`, `raw_pos_rate`, `source_adj_pos_rate` (50/50 equal-weighted YouTube & Reddit rate), `wilson_95_ci`, `support_tier` (`full` `n ≥ 5`, `hedged` `n = 3–4`), `aspects` (`scent`, `longevity`, `projection`, `price_value`), `tags` (`blind_buy`, `reformulation`, `compliments`, `summer_heat`, `winter_cold`), and up to 3 sanitized verbatim quotes (`≤ 24` words, URLs/handles stripped).

---

## 4. Data Cleaning, Privacy & Anti-Leakage Transformations

1. **Deduplication & Bot/Spam Hygiene:** Removed exact/near-duplicate comments, stripped URLs and user handles (`@user`, `u/user`), and hashed all author identifiers into opaque `author_id` tokens for privacy and ToS compliance.
2. **Chronological & User-Disjoint Splitting:** Enforced strict temporal ordering (`train_thru_2024` → `val_2025` → `test_2026`) AND zero `author_id` overlap across splits so models are evaluated on unseen users and unseen future seasons.
3. **Platform-Shift Adjustment:** Discovered that YouTube share shifts sharply across splits (`29% → 58% → 79%`). Review Cards therefore compute both raw positivity and a **50/50 source-adjusted positivity rate** whenever both platforms have `n ≥ 2` polar reviews.
4. **Parent Metadata Recovery:** Re-linked `32,722 / 32,729` YouTube comments (`99.98%`) to their `396` parent video titles and `24,971 / 24,971` Reddit posts (`100%`) to structured titles/flairs via sidecar join (`item_metadata.csv`) without modifying any split rows.
5. **Audited Entity-Linking Guards:** After a 150-row manual human audit, added a Common-English Phrase Guard (`"I Will"`, `"Like This"`, `"white tea"`, `"irresistible"`, `"allergic reaction"`), context-only brand matching for `"Guess"`, multi-word flanker/concentration conflict guards (`Pure White Linen`, `Dior Sauvage EDT` vs `EDP`, `Valentino Uomo Intense`), and listicle/creator-praise gates on `parent_title_match` — pruning `2,907` noisy links to retain `14,295` high-precision catalog matches.
6. **Zero-Leakage Evaluation Splits:** All `50` held-out Review-RAG benchmark queries (`eval_50_review_rag.json`) were strictly excluded by `PERF-ID` from the `6,653` reranker fine-tuning pairs (`reranker_train.jsonl`).
