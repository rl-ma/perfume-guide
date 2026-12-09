# Phase 2 Progress Log — PerfumePedia

*Living log of everything completed so far across **Phase 2A** (5-Year Multi-Season Dataset & Active Learning) and **Phase 2B** (Metadata Recovery, Entity-Linked Review RAG, and Reranker Fine-Tuning).*  
*Last updated: 2026-12-03*

---

## 1. Phase 2A — 5-Year Multi-Season Dataset & Active Learning (`scripts/09`–`12`)

### A. Multi-Season Corpus & Walk-Forward Splits
- Expanded Phase 1's short-window social dataset into **`57,700` user-disjoint rows** (`25,603` 5-year Reddit posts via Arctic Shift + `35,000` YouTube comments), split strictly chronologically with zero author overlap:
  - `data/phase2/splits/train_thru_2024.csv` (`20,606` rows)
  - `data/phase2/splits/val_2025.csv` (`12,461` rows)
  - `data/phase2/splits/test_2026.csv` (`24,633` rows — locked future holdout)
- Identified a major **platform mix shift** across time: YouTube share rises from **29% (`train_thru_2024`) → 58% (`val_2025`) → 79% (`test_2026`)**, motivating source-adjusted metrics in Phase 2B.

### B. Uncertainty-Based Active Learning (`scripts/12_phase2_active_learning_seasonal.py`)
- Trained a Round-1 `SetFit BGE-large` student on a random seed, scored the unlabeled training pool, and sampled the most uncertain boundary cases (`p ∈ [0.25, 0.75]`) for 3-teacher labeling (`Qwen3-30B-A3B` + `Mistral-Small-24B` + `Qwen2.5-72B-AWQ`).
- Minority complaint density increased **7.4×** (`10.2% → 75.4%`, `70 → 408` TRAIN negatives).
- **Locked `test_2026` F1 Progression:**
  - `VADER (Lexicon Baseline)`: `0.3387`
  - `Twitter-RoBERTa (Zero-Shot)`: `0.6395`
  - `SetFit BGE-large (Phase 1 baseline)`: `0.4444`
  - `SetFit BGE-large (Round 1: Random Seed)`: `0.7547`
  - **`SetFit BGE-large (Round 2: + Active Learning)`:** **`0.7939`** (Summer `0.9286`, Fall `0.8108`, Winter `0.7568`, Spring `0.6897`).

---

## 2. Phase 2B — Entity-Linked Community Review Layer & RAG Fine-Tuning

### Step 1 — Parent Metadata Recovery (`scripts/13_phase2_recover_metadata.py`)
- **Problem Diagnosed:** `scripts/11` had dropped YouTube `video_id` when writing the 57,700-row splits, leaving 32,729 short YouTube comments (e.g., *"this lasts forever"*, *"worth every penny"*) disconnected from the video titles that identify which perfume is being reviewed. Reddit posts also had titles concatenated into `text_clean` without structured `title` / `flair` fields.
- **Recovery Execution:**
  - Queried YouTube Data API v3 `commentThreads.list` (50 comment IDs/call, 653 batches) to recover `video_id`, then `videos.list` (50 video IDs/call) to fetch `title`, `channel`, `tags`, and `description`.
  - Queried Arctic Shift `/api/posts/ids` (100 post IDs/call, 248 batches) to recover structured Reddit `title`, `link_flair_text`, and `subreddit`.
  - Built resumable 25-batch checkpointing without modifying the locked split files.
- **Final Recovery Results (`data/phase2/metadata/recovery_summary.json`):**
  - **YouTube:** `32,722 / 32,729` comments linked to video titles (**99.98%**) across **`396` unique videos**.
  - **Reddit:** `24,971 / 24,971` posts linked to structured titles & flairs (**100.00%**).
  - **Total:** **`57,693 / 57,700` (99.99%)** saved to `data/phase2/metadata/item_metadata.csv`.

### Step 2 — 3-Way Entity Linking, False-Positive Audit & Reviewer Workbook (`scripts/14_phase2_entity_linker.py`)
- Built a **2,987-alias gazetteer** across `161` catalog houses and `1,496` perfumes (combining canonical catalog names, concentration-stripped names, curated community nicknames like `BR540`, `CDNIM`, `BDC`, `SWY`, `TDH`, and longest-span-first flanker priority).
- Implemented **3-way classification** (`catalog_match`, `out_of_catalog_perfume`, `not_a_perfume`) with brand-proximity blocking (`±85` chars) and `parent_title` fallback for pronominal YouTube comments.
- **Initial Audit & Precision Fix:**
  - First pass linked `18,934` rows, but a top-60 spot check immediately caught everyday English phrases matching as standalone perfume names (`Giorgio Armani — I Will` 862 hits, `ELDO — Like This` 819 hits, `D&G — The Only One` 256 hits, `Narciso Rodriguez — For Her` 182 hits, `Widian — New York`, `Givenchy — Gentleman`).
  - Added a **Common-English Phrase Guard** (`COMMON_EVERYDAY_WORDS` + `is_common_english_phrase`) forcing brand proximity on all everyday 1–3 word phrases, and fixed confidence scoring so inferred brands don't masquerade as explicit brand mentions.
- **Cleaned Coverage (`data/phase2/linking/linking_coverage_report.json`):**
  - `catalog_match`: **`17,202` rows (29.8%)** — balanced across **YouTube (`9,190`)** and **Reddit (`8,012`)** (up ~2.4× from `~7,046` before metadata recovery).
  - `out_of_catalog_perfume`: **`8,046` rows (13.9%)** — cleanly routed to Brand Cards instead of forcing false links.
  - `not_a_perfume`: **`32,452` rows (56.2%)**.
  - **Perfume coverage:** **`602`** perfumes with `n ≥ 5`, **`436`** with `n ≥ 10`, **`283`** with `n ≥ 20`.
  - Top linked perfumes are all genuine community heavyweights: YSL Y EDP (`471`), MFK Baccarat Rouge 540 (`438`), French Avenue Liquid Brun (`415`), Creed Aventus (`409`), Armani Stronger With You (`389`), Versace Eros (`386`), Armaf CDNIM (`371`), Dior Sauvage (`370`), Lattafa Khamrah (`324`).
- **Human Audit Package Created:**
  - `data/phase2/linking/entity_link_audit_150.csv` (150 stratified rows across 5 buckets, with `linked_perfume_names`).
  - `data/phase2/linking/entity_link_audit_150_reviewer.xlsx` (clean Excel/Google Sheets workbook with technical columns removed, dropdown menus for `Correct? (1 or 0)` and `Error Tag`, and a live `Instructions & Live Score` formula tab).
  - `data/phase2/linking/AUDIT_INSTRUCTIONS.md` (plain-English reviewer handoff guide).

### Step 3 — Target-Aware ABSA & Time-Scoped Review Cards (`scripts/15_phase2_review_cards.py`)
- Persisted **`27,731` target-aware `(review, entity)` aspect rows** to `data/phase2/cards/phase2_aspect_labels.csv` (`scent`, `longevity`, `projection`, `price_value` + tags `blind_buy`, `reformulation`, `compliments`, `summer_heat`, `winter_cold`).
- Engineered production statistical guardrails on every card:
  - **Wilson 95% Confidence Intervals**
  - **50/50 Source-Adjusted Positivity Rate** (equal-weighting YouTube and Reddit when both have `n ≥ 2`, neutralizing the `29% → 79%` YouTube platform shift)
  - **Minimum-Support Rule:** `n ≥ 5` = full % + CI; `n = 3–4` = hedged qualitative signal (no % shown); `n < 3` = suppressed at perfume level and rolled up to Brand Card (`[BRAND-XXXX]`).
  - **Target-Centered Quote Extraction:** Strips concentration suffixes before locating the perfume mention so verbatim quotes (`≤ 24` words, stripped of URLs/handles) center directly on the matched perfume.
- **Dual Temporal Snapshots Exported:**
  - `data/phase2/cards/review_cards_2025_11_30.json` (**zero `test_2026` leakage**): `628` perfume cards (`506` full, `122` hedged).
  - `data/phase2/cards/review_cards_2026_12_01.json` + `docs/review_cards.json` (`1.59 MB`, live serving): **`735` perfume cards** (`602` full, `133` hedged) + **`148` brand cards**.
  - *(Note: currently scored with `target_aware_lexicon_v1`; script already accepts `--labels-csv` to swap in persisted Round-2 Active-Learning `SetFit BGE-large` GPU predictions.)*

### Step 4 — Reranker Fine-Tuning Prep, Live RAG Integration & Website UI
- **Hard-Negative Dataset & 50-Query Benchmark (`scripts/16_phase2_finetune_reranker.py`):**
  - Built `data/phase2/finetune/reranker_train.jsonl` (**`6,735` pairs**) and `reranker_val.jsonl` (**`749` pairs**) targeting same-brand flankers, review-aspect queries, negated constraints (`"not sweet"`), and policy/allergy traps.
  - Built held-out **`50`-query Review-RAG benchmark** (`data/phase2/finetune/eval_50_review_rag.json`) with zero perfume overlap against training pairs.
- **Live Colab RAG Server Upgrade (`scripts/serve_colab_rag_api.py`):**
  - Loads `docs/review_cards.json` and auto-detects `models/bge-reranker-v2-m3-perfumepedia/` when present.
  - Separates `VERIFIED CATALOG EVIDENCE` (`[PERF-XXXX]`) from `COMMUNITY REVIEW EVIDENCE` (`[REV-XXXX]` / `[BRAND-XXXX]`) in the prompt.
  - Added a **deterministic `< 2 ms` numeric & citation verifier** (`verify_grounded_response`) checking every cited ID, `%`, and `n=` against retrieved evidence on every response.
- **Website UI Upgrade (`docs/app.js`, `docs/styles.css`, `docs/index.html`):**
  - Renders **Community Verdict** strips on matched perfume cards (source-adjusted %, sample size, platform badge, aspect chips, and sanitized quote) and highlights `[REV-XXXX]` / `[BRAND-XXXX]` citations.

- **150-Row Manual Audit & Second-Pass Precision Patch (2026-12-08):**
  - Teammate graded all 150 rows (`53.0%` raw `catalog_match` precision; `60.0%` single-text, `33.3%` multi-perfume, `63.3%` parent-title, `76.7%` out-of-catalog, `85.0%` not-a-perfume).
  - Full-text inspection revealed **11 of the "not in visible text" Reddit errors** were actually true matches located past the `260`-char audit snippet cutoff (implying ~68–70% true v1 precision), while the remaining errors fell into **4 clean, fixable root causes**:
    1. **Listicle & creator-praise `parent_title_match` leaks** (*"3 Amazing PDM Layton Alternatives"*, *"5 Best BR540 Clones"*, *"Smell Irresistible"*, *"Her accent was amazing"*) → blocked listicle/comparison/alternatives video titles and required actual fragrance-review vocabulary (`REVIEW_SIGNAL_RE`) before inheriting a single-perfume video title.
    2. **False-phrase & note-word collisions** (*"white tea"*, *"irresistible"*, *"reaction"*, *"I guess"*, *"amber"* within 85 chars of *"Prada"*) → added context-only brand regex for `Guess`, added note/everyday words to `GENERIC_WORDS`, and tightened `near_brand` proximity from `85` → `35` chars.
    3. **Flanker / concentration collapse** (*Pure White Linen* → *White Linen*, *Tender Romance* → *Romance*, *Dior Sauvage EDT* → *Sauvage EDP*, *Valentino Uomo Intense* → *Uomo*, *JPG Le Male elexir* → *Le Male*) → added `PRE_FLANKER_MODS` + 4-token `POST_FLANKER_MODS` guard + typo normalization (`elexir`, `faranheit`, `arianna grande`).
    4. **Missed aliases** → added `1 Million Lucky`, `Prada Les Infusions Iris`, `Joop! Homme`, `Dior Fahrenheit`, `Ariana Grande R.E.M.`, `Prada Paradoxe`, `Jimmy Choo I Want Choo`, `Dior Blooming Bouquet`, `Givenchy Reserve Privee`.
    5. **Match-centered audit snippets** (`400` chars centered on the matched span) so long Reddit posts are never cut off in future audits.
  - **Post-Patch Coverage (`data/phase2/linking/linking_coverage_report.json`):**
    - `catalog_match`: **`14,295` high-precision rows** (`7,214` YouTube + `7,081` Reddit; `2,907` noisy/listicle/flanker links pruned; `Guess` completely eliminated from top brands).
    - `out_of_catalog_perfume`: **`7,786` rows** | `not_a_perfume`: **`35,619` rows**.
    - **Review Cards rebuilt (`docs/review_cards.json`, `1.52 MB`):** **`703` perfume cards** (`584` full `n ≥ 5`, `119` hedged `n = 3–4`) + **`148` brand cards**; `2025-11-30` leakage-free snapshot has **`596` perfume cards** (`480` full, `116` hedged).
    - **Reranker dataset refreshed (`scripts/16`):** `6,653` train pairs, `740` val pairs, `50` held-out eval queries.
    - Regression check verified **18/19** specific audited error rows resolved (including `Pure White Linen`, `white tea`, `JPG Le Male Elixir`, `Prada Amber`, `Kenneth Cole Reaction`, `Dior Sauvage EDT`, `Valentino Uomo Intense`, `PDM Layton Alternatives`, `5 Best BR540 Clones`, `Smell Irresistible`, `Her accent was amazing`, `I guess`, `Infusion d'Iris`, `Joop! Homme`, `Fahrenheit`, `1 Million Lucky`, `R.E.M.`, `Tender Romance`).

- **Colab L4 Reranker Fine-Tuning & 3-Arm 50-Query Evaluation (2026-12-08, `NVIDIA L4 24 GB`):**
  - **Hard-Negative Reranker Fine-Tuning (`scripts/16_phase2_finetune_reranker.py`, `data/phase2/finetune/reranker_eval_results.json`):**
    - Base `BAAI/bge-reranker-v2-m3` (`740` val pairs): `val_loss = 0.7047`, **`val_acc = 80.95%`**.
    - Fine-Tuned `bge-reranker-v2-m3-perfumepedia` (Epoch 1 best): `val_loss = 0.0309`, **`val_acc = 99.59%`** (`+18.64 pts`).
  - **3-Arm 50-Query Review-RAG Benchmark (`scripts/17_phase2_eval_3arms.py`, `data/phase2/finetune/eval_3arms_results.json`):**
    - **Arm 1 (`Catalog-Only`):** `78.0%` Citation Validity, `100.0%` Numeric Grounding, `100.0%` Abstention (10/10), `100.0%` R@5 on all 25 named-perfume/review/flanker queries (`62.5%` overall R@5), `265.5 ms` retrieval.
    - **Arm 2 (`+Review Cards`):** **`98.0%` Citation Validity (+20.0 pts!)**, `100.0%` Numeric Grounding, `100.0%` Abstention, `33.3%` review-citation rate on review queries, `331.2 ms` retrieval.
    - **Arm 3 (`+Review Cards + Fine-Tuned Reranker`):** **`98.0%` Citation Validity**, **`100.0%` Numeric Grounding**, **`100.0%` Abstention**, **`61.1%` review-citation rate on review queries (nearly 2× Arm 2)**, **`83.5 ms` retrieval (4× faster than Arm 2)**.
    - *Diagnostic note:* `Base Qwen3-4B` achieved `98.0%` citation validity and `100.0%` numeric grounding (well above our `90%` gate), confirming that **Qwen3-4B QLoRA is NOT needed**. The `0.0` R@5 on the 15 open-ended `negation_constraint` / `seasonal_preference` / `cross_lingual_zh` rows reflects a single-ID synthetic ground-truth artifact (many valid catalog perfumes match broad note prompts, not just 1 arbitrary ID).

---

## 3. Remaining Phase 2 Checklist
1. **Optional:** Persist Round-2 Active-Learning `SetFit BGE-large` predictions over the `14,295` linked reviews to upgrade `docs/review_cards.json` from lexicon → `0.7939` F1 model.
2. **Optional:** Add Phase 2B results table to the Analytics tab (`docs/index.html`) and push local commits when ready.
