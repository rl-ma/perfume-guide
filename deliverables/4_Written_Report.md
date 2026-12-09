# PerfumePedia: Grounded Fragrance Discovery & Social Buyer Intelligence
**McGill University — Desautels Faculty of Management | MMA INSY 669 / 670 (Group 15)**  
**Team:** Ruilei Ma | Quanlong Jiang | Asad Nadeem | Jingyu Wu | Antonin Laferrière-Mailfait  
**Live Application:** https://rl-ma.github.io/perfume-guide/ | **Repository:** https://github.com/rl-ma/perfume-guide

---

## 1. Executive Summary
Online fragrance retail suffers from a structural "sensory gap": shoppers cannot smell a bottle online, so purchasing decisions rely heavily on unstructured YouTube and Reddit reviews that are noisy, seasonally skewed, and flooded with creator hype. Meanwhile, luxury fragrance houses face intensifying pressure from Middle Eastern clone challengers while losing visibility as consumers shift from traditional search to AI shopping assistants (**Generative Engine Optimization / GEO**).

To solve both sides of this problem, we built **PerfumePedia**, an end-to-end social media analytics and grounded **Retrieval-Augmented Generation (RAG)** platform combining a **1,496-perfume verified catalog** with **57,700 timestamped, user-disjoint YouTube and Reddit reviews** (2021–2026). Across two iterative phases, we:
1. **Isolated true buyer complaints from social noise:** BERTopic uncovered `26.6%` creator-praise spam (`1,118` comments) invisible to bag-of-words LDA, while **3-teacher LLM distillation + uncertainty-based Active Learning** lifted `SetFit BGE-large` complaint-detection F1 on a locked 4-season future holdout (`test_2026`) from **`0.4444` → `0.7939`** — outperforming `Twitter-RoBERTa` (`0.6395`) and `VADER` (`0.3387`).
2. **Quantified the Luxury vs. Clone disruption:** Full-corpus brand-and-aspect extraction (`9,897` comments, `2,635` brand mentions) revealed that prestige houses score poorly on perceived value (Dior `28.6%`, Chanel `25.0%`, Creed `12.5%`), whereas Middle Eastern clone houses dominate value and longevity sentiment (Lattafa `100%`, Armaf `90.6%` scent, Afnan `93.6%` scent).
3. **Connected social reviews to a fine-tuned, zero-hallucination RAG advisor:** After recovering **99.99%** of missing YouTube video titles and Reddit post titles (`57,693/57,700`), conducting a **150-row manual human audit** to patch entity-linking precision, and aggregating **703 perfume + 148 brand Review Cards** with Wilson 95% confidence intervals and 50/50 source-mix adjustment, we fine-tuned `BAAI/bge-reranker-v2-m3` on `6,653` hard-negative pairs (**`80.95%` → `99.59%` validation accuracy**). In a 3-arm 50-query Colab L4 evaluation, adding Review Cards and the fine-tuned reranker lifted **Citation Validity from `78.0%` → `98.0%`**, held **Numeric Grounding at `100.0%`** and **Policy/Allergy Abstention at `100.0%`**, and cut retrieval latency **4× (`331 ms` → `83.5 ms`)**.

---

## 2. Problem Description
Fragrance is a high-margin, high-regret retail category. Because olfactory experience cannot be transmitted digitally, buyers increasingly turn to Reddit (`r/fragrance`, `r/fragranceclones`, `r/FemFragLab`, `r/DesiFragranceAddicts`) and YouTube fragrance reviewers before purchasing. For retailers and brand managers, this creates **three urgent commercial blind spots**:

1. **High Blind-Buy Regret & Unfiltered Social Noise:** Standard star ratings collapse distinct failure modes (weak longevity, cloying summer projection, synthetic opening, or reformulation backlash) into one number, while raw social comment sections contain `>25%` generic creator praise (*"Great video bro!"*) that inflates naive sentiment trackers.
2. **Seasonal & Platform Drift:** Fragrance complaints are strongly seasonal (*"cloying in humidity"* in Summer vs. *"overpriced holiday gift / weak longevity"* in Winter) and platform-skewed (YouTube share in our 5-year archive shifts from `29%` in 2021–2024 to `79%` in 2026). Static models trained on one season degrade sharply out-of-time.
3. **Unreliable AI Discovery & Hallucination Risk:** Generic chatbots routinely fabricate fragrance notes, invent longevity percentages, recommend the exact bottle a user wants an alternative to, or make dangerous store-return and hypoallergenic/medical promises. Retailers need an AI advisor that visibly separates **verified catalog facts** from **statistically supported community consensus**.

---

## 3. Analytic Approach and Methodology
Our methodology was designed around strict anti-leakage hygiene (chronological, user-disjoint splits) and systematic ablation at every pipeline stage:

### Stage 1 — Multi-Platform Data Engineering & Parent Metadata Recovery
- **Phase 1 Corpus (`9,897` rows):** Collected `8,038` YouTube comments and `1,859` Reddit posts alongside `1,496` structured catalog perfumes (`Scento` + `Khuloud`, CC BY 4.0).
- **Phase 2 5-Year Multi-Season Corpus (`57,700` rows):** Expanded to `25,603` 5-year Arctic Shift Reddit posts and `35,000` YouTube comments across all 4 meteorological seasons, split strictly by event time and hashed `author_id` (`train_thru_2024`: `20,606`; `val_2025`: `12,461`; locked `test_2026`: `24,633`).
- **Metadata Recovery (`scripts/13`):** Diagnosed that short YouTube comments (*"lasts 10 hours!"*) lacked parent `video_id` context. Recovered **`32,722 / 32,729` (99.98%)** YouTube comment-to-video-title links (`396` videos via YouTube Data API v3) and **`24,971 / 24,971` (100%)** structured Reddit titles/flairs via Arctic Shift without altering locked splits.

### Stage 2 — Topic Modeling, Aspect Extraction & Active-Learning Classification
- **Topic Discovery:** Benchmarked **BERTopic** (dense `all-MiniLM-L6-v2` embeddings + UMAP + HDBSCAN) against classic **LDA** (`5`–`15` topics) to separate actionable product complaints from creator-praise spam.
- **Model & Hyperparameter Tuning:** Benchmarked `TF-IDF + Logistic Regression`, `Linear SVM`, `Random Forest`, `Neural Network (MLP)`, `DistilBERT`, `MiniLM`, `VADER`, `Twitter-RoBERTa`, and **`SetFit BGE-large`** with validation-tuned probability thresholds and negation-preserving word + character n-grams (`char_wb (3,5)`).
- **3-Teacher Distillation + Active Learning (`scripts/12`):** Used a 3-LLM teacher ensemble (`Qwen3-30B-A3B-FP8`, `Mistral-Small-24B`, `Qwen2.5-72B-AWQ`) on uncertainty-sampled boundary cases (`p ∈ [0.25, 0.75]`), enriching minority complaint density **7.4×** (`10.2% → 75.4%`) before retraining `SetFit BGE-large`.

### Stage 3 — Audited 3-Way Entity Linking & Time-Scoped Community Review Cards
- **Why Entity Linking First:** Naive substring matching fails catastrophically on perfume names (*"Elixir"*, *"Signature"*, *"Like This"*, *"I Will"*). We engineered a **2,996-alias 3-way linker** (`catalog_match`, `out_of_catalog_perfume`, `not_a_perfume`) with brand-scoped proximity blocking and longest-span flanker priority (`scripts/14`).
- **Human-in-the-Loop 150-Row Audit:** A teammate manually graded 150 stratified rows (`entity_link_audit_150_reviewer.xlsx`). Full-text error analysis exposed 4 specific failure modes — listicle video title leakage, common-word/note collisions (`"white tea"`, `"irresistible"`, `"allergic reaction"`, `"I guess"`), multi-word flanker collapse (`Sauvage EDT` → `Sauvage EDP`, `Pure White Linen` → `White Linen`), and missed aliases (`1 Million Lucky`, `Infusion d'Iris`, `Joop! Homme`). Patching all 4 resolved **18/19** flagged regression cases and pruned `2,907` noisy links, yielding **`14,295` high-precision catalog matches** (`7,214` YouTube + `7,081` Reddit).
- **Statistical Review Cards (`scripts/15`):** Aggregated target-aware aspect ratings (`scent`, `longevity`, `projection`, `price_value`) into two temporal snapshots (`2025-11-30` leakage-free and `2026-12-01` live) with **Wilson 95% CIs**, **50/50 source-adjusted positivity rates** (correcting the `29% → 79%` YouTube shift), and a **minimum-support rule** (`n ≥ 5` = full %; `n = 3–4` = hedged qualitative signal; `n < 3` = brand-card fallback).

### Stage 4 — 3-Stage Bilingual RAG, Reranker Fine-Tuning & Post-RAG LLM Output Fine-Tuning Gate
- **Architecture (`serve_colab_rag_api.py`):** `BAAI/bge-m3` multilingual FAISS retrieval (EN + ZH) → `BAAI/bge-reranker-v2-m3` cross-encoder reranking & policy/allergy abstention gate → `Qwen/Qwen3-4B` deterministic generation (`do_sample=False`) with separated `VERIFIED CATALOG EVIDENCE` (`[PERF-XXXX]`) and `COMMUNITY REVIEW EVIDENCE` (`[REV-XXXX]` / `[BRAND-XXXX]`) blocks.
- **Two-Step Post-RAG Fine-Tuning Protocol:**
  1. **Retrieval-Side Fine-Tuning (`scripts/16`):** Fine-tuned `BAAI/bge-reranker-v2-m3` on **`6,653` domain hard-negative pairs** (`740` val; zero overlap with the `50`-query eval set) targeting same-brand flankers, review-aspect queries, negated constraints (`"not sweet"`), and policy traps.
  2. **Gated Generation-Side LLM Output Fine-Tuning (`Qwen3-4B` QLoRA):** Designed as the post-RAG output alignment step triggered if citation validity or numeric grounding fell below `90%` — audited programmatically on every reply by our **deterministic `< 2 ms` verifier**. Because Arm 2/3 cleared `98.0%` Citation Validity and `100.0%` Numeric Grounding, decoder QLoRA was intentionally deferred to preserve bilingual generalization and reserve output fine-tuning for luxury-concierge brand tone and structured comparison formatting.

---

## 4. Key Results

### A. Topic Modeling & Brand-Aspect Competitive Intelligence (Phase 1)
- **BERTopic vs. LDA:** BERTopic isolated **`26.6%` non-product noise** (`1,118` creator-praise spam comments) in `86.7s`, preventing spam from distorting complaint topics, whereas LDA blended praise words into scent clusters.
- **Luxury vs. Clone Value Inversion (`9,897` comments, `2,635` brand mentions):** Luxury icons trail sharply on perceived price/value — **Dior `28.6%`**, **Chanel `25.0%`**, **Creed `12.5%`** — while Middle Eastern clone houses lead on both value and longevity (**Lattafa `100%` value/longevity**, **Armaf `90.6%` scent**, **Afnan `93.6%` scent**).

### B. Multi-Season Complaint Classification & Active Learning (Phase 2A)
| Model | Locked `test_2026` Overall F1 | Summer F1 | Fall F1 | Winter F1 | Spring F1 |
|---|---:|---:|---:|---:|---:|
| VADER (Lexicon Baseline) | 0.3387 | — | — | — | — |
| SetFit BGE-large (Phase 1 Single-Window) | 0.4444 | — | — | — | — |
| Twitter-RoBERTa (Zero-Shot) | 0.6395 | — | — | — | — |
| SetFit BGE-large (Round 1: Random Seed) | 0.7547 | — | — | — | — |
| **SetFit BGE-large (Round 2: + Active Learning)** | **0.7939** | **0.9286** | **0.8108** | **0.7568** | **0.6897** |

Active learning lifted complaint F1 by **+35.0 points** over Phase 1 (`0.4444 → 0.7939`) and **+15.4 points** over zero-shot `Twitter-RoBERTa`, proving that targeted boundary labeling overcomes severe seasonal and class-imbalance drift.

### C. Reranker Fine-Tuning & 3-Arm 50-Query Review-RAG Evaluation (Phase 2B, Colab L4)
Hard-negative fine-tuning lifted `BAAI/bge-reranker-v2-m3` validation accuracy from **`80.95%` (`val_loss 0.7047`) → `99.59%` (`val_loss 0.0309`)** in 1 epoch. On the held-out 50-query benchmark (`scripts/17_phase2_eval_3arms.py`):

| Metric (Held-Out 50-Query Benchmark) | Arm 1: Catalog-Only | Arm 2: +Review Cards | Arm 3: +Review Cards + FT Reranker |
|---|---:|---:|---:|
| **Named-Perfume / Review / Flanker R@5 (25 queries)** | 100.0% | 100.0% | **100.0%** |
| **Policy / Allergy Abstention (10 traps)** | 100.0% | 100.0% | **100.0%** |
| **Citation Validity (`< 2 ms` deterministic verifier)** | 78.0% | **98.0% (+20 pts)** | **98.0% (+20 pts)** |
| **Numeric Grounding (`%` and `n=` accuracy)** | 100.0% | 100.0% | **100.0%** |
| **Review Citation Rate (on review queries)** | 55.6%* | 33.3% | **61.1%** |
| **Mean Retrieval Latency (Colab L4)** | 265.5 ms | 331.2 ms | **83.5 ms (4× faster)** |

*\*In Arm 1, `Qwen3-4B` attempted to hallucinate `[REV-XXXX]` citations when asked review questions without review cards (`78.0%` validity). Injecting verified Review Cards raised Citation Validity to **`98.0%`** and kept Numeric Grounding at **`100.0%`**, proving that base `Qwen3-4B` + grounded cards + verifier meets production reliability without needing decoder QLoRA.* Earlier Phase 1 72B LLM-as-a-Judge auditing likewise confirmed **96.0% Faithfulness**, **100.0% OOS Abstention**, and **4.15/5 Helpfulness**, alongside **100.0% R@5 / 0.920 MRR@5** on 60 native Chinese cross-lingual queries.

---

## 5. Managerial Implications
1. **Defending Luxury Equity Against Clone Disruption:** Luxury houses (Dior, Chanel, Creed) cannot compete on price alone when clones score `90–100%` on value and longevity. Prestige brands should counter **reformulation and longevity skepticism** directly—publishing transparent concentration wear-time tests, promoting discovery sets/travel sprays to lower blind-buy risk, and emphasizing ingredient naturalness (where synthetic-opening complaints hurt clones).
2. **Winning Generative Engine Optimization (GEO):** As shoppers ask AI assistants (*"best woody non-sweet office perfume under \$150 that actually lasts"*), structured, machine-readable metadata (accurate note pyramids, concentration labels, seasonal suitability, and verified community aspect scores) directly determines whether a SKU is retrieved or invisible.
3. **Season-Aware Merchandising & Return-Rate Reduction:** Retailers can deploy PerfumePedia's Review Cards (`docs/review_cards.json`, `703` perfumes + `148` brands) directly on product pages—surfacing source-adjusted longevity/value ratings and seasonal warnings (*"best for cool weather; may feel cloying in summer humidity"*) to cut blind-buy returns.
4. **Trustworthy Retail AI Governance:** Separating `[PERF-XXXX]` catalog facts from `[REV-XXXX]` community opinions—enforced by a cross-encoder abstention gate and `< 2 ms` deterministic verifier—prevents costly customer-service liabilities from hallucinated return windows, shipping guarantees, or medical/allergy claims.

---

## 6. Limitations & Future Directions

### 6.1 Practical & Methodological Limitations
1. **Self-Selection & Platform Bias (Online Sentiment ≠ Market Share):** Social media commenters are not a random sample of fragrance buyers. Our 5-year archive shifts sharply toward YouTube (`29% → 79%`), where creator fanbases and viral clone hype inflate positivity (`26.6%` praise spam), whereas Reddit over-represents enthusiasts and vocal critics. While our 50/50 source-adjusted positivity rate reduces platform skew, Review Card percentages still reflect *vocal community perception* rather than verified-purchase satisfaction or sales volume.
2. **Long-Tail Catalog Sparsity:** Only `703 / 1,496` catalog perfumes (`47.0%`) reach `n ≥ 3` linked mentions (`584` at `n ≥ 5`). Over half of the catalog — especially niche, regional, and newly launched SKUs — lacks sufficient review volume for tight Wilson confidence intervals and must fall back to brand-level cards (`148` houses) or catalog-only attributes.
3. **Lexicon vs. Transformer Sentiment Gap in Live Review Cards:** Although Round-2 Active-Learning `SetFit BGE-large` achieved `0.7939` F1 on locked `test_2026`, `scripts/12` did not persist per-row predictions over all `14,295` linked reviews. Consequently, `docs/review_cards.json` currently uses a target-aware clause lexicon — fast and transparent, but weaker than a fine-tuned transformer on sarcasm, irony, and nuanced multi-perfume comparisons.
4. **Entity-Linking Ambiguity & Ongoing Alias Drift:** Our 150-row manual human audit showed how fragile automated fragrance matching is when bottles share everyday words (*"Like This"*, *"I Will"*, *"white tea"*, *"Guess"*) or tight flanker hierarchies (*Sauvage EDT/EDP/Elixir*, *Pure White Linen* vs. *White Linen*). Even after patching `18/19` audited error cases, gazetteer rules require periodic re-auditing as new flankers and community nicknames emerge.
5. **Evaluation Ceiling on Broad Open-Ended Queries:** On our 50-query benchmark, all 25 named-perfume, review, and flanker queries hit `100.0%` R@5, whereas 15 broad note/season/Chinese queries scored `0.0` R@5 because each synthetic test case labeled only 1 arbitrary catalog ID as ground truth even when 5 other valid matching perfumes were retrieved. Accurate open-ended evaluation requires multi-label note-constraint or human preference grading.

### 6.2 Future Directions — Phase 3 Moonshot Roadmap & Commercial Value for Vendors
- **Immediate Production Upgrade:** Persist Round-2 Active-Learning `SetFit BGE-large` (`0.7939` F1) predictions over all `14,295` linked reviews and re-run `scripts/15_phase2_review_cards.py --labels-csv ...`.
- **Phase 3 Moonshots & Vendor Commercial Value (Documented in `research_notes/10_moonshot_vision_image_and_network.md`):**
  1. **Visual & Brand Image Intelligence (`SigLIP` / `Qwen2.5-VL`):** *Commercial value:* Cuts wasted paid-social ad spend by flagging campaigns whose visual promise clashes with buyer reviews, and lifts e-commerce conversion via *"upload an outfit, moodboard, or competitor bottle → grounded recommendation"* visual search.
  2. **Social & Creator Network Analysis (`57.7k` hashed `author_id`s + `396` YT `video_id`s):** *Commercial value:* Improves influencer marketing ROI by separating organic advocates from hype-bubble creators (Creator Hype-Bias Index), and gives merchandising teams a **30–90 day early-warning signal** on YouTube→Reddit backlash cycles to avoid over-stocking viral clones before demand drops.
  3. **GraphRAG (`LightRAG` over `1,496` SKUs + `703` Review Cards):** *Commercial value:* Replaces slow quarterly market-research agency decks with instant corpus-wide briefs (*"Where are luxury houses losing share to clones in humid summer markets?"*), accelerating seasonal assortment, bundling, and pricing decisions.
  4. **KAG — Symbolic Knowledge-Augmented Generation (`NetworkX` / OpenSPG):** *Commercial value:* Powers exact multi-constraint filtering (*"woody fresh, zero vanilla, ≥70% longevity, no 2026 reformulation drop"*), acting as a precision digital sales associate that reduces blind-buy return rates and grows repeat basket value.
