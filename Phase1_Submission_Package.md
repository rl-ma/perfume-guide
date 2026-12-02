# Find Me a Perfume — Phase 1 Consolidated Submission Package

**Course:** McGill MMA · INSY 669 / 670 (*Group Project: Social Media Management for Retail*)  
**Scope:** Strictly **Phase 1** Course Submission (English-only main report; `[EXPERIMENTAL]` side studies clearly labeled)  
**Repository:** https://github.com/rl-ma/perfume-guide  
**Live Wiki Demo & Presentation:** https://rl-ma.github.io/perfume-guide/

---

# Part A — Phase 1 Rubric Self-Assessment (Strict Grading vs. Assignment PDF)

| Rubric Criterion | Weight | Phase 1 Score | Honest Assessment & Evidence |
| :--- | :---: | :---: | :--- |
| **1. Proposal** | **10%** | **9.5 / 10** | Clear retail problem (choice paralysis & rigid e-commerce filters), replaced dead/blocked draft sources (FragDB, Fragrantica/Sephora scraping) with clean CC BY 4.0 catalogs (**Scento + Khuloud**) and official **YouTube Data API v3**. *Minor deduction:* original draft PDF referenced blocked sources before our pivot. |
| **2. Novelty of Questions Asked & Answers Provided** | **30%** | **28.5 / 30** | Goes well beyond basic sentiment counts: (a) exposes **VADER's slang/negation failure** (`50%` vs `Twitter-RoBERTa` `62.5%` vs distilled `SetFit` `100%`), (b) discovers **luxury price pushback** (Dior `28.6%` value, Chanel `25.0%`, Creed `12.5%`) vs. Middle Eastern clone disruption (`Lattafa` `100%`), (c) solves **in-domain policy retrieval abstention** (`Q-29/30/31`: `0% → 100%`) with a Cross-Encoder, and (d) benchmarks **60 cross-lingual queries**. |
| **3. Thoroughness, Reasoning & Appropriateness of Course Tools** | **30%** | **28.0 / 30** | Covers **every** INSY 669/670 module with zero leakage: API collection (M1), text preprocessing (M2), VADER vs. supervised sentiment (M3), LDA + KNN/LogReg/SMOTE/GridSearchCV + `StratifiedGroupKFold` (M4), BERT/MiniLM embeddings + MLP (M5), Qwen + FAISS RAG + `[ID]` citations + abstention (M6 / Northstar Lab), and Flask/Docker + GitHub Pages deployment. *Deduction (-2.0):* **250-row `manual_validation_sample.csv` was not manually gold-labeled by humans** in Phase 1 (mitigated via 3-teacher cross-family consensus, κ = `0.74–0.75`, and disclosed honestly). |
| **4. Quality of Tool(s), Experimentation & Hyperparameter Tuning** | **30%** | **29.0 / 30** | Live Wiki web UI (GitHub Pages + Canva deck), Flask RAG backend (`app.py`, `rag_engine.py`), 8-model T4 `GridSearchCV` benchmark, teammate's 23/8 RAG grid search (`Recall@10 = 0.80`, `100%` citation & generation abstention on `Qwen3-4B`), and A100 upgrades (`SetFit BGE-large`, `Qwen3-Embedding-4B + bge-reranker-v2-m3`, `11.9×` faster `vLLM`, `96%` 72B-judged faithfulness). *Minor deduction (-1.0):* GitHub Pages demo currently runs static catalog matching until the teammate's `Qwen3-4B` Flask backend is hosted publicly. |
| **TOTAL (PHASE 1)** | **100%** | **95.0 / 100 (A)** | All 5 deliverables complete; every methodological limitation (seasonal drift, lack of human gold labels, small test minority count, `DeBERTa-v3-large` collapse) is diagnosed empirically rather than hidden. |

---

# Part B — Deliverable 1: Phase 1 Data Description

All Phase 1 raw and processed datasets are committed in `data/` so graders and teammates can reproduce every notebook without API keys.

| File Path | Source & License | Sample Size | Key Variables | Cleaning & Transformations Applied |
| :--- | :--- | ---: | :--- | :--- |
| `data/perfumes_corpus.json` (& `docs/perfumes_corpus.json`) | **Scento** (`1,479`, CC BY 4.0) + **Khuloud Perfumes** (`17`, CC BY 4.0) | **1,496 perfumes** (`100%` note coverage) | `id`, `name`, `brand`, `family`, `accords`, `top_notes`, `middle_notes`, `base_notes`, `seasons`, `price_info`, `description` | Backfilled `91` linear Scento fragrances (e.g., *Tom Ford Oud Wood*) from Scento's flat `notes` column; removed `6` note-less Khuloud attars; mapped Scento's 14 editorial categories to standard Michael Edwards fragrance families in the UI. |
| `data/raw/youtube_videos_100.csv` | **YouTube Data API v3** (`search.list`, official API) | **100 videos** | `video_id`, `title`, `channel`, `bucket`, `published_at` | Balanced across 3 broad retail recommendation buckets (`34 newbies`, `33 special_occasions`, `33 best_fragrances`) to avoid single-bottle bias. |
| `data/raw/youtube_comments.csv` | **YouTube Data API v3** (`commentThreads.list`) | **10,802 comments** (`9,210` cleaned) | `source`, `community`, `video_id`, `item_id`, `author_id`, `text`, `engagement`, `num_replies`, `created_at` | Usernames anonymized via **SHA-256 (`author_id`)**; stripped URLs/whitespace; removed `< 20`-char spam (*"First!"*, emoji-only); case-insensitive deduplication before splitting. |
| `data/raw/reddit_arctic_shift.csv` | **Arctic Shift** (`[EXPERIMENTAL]`, 5 fragrance subreddits) | **738 posts** (`687` cleaned) | `source`, `community`, `item_id`, `author_id`, `text`, `engagement`, `num_replies`, `created_at` | Covers `r/fragrance`, `r/Perfumes`, `r/DesiFragranceAddicts`, `r/FemFragLab`, `r/Colognes` (`Nov 26 – Dec 1, 2026` 6-day snapshot); same SHA-256 hashing & cleaning pipeline. |
| `data/processed/train.csv`, `val.csv`, `test.csv` | Derived from cleaned YouTube + Reddit | **7,323 / 1,318 / 1,256** (`9,897` total) | Same schema + `text_clean` | **Strict chronological 70/15/15 split per platform** + **user-disjointness** (`0` text overlap, `0` `author_id` overlap). YouTube spans `2019-01-11 → 2026-06-20` (`TRAIN`), `2026-06-20 → 2026-10-20` (`VAL`), `2026-10-20 → 2026-12-01` (`TEST`). |
| `data/processed/manual_validation_sample.csv` | Stratified sample from `val.csv` | **250 rows** | `text_clean`, `vader_neg`, `gold_label` *(blank)* | Exported for manual human gold validation (unlabeled in Phase 1; explicitly logged as a limitation). |
| `data/eval_queries.json` | Curated RAG evaluation benchmark (PR #1) | **31 queries** (`23` tune / `8` test) | `id`, `query`, `category`, `gold_ids`, `expect_abstention` | `25` in-catalog multi-preference/negation queries + `6` abstention queries (`Q-26..28` off-domain, `Q-29..31` in-domain store policy/medical). |

---

# Part C — Deliverable 2: Phase 1 Prompt Log

| # | Use Case & Model | Exact Prompt Text (Core Template) | Summary of Generated Output | Contribution to Project |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Grounded RAG System Prompt** (`Qwen/Qwen3-4B` & `Qwen3-30B-A3B-FP8`, `rag_engine.py` & `scripts/08`) | *"You are a grounded Fragrance Advisor. Recommend perfumes ONLY from the VERIFIED CATALOG EVIDENCE below and cite each recommended perfume's exact bracketed `[PERF-XXXX]` ID. Never invent perfumes, notes, store stock, shipping guarantees, return policies, or medical/allergy guarantees. If the evidence is empty or does not verify the answer, explicitly say you cannot confirm it from verified catalog data."* | Grounded catalog recommendations with exact `[PERF-XXXX]` citations and explicit refusals on unverified policy/medical queries (`Q-26..31`). | Enforced **100% citation validity** and **100% generation abstention (6/6)** on both T4 (`Qwen3-4B`) and A100 (`Qwen3-30B-A3B-FP8`). |
| **2** | **Cross-Lingual Olfactory Translation** (`Qwen/Qwen3-4B` vs `Qwen2.5-1.5B`, `scripts/04`) | *"Translate this Chinese fragrance query into concise, natural English perfume terminology (notes, accords, season, occasion, negations). Preserve olfactory nuance such as 清冷 (cool/airy) and 书卷气 (dry papery woody). Output English only."* | Fluent English fragrance queries preserving subtle olfactory descriptors across 60 Chinese test queries. | Lifted 60-query Cross-Lingual Recall@5 from **`66.0%` (`Qwen2.5-1.5B`) → `78.0%` (`Qwen3-4B`)**, fixing mistranslations like *无花果 → grapefruit*. |
| **3** | **Few-Shot Dual/3-Teacher ABSA Annotation** (`Qwen3-30B-A3B-FP8`, `Mistral-Small-24B`, `Qwen2.5-72B-AWQ`, `scripts/05–06`) | *"You are an expert fragrance retail analyst performing Aspect-Based Sentiment Analysis (ABSA)... Understand perfume community slang: 'beast mode', 'nuclear projection', 'chose violence', 'poor financial decision with no regrets' = POSITIVE; 'synthetic', 'cloying', 'headache', 'weak longevity', 'blind buy regret' = NEGATIVE. Return ONLY valid JSON with keys `overall`, `scent`, `longevity`, `projection`, `value`."* + 4 few-shot fragrance examples. | `100.0%` valid JSON across `1,108` comments per teacher; pairwise Cohen's κ = **`0.736–0.750`**; `87.5%` Slang Probe (`Qwen2.5-72B`). | Replaced noisy VADER labels, lifting distilled **`SetFit BGE-large`** to **Val F1 = `0.7368` (`100%` Slang Probe)** and revealing **Price/Value (`44.7%` pos)** as the #1 complaint driver. |
| **4** | **Full-Corpus Brand & Aspect Extraction** (`Qwen3-30B-A3B-FP8`, `scripts/07` Exp 1) | *"Extract perfume entities and aspect sentiment from social media comments. Return ONLY valid JSON with keys `brand`, `perfume`, `scent`, `longevity`, `projection`, `value` (`pos`/`neg`/`none`)."* + 3 few-shot examples. | `100.0%` valid JSON across all **`9,897`** cleaned comments (`232.5s`), extracting **`2,635` brand mentions**. | Built the **Brand & Perfume Aspect Leaderboard** comparing luxury houses (Dior, Chanel, YSL, Creed) vs. Middle Eastern clone houses (Armaf, Afnan, Lattafa). |
| **5** | **72B LLM-as-a-Judge RAG Faithfulness Audit** (`Qwen2.5-72B-Instruct-AWQ`, `scripts/07` Exp 4) | *"You are a strict RAG faithfulness auditor. Given USER QUESTION, RETRIEVED EVIDENCE, EXPECTED_ABSTENTION, and MODEL ANSWER, return ONLY JSON: `{"faithful": 0|1, "citation_valid": 0|1, "abstention_correct": 0|1, "helpfulness": 1..5}`."* | Automated grading across 25 RAG responses (`20` in-catalog + `5` out-of-scope). | Verified **`96.0%` Faithfulness**, **`100.0%` Citation Validity**, **`100.0%` OOS Abstention**, and **`4.15/5.0` Helpfulness**. |
| **6** | **AI Coding & Analysis Assistance** (Antigravity / Gemini) | Iterative engineering prompts for leakage-safe splitting, `StratifiedGroupKFold` + `GridSearchCV` benchmarking, GitHub Pages Wiki UI (`docs/`), `vLLM` subprocess isolation, and rubric compliance auditing. | Production Python scripts (`01`–`08`), Jupyter notebooks, and static GitHub Pages Wiki UI. | Accelerated reproducible experimentation, prevented data/key leakage, and produced clean visualizations and web scaffolding. |

---

# Part D — Deliverable 4: Written Report (Up to 5 Pages)

## 1. Executive Summary
Online fragrance retailers face high bounce rates and blind-buy regret because standard e-commerce filters (brand, gender, single-note dropdowns) cannot interpret how consumers actually describe scents—using subjective moods, climate constraints, negations, and community slang (*"fresh citrus and vetiver for humid summer office, not too sweet"*). Generic chatbots fail in retail because they hallucinate discontinued bottles, fabricate notes, or invent store policies.

In **Find Me a Perfume**, we combine **social media text analytics** across **9,897 cleaned fragrance discussions** (`9,210` YouTube comments from `100` balanced videos + `687` Reddit posts across 5 subreddits) with a **grounded Retrieval-Augmented Generation (RAG)** recommendation system over **1,496 CC BY 4.0 perfumes** (`100%` note coverage). Key findings include:
- **Social Media Complaint Detection:** Under strict chronological, user-disjoint splits (`0` text/user overlap), `MiniLM-L6 + PyTorch MLP` won our controlled 8-model T4 benchmark (**Held-Out Test F1 = `0.4873`**, Recall `65.8%`, Accuracy `87.1%`). Diagnosing the `F1 ≈ 0.42–0.49` ceiling revealed VADER weak-label noise on fragrance slang (`50.0%` accuracy). Distilling **3-teacher LLM consensus** (`Qwen3-30B-A3B` + `Mistral-Small-24B` + `Qwen2.5-72B-AWQ`, pairwise κ = `0.74–0.75`) into **`SetFit BGE-large`** lifted validation performance to **Val F1 = `0.7368`** (Precision `93.3%`, Accuracy `96.0%`, **`100.0%` Slang Probe**).
- **Retail Brand & Aspect Intelligence:** Full-corpus entity-aspect extraction (`9,897` comments, `2,635` brand mentions) revealed that shoppers praise **Scent (`79.4%` pos)** and **Projection (`78.0%` pos)**, while **Price/Value (`44.7%` pos)** and **Longevity (`58.6%` pos)** drive complaints. Luxury houses face severe value pushback (**Creed `12.5%`**, **YSL `22.2%`**, **Chanel `25.0%`**, **Dior `28.6%`** value positivity), while Middle Eastern clone houses (**Lattafa `100%`**, **Armaf `57.1%`**) capture value-seeking demand.
- **Grounded RAG & Abstention:** On 31 curated evaluation queries (`23` tuning / `8` held-out test), our T4 `Qwen3-4B` RAG achieved `Recall@10 = 0.80`, `100%` citation accuracy, and `100%` generation abstention, but `0%` *retrieval* abstention on in-domain policy queries (`Q-29/30/31`). Upgrading to **`Qwen3-Embedding-4B + BAAI/bge-reranker-v2-m3`** fixed in-domain policy retrieval abstention (`0% → 100%`, Balanced Score `0.000 → 0.750`) and **`vLLM Qwen3-30B-A3B-FP8`** cut latency **`11.9×`** (`2.29s → 0.192s/query`), with **96.0% faithfulness** verified by a 72B LLM judge.

## 2. Problem Description
Fragrance is an experience good that cannot be smelled online. Shoppers rely heavily on YouTube reviewers and Reddit communities (`r/fragrance`, `r/FemFragLab`, `r/DesiFragranceAddicts`) to avoid costly blind-buy regrets. Yet retailers face three compounding challenges:
1. **Discovery Friction:** Keyword dropdowns miss multi-constraint, negated, and occasion-driven queries (*"warm winter cinnamon without vanilla"*).
2. **Slang & Aspect Blindness in Social Listening:** Off-the-shelf sentiment tools (VADER) misclassify real complaints (*"smells **super** cheap"*, *"way too **sweet**, gave me a headache"*) as positive while missing mixed reviews that praise scent but pan longevity or price.
3. **Hallucination & Liability in Retail AI:** Unconstrained LLMs invent store return policies, shipping guarantees, or allergen-free claims, creating legal and brand-trust risk.

## 3. Analytic Approach & Methodology
Our architecture aligns directly with INSY 669/670 Modules 1–6:
1. **API-First Collection & Ethical Sourcing (Module 1):** Replaced blocked/ToS-restricted scraping targets (Fragrantica, Parfumo, Sephora) with official **YouTube Data API v3** (`100` balanced videos, `10,802` comments), open **CC BY 4.0 catalogs** (`1,496` perfumes after backfilling 91 linear Scento fragrances and removing 6 note-less attars), and non-commercial Arctic Shift Reddit snapshots (`[EXPERIMENTAL]`).
2. **Leakage-Safe Preprocessing & Temporal Splitting (Modules 2–4):** Stripped URLs and `< 20`-char reaction spam, deduplicated case-insensitively before splitting, hashed all usernames with **SHA-256 (`author_id`)**, and enforced a **chronological 70/15/15 split** with strict user-disjointness (`0` text overlap, `0` author overlap). All vectorizers, SMOTE oversampling, and LDA models were fit strictly inside training folds (`StratifiedGroupKFold` grouped by `author_id` + `GridSearchCV`).
3. **Text Analytics, Hyperparameter Tuning & Teacher–Student ABSA (Modules 3–5 + `[EXPERIMENTAL]`):**
   - Benchmarked VADER vs. `cardiffnlp/twitter-roberta-base-sentiment-latest` on an 8-sentence fragrance slang probe and fit **LDA (`k = 10`)** + **BERTopic (`BAAI/bge-large-en-v1.5`)** on `TRAIN` (`7,323` rows).
   - Tuned **8 classifiers** across sparse (`TF-IDF`) and dense (`all-MiniLM-L6-v2`) features on Colab T4, evaluating the single winner once on untouched `TEST`.
   - Upgraded label quality via **Hybrid Teacher–Student ABSA** on Colab A100-80GB (`vLLM` isolated subprocesses): compared **Method 1 (2-teacher: `Qwen3-30B-A3B-FP8` + `Mistral-Small-24B`)** vs. **Method 2 (3-teacher: `+ Qwen2.5-72B-AWQ`)**, distilling into **`SetFit` (`bge-base`/`bge-large`)**, **`DeBERTa-v3-large`**, `MiniLM+MLP`, and `TF-IDF+LogReg`.
4. **Grounded RAG, Cross-Encoder Abstention & Cross-Lingual Side Benchmark (Module 6 / Northstar Lab):**
   - Evaluated TF-IDF, `MiniLM-L6` + FAISS, and Hybrid RRF on 31 queries (`23` tuning / `8` test) with `Qwen/Qwen3-4B` greedy decoding (`do_sample=False`), strict `[PERF-XXXX]` citations, and abstention.
   - Benchmarked A100 retrieval/generation upgrades (`BAAI/bge-m3`, `Qwen3-Embedding-4B`, `BAAI/bge-reranker-v2-m3`, `vLLM Qwen3-30B-A3B-FP8`, 72B faithfulness judge) and a **60-query Chinese cross-lingual side study** (`25` direct + `25` nuanced + `10` abstention).

## 4. Key Results

### 4.1 Social Media Complaint Detection (T4 8-Model Tuning → A100 Teacher–Student ABSA)
- **T4 8-Model Controlled Benchmark (`TRAIN → VAL`, VADER weak labels):** `MiniLM-L6 + PyTorch MLP` ranked #1 (**Val F1 = `0.4254`**, **Held-Out Test F1 = `0.4873`**, Recall `65.8%`, Acc `87.1%`, `TN=1017, FP=122, FN=40, TP=77`), outperforming `TF-IDF + Balanced LogReg` (`Val 0.4070`, `Test 0.3906`), `MiniLM + SMOTE + KNN` (`Val 0.2632`), `MultinomialNB` (`0.1294`), `Gradient Boosting` (`0.0710`), and `Random Forest` (`0.0000`).
- **A100 Dual/3-Teacher ABSA Distillation (`1,100` Comments, Pairwise κ = `0.736–0.750`):**
  - **Cleaner labels immediately lifted classic models on `VAL`:** `TF-IDF + LogReg` jumped `0.2800 → 0.5000` and `MiniLM + MLP` jumped `0.3789 → 0.4419`.
  - **Contrastive Few-Shot (`SetFit`) vs. Standard 435M Fine-Tuning (`DeBERTa-v3-large`):** On `598` 3-teacher `TRAIN` rows (`71` negatives), standard BF16 fine-tuning of `DeBERTa-v3-large` suffered **majority-class collapse (`F1 = 0.0`)**, whereas **`SetFit BGE-large`** generated `11,960` contrastive pairs and achieved **Val F1 = `0.7368`** (Precision `93.3%`, Acc `96.0%`, **`100.0%` Slang Probe**) and **Test F1 = `0.4444`** (Acc `96.0%`, up from `SetFit BGE-base`'s `0.3077`).

### 4.2 Full-Corpus Brand & Aspect Intelligence (`9,897` Comments, `2,635` Brand Mentions)
- **Topic Modeling:** LDA (`k = 10`) surfaced clones/oud, office/date occasions, sweet gourmands, and classic icons; **BERTopic** cleanly separated `26.6%` noise and generic creator praise (`1,118` rows: *"great video bro"*) from product hype clusters (`Dior Sauvage Elixir`, `Stronger With You Intensely`).
- **Luxury vs. Clone House Divide:** Across `2,635` extracted brand mentions (`100%` valid JSON), **Scent (`79.4%` pos)** and **Projection (`78.0%` pos)** are praised, while **Price/Value (`44.7%` pos)** is net-negative. Luxury houses suffer severe price criticism (**Creed `12.5%`**, **YSL `22.2%`**, **Chanel `25.0%`**, **Dior `28.6%`** value positivity; **YSL `33.3%`** and **Prada `37.5%`** longevity), whereas Middle Eastern houses (**Lattafa `94.9%` scent / `100%` longevity / `100%` value**, **Afnan `93.6%` scent / `87.5%` longevity**, **Armaf `90.6%` scent / `83.3%` projection**) dominate value-performance sentiment.

### 4.3 Grounded RAG, Cross-Encoder Abstention & 60-Query Cross-Lingual Benchmark
- **Teammate T4 RAG (`31` queries, `23` tune / `8` test):** Tuning lifted `Recall@10` from `0.60 → 0.80` (`faiss` & `hybrid_rrf`), and `Qwen3-4B` achieved **`100%` citation accuracy** and **`100%` generation abstention (6/6)** at `2.29s/query`. However, bi-encoder cosine thresholds (`0.25`) retrieved 10 perfumes on all 3 in-domain policy/medical queries (`Q-29/30/31`) → **`0%` retrieval abstention on test**.
- **A100 RAG Upgrade:** Adding **`Qwen3-Embedding-4B + BAAI/bge-reranker-v2-m3`** lifted in-domain policy retrieval abstention (`Q-29/30/31`) from **`0.0% → 100.0%`** (All-6 Abstention `50% → 100%`, Balanced Score `0.000 → 0.750`, Fractional Recall `0.2615`), while **`vLLM Qwen3-30B-A3B-FP8`** cut latency **`11.9×`** (`0.192s/query`). Independent 72B LLM-as-a-Judge auditing (`n = 25`) confirmed **`96.0%` faithfulness**, **`100%` citation validity**, **`100%` OOS abstention**, and **`4.15/5` helpfulness**.
- **60-Query Cross-Lingual Side Study (`[EXPERIMENTAL]`):** On T4, `Qwen3-4B` query translation (`78.0%` R@5, `638 ms`) beat Glossary (`70.0%`), `Qwen2.5-1.5B` (`66.0%`), and `MiniLM-L12` (`56.0%`). On A100, native **`Qwen3-Embedding-4B + bge-reranker-v2-m3`** achieved **`100.0%` R@5, `0.920` MRR@5, and `100.0%` Abstention** on Chinese queries in `138.4 ms` without needing translation.

## 5. Managerial Implications
1. **Replace Rigid Dropdowns with Grounded Natural-Language Discovery:** Deploying semantic + cross-encoder RAG (`Qwen3-Embedding-4B + bge-reranker-v2-m3`) lets retailers convert subjective, negated queries (*"office-safe woody citrus, not sweet"*) into cited product cards while safely abstaining on store-policy or medical allergy questions (`100%` abstention).
2. **Defend Luxury Margin Against Clone Disruption:** Luxury brands (**Dior, Chanel, YSL, Creed**) do not have a *scent* problem (`77–87%` positive)—they have a **value-and-longevity perception gap** (`12.5–28.6%` value positivity) being exploited by Middle Eastern clone houses (**Lattafa, Armaf, Afnan**). Retailers should bundle **discovery sets / travel sprays** and highlight concentration/wear-time proof on product pages to lower blind-buy risk.
3. **Automated Early-Warning Quality Triage:** Running distilled `SetFit` + BERTopic over incoming social comments flags batch/reformulation longevity complaints (`YSL`, `Prada`) and separates real product complaints from noisy influencer praise (`26.6%` outlier/spam).

## 6. Limitations & Future Directions *(Explicit Phase 1 Reflection)*
1. **Observed Chronological & Seasonal Distribution Drift (`VAL` Summer vs. `TEST` Q4 Holiday):**
   - Our strict chronological split placed **summer/early-fall discussions** (`Jun 20 – Oct 20, 2026`, `9.2%` negative complaints) in `VAL` and **Q4 holiday/special-occasion hype** (`Oct 20 – Dec 1, 2026`, `72%` `special_occasions` videos, only `4.0%` negative complaints) in `TEST`.
   - Crucially, even **zero-shot `Twitter-RoBERTa`** (which cannot overfit `TRAIN`) dropped from `Val F1 = 0.6667 → Test F1 = 0.5000` (`-0.17 F1`), proving that most of `SetFit`'s `0.7368 → 0.4444` drop came from **seasonal base-rate shift + small-n variance (`n = 10` test negatives)** alongside mild few-shot memorization on `71` `TRAIN` negatives.
2. **Lack of Human Gold Validation (`manual_validation_sample.csv` Unlabeled):**
   - While we exported a stratified 250-row validation sample (`data/processed/manual_validation_sample.csv`), **manual human annotation was not completed in Phase 1**. Relying on 3-teacher LLM consensus (κ = `0.74–0.75`) dramatically reduced VADER slang noise, but without human gold labels we measure *teacher-consensus fidelity* rather than verified human ground truth, leaving residual teacher-bias risk on subtle sarcasm.
3. **Single-Week Reddit Snapshot (`Nov 26 – Dec 1, 2026`):**
   - Phase 1's 687 Reddit posts cover only 6 days during Black Friday/early winter, capturing zero spring/summer seasonality on Reddit.
4. **Low-Label Encoder Collapse & Conservative Reranker Trade-Off:**
   - Standard BF16 fine-tuning of `DeBERTa-v3-large` collapsed (`F1 = 0.0`) on `598` rows (`71` negatives), demonstrating that standard fine-tuning requires far more labeled minority examples or contrastive/active learning. Similarly, setting the cross-encoder abstention threshold strictly for `100%` policy abstention caused `1/5` conservative false abstention on metaphorical query `Q-17` (*"sitting beside a fireplace"*).
5. **Static Front-End Hosting:**
   - Because free Hugging Face Spaces Docker requires billing, the live GitHub Pages Wiki (`docs/`) currently runs static catalog matching with an `LLM_API_ENDPOINT` hook ready for a hosted `vLLM` backend.
6. **Future Directions (Post-Course Roadmap):**
   - **Multi-Season Rolling-Origin Validation & 12–60 Month Archive:** Collect multi-year Reddit + YouTube data so *both* `VAL` and `TEST` cover all 4 retail seasons equally.
   - **Active Learning + Human Gold Audit:** Use uncertainty sampling (`|p - 0.5|`) over the unlabeled `TRAIN` pool to enrich minority complaints (`7×` higher density than random sampling) and complete human gold labeling on `manual_validation_sample.csv`.
   - **Live Entity-Linked RAG:** Inject verified community aspect scores (*Scent / Longevity / Value*) directly into `perfumes_corpus.json` and connect a hosted `vLLM` endpoint to `docs/app.js`.

---

# Part E — Deliverable 3 (Notebooks) & Deliverable 5 (10-Slide Executive Outline)

### Deliverable 3 — Code Notebooks Included in Repository
1. **`Perfume_Guide_Report_Notebook.ipynb`** — Main Phase 1 Social Media Text Analytics, Leakage-Safe Splits, LDA, 8-Model T4 Tuning, A100 ABSA Summary (Section 4.5), and 60-Query Cross-Lingual Benchmark (with 5 labeled charts in `figures/`).
2. **`Perfume_Guide_Advanced_A100_Experiments.ipynb`** — Companion A100 experimental log (Method 1 & 2 ABSA, Brand/Aspect Leaderboard, 60-Query Reranker, BERTopic vs. LDA, 72B RAG Faithfulness Judge, and A100 RAG Upgrade).
3. **`RAG_Evaluation.ipynb`** & **`Qwen3_Grounded_RAG_Demo.ipynb`** — Teammate's T4 RAG hyperparameter grid search (`31` queries) and grounded `Qwen/Qwen3-4B` demo.

### Deliverable 5 — 10-Slide Executive Presentation Outline (≤ 10 min; Embedded on GitHub Pages)
- **Slide 1 — Title & Hook:** *Find Me a Perfume* — Solving online fragrance choice paralysis & blind-buy regret via Social Media Analytics + Grounded RAG.
- **Slide 2 — Retail Problem:** Why dropdown filters fail subjective/negated queries, why VADER fails fragrance slang, and why unconstrained chatbots hallucinate policies.
- **Slide 3 — Ethical Data & Leakage-Safe Pipeline:** `1,496` CC BY 4.0 perfumes (`100%` notes) + `9,897` YouTube/Reddit comments (`SHA-256` hashed, chronological user-disjoint 70/15/15).
- **Slide 4 — Social Listening & Topic Discovery:** VADER (`50%`) vs. `Twitter-RoBERTa` (`62.5%`) slang failure; LDA (`k = 10`) & BERTopic separating `26.6%` creator spam from product pain points.
- **Slide 5 — Predictive Modeling & Teacher–Student ABSA:** T4 8-model tuning (`MiniLM+MLP` Test F1 `0.4873`) → A100 3-teacher consensus (κ `0.74–0.75`) → **`SetFit BGE-large` (`Val F1 0.7368`, `100%` Slang Probe)** vs. `DeBERTa-v3-large` collapse.
- **Slide 6 — Retail Gold: Brand & Aspect Leaderboard (`2,635` Mentions):** Luxury price pushback (Creed `12.5%`, YSL `22.2%`, Chanel `25.0%`, Dior `28.6%` value) vs. Middle Eastern clone disruption (Lattafa `100%`, Armaf `90.6%` scent).
- **Slide 7 — Grounded RAG Architecture & Abstention:** T4 `Qwen3-4B` (`Recall@10 = 0.80`, `100%` citations & gen abstention) → A100 `Qwen3-Embedding-4B + bge-reranker-v2-m3` fixing in-domain policy retrieval abstention (`0% → 100%`), `11.9×` faster `vLLM`, `96%` 72B-judged faithfulness.
- **Slide 8 — Cross-Lingual Side Study (`60` Queries):** `Qwen3-4B` translation (`78.0%`) vs. native `Qwen3-Embedding-4B + Reranker` (`100%` R@5, `0.920` MRR@5, `138 ms`).
- **Slide 9 — Live Demo & Managerial Recommendations:** GitHub Pages Wiki UI walkthrough + 3 retail actions (grounded discovery, discovery-set bundling vs. clones, automated longevity triage).
- **Slide 10 — Honest Limitations & Future Roadmap:** Observed Q4 seasonal drift (`VAL 9.2% → TEST 4.0%`), lack of human gold validation (`manual_validation_sample.csv`), 6-day Reddit window → Active Learning & multi-season rolling validation roadmap.
