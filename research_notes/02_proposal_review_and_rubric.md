# Proposal Review, Rubric Gap Analysis & Local LLM Upgrade Options

**Course:** McGill MMA — INSY 669 / 670 (*Group Project: Social Media Management for Retail*)  
**Scope:** English-only main report & demo; side cross-lingual benchmark (`[EXPERIMENTAL]`); local LLM upgrade path beyond `Qwen/Qwen2.5-0.5B-Instruct`.

---

## 1. Revised 1-Page Proposal (Aligned to Grading Guide)

### Title
**Find Me a Perfume: Social Media Text Analytics & Grounded RAG for Fragrance Retail**

### 1. Real-World Retail Problem & Why a Solution Does Not Readily Exist
Online fragrance retailers suffer from high bounce rates, choice paralysis, and low conversion rates because standard e-commerce filters (brand, gender, single-note dropdowns) cannot capture how shoppers actually describe scents—using subjective moods, climate constraints, and negations (e.g., *"something fresh and woody for humid summer heat, not too sweet"* or *"similar to Bleu de Chanel but warmer for winter evenings"*). Generic chatbots fail in retail because they hallucinate discontinued bottles, invent notes, or fabricate store policies. Solving this requires combining **real consumer language from social fragrance communities** with a **grounded, retrieval-augmented recommendation system** that cites verified catalog evidence.

### 2. Planned Social Media & Text Analytics Approach
We will combine two complementary INSY 669/670 workflows:
1. **Social Media Text Analytics (Notebook — Modules 3–5):**
   - Extract consumer discussions from fragrance social communities to analyze real-world scent descriptors, recurring pain points (e.g., longevity, synthetic smell, climate suitability, value), and brand perception.
   - Apply **sentiment analysis** (VADER baseline + supervised TF-IDF/embedding classifiers tuned via `StratifiedKFold` + `GridSearchCV`) and **LDA topic modeling** to surface actionable retail insights with labeled visualizations.
2. **Grounded RAG Recommendation Tool (Flask Web App — Module 6 / Northstar Lab):**
   - Build an interactive front-end + back-end demo comparing **lexical retrieval (TF-IDF + cosine)**, **semantic retrieval (`all-MiniLM-L6-v2` + FAISS `IndexFlatIP`)**, and **experimental hybrid retrieval (Reciprocal Rank Fusion)** over structured fragrance descriptions and derived community signals.
   - Generate grounded, `[ID]`-cited explanations using a **local pretrained LLM** (baseline `Qwen/Qwen2.5-0.5B-Instruct`, benchmarked against a stronger local model) with strict abstention on unverified queries and Mode E conversation memory.
   - Evaluate retrieval (`Recall@k` and abstention accuracy) **separately** from generation, with systematic hyperparameter tuning (`top_k`, `min_score`, TF-IDF `ngram_range`/`max_features`).
3. **Side Experiment (`[EXPERIMENTAL]`):**
   - Benchmark **query translation (glossary/MT + English MiniLM)** vs. **native multilingual embeddings** (`paraphrase-multilingual-MiniLM-L12-v2`) on Chinese fragrance queries to test whether direct translation distorts subjective olfactory meaning. *(Main report remains English-only.)*

### 3. Data Sources (Feasible & Legally Accessible)
Replacing unfeasible/blocked sources from the earlier draft (FragDB is a placeholder; Fragrantica/Parfumo/Sephora block scraping via Cloudflare/WAF and `ai-train=no` ToS):
- **Structured Fragrance Catalog (Clean Open Licenses):**
  - **Scento Perfume Dataset** (`github.com/Scento-com/perfume-dataset`, CC BY 4.0): 1,479 perfumes, 160 houses, 420 materials, note pyramids, seasons, and original descriptions.
  - **Khuloud Fragrance Data** (`github.com/infokhuloud-dotcom/khuloud-fragrance-data`, CC BY 4.0): 17 perfumes + 6 attars with structured INR pricing and notes.
  - **Wikidata** (`Q131746`, CC0): Supplemental brand/release metadata and multilingual labels.
- **Social Media Community Data:**
  - **Reddit (`r/fragrance` / `r/DesiFragranceAddicts`):** Consumer discussions, scent-of-the-day threads, and review themes accessed via the **official Reddit OAuth API** (or derived, non-verbatim community signals for the demo, honoring Reddit's no-AI-training and deletion rules).

---

## 2. Gap Analysis Against the Grading Rubric

| Grading Criterion | Weight | Current Status (`perfume-guide/`) | Gaps to Close |
|---|---|---|---|
| **Proposal** | **10%** | Strong retail problem & business motivation. | Draft still cites dead/blocked sources (**FragDB**, **Fragrantica/Parfumo/Sephora scraping**). Must update to feasible sources above and highlight the **social media** angle. |
| **Novelty of questions asked & answers provided** | **30%** | Standard RAG comparison (keyword vs. semantic vs. hybrid). | Sharpen into 3 concrete questions: (1) lexical vs. semantic retrieval on subjective/negated queries, (2) social media pain-point & sentiment drivers in fragrance retail, (3) *(side benchmark)* translation vs. multilingual embeddings on olfactory nuance. |
| **Thoroughness, reasoning & appropriateness of course tools** | **30%** | Strong alignment with **Northstar RAG Lab** & **INSY 670 Flask/Docker** reference. | Missing the rubric's explicit **social media text analytics** (VADER/supervised sentiment, LDA topic modeling, labeled plots). Also fix the overclaimed `[COURSE-STANDARD: ASS4 Cell 10]` comment on custom negation-preserving TF-IDF in `rag_engine.py`. |
| **Tool quality, experimentation & hyperparameter tuning** | **30%** | Working Flask + vanilla JS 3-tab app with `/health`, `/api/recommend`, `/api/eval`, `/api/catalog`. | **Zero hyperparameter tuning** right now (`min_score`, `top_k`, `ngram_range`, RRF `k=60` are all hard-coded). Add systematic sweeps on a validation set (`Recall@k` + abstention) and `GridSearchCV` for the sentiment classifier. Fix the empty-retrieval abstention short-circuit bug in `rag_engine.py:1314-1321`. |

### 5 Required Deliverables — Checklist
- [ ] **1. Data File(s) + Data Description:** Populate `perfume-guide/data/` (currently missing → app runs on 6 mock docs) and document variables, sources, sample size, and cleaning steps.
- [ ] **2. Prompt Log:** Log `SYSTEM_PROMPT` and all AI/LLM prompts used for analysis or coding (prompt text, output summary, contribution).
- [ ] **3. Code Notebook (`.ipynb`):** Create a structured notebook (import → preprocessing → sentiment/LDA + RAG tuning → labeled visualizations → interpretation) alongside the Flask app.
- [ ] **4. Written Report (Up to 5 pages, English-only):** Executive Summary, Problem Description, Analytic Approach, Key Results, Managerial Implications, Limitations & Future Directions.
- [ ] **5. Presentation Slides (8–10 slides, max 10 min):** Executive summary + live demo.

---

## 3. Upgrading Beyond `Qwen/Qwen2.5-0.5B-Instruct`

`Qwen/Qwen2.5-0.5B-Instruct` is the course baseline because it runs on free CPU/Colab, but at 0.5B parameters it can struggle with strict `[PERF-XXXX]` citation formatting, nuanced comparisons, and abstention.

> **Course framing:** Keep `Qwen2.5-0.5B-Instruct` as your **course baseline** and treat a larger local model as an **`[EXPERIMENTAL]` ablation** — hold the retriever, prompt, and greedy decoding (`do_sample=False`) fixed, and compare citation compliance, grounding, and latency side-by-side.

### Recommended Local Drop-In Upgrades (Hugging Face `AutoModelForCausalLM`)

All of these work with the exact same `AutoTokenizer` + `apply_chat_template` + `AutoModelForCausalLM` pipeline in `rag_engine.py` (no API keys):

| Model | Size (FP16 / BF16) | Best Hardware | Pros / Cons for Your Demo |
|---|---|---|---|
| **`Qwen/Qwen2.5-0.5B-Instruct`** *(current)* | ~1.0 GB | CPU / MPS / CUDA | Course baseline; fast, but weakest instruction & citation compliance. |
| **`Qwen/Qwen2.5-1.5B-Instruct`** *(recommended first step)* | ~3.1 GB | Mac MPS or CPU | **Best drop-in upgrade.** Noticeably stronger grounding and `[PERF-XXXX]` citation accuracy while still fast locally. |
| **`Qwen/Qwen2.5-3B-Instruct`** *(sweet spot on Apple Silicon)* | ~6.2 GB | Mac MPS (16 GB+ RAM) or T4 GPU | Much better nuanced reasoning (e.g., comparing notes/negations) and cleaner abstention. Too slow on CPU-only `float32`. |
| **`Qwen/Qwen2.5-7B-Instruct`** | ~14.5 GB (or ~4.5 GB 4-bit) | 24 GB+ Mac MPS / GPU / quantized (`ollama` or `llama.cpp`) | Strongest local quality, but **do not** run unquantized `float32` on CPU (~28 GB RAM). Best served via 4-bit quantization if needed. |
| **`meta-llama/Llama-3.2-3B-Instruct`** | ~6.4 GB | Mac MPS / GPU | Strong English prose, but **gated** on Hugging Face (requires HF account + license acceptance + `HF_TOKEN`). |

### One Code Change Needed in `rag_engine.py` Before Upgrading
Right now, `rag_engine.py` (line 56) only checks for NVIDIA CUDA:
```python
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```
On an Apple Silicon Mac, that forces `float32` on **CPU** (doubling RAM usage and making `1.5B`–`3B` models slow). Updating device detection to support Apple Silicon **MPS** with `float16`/`bfloat16`:
```python
if torch.cuda.is_available():
    DEVICE = "cuda"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
```
and using `torch.float16` on `cuda`/`mps` (and `torch.float32` on `cpu`) will make `Qwen2.5-1.5B-Instruct` or `Qwen2.5-3B-Instruct` fast and practical for a live demo.

---

## 4. Additional Social Media Data Sources (Feasibility Comparison)

### Best / Most Feasible Sources

| Source | What You Get | Access / Cost | Fit for Your Rubric |
|---|---|---|---|
| **Extra Subreddits** (`r/fragrance`, `r/Perfumes`, `r/FemFragLab`, `r/Colognes`, `r/Indiemakeupandmore`) | Rich long-form reviews, "find me a perfume" requests, dupe/clone comparisons, climate & longevity debates. | **Official Reddit OAuth API** (free, 100 QPM, needs app approval) or Arctic Shift (`[EXPERIMENTAL]`, derived signals only). | **High** — same pipeline as `r/DesiFragranceAddicts`, instantly broadens your dataset across demographics & niches. |
| **YouTube Comments** (e.g., fragrance review channels) | Thousands of consumer comments (blind-buy regret, longevity complaints, dupe requests) + **engagement metrics** (likes, replies, views). | **Official YouTube Data API v3** (`commentThreads.list`) — **free** (10,000 quota units/day), clean JSON via `requests`. | **Very High** — officially listed in the grading guide, clean API-first workflow (Module 1), and enables **influencer/engagement analysis** + sentiment/LDA. |
| **Bluesky** (`#perfume`, `#fragrance`) | Short-form consumer posts, SOTD, brand mentions. | **Public AT Protocol API** (`public.api.bsky.app`) — **free, no API key required** for public search. | **Medium** — clean, zero-friction API, though the fragrance community is much smaller than Reddit/YouTube. |

### Hard / Paywalled / Blocked (Avoid for a Student Demo)
- **X (Twitter):** Free API tier is write-only (no search/read); Basic read access is \$200/month, and scraping violates ToS. **Skip.**
- **TikTok (`#PerfumeTok`) & Instagram:** Massive fragrance communities, but no open consumer read API (TikTok Research API requires formal institutional approval; Instagram Graph API only reads your own business account). **Skip.**
- **Perfume Forums (Basenotes, Fragrantica forums, Parfumo):** No public APIs, Cloudflare/WAF `403` blocks, and explicit no-copy / `ai-train=no` terms. **Skip.**

### Recommended Social Media + Catalog Stack
1. **YouTube Data API v3** (comments + engagement metrics on top fragrance review videos) for **Social Media Sentiment & LDA Topic Analysis**.
2. **Reddit** (`r/fragrance` + `r/Perfumes` + `r/DesiFragranceAddicts`) for real natural-language "find me a perfume" queries and derived community signals.
3. **Scento + Khuloud** (CC BY 4.0) as the clean, grounded product catalog for the **Flask RAG demo**.

---

## 5. Labeling Strategy (Course-Aligned to INSY 669/670)

Because the project has two components (a **Social Media Text Analytics notebook** and a **Grounded RAG tool**), use two distinct, course-standard labeling workflows:

### A. Social Media Classification Labels (Notebook — `Case 4 Assignment.docx` Part B)
Use **Hybrid Weak Supervision + Manual Gold Validation** (directly taught in Case 4 & Module 3):
1. **Topic Discovery (LDA):** Fit LDA (`k ∈ {10, 15, 20}`) on YouTube comments / Reddit posts to identify a high-value retail category (e.g., *Longevity / Performance Complaints*, *Value / Dupe Seeking*, or *Negative Sentiment*).
2. **Weak Labeling Rules:**
   - *For a retail category:* Build a 10–30 term seed vocabulary from LDA top words + domain intuition to generate initial weak binary labels (`1 = category present`, `0 = not present`).
   - *For sentiment:* Use **VADER** (`SentimentIntensityAnalyzer`) as an unsupervised baseline (`compound <= -0.05` negative, `>= 0.05` positive, else neutral).
3. **Manual Validation (Gold Subset):** Manually review and correct a stratified sample of **200–300 comments** (e.g., 50% of positive weak labels + sampled negatives) so your final test metrics are measured against **human-verified ground truth**, not noisy weak rules.
4. **Leakage & Imbalance Guardrails (Modules 3–4):**
   - Deduplicate comments **before** `train_test_split(..., test_size=0.20, stratify=y, random_state=42)`.
   - Fit `TfidfVectorizer` inside a `Pipeline` on training folds only.
   - If the target class is imbalanced, apply `SMOTE` or `class_weight="balanced"` on **training data only** — never on the test set.
   - Tune hyperparameters via 5-fold `StratifiedKFold` + `GridSearchCV`; touch the held-out test set **once** at the end and report **5 FP + 5 FN** error analysis.

### B. RAG Retrieval Evaluation Labels (`data/eval_queries.json` — Northstar Lab Cell 11)
1. Curate **20–30 realistic English queries** inspired by real Reddit/YouTube shopper questions:
   - **~20–24 answerable queries** spanning direct notes, subjective moods, negations (`"not sweet"`), climate (`"humid summer"`), and comparisons (`"similar to X but warmer"`).
   - **~5–6 unanswerable / out-of-scope queries** (store return policies, shipping times, medical/allergy guarantees, non-perfume items) with `expect_abstention: true` and `gold_ids: []`.
2. Manually verify the **`gold_ids`** (e.g., `["PERF-0012", "PERF-0045"]`) from your Scento + Khuloud catalog for each answerable query.
3. Split into a **tuning set** (to sweep `min_score`, `top_k`, and TF-IDF settings) and a **held-out test set** (reported once in the final report for `Recall@k` and abstention accuracy).
