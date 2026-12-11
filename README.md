<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="perfumepedia: social media text analytics and grounded RAG fragrance encyclopedia">
</p>

<h3 align="center">Ask in plain language, get grounded fragrance recommendations</h3>

<p align="center">
  57,700 community fragrance discussions distilled into aspect sentiment, paired with a cited 1,496-perfume RAG engine.<br>
  <a href="https://rl-ma.github.io/perfumepedia/"><strong>Live Static Wiki Demo</strong></a> · McGill MMA (INSY 669 / 670)
</p>

<br>

<p align="center">
  <img src="./assets/readme/section-what.svg" width="100%" alt="01 What it does: 57k community reviews distilled into a cited fragrance encyclopedia">
</p>

- **Grounded recommendations, zero hallucinations.** Retrieves from `1,496` normalized fragrances (`100%` note coverage) with **`100%` citation validity**, **`96.0%` faithfulness**, and **`100%` out-of-scope abstention** on policy/medical queries.
- **Understands fragrance slang.** Three-teacher LLM distillation into `SetFit BGE-large` hits **`0.7939` locked 2026 test F1** (`95.67%` accuracy, `100%` slang probe) — beating `Twitter-RoBERTa` by `+0.154` F1.
- **Separates hype from value.** Full-corpus aspect analytics (`9,897` comments, `2,635` brand mentions) reveals luxury houses facing sharp value pushback (`12–29%` value sentiment) while Middle Eastern houses (`Lattafa`, `Armaf`, `Afnan`) win on longevity and price.
- **Works natively across languages.** `Qwen3-Embedding-4B` + `BAAI/bge-reranker-v2-m3` reaches **`100%` R@5** and **`0.920` MRR@5** on native Chinese queries in `138.4 ms` — no translation step needed.

<br>

<p align="center">
  <img src="./assets/readme/section-how.svg" width="100%" alt="02 How it works: teacher-student sentiment distillation meets hybrid RAG reranking">
</p>

1. **Collect multi-year community data.** Gather `35,000` YouTube comments (`397` videos) and `25,603` 5-year Reddit posts (`60` months) alongside `1,496` CC BY 4.0 fragrances (`1,479` Scento + `17` Khuloud).
2. **Enforce leakage-free splits.** Hash `author_id` (`SHA-256`) and split chronologically + user-disjoint across all four seasons (`20,606` train thru 2024 / `12,461` val 2025 / `24,633` locked test 2026).
3. **Distill 3 frontier teachers.** Consensus labels from `Qwen3-30B-A3B-FP8`, `Mistral-Small-24B`, and `Qwen2.5-72B-AWQ` (pairwise $\kappa = 0.736\text{–}0.750$) train a compact `SetFit BGE-large` student with active-learning uncertainty sampling (`75.4%` minority density).
4. **Retrieve and rerank.** Hybrid BM25/FAISS retrieval upgraded with `Qwen3-Embedding-4B` + `BAAI/bge-reranker-v2-m3` lifts in-domain policy abstention from `0% → 100%` (`Balanced Score 0.750`).
5. **Generate fast, cited answers.** `vLLM Qwen3-30B-A3B-FP8` cuts generation latency **11.9×** (`2.29s → 0.192s`), audited by a 72B LLM-as-a-Judge (`4.15/5` helpfulness).

<br>

<p align="center">
  <img src="./assets/readme/section-start.svg" width="100%" alt="03 Get started: browse the live wiki, or launch the local RAG server">
</p>

### Option 1 · Browse the live wiki

Open [**rl-ma.github.io/perfumepedia**](https://rl-ma.github.io/perfumepedia/) — no install or API keys needed.

### Option 2 · Run the local RAG app

All raw and processed datasets are included locally under `data/`.

```bash
git clone https://github.com/rl-ma/perfumepedia.git
cd perfumepedia
pip install -r requirements.txt

# Launch Flask RAG demo (skip eager LLM download if testing retrieval only)
PERFUME_SKIP_BG_LLM=1 python app.py
```

Open <http://127.0.0.1:5050> in your browser.

<details>
<summary><strong>Benchmarks &amp; experiments</strong></summary>
<br>

| Track | Winning Configuration | Headline Result |
|---|---|---|
| **Phase 1 T4 Social Benchmark** | `MiniLM-L6` + PyTorch MLP | Held-Out Test F1 `0.4873` (`7,323 / 1,318 / 1,256` user-disjoint) |
| **Phase 2 5-Year Active Learning** | 3-Teacher → `SetFit BGE-large` | Locked `test_2026` F1 **`0.7939`** (`82.5%` Recall · `95.7%` Acc · Summer `0.929`) |
| **60-Query Cross-Lingual Retrieval** | `Qwen3-Embedding-4B` + `bge-reranker-v2-m3` | **`100.0%` R@5** · **`0.920` MRR@5** · `138.4 ms` (no translation) |
| **72B LLM-as-a-Judge RAG Audit** | `BAAI/bge-m3` + `Qwen3-4B` | **`96.0%` Faithfulness** · **`100%` Citation** · **`100%` Abstention** |
| **A100 RAG Upgrade (31 queries)** | `Qwen3-Embedding-4B` + `vLLM Qwen3-30B` | Policy abstention `0% → 100%` · Latency `2.29s → 0.192s` (**11.9×**) |

</details>

<details>
<summary><strong>Files</strong></summary>
<br>

```text
app.py, rag_engine.py                      Flask RAG backend & retrieval engine
docs/                                      GitHub Pages static wiki (index.html, app.js, corpus)
data/perfumes_corpus.json                  1,496 normalized CC BY 4.0 fragrances (100% notes)
Perfume_Guide_Report_Notebook.ipynb        Phase 1 text analytics, tuning & cross-lingual notebook
Perfume_Guide_Advanced_A100_Experiments.ipynb   A100 distillation, BERTopic, RAG judge & Phase 2 log
scripts/01..04_*.py                        T4 benchmarks, RoBERTa slang probe & translation tests
scripts/05..08_*.py                        A100 teacher-student ABSA, reranker & vLLM RAG upgrades
scripts/09..12_*.py                        5-year Reddit/YouTube collectors & Active Learning splits
Phase1_Submission_Package.md               Consolidated Phase 1 written report & slide outline
research_notes/08_phase2_roadmap.md        Remaining production backlog
```

</details>

<br>

<p align="center">
  INSY 669 / 670 · McGill Desautels MMA · Built with Python, PyTorch, SetFit &amp; vLLM
</p>
