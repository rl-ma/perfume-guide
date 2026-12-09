# PerfumePedia — Moonshot Ideas: Visual Intelligence & Network Analysis

*Brainstorming backlog for **Phase 3 / Capstone / Portfolio Extensions** combining **Computer Vision / Multimodal AI** (brand imagery, bottles, marketing campaigns, Instagram) with **Social & Creator Network Analysis** (Reddit communities, YouTube audiences, hype propagation).*  
*Created: 2026-12-03*

---

## Pillar 1 — Visual & Brand Image Intelligence (Bottles, Campaigns, Instagram)

Fragrance is one of the most visually driven consumer categories — shoppers can't smell a perfume online, so **bottle design, campaign photography, and Instagram aesthetics** carry massive brand positioning signal.

### 1. Visual-to-Olfactory Alignment Map (*"Does the Bottle Match the Scent?"*)
- **Idea:** Embed official bottle photos + marketing campaign stills using a multimodal vision encoder (`SigLIP-SO400M` or `CLIP-ViT-L/14`) and project them alongside our `bge-m3` scent-note embeddings.
- **What it reveals:**
  - **Visual archetypes by scent family:** Dark/obsidian/amber glass → oud & leather; frosted pastel/minimalist glass → clean musk & tea; ornate gold/baroque flacons → Middle Eastern sweet amber/vanilla clones.
  - **Brand outliers & positioning whitespace:** Spot perfumes whose visual packaging clashes with their actual scent profile (or where a luxury house and a \$35 clone house occupy the *exact same* visual embedding cluster!).
- **Data needed:** Official bottle thumbnails (from Scento / brand press kits) + 3–5 campaign/Instagram images per top 100 perfumes.

### 2. Instagram & Campaign Creative Audit vs. Real Buyer Sentiment (*"Ad Promise vs. Reality Gap"*)
- **Idea:** Run a Vision-Language Model (`Qwen2.5-VL-7B` or `Gemini`) over brand Instagram posts and campaign ads to extract structured visual tags: *setting* (beach, nightclub, minimalist studio, Parisian street), *color palette*, *lighting/mood* (warm/sensual vs. crisp/clinical), *demographic framing*, and *luxury cues*.
- **Cross-tab with Phase 2 Review Cards:**
  - Compare **what the brand markets** (e.g., *"crisp Mediterranean summer getaway"* in Instagram posts) against **what buyers actually complain about** in our 57,700 reviews (e.g., *"cloying in summer heat, fades in 2 hours"*).
  - Quantify a **Brand Expectation Gap Score** per house — gold for marketing/brand strategy consulting.

### 3. Luxury vs. Clone Packaging Similarity Detector
- **Idea:** Compute cosine similarity in visual embedding space (`DINOv2` + `SigLIP`) between luxury flagship bottles (Dior, Creed, MFK, Parfums de Marly, Tom Ford) and Middle Eastern clone houses (Lattafa, Armaf, Afnan, French Avenue, Rasasi).
- **Business insight:** Test whether **visual bottle mimicry** correlates with higher community sentiment or higher Reddit/YouTube mention velocity — or whether original-design clone bottles (e.g., *Lattafa Khamrah*) outperform look-alike dupes.

### 4. Multimodal "Moodboard / Outfit / Vibe-to-Perfume" Search inside PerfumePedia
- **Idea:** Let a user upload **any photo** (an outfit, a rainy Kyoto café, a minimalist desk, a wedding moodboard, or a perfume bottle they saw in a store) to PerfumePedia's Advisor.
- **Pipeline:** `Qwen2.5-VL` extracts mood/season/aesthetic descriptors (or identifies the bottle) → feeds directly into our grounded `bge-m3` + fine-tuned `bge-reranker-v2-m3` + Review Cards RAG pipeline → returns 3 grounded catalog recommendations with `[PERF-XXXX]` + `[REV-XXXX]` citations.
- **Why it's a killer demo:** Instantly differentiates PerfumePedia from every text-only RAG chatbot.

### 5. Influencer Thumbnail & Visual Hook Analysis (YouTube + Instagram)
- **Idea:** We already recovered `396` unique YouTube `video_id`s in Step 1 (`13_phase2_recover_metadata.py`) — every one has a public thumbnail (`https://i.ytimg.com/vi/{video_id}/hqdefault.jpg`).
- **Analysis:** Extract thumbnail visual features (face emotion, text overlay like *"BEAST MODE"* / *"PANTY DROPPER"* / *"REGRET"*, number of bottles shown, color saturation) and model how thumbnail sensationalism predicts:
  1. Comment volume & engagement, and
  2. **Sentiment skew** (e.g., do clickbait thumbnails attract more hype praise spam vs. critical buyer feedback?).

---

## Pillar 2 — Social & Creator Network Analysis (Reddit & YouTube)

We already have **`57,700` timestamped, author-hashed (`author_id`), entity-linked reviews** across **5 subreddits** and **`396` YouTube videos** — we can build real graphs *today* with zero new scraping, and expand further with creator/channel metadata!

### 1. Perfume Co-Mention & Dupe-Displacement Graph (Reddit + YouTube)
- **Graph Construction:** Nodes = `602` well-covered catalog perfumes (colored by Luxury vs. Niche vs. Clone house); Edges = co-occurrence in the same post/comment (`weight` = PMI or co-mention count), with **directed sentiment edges** (*"switched from X to Y"*, *"Y is a better clone of X"*).
- **Algorithms:** Leiden / Louvain community detection + PageRank / Betweenness Centrality.
- **Insights:**
  - Identify **gateway perfumes** (high betweenness centrality that bridge Designer → Niche, e.g., *Dior Homme Intense*, *YSL La Nuit de L'Homme*, *Acqua di Giò*).
  - Map **clone-displacement clusters**: see which luxury flagships (*Creed Aventus*, *MFK BR540*, *PDM Althaïr*) are surrounded by dense satellite rings of clone mentions (*Armaf CDNIM*, *French Avenue Liquid Brun*, *Lattafa Khamrah*).

### 2. Cross-Subreddit Cultural & Taste Tribes (`r/fragrance` vs. `r/fragranceclones` vs. `r/FemFragLab` vs. `r/DesiFragranceAddicts`)
- **Graph Construction:** Bipartite graph of `author_id ↔ subreddit` and `perfume ↔ subreddit` (using our recovered Reddit metadata!).
- **Insights:**
  - Measure **taste overlap (Jaccard / cosine)** and **author migration** across subreddits over 5 years (e.g., do users start in `r/fragrance`, move to `r/fragranceclones`, or cross over to `r/DesiFragranceAddicts`?).
  - Detect **regional/climate scent preferences**: e.g., how high-heat longevity complaints in `r/DesiFragranceAddicts` differ from winter gourmand hype in `r/fragrance` and `r/FemFragLab`.

### 3. YouTube Creator → Audience → Brand Influence Network
- **Graph Construction:** Tripartite graph: `YouTube Channel (Creator)` → `Commenter (author_id)` → `Brand / Perfume`.
- **Insights:**
  - **Audience Overlap & Echo Chambers:** Which fragrance YouTubers share the exact same commenters? Are there distinct "Luxury/Niche" vs. "Clone/Budget" YouTube clusters?
  - **Creator Shill / Hype-Bias Index:** Compare a perfume's positivity rate in a specific creator's comment section vs. its baseline positivity rate on Reddit (`r/fragrance`). Large positive divergence = creator-driven hype bubble!
  - **Bot / Praise-Spam Ring Detection:** Detect `author_id`s who post near-identical generic praise (*"Great video bro!"*, *"Instant like!"*) across dozens of videos within minutes of upload — extending our Phase 1 BERTopic noise finding (`26.6%` spam) into a graph-based filter.

### 4. Hype-to-Backlash Temporal Diffusion Curve (*YouTube → Reddit Lag*)
- **Idea:** Using our 5-year timestamps (`2021–2026`), track when a perfume first spikes on **YouTube** (`t0`) vs. when it peaks on **Reddit** (`t1`) vs. when **complaint/regret rate** (`"overhyped"`, `"blind buy regret"`, `"synthetic"`) peaks (`t2`).
- **Hypothesis to test:** Do viral TikTok/YouTube clone launches follow a predictable **30–90 day Hype → Blind-Buy Regret cycle** on Reddit? If so, PerfumePedia can display a live **"Hype Cycle Stage"** badge (*Emerging / Peak Hype / Post-Hype Correction / Proven Classic*).

### 5. Author Expertise & Credibility Scoring (Weighted Review Cards)
- **Idea:** Not all reviewers are equal — a commenter who has reviewed 15 different perfumes across 3 seasons with balanced pros/cons is far more informative than a one-off *"10/10 beast mode"* comment.
- **Graph Metric:** Compute a **Reviewer Diversity & Balance Score** per `author_id` (number of distinct perfumes discussed, sentiment entropy, average review length, engagement) and weight our Phase 2B Review Cards by reviewer credibility — reducing astroturfing and fanboy skew.

---

## Pillar 3 — Unified "Moonshot" Capstone Concepts (Combining Image + Network + RAG)

| Concept | Combines | High-Level Pitch | Feasibility |
|---|---|---|---|
| **1. "Vibe-to-Scent" Multimodal Advisor** | Bottle/Moodboard Images + Grounded Review-RAG | Upload an outfit, moodboard, or bottle photo → PerfumePedia explains the visual vibe and recommends grounded perfumes with catalog notes + real community verdicts. | **High** (1–2 weekends on Colab L4 using `Qwen2.5-VL-7B`) |
| **2. Fragrance Hype & Brand Equity Atlas** | YouTube Thumbnails + Creator/Reddit Graphs + 5-Year Sentiment | Interactive Gephi/Plotly/D3 network dashboard mapping Luxury vs. Clone clusters, Creator Hype Bias, and 30–90 day YouTube→Reddit backlash lag. | **High** (we already have `57.7k` rows + `396` video IDs + `author_id`s!) |
| **3. Brand Marketing vs. Buyer Reality Audit** | Instagram/Campaign VLM Tags + Aspect Review Cards | Consulting-grade brand audit quantifying where a luxury house's Instagram aesthetic & claims diverge from actual buyer longevity/value reviews. | **Medium** (requires curated sample of ~50–100 brand IG/campaign posts) |
| **4. Credibility-Weighted & Hype-Aware RAG** | Reviewer Graph Centrality + Temporal Diffusion + Review Cards | Upgrade PerfumePedia's RAG cards with a *"Hype Cycle Stage"* and *"Veteran Reviewer vs. Hype Crowd"* split so buyers avoid blind-buy regret traps. | **High** (purely builds on existing Phase 2 data!) |
| **5. PerfumePedia GraphRAG + KAG Advisor** | Typed Perfume KG + Community Summaries + Logical-Form Solver | Upgrade from flat vector retrieval to multi-hop clone/perfumer traversal, corpus-wide trend synthesis, and exact symbolic filtering (negation, numeric thresholds, temporal diffs). | **Medium–High** (can start lightweight in NetworkX/LightRAG on Colab L4) |

---

## Pillar 4 — GraphRAG & KAG (Knowledge-Augmented Generation)

### Why Flat Vector RAG Hits a Ceiling in Fragrance Discovery
Our current Phase 2B pipeline (`bge-m3` + fine-tuned `bge-reranker-v2-m3` + Review Cards) is strong for single-hop lookup and semantic vibe matching, but **dense vector similarity structurally struggles on 4 high-value query types**:
1. **Global Corpus Sensemaking:** *"How did community sentiment toward Middle Eastern clone houses vs. French luxury houses change between 2024 and 2026?"* (Requires aggregating across hundreds of entities, not top-4 chunks.)
2. **Multi-Hop Relational Queries:** *"Recommend a summer clone of a Dior fragrance that shares a perfumer or accord family with Aventus, excluding anything with vanilla."*
3. **Strict Negation & Set Logic:** Vector embeddings still pull `"sweet vanilla"` docs when a user asks for `"not sweet, no vanilla"` because the tokens appear in the query.
4. **Exact Numerical & Temporal Constraints:** *"Perfumes with ≥ 75% positive longevity (`n ≥ 20`) whose 2026 sentiment dropped compared to 2025."*

Both **GraphRAG** and **KAG** solve different halves of this ceiling — and our Phase 2B outputs (`1,496` perfumes + `735` Review Cards + `148` Brand Cards + `17,202` entity links + `396` YouTube videos) already contain almost every node and edge needed.

---

### Option A — GraphRAG (Microsoft GraphRAG / LightRAG)
**Core Mechanism:** Extract a heterogeneous graph, run hierarchical community detection (**Leiden clustering**), pre-summarize each community at multiple granularity levels, and support **Local Search** (entity neighborhood) + **Global Search** (map-reduce over community reports).

- **PerfumePedia Graph Schema:**
  - **Nodes:** `Perfume (1,496)`, `House (161)`, `Note`, `Accord`, `Perfumer`, `ReviewCard (735)`, `Subreddit (5)`, `YouTubeCreator`, `VisualArchetype` *(if Pillar 1 added)*.
  - **Edges:** `HAS_NOTE`, `MADE_BY_HOUSE`, `FLANKER_OF`, `CLONE_OF` *(mined from Reddit/YT co-mentions)*, `CO_MENTIONED_WITH`, `DISCUSSED_IN`, `REVIEWED_BY_CREATOR`.
- **Where GraphRAG Shines for PerfumePedia:**
  - **Global Trend & Market-Intelligence Questions:** *"What are the top complaints about luxury designer houses in humid summer?"* or *"Which scent families are surging on `r/fragranceclones` vs. `r/FemFragLab`?"*
  - **Discovery via Neighborhood Hops:** Traversing `Perfume → Shared Base Notes → Same Perfumer → High-Sentiment Clone` surfaces non-obvious recommendations that pure cosine similarity misses.
- **Practical Engineering Note (Cost Control):**
  - **Do NOT** run Microsoft GraphRAG's default LLM entity extractor over all `57,700` raw comments (expensive and noisy with YouTube praise spam).
  - Instead, build a **LightRAG / Curated GraphRAG** directly from our already-cleaned Phase 2B artifacts (`perfumes_corpus.json` + `review_cards_2026_12_01.json` + `phase2_entity_links.csv` co-mention edges) — **~95% lower indexing cost** and zero spam nodes.

---

### Option B — KAG (Knowledge-Augmented Generation, Ant Group / OpenSPG)
**Core Mechanism:** Unlike unconstrained GraphRAG (which relies on free-form LLM-extracted triples and text summaries), **KAG** pairs a **strict, domain-typed Knowledge Graph** with **mutual indexing** (every KG fact links directly back to its `[PERF-XXXX]` / `[REV-XXXX]` text evidence) and a **Logical-Form Solver (`KAG-Solver`)** that decomposes user questions into explicit symbolic + retrieval steps before generation.

- **How KAG Maps Directly to PerfumePedia:**
  1. **Typed Domain Schema (`KAG-Builder`):**
     - `Perfume {id, brand, family, concentration, notes_top[], notes_mid[], notes_base[], accords[]}`
     - `ReviewSnapshot {card_id, perfume_id, as_of_date, n, source_adj_pos_rate, longevity_pos, value_pos, reformulation_mentions}`
     - `Relation {CLONE_OF(confidence), FLANKER_OF, SIMILAR_VIBE, CO_MENTIONED(pmi), HYPED_BY(creator_id)}`
  2. **Mutual Indexing:** Every `Perfume` and `ReviewSnapshot` node points to its exact catalog text + sanitized review quotes, and every text chunk points to its linked KG entities — so symbolic answers remain 100% citation-grounded (`[PERF-XXXX]` + `[REV-XXXX]`).
  3. **Logical-Form Decomposition (`KAG-Solver`):**
     - Example query: *"Find a woody fresh alternative to Creed Aventus that has ≥ 70% longevity (n ≥ 10), is NOT sweet, and didn't drop in 2026."*
     - **KAG Plan:**
       1. `GraphHop`: `candidates = neighbors("Creed Aventus", rel in [CLONE_OF, SIMILAR_VIBE])`
       2. `SymbolicFilter`: `exclude(notes ∩ {vanilla, caramel, tonka, praline})` AND `require(notes ∩ {woody, cedar, birch, citrus})`
       3. `MetricFilter`: `longevity_pos >= 0.70 AND n >= 10`
       4. `TemporalCompare`: `pos_rate(2026-12-01) - pos_rate(2025-11-30) >= -0.05`
       5. `Synthesize`: Pass exact surviving nodes + linked quotes to `Qwen3-4B` + `< 2 ms` verifier.
- **Why KAG Is Uniquely Strong Here:**
  - Completely eliminates **negation leakage**, **numeric hallucination**, and **temporal leakage** (our `2025-11-30` vs. `2026-12-01` snapshots become first-class graph attributes!).
  - Works smoothly even with a **4B decoder (`Qwen3-4B`)** because the hard filtering, math, and multi-hop joins happen deterministically in the graph engine instead of inside the small LLM's weights.

---

### Side-by-Side Comparison: Vector RAG vs. GraphRAG vs. KAG

| Dimension | Current Phase 2B (Hybrid Vector RAG + Review Cards) | GraphRAG (LightRAG / Leiden Summaries) | KAG (Typed KG + Logical-Form Solver) |
|---|---|---|---|
| **Best Query Types** | Semantic vibe (*"cozy rainy-day tea"*), single-perfume Q&A, cross-lingual EN/ZH | Corpus-wide market trends, brand-level themes, creator/community summaries | Multi-hop clones/flankers, strict negation (*"no vanilla"*), numeric/temporal comparisons |
| **Negation & Math Accuracy** | Moderate (reranker + prompt) | Low–Moderate (summary-based) | **Very High (deterministic symbolic execution)** |
| **Indexing Cost (Colab L4)** | Very Low (< 1 min) | Low if built on Review Cards (~5–10 min); High on raw 57.7k | **Low** (structured schema from existing JSON/CSV, no 57.7k LLM extraction) |
| **Serving Latency** | ~0.2–1.5 s | ~2–5 s (Global Search map-reduce) | ~0.5–1.8 s (1 planning call + < 5 ms graph execution) |
| **Citation Grounding** | `[PERF-XXXX]` + `[REV-XXXX]` | Community report citations | **Exact mutual-indexed `[PERF-XXXX]` + `[REV-XXXX]` + execution trace** |

---

### Recommended Moonshot Architecture: **Routed Hybrid (Vector + LightRAG + Mini-KAG)**
Rather than replacing our fast Phase 2B pipeline, add a lightweight **3-way Intent Router** on top of our existing data:
1. **Route 1 — Vibe / Fuzzy / Cross-Lingual Queries** → Existing **Phase 2B Vector + Fine-Tuned `bge-reranker-v2-m3`** (fastest, best for *"清冷木质茶香"* or moodboard images).
2. **Route 2 — Global Trend / Market-Strategy Queries** → **LightRAG / GraphRAG** over Leiden-clustered `House + ReviewCard + Subreddit/Creator` community summaries.
3. **Route 3 — Structured / Multi-Hop / Negation / Numeric / Temporal Queries** → **Mini-KAG** (`NetworkX` or `DuckDB + Neo4j/OpenSPG` typed KG + JSON logical-form planner + deterministic executor) with full execution-trace citations.

*Implementation note:* A **Mini-KAG prototype** can be built in ~150 lines of Python using `NetworkX` directly on top of `data/perfumes_corpus.json`, `data/phase2/cards/review_cards_2025_11_30.json`, `docs/review_cards.json`, and `data/phase2/linking/phase2_entity_links.csv` — zero external infrastructure required, and ideal for an **Arm 4 (+Graph/KAG)** benchmark on our 50-query eval set!

---

## Recommended First Quick Win (Zero New Scraping)
If we ever kick off Phase 3, the highest-ROI first prototype uses data **already in the repo**:
1. **Perfume Co-Mention & Clone-Displacement Graph** from `data/phase2/linking/phase2_entity_links.csv` (17,202 linked rows, `author_id`, `source`, `created_at`).
2. **Mini-KAG Symbolic Graph Executor** (`NetworkX`) over our `1,496` perfumes + dual temporal Review Card snapshots (`2025-11-30` vs. `2026-12-01`) to handle negation, numeric thresholds, and clone-hop queries deterministically.
3. **YouTube Thumbnail Visual Hook Analysis** using the `396` recovered `video_id`s in `data/phase2/metadata/item_metadata.csv`.
4. **Interactive Network Visualization** embedded directly in a new **"Ecosystem & Trends"** tab on the PerfumePedia GitHub Pages site.
