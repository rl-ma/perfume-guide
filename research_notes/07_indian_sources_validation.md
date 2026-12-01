# Research Notes — Validating the Claim: "Indian source = Arctic Shift + INR/attar datasets for the perfume demo"

**Task.** Validate the user's claim: *for the Indian source there's Arctic Shift + INR/attar datasets that can be used for the perfume demo.* Determine whether those datasets **exist** and are **usable**. (1) Query **Arctic Shift** (`https://arctic-shift.photon-reddit.com`) posts/comments in **r/DesiFragranceAddicts** for Indian-brand + pricing signals (brands: **Ajmal, Beardo, Bella Vita, Bla bli Blu, EM5, VR7, Miniso, Attar companies**; INR tokens **₹, INR, `rs`, `rupees`**; attar terms **attar, ittar, oil-based perfume, roll-on**) via `/api/posts/search` + `/api/comments/search`, `subreddit=DesiFragranceAddicts`, `query`/`title` + `body`, respecting documented limitations on active subreddits; report concrete hit counts + 2-3 real snippets with IDs; judge how much structured-ish data (brand + price + review prose) can actually be extracted. (2) Look for ready-made **INR/attar** datasets on **GitHub / Hugging Face / Kaggle** with exact URLs, row counts, fields, licenses, freshness; say **not found** explicitly. (3) Legality/usability. (4) Verdict per candidate + guardrails. **Report back** with file path + the single most important condition for using Arctic Shift data.

**Prior context (read first, not re-derived):** `research_notes/01_data_sources.md` (esp. §4 r/DesiFragranceAddicts deep-dive, §5.4 Kaggle, §5.5 HF, §4.3–4.4 Reddit API + Arctic Shift + legal, §6 Indian summary, §7 EXPERIMENTAL, §8 pipeline, §9 unverified) and `research_notes/04_extended_course_material.md` **§4** (corrected course verdict). The sibling `research_notes/05_chinese_sources_validation.md` (Chinese analog) was also checked for format. 

**Date:** 2026-11-28 (session); fetch timestamps show **2026-11-29 UTC** (`date: Sun, 29 Nov 2026`, `retrieved_on` epochs ~`17958…`, Arctic Shift `retrieved_2nd_on`, `num_*_updated_at` ~`17954…`, `17958…`). 

**Honesty / no fabrication.** Every URL, status, count, quote, license string below was **fetched or read live in this session** unless explicitly marked **unverified** / **not re-checked** / **carried forward from `01`** / **prior session**. Counts from keyword search are **reported exactly as observed** (capped at `limit`, lower bounds, or `timeout`), **not** presented as exact totals. Nothing was downloaded in bulk; **no packages installed**; **no app run**; `websearch` not relied on for any positive finding. **Read-only** on all existing files; **only this file `research_notes/06_indian_sources_validation.md` was created.** Short quotes are verbatim excerpts; `[…]` marks elision; `(…)` brackets mark my translation/annotation.

**Constraints honored.** Prefer direct HTTP + official APIs; `websearch` is rate-limited **429** (see §0); **exact errors recorded** for blocked calls (§0, §7); **no large downloads** (largest fetched body = Khuloud JSON ~11 KB; nothing `curl -O` / `git clone`; Kaggle listing read only, no dataset download); **no package installs**; **no app runs**; existing files untouched.

---

## 0. Method, tools, honesty, and exact blocked statuses (concrete findings, not guesses)

**Tools.** `curl` (HTTP/2, timeouts, `-G --data-urlencode`, `-D -`, `-w %{http_code}`, `-L`); `jq`; official APIs only. 

**Course context (04 §4.4 corrected verdict, re-applied).** INSY 669/670 teaches **honest text analytics; TF-IDF + cosine + KNN; sentence-transformer `all-MiniLM-L6-v2` + FAISS `IndexFlatIP` RAG; fixed local `Qwen2.5-0.5B-Instruct` + chat template + greedy `do_sample=False` + grounding + abstention + actual-ID `[ID]` citations; `Recall@k` + appropriate-abstention retrieval eval separate from generation; two-stage retrieval-vs-answer; Mode E retrieval memory; small Flask baseline (`GET /`, `GET /health`, `GET /sample/<int:i>`, `POST /predict`, `0.0.0.0:5050`, `python:3.11-slim`); polite data acquisition (requests + BeautifulSoup + **robots/rate-limit/ToS** + snapshot); evaluation honesty / no leakage / honest limits.** Still **experimental / not course-taught** (04 §4.3): **CJK glossary / cross-lingual expansion; non-English corpora (`stop_words='english'` only); commercial-ranking validation; no AI-training-on-scraped-content; nosetime/Fragrantica/Parfumo scraping; third-party-archive licensing; hybrid RRF; persistence/telemetry.** **The task itself states CJK/INR specifics are not course-taught.** This note uses course support only for **how to evaluate honestly and label sources**; it does **not** treat "Indian source + INR + attar + Arctic Shift" as course-mandated.

**Exact blocked / rate-limited statuses recorded this session.**

| Surface | Exact result |
|---|---|
| `websearch` tool | **HTTP 429 "Web search rate limited"** in prior session (`01` §0, §9); a single call in this session returned results but **no positive claim rests on it**; not used for verification. Task states websearch was rate-limited 429. |
| Arctic Shift `/api/*` under rapid sequential calls | **HTTP 429** body `{"data":null,"error":"Too many requests"}` + headers **`x-ratelimit-reset: 3`**, **`x-ratelimit-reset-at: <epoch-ms>`**; then **`{"data":null,"error":"Timeout. Maybe slow down a bit"}`**; aggregate+keyword `{"error":"At least one of 'before' or 'after' must be set","data":null}`. Retried with `sleep` + `limit=25` + single calls; results **vary run-to-run** (§2.2). |
| Official Reddit `.json` unauth | `https://www.reddit.com/r/DesiFragranceAddicts.json?limit=5` → **HTTP 403**; `https://old.reddit.com/r/DesiFragranceAddicts.json?limit=5` → **302 → `https://old.reddit.com/login/?reason=lor2&dest=…` → final HTTP 403**. Official API **OAuth required**; HTML scraping hit anti-bot challenge (`01` §4.3). |
| Reddit policy `support.reddithelp.com` | `https://support.reddithelp.com/hc/articles/42728983564564` (Responsible Builder) and `/hc/articles/26410290525844` (Public Content) and `/hc/en-us/articles/16160319875092` (Data API Wiki) → **HTTP 403** to `curl`. **Data API Terms** `https://www.redditinc.com/policies/data-api-terms` → **HTTP 200** (verbatim used, §4); **Developer Terms** `https://www.redditinc.com/policies/developer-terms` → **HTTP 200**. Reddit **Data API Wiki** `https://www.reddit.com/wiki/api` → **200 but anti-bot empty shell** (not machine-readable here); 48h retention wording sourced from `01` §4.4 + task, **not re-fetched live**. |
| `reddit.com` unauth HTML | **403** / anti-bot JS challenge (`01` §4.3, §5.3; re-confirmed `.json`). |
| GitHub repo search `api.github.com/search/repositories` | **HTTP 200**; exact queries run; rate limits **10 req/min unauthenticated** for search; `total_count` read. No `GITHUB_TOKEN`. |
| Hugging Face `huggingface.co/api/datasets?search=` | **HTTP 200** no auth; `datasets-server` `/info`,`/first-rows` used; one empty repo → `{"error":"The dataset is empty.",...}`; `Not found.`. |
| Kaggle `www.kaggle.com/api/v1/datasets/list?search=` | **HTTP 200 anonymous**; `count` read; **dataset download needs a free Kaggle account + API token** (`KAGGLE_USERNAME`+token) **not verified; nothing downloaded** (`01` §9). |
| `api.github.com/repos/ArthurHeitmann/arctic_shift` | **HTTP 200**; **`license: null`**; `default_branch=master`; ~1944★; `pushed_at 2026-11-14`. No `LICENSE` file in repo root listing; README has no license text. |

---

## 1. Verdict summary on the user's claim

**The claim has two parts. They are not equally true.**

1. **"For the Indian source there's Arctic Shift … that can be used for the perfume demo."**
   **TRUE that it exists; USABLE WITH CONDITIONS — not clean-licensed, EXPERIMENTAL.** Arctic Shift is live (HTTP 200, no auth); **r/DesiFragranceAddicts** is real (`t5_52t40p`, public, created 2021-09-23, **325,205 subscribers**, **~118,081 posts + ~1,391,525 comments** archived); Indian-brand, **INR**, **attar/ittar/oil-based/roll-on**, review prose are **abundant**; concrete brand+price+prose can be extracted (§2.7). **But** Arctic Shift is an **unofficial mirror granting NO license**; Reddit's rules + per-user copyright + removals still bind; **no AI-training without rightsholder permission**; **no verbatim republishing**; **no commercial use without separate written approval**; honor removals/deletions; keyword search on an active subreddit is **best-effort + timeouts**; quality/normalization needed. **Not course-taught; EXPERIMENTAL.** 

2. **"… + INR/attar datasets."**
   **NOT TRUE in general — NOT FOUND.** No ready-made **general "INR"** dataset and no ready-made **general "attar"** dataset on **GitHub / Hugging Face / Kaggle** (explicit `total_count=0` / `count=0`, or only **substring noise** — e.g. heart-**attar**ck, **attardan**, **kattar**, chip-design **attar-zoo**, usernames containing "Attar"; §3). **INR pricing exists *inside* Arctic Shift user prose, not as a structured dataset.** **One concrete exception:** **`infokhuloud-dotcom/khuloud-fragrance-data`** (GitHub) — a **single-brand own-brand** dataset, **Khuloud Perfumes (New Delhi)**, **CC BY 4.0**, **17 perfumes + 6 attars**, **INR prices**, notes/family/season, `as_of 2026-10-08`, **no reviews** (§3.1.1). Usable **with conditions**; not a general Indian/attar corpus. 
   **Kaggle `search=perfume+india` returns exactly one item**, `priyanshubhaskar/perfume-and-psychology`, **CC0**, ~7 KB, lastUpdated **2025-11-14** — **not confirmed INR/attar**, fields unverified (download needs token). **"Atmor" / "Miniso House of Fragrance"** Indian-attar brands: **not found in this subreddit** (`01` §4.2, §9; `Atmor` `atmor.com` "Coming Soon"; `Miniso House of Fragrance` not found; **not re-checked live in this session**). 

**Net verdict.** **Arctic Shift + r/DesiFragranceAddicts: `usable with conditions`.** **Ready-made INR/attar datasets (general): `not found`.** **Khuloud INR+attar single-brand set: `usable with conditions`.** **Official Reddit API: `usable with conditions` (and cleaner legally than Arctic Shift, but still no AI-training + no-commercial + honor-removals; needs OAuth + Responsible-Builder approval).** **Keep everything `EXPERIMENTAL`, out of any commercial claim.** 

**Single most important condition for using Arctic Shift data:** **Arctic Shift grants NO license and is an unofficial mirror — you remain fully bound by Reddit's Terms/Rules and per-user copyright; in particular, user content may NOT be used to train AI models without express rightsholder permission, must NOT be republished verbatim, and content that is removed/deleted (incl. removal requests submitted to Arctic Shift's form) must be deleted.** (Conservative operational reading: store **only derived, non-verbatim signals**, keep it **EXPERIMENTAL/non-commercial**, honor **removals/deletions**.) See §4.1 and §5.

---

## 2. Part 1 — Arctic Shift + r/DesiFragranceAddicts: LIVE EVIDENCE

### 2.1 Service identity & access (verified live 2026-11-29)

- **Base:** `https://arctic-shift.photon-reddit.com`; **HTTP 200**; `server: cloudflare`; no auth verified. **Project Arctic Shift.** Repo `https://github.com/ArthurHeitmann/arctic_shift` (~1.9k/1944★; `license: null`; pushed 2026-11-14). 
- **Self-description (repo README verbatim):** *"Making Reddit data accessible to researchers, moderators and everyone else. Interact with the data through large dumps, an API or web interface."* Features: **Downloads** (`.zst`/`.zst_blocks`→**`.zst`**, `.jsonl/.ndjson`, monthly dumps `download_links.md`, Releases, download-tool), **API** ("my **(limited)** API"), Search UI `/search`, Live Charts, Source Code; helper `scripts/processFiles.py` (needs Python ≥3.10 + `zstandard`; **not installed**, not used). 
- **API (`api/README.md`, verbatim key bits):** *"An API for querying reddit data."* *"**No uptime or performance guarantees :)**"* Base `https://arctic-shift.photon-reddit.com`; **status** `https://status.arctic-shift.photon-reddit.com`; **Search UI** `/search`. **No license** stated. **Rate limiting:** *"If you're a normal user and only make a couple requests per second, you have nothing to worry about… excessive requests might get rate limited… **429**… `X-RateLimit-Reset` / `X-RateLimit-Reset-At`. free service… use the monthly dumps"* (observed `x-ratelimit-reset`, `x-ratelimit-reset-at`; error `"Too many requests"`, `"Timeout. Maybe slow down a bit"`). **Query timeout:** `"Query timed out"`; reduce `limit`, narrow `after`/`before`/`subreddit`/`author`; *"Sometimes the database needs to warm up, so if you try again a second time, it might work."* **Data currency:** *"After roughly **36 hours**, all data is updated and should then be the same as that released in .zst dumps… before that `score`,`num_comments`, etc. will be 1 or 0."* Time-series *"Data might not be 100% accurate"*. 
- **Data collection (`file_content_explanations.md`, verbatim):** *"All data is retrieved through the official reddit API. Content from private or quarantined subreddits is not included."* Objects slightly modified; UTF-8; keys sorted; `body_html` removed; `retrieved_on` added; **retrieved a second time with 36h delay** + merged; `_meta.retrieved_2nd_on`; **`_meta.was_deleted_later`=true** if deleted in 2nd pass; **`_meta.was_initially_deleted`=true + body restored**; **`_meta.removal_type`**; **`_meta.is_edited`**; `_meta.note`; `archived/locked/score/num_comments/ups/upvote_ratio…` updated. 
- **Contact & removal (repo README, verbatim section "Contact & Removal requests"):** removal + generic support **Google Form** `https://docs.google.com/forms/d/e/1FAIpQLSfzkmE8Bg6K_xii7aRm66ljzvo2tR59lTsdJ99acW4WX786Vw/viewform?usp=sf_link`; **"To check if your data is in the dataset, search for your username [here](https://arctic-shift.photon-reddit.com/search)."**; other archives' removal forms (Pushshift, PullPush `removals.pullpush.io`, archive.org); **Discord**; **email `arctic.shift.contact@gmail.com`**; "open an issue or pull request." **No defined retention/SLA; no license; no warranty.** (`01` §4.3/§9 carries "unofficial; no license; removal; you still owe Reddit rules"; **Arctic Shift license text itself is `unverified`.**)
- **Endpoints used + documented (`/api/posts/search`, `/api/comments/search`):** common `author`,`subreddit`,`author_flair_text`,`after`,`before`,`limit`(1-100|`"auto"`, default 25),`sort=asc|desc`,`md2html`,`fields`,`format=json|rss|jsonfeed`. **Posts:** `query`(title+selftext),`title`,`selftext`,`link_flair_text`,`url`,`url_exact`,`over_18`,`spoiler`,`crosspost_parent_id`. **`title`/`selftext`/`link_flair_text`/`query` "Only in use with `author` or `subreddit` … **(not supported with very active users or subreddits)**".** **Comments:** `body`,`link_id`,`parent_id`; **`body` "Only in use with `author`, `subreddit`, `link_id` or `parent_id` … (not supported with very active users or subreddits)"**; `/api/comments/tree`. Also `/api/posts/ids`,`/api/comments/ids`, `/api/*/search/aggregate`, `/api/subreddits/*`, `/api/users/*`, `/api/short_links`, `/api/time_series`. 
- **Keyword-search semantics (doc, verbatim + caveat):** *"**This section is now out of date! Available search features might change and are not guaranteed**."* *"when searching posts: simply keyword search only (fast), when searching comments: postgres FTS features (slow)"*; `websearch_to_tsquery`; **`Word1 Word2` = AND any order**; **`"Word1 Word2"` phrase**; **`OR`**; **`-Word` negation**. 
- **Selectable fields (doc):** both `author`,`author_fullname`,`author_flair_text`,`created_utc`,`distinguished`,`id`,`retrieved_on`,`subreddit`,`subreddit_id`,`score`; posts `crosspost_parent`,`link_flair_text`,`num_comments`,`over_18`,`post_hint`,`selftext`,`spoiler`,`stickied`,`title`,`url`; comments `body`,`link_id`,`parent_id`. 
- **Subreddit stats (`/api/subreddits/search?subreddit=DesiFragranceAddicts&limit=1`, HTTP 200):** `name=t5_52t40p`, `id=52t40p`, `display_name=DesiFragranceAddicts`, `subreddit_type=public`, `over18=false`, `lang=en`, `created_utc=1632373065` (**2021-09-23**), **`subscribers=325205`**, `public_description="A space for Indians to discuss their thoughts on everything related to fragrances."`, `suggested_comment_sort=confidence`, `should_archive_posts=true`, **`_meta`: `num_posts=118081`, `num_comments=1391525`, `earliest_post=1632373065`, `earliest_comment=1632641560`, `num_posts_updated_at=1795418159`, `num_comments_updated_at=1795457431`, `retrieved_on=1795834709`.** (Counts `01` §4.1/§4.3 carried + re-verified.) 
- **Subreddit rules (`/api/subreddits/rules?subreddits=DesiFragranceAddicts`, HTTP 200; short_names verbatim):** "Upholding Moderator Authority"; "Please comment on the weekly discussion post."; "**Posts need to have specific titles**" (*"For Reviews: Always include the fragrance name in the title. For Legit Checks: Specify the page/website… For Deal Alerts / Price Checks: Mention the page/website, perfume name, and price in the title."*); "No shelfies or show-and-tell without accompanying reviews and descriptions"; "No low effort posts… ***Please follow this template… Budget: / Age: / Gender: / Preferred Notes: / Occasion: / Weather:***"; "Giveaway Rules"; "**Sale/seller feedback and recommendation posts are not allowed**"; "No asking for money or any transaction related post"; "No Karma Farming, Irrelevant Content, or Low-Effort Posts"; "Obscenity, porn, slurs, political, religious topics and bullying not allowed."; "**No Manipulative Marketing, Self-Promotion, or Deceptive Practices**"; "**Anonymize all images/screenshots**"; "Harassment/calls to action against others"; "Humour/Meme posts only allowed on Mondays."; "ISO Posts not allowed without mentioning the list of sellers/sites…". 

### 2.2 Concrete query log — my live calls (2026-11-29)

Subreddit fixed `subreddit=DesiFragranceAddicts`; `sort=desc`; `limit` as shown; `query=` for posts, `body=` for comments. **Counts are number returned (capped at `limit`; lower bound), OR `timeout`/`429`. NOT exact totals.** `error` strings verbatim. **Counts vary run-to-run under server load; keyword search on this very active subreddit is best-effort (§2.1); I retried with `sleep` + `limit=25`.** 

**Posts — `/api/posts/search?subreddit=DesiFragranceAddicts&query=<term>&limit=…`**

| `query` | observed count | status / error | example IDs (captured) |
|---|---|---|---|
| `Ajmal` | 0 (timed out) | `{"data":null,"error":"Timeout. Maybe slow down a bit"}`; once `"Too many requests"` (429); `limit=25`/`title=` variants also timed out; `after=2021-09-23` did not help here | brand verified at post level via `1xuapi6` (title) + `1toxpyc` + comments; **also `01` prior session** |
| `Beardo` | 0 (timed out) | `Timeout. Maybe slow down a bit` | post `1xuapi6` title contains "Beardo"; comments below; **`01`** |
| `Bella Vita` | **100** (capped) | `error=null` | `1y6ukq7`, `1y4e1mo`; also `1xuapi6`. **Discrepancy:** `01` prior session post-level `query=Bella Vita` returned **no posts**, brand seen in **comments** + mixed lists; now returns 100 → confirms doc "not guaranteed" |
| `Bla bli Blu` | **100** (capped) | `error=null` | `1y7qrtx`, `1y4y24z`. **Variant spelling `Bal bli blu`.** (`01` `1y7qrtx`, series "Trying Indian perfume brands Part N") |
| `EM5` | **100** (capped) | `error=null` | `1y6uyxd`, `1y675bs`. (`01` `1xuapi6`) |
| `VR7` | **1** | `error=null` | `1xuapi6`, selftext `[removed]`. (`01` Diwali list `1xuapi6`) |
| `Miniso` | **100** (capped) | `error=null` | `1y6yo0f`, `1x2ozqk`. (`01` `query=Miniso`→5 in prior session; here 100 capped) |
| `attar` | **100** (capped) | `error=null` | `1y7kz4o`, `1y6pi3k`; +comments |
| `ittar` | **100** (capped) once; then `timeout` | mixed | `1x8sy57`, `1wyuosg`. **`01`** |
| `oil-based perfume` | 0 (timed out) | `Timeout…` | phrase not isolated; **`oil-based` string present in prose** (`1y6pi3k` selftext; FTS hyphen-splitting unverified here; `oil-based perfume` phrase query timed out); no exact `oil-based perfume` phrase confirmed |
| `roll-on` / `rollon` | 0 (timed out) | `Timeout…` | **variant `rollon`** in `1y6pi3k` title; `roll-on` query timed out; **no clean count**; `1wyuosg` ittar |
| `₹` | 0 (timed out) | `Timeout…` | **₹ present in real content** (`1y6ukq7`,`1y6uyxd`,`1y6n71c`, …); **no exact `₹`-only count**; FTS tokenization of `₹3000` unverified |
| `INR` | **100** (capped) | `error=null` | `1y6n71c`, `1y7tn75`. **`01`** |
| `rs` / `Rs` | 0 (timed out) | `Timeout…` | `rs` currency in prose (`1y…`, `19t…`); **no posts-level `rs` count** |
| `rupees` | 0 (timed out) | `Timeout…` | `rupees` in prose; **no posts-level count** |
| `attar companies` | **7** | `error=null` | `1xig6mc`, `1toxpyc`. **`query=attar company`** timed out |
| `attar company` | 0 (timed out) | `Timeout…` | see `attar companies` |
| `Atmor` | 0 in `01`; **not re-checked live** | `01` §4.2/§9 "keyword `Atmor` returned 0 posts + 0 comments"; `atmor.com` "Coming Soon" | **not found**; **not re-verified** |
| `Miniso House of Fragrance` | not found in `01`; **not re-checked live** | `01` §4.2/§9 | **not found** |

**Comments — `/api/comments/search?subreddit=DesiFragranceAddicts&body=<term>&limit=…`** (Postgres FTS, slower)

| `body` | observed count | status / error | example comment IDs (captured) |
|---|---|---|---|
| `Ajmal` | **100** (limit100); **25** (limit25); then `timeout` | mixed | `19tbz6yahn3sx`, `19tbrzcql85qc`, `19tbnczjkfs3l`. **`01`** |
| `Beardo` | **25** (capped); then `timeout`; then **25** | mixed | `19tbsxmxj4nvm`, `19t7cfqtkyuas`, `19t5ol732lsgw`. **`01`** |
| `Bella Vita` | **25** (capped); then `timeout`; then **25** | mixed | `19tbsxmxj4nvm`, `19tbiy4bobgec`. **`01` prior `body=Bella Vita`→5** |
| `Bla bli Blu` | **25** (capped); then `timeout` | mixed | `19tbsxmxj4nvm`, `19tbs4ykhd7mo`. **`01`** |
| `EM5` | **100** (limit100); **25** (limit25) | `error=null` | `19ta002mml943`, `19ta0pwxggh9d`. **`01`** |
| `VR7` | 0 (timed out) | `Timeout…` | post-level `1xuapi6`; **`01`** |
| `Miniso` | 0 (timed out) | `Timeout…` | post-level `1y6yo0f`,`1x2ozqk`; **`01`** |
| `attar` | **100** (limit100); **25** (limit25) | `error=null` | `19tbnogmq6n0i`, `19tbky36d63xf`. **`01`** |
| `ittar` | 0 (timed out) | `Timeout…` | post-level `1x8sy57`,`1wyuosg`; **`01`** |
| `oil-based perfume` | 0 (timed out) | `Timeout…` | `oil-based` in prose (`1y6pi3k`); no exact phrase count |
| `roll-on` / `rollon` | 0 (timed out) | `Timeout…` | **`rollon`** title (`1y6pi3k`); `roll-on` query timed out; no clean count |
| `₹` | 0 (timed out) | `Timeout…` | ₹ present in comments (e.g. `19ta002mml943`); no exact count |
| `INR` | **25** (capped); then `timeout` | mixed | `19t4jso65xkpw` ("30K INR"), `19tb9kemhnezm`. **`01`** |
| `rs` | **100** (limit100); **25** (limit25) | `error=null` | `19tbxmrkanjvm` ("Rs. 250"), `19tbjler8du5e` ("300 rs"). `700rs/100ml` appears in `19t7cfqtkyuas` (via `body=Beardo`, not `body=rs`; `700rs` not a `rs` token, §2.2 note) |
| `Rs` | **100** (limit100) | `error=null` | same as `rs` (FTS case-insensitive; `Rs.`) |
| `rupees` | **25** (capped); then `timeout` | mixed | `19tbcoue2z24k`, `19t9qvhoety80`. **`01`** |
| `Attar companies` / `attar company` | 0 (timed out) | `Timeout…` | posts `query=attar companies`→**7**; `1toxpyc` |

**Aggregation probe.** `/api/comments/search/aggregate?aggregate=created_utc&frequency=year&subreddit=…&body=Ajmal&after=2021-09-23` → first `{"error":"At least one of 'before' or 'after' must be set"}`, then with `after` → `{"error":"Timeout. Maybe slow down a bit"}`. **Exact totals not obtainable** for keyword-filtered active-subreddit queries here. (Unfiltered subreddit totals **are** obtainable from `_meta`, §2.1.) 

**`rs` matching note.** FTS `websearch_to_tsquery('rs')` matches the **word `rs`** (`rs`,`Rs`,`Rs.`,`rs`, …), **not** substrings inside `worst`; **but** `700rs`/`700rs/100ml` (no space) is a different token and would **not** match `body=rs`. **Currency vs. non-currency `rs` can't be separated by query alone; post-filter needed.** (Captured `rs` examples are currency; **not** proven exclusive.) 

### 2.3 Concrete real snippets (verbatim; IDs; short) — 2-3+ per requirement

> **Scope note (honesty + legality).** These are **short verbatim excerpts captured for evidence in this internal research note**, **not** cleared for reuse. Arctic Shift grants **no license**; Reddit user content is **© each user**; **no verbatim republishing** in the perfume demo; **honor removals**; recommended demo practice is **derived, non-verbatim signals only** (§4.2, §5.2). Snippets are short, attributed, non-commercial, and **`[…]`-elided**; **not** full reviews. 

1. **Post `1y7qrtx`** (r/DesiFragranceAddicts, author `Lanky_Meat_1805`, created_utc **1795885104**, flair **Review**, score **21**, num_comments **12**, `is_self=false`, `removed_by_category=null`, `retrieved_on=1795885118`, `_meta.retrieved_2nd_on=1795906708`, `name=t3_1y7qrtx`, `subreddit_id=t5_52t40p`, permalink `/r/DesiFragranceAddicts/comments/1y7qrtx/trying_indian_perfume_brands_part_3_bla_bli_blu/`, url `https://i.redd.it/…jpeg`).
   - **title:** *"Trying Indian perfume brands Part 3 - Bla bli Blu."*
   - **selftext:** *"Went to Bua’s house and found these. Negatives - They should change the name of the company from Bla bli blu to Gu Gu Gu. Positives - This reminded me of my childhood though. When I was young… I’d fallen into a Tabela full of cows and their dung. And that’s what this Bla bli Blu reminded me of today, my childhood and cow shit."* (`[…]` elided; verbatim fragments; **not for verbatim reuse**, §4.)
2. **Comment `19ta002mml943`** (`name=t1_19ta002mml943`, `link_id=t3_1y6xdhl`, `parent_id=t3_1y6xdhl`, author `BrutalDevil111`, created_utc **1795799561**, score **-4**, `retrieved_on=1795806009`, `_meta.retrieved_2nd_on=1795883183`). **Brand + clone + INR + prose + unverified claims:**
   *"Kayaan Classic replicates the same scent for **₹3000** now. You may try **EM5 Homme Intense** and its also close, costs just **₹499**. The original is now costing around **₹14,000** or so. Hence, you can get this expensive experience for cheaper nowadays."*
3. **Comment `19t7cfqtkyuas`** (`link_id=t3_1y5hqu9`, author `ommiiiii`, created_utc **1795671006**, score **1**, `retrieved_on=1795688568`, `_meta=null`). **Beardo + price-per-100ml + lasting review:**
   *"After trying all the premium perfumes of **Beardo**, all I can say is that the perfumes are good (except Blue Blood) but they should be ideally priced at around **700rs/100ml**. The primary issue with them is the lasting, all of the excluding Blue Blood tapped out at the **5 hour** mark."*
4. **Post `1y6pi3k`** (author `Additional_Island553`, created_utc **1795773241**, flair **Advice**). **Attar + roll-on + oil-based + maceration:**
   - **title:** *"Attar rollon Maceration"*
   - **selftext:** *"Do attars require maceration? Since they are **oil-based**, is it necessary to let them rest for maceration?"* (`rollon` title variant; `roll-on` query timed out; **no structured attar field**.)
5. **Post `1y6n71c`** (author `chanderggs`, created_utc **1795764321**, flair **Advice**). **INR + recommendation template + notes:**
   - **title:** *"Female best perfume near **INR 1000** having good longevity and projection."*
   - **selftext:** *"Budget: **INR 1000** or nearby / Age: 35 / Gender: Female / Preferred Notes: Rose, jasmine, bergamot, vanilla, sandalwood, and musk / Occasion: Daily / Weather: Hot/Summe…"* (`[…]`; template §2.1; `1y6n71c`.)
6. **Post `1xuapi6`** (author `bittu_perfume_addict`, created_utc **1794483998**, flair **Discuss**, `name=t3_1xuapi6`, **`selftext="[removed]"`**). **Multi-brand + VR7 + removal:**
   - **title:** *"My Diwali Budget Perfume Collection — **Ajmal, Beardo, EM5, Bella Vita & VR7 Fragrance** | Mini Reviews + AMA."* (selftext **removed**; §4 removal handling.)
7. **Post `1toxpyc`** (author `amj2202`, created_utc **1779864969**, flair **Advice**). **Attar companies + attar-brand names + IFRA-natural:**
   - **title:** *"Attar companies that are known for 100% natural attars?"*
   - **selftext:** *"…I have come across **Kannauj Attars, Raahi Perfumes, Hasan Oud, MD Yakoob, Gulabsingh Jormal, Ajmal**. Which of these cater to what I'm looking for? **Ajmal claims IFRA compliance, but that surely doesn't mean natural.**…"* 
8. **Comment `19tbcoue2z24k`** (`link_id=t3_1y7gw06`, author `Cool_Opening_2490`, created_utc **1795865057**). *"Habibi brand clones it 90% for **4000 rupees**."* 
9. **Comment `19t9qvhoety80`** (`link_id=t3_1y695it`, author `Impressive_Couple345`, created_utc **1795787283**). *"Which one smell like this? In **150 rupees**."* 
10. **Comment `19tbxmrkanjvm`** (`link_id=t3_1y7h8fc`, author `smwln`, created_utc **1795893228**). *"…not to dismiss the originals based on a **Rs. 250** comparison…"* 
11. **Comment `19t4jso65xkpw`** (`link_id=t3_1y4fxjt`, author `MinimumMedicine4436`, created_utc **1795535623**). *"Full bottle price ? **30K INR** ?"* 
12. **Comment `19tbsxmxj4nvm`** (`link_id=t3_1y7qrtx`, author `acnologiarn`, created_utc **1795886909**). *"is there a single indian house thats actually worth it? **bla bli blu, beardo, bella vita, that poets of tokyo house**, these all seem like such scams."* (also surfaces **Poets of Tokyo**, **sentiment skepticism**; `01`.)

### 2.4 Brand coverage (observed; aliases; retailer; no normalization)

| Brand (task) | Posts `query=` observed | Comments `body=` observed | Aliases / notes observed | Retailer/context tokens seen |
|---|---|---|---|---|
| **Ajmal** | timeout; verified at post `1xuapi6`,`1toxpyc`; `01` | capped (100/25); timeouts; ex. `19tbz6yahn3sx`,`19tbrzcql85qc`,`19tbnczjkfs3l` | `Ajmal`; **Ajmal claims IFRA compliance ≠ natural** (`1toxpyc`); Ajmal bakhoor/dakhoon; **Kannauj Attars** listed alongside | Myntra/Nykaa/Flipkart (`01`) |
| **Beardo** | timeout; `1xuapi6`; `01` | capped 25; timeouts; ex. `19tbsxmxj4nvm`,`19t7cfqtkyuas`,`19t5ol732lsgw` | `Beardo`; **Beardo G&T**; **Blue Blood** exception; **700rs/100ml**; lasting ~5h; **Myntra** "Beardo going weirdo with prices" (`01`) | Myntra; `01` |
| **Bella Vita** | **100**; ex. `1y6ukq7`,`1y4e1mo`; `1xuapi6` | capped 25; ex. `19tbsxmxj4nvm`,`19tbiy4bobgec` | **Bella Vita Luxury**; **attars+perfumes**; "white labelled product by same company who makes bella vita"; scam-skepticism (`01`,`19tbsxmxj4nvm`); **under ₹300** (`1y6ukq7`) | Bella Vita Shopify (retailer `01`); `01` |
| **Bla bli Blu** | **100**; ex. `1y7qrtx`,`1y4y24z` | capped 25; ex. `19tbsxmxj4nvm`,`19tbs4ykhd7mo` | **`Bal bli blu`** variant; series **"Trying Indian perfume brands Part N"**; renamed "Gu Gu Gu" joke; **`borntostandout`** mention (`19tbs4ykhd7mo`); "lemony" (`01`) | in-person; `01` |
| **EM5** | **100**; ex. `1y6uyxd`,`1y675bs` | **100**/25; ex. `19ta002mml943`,`19ta0pwxggh9d` | `em5`; **EM5 Homme Intense**; **clones of designer**; **₹499**; `1xuapi6`; **millennial perfumes** comparison (`1y675bs`) | `01` |
| **VR7** | **1**; `1xuapi6` `[removed]` | timeouts | **VR7 Fragrance**; `1xuapi6`; `01` | `01` |
| **Miniso** | **100**; ex. `1y6yo0f`,`1x2ozqk` | timeouts | **MINISO**; **Miniso Miss Charm Romance**; **Miniso Dear True Love**; **candle→perfume dupe** (`1y6yo0f`,`1x2ozqk`); **Miniso House of Fragrance NOT found** | `miniso.com` (`01`, not rechecked); `01` |
| **Attar companies** | **7** `query=attar companies`; `query=attar company` timeout | timeouts | **Kannauj Attars, Raahi Perfumes, Hasan Oud, MD Yakoob, Gulabsingh Jormal, Ajmal** (`1toxpyc`); **Al-Maham, The DUA Brand, The Sentinel Attar** (`1xig6mc`); **100% natural / IFRA** claims | `01`; `1xig6mc` |

**Not found / not verified.** **Atmor** keyword → 0 (`01`, not re-checked); `atmor.com` "Coming Soon" (`01`); **"Miniso House of Fragrance"** distinct Indian brand **not found** (`01`, not re-checked); **no structured Indian-brand field**; **no brand registry in Arctic Shift**; **no authoritative brand-normalization map**. 

### 2.5 INR token coverage (observed; not structured)

- **`₹` (U+20B9):** present in real prose: `₹300` (`1y6ukq7` title), `₹2,000` (`1y6uyxd` `₹2,000` + `under 2k`), `₹3000`,`₹499`,`₹14,000` (`19ta002mml943`), `under ₹300` (`1y6ukq7`); **`01` §4.2 `₹10k+`,`₹5,000`**. **Dedicated `query=₹`/`body=₹` timed out; no exact `₹`-only count; `₹3000` vs `₹ 3000`; FTS tokenization unverified.**
- **`INR`:** posts `query=INR`→**100**; comments `body=INR`→**25**; `INR 1000`,`INR 1000`,`30K INR`,`INR` near `1000`, `INR` in title `1y6n71c`, comment `19t4jso65xkpw`,`19tb9kemhnezm`. 
- **`rs` / `Rs` / `Rs.`:** comments `body=rs`→**100**, `body=Rs`→**100**; captured `Rs. 250`,`300 rs` (`rs`-matching); **`700rs/100ml`** (`19t7cfqtkyuas`, captured via `body=Beardo`, **not** a `body=rs` hit); `150 rupees`,`4000 rupees` are `rupees` not `rs`; posts `query=rs` timeout; **standalone-`rs` vs `700rs` token nuance; not currency-exclusive**. 
- **`rupees`:** comments `body=rupees`→**25**; `4000 rupees`,`150 rupees`; posts timeout. 
- **Shorthand `K`/`k`:** `2k`,`under 2k`,`30K INR`, **`01` `₹10k+`,`₹5,000`,`₹10k+`**; **not separated**. 
- **Price contexts:** `price`,`cost`,`priced`,`budget`,`Budget:`,`under ₹X`,`for X`,`X/100ml`,`X/10ml`,`X/100ml`,`Xml`,`10ml/100ml`,**retailer** (Myntra, Nykaa, Flipkart, Amazon.in, Ajmal, Bella Vita, …), **EMI/UPI** (`01` §4.2), **`deal`,`legit check`,`dupe`,`clone`,`inspired`,`scam`,`sarcasm`,`not verified`**. **No structured amount+currency+size+retailer field.** 

### 2.6 Attar term coverage (observed; variants)

- **`attar`:** posts **100**; comments **100**/25; ex. `1y7kz4o`,`1y6pi3k`,`19tbnogmq6n0i`,`19tbky36d63xf`. 
- **`ittar`:** posts **100** once then timeout; comments timeouts; ex. `1x8sy57`,`1wyuosg`. 
- **`oil-based perfume` / `oil-based`:** phrase query timeout; **`oil-based` string present in prose** (`1y6pi3k` selftext; FTS hyphen-splitting unverified here); **no exact `oil-based perfume` phrase count**. 
- **`roll-on` / `rollon`:** query timeouts; **variant `rollon`** (`1y6pi3k` title); `roll-on` query timed out; **`1y6pi3k` "Attar rollon Maceration" + maceration**; `1wyuosg`. 
- **Attar-related prose:** **alcohol-free** (Khuloud; `1xig6mc`), **maceration**, **oil-based**, **rollon/roll-on**, **bakhoor/dakhoon**, **Ajmal claims IFRA / not natural**, **PSA don't use ittar on clothes** (`1wyuosg`), **attar vs perfume**, **100% natural attars** (`1toxpyc`). **No attar flag / no structured attar field.** 

### 2.7 How much structured-ish data can actually be extracted (honest assessment)

**Reliable structured fields (from real returned objects, §2.1):** `id`,`name`(`t3_`/`t1_`),`subreddit`,`subreddit_id`,`author`,`author_fullname`,`author_flair_text`,`created_utc`,`edited`,`score`/`ups`,`num_comments`,`link_flair_text`,`is_self`,`url`,`permalink`,`removed_by_category`,`retrieved_on`,`_meta.*`,`selftext`,`body`,`link_id`,`parent_id`,`title`,`link_flair_*`. **Always available**; safe. 

**NOT structured (must extract + normalize; not guaranteed):**
- **Brand:** only in prose; **no brand field**; **aliases** (`Bal bli blu`/`Bla bli Blu`; `bella vita`/`Bella Vita Luxury`; `em5`/`EM5`; `MINISO`; `VR7`/`VR7 Fragrance`; `attar`/`ittar`; `Bua's`; `Kayaan Classic` clone vs `EM5`; `Poets of Tokyo`; `Wisal`; `Al-Maham`…); **no canonical brand map**; **no Indian-brand flag**; **no retailer field**; **no attar flag**; brand often in **title** (Review/Deal rules, `1xuapi6`) but also comments + mixed lists. 
- **Price:** only prose; **no amount+currency+size+retailer structured field**; tokens **₹/INR/Rs/Rs./rs/rupees/K/k**, commas, `/100ml`,`/10ml`,**`700rs/100ml`**, shorthand `2k`/`30K`, `Budget:`, **`under X`**, questions, **sarcasm**, **dupes/clones**, **unverified/`legit check`**, **sales**; **no clean numeric price**; **sale posts not allowed on sub but prices discussed**; `01`. 
- **Review/sentiment:** **no rating field**; **community `score` ≠ sentiment**; sentiment in prose; **no accuracy guarantee**; **no scent-notes schema** (notes in prose; not course-taught CJK/notes normalization); flairs **Review/SOTD/Advice/Discuss/Legit check/Deal** (+emoji); **`[deleted]`/`[removed]`/`removed_by_category`/`_meta.was_deleted_later`**. 
- **Recommendation template** `Budget/Age/Gender/Preferred Notes/Occasion/Weather` (`1y6n71c`, §2.1) is **parseable** but optional. 

**What a realistic bounded EXPERIMENTAL extraction would produce (derived, non-verbatim):** per post/comment `source_id`,`source_kind`,`permalink`,`created_utc`,`score`,`flair`, `brand_mentions[]`, `brand_alias_normalized`, `is_indian_brand`, `is_attar|ittar|oil_based|roll_on`, `price_mentions[] {amount,currency=INR,tokens,bottle_ml,retailer,raw_span}`, `sentiment_label`, `is_dupe_clone`, `is_unverified_legit_check`, `is_sale`, `removed` — **not** raw user text. 

**Quality caveats (honest eval; 04 §4).** **Recall** imperfect: keyword search **not supported on very active subs**; **timeouts**; **non-determinism under load**; **variant spellings**; **`rs` token vs `700rs`**; **₹ tokenization**; **AND semantics**; doc "**not guaranteed**"; **"not supported" vs doc says 'fast'**; **`limit` cap**; **no total counts** for filtered queries; **36h freshness**; **`[deleted]`/`[removed]`.** **Precision** imperfect: sarcasm; `scam` claims; dupe/clone vs original; **sales**; **unverified pricing**; **question vs purchase**. Use **Recall@k / appropriate-abstention** honest eval (course 04 §4.4), **no leakage**, **two-stage** retrieval-vs-answer, **no commercial claim**. 

**And legality caps everything (§4):** extracted structured signals must remain **EXPERIMENTAL**, **non-commercial**, **no AI training**, **no verbatim republishing**, **honor removals**. 

---

## 3. Part 2 — Ready-made "INR/attar" datasets: GitHub / Hugging Face / Kaggle (exact URLs + results)

**Honesty.** Exact queries run; `total_count`/`count` read; **not downloaded**; **fields/rows verified only where stated**; **"not found" explicit**; **substring noise separated**; **no fabrication**. Kaggle listing anonymous; **download needs Kaggle account+token (not verified; nothing downloaded)**; HF `datasets-server` read; GitHub unauth (rate limits §0). 

### 3.1 GitHub REST `api.github.com/search/repositories`

**(a) `GET https://api.github.com/search/repositories?q=attar+dataset`** → HTTP 200, **`total_count=1`.**
- `boradpreet/Heart_Attarck_Dataset` (`https://github.com/boradpreet/Heart_Attarck_Dataset`) — *"Here we are predict the Patient come Heart Attack or Not"*; **NOT perfume/attar**; matches substring **"attar" in "Heart_Attarck"**; **no license**; 0★; created/pushed 2024-08-31. 
- **Verdict: NOT FOUND** for attar-perfume/INR. 

**(b) `GET https://api.github.com/search/repositories?q=indian+perfume`** → HTTP 200, **`total_count=15`.** Relevant inspection (rest are apps/stores/prototypes, not clean datasets; most **no license**):
- `bahoff1205-cyber/parkavenue` — "indian perfume brands"; **no license**; 2026-11-19.
- `sheikadnan/perfume-brand-website` — Indian perfume brand **e-commerce + Razorpay**; **MIT**; **website, not dataset**; 2026-10-06.
- `FineFur/Saurabhya-A-perfume-project` — MERN e-commerce; no license; 2026-09-16.
- `slvandana6/aromakart-perfume-sales-analytics` — **fictional** Indian perfume e-commerce analytics; no license; 2026-10-04.
- `JaneshS/decant-finder` — cheapest perfume **decants from Indian sellers**; no license; 2026-10-26.
- `infokhuloud-dotcom/khuloud-fragrance-data` — **Khuloud own-brand open data; CC BY 4.0; INR + attar; see §3.1.1.**
- `dhanashreehampiholi/End-to-end-case-analysis-on-Perception-of-Indian-consumers-towards-perfumes-and-fragrances` — case analysis; no license; 2024-01-25.
- `sparrow313/Perfume_project` — "database of perfumes… for people in India… Indian climatic conditions"; no license; 2024-07-21. 
- `SubhojitDevOps/indian-instincts-landing`, `CouldAI-Agent/…French Perfume…`, `fatma-elshall/Ecommerce_womenFashion_EDA` (30k women-fashion incl perfumes, **not perfume-only**), `suhealsyed/pandas_project1` (same 30k, **not perfume-only**), `bl26sriparna-lab/SEVEN`, `hp-pishori/sparsh-gandha-3d`, `socialtoapall/…NEET…`. 
- **Verdict: NO clean ready-made general INR/attar dataset; only single-brand own-brand CC BY 4.0 Khuloud.** 

**(c) `GET https://api.github.com/search/repositories?q=perfume+INR`** → HTTP 200, **`total_count=0`.** **NOT FOUND.** 

**(d) Related `GET ...?q=PerfumeDB`** → `total_count=4`, no license/stale (`schappell02/perfumeDB`, BPAL scrape, **not INR/attar**) (`01` §5.3); **not re-checked this session**; **not relevant to INR/attar**. 

#### 3.1.1 Khuloud `infokhuloud-dotcom/khuloud-fragrance-data` (the one real INR+attar find) — verified

- **Repo:** `https://github.com/infokhuloud-dotcom/khuloud-fragrance-data`. 
- **License:** **CC BY 4.0.** `LICENSE` (341 B, HTTP 200) verbatim: *"Creative Commons Attribution 4.0 International (CC BY 4.0). Copyright (c) 2026 Khuloud Perfumes (https://khuloudperfumes.com). You are free to share and adapt this data for any purpose, provided you give appropriate credit to Khuloud Perfumes and link to the license. Full license text: https://creativecommons.org/licenses/by/4.0/legalcode."* README *"published under CC BY 4.0… free to reuse with attribution"* + `meta.license="CC BY 4.0"`. **Caveat:** GitHub `/repos` `license` field = **`"Other"` / `spdx_id=NOASSERTION`** (auto-detection), **but the actual `LICENSE` text is unambiguous CC BY 4.0**; **copyright holder = Khuloud Perfumes** (single vendor; **own-brand data**). 
- **Files:** `data/khuloud-fragrances.json` (**11,033 B**; keys `meta`,`perfumes`,`attars`), `data/khuloud-fragrances.csv` (**4,318 B**; **perfumes only**), `README.md`, `LICENSE`, `_config.yml`. 
- **Row counts:** **`perfumes`=17, `attars`=6** (total 23). 
- **Perfume fields:** `name,brand,type,family,best_season,top_notes,heart_notes,base_notes,price_inr_10ml,price_inr_30ml,price_inr_100ml,url,note`. **Attar fields:** `name,brand,type,price_inr_6ml,price_inr_12ml,url`. `type` e.g. *"Perfume spray (Extrait strength, 40% perfume oil)"*, *"Attar (oil-based, alcohol-free)"*. **`meta`:** `brand=Khuloud Perfumes`,`country=India`,`city=New Delhi`,`website=https://khuloudperfumes.com`,`source="Product pages at khuloudperfumes.com"`,`as_of="2026-10-08"`,`license="CC BY 4.0"`. 
- **Currency:** **INR**; **prices numeric** (e.g. Citrus Reverence **₹599/₹1,199/₹2,999** perfume; attar **₹549/₹999**; verified `price_inr_*` floats; README INR tables). **Sizes 10/30/100 mL; attar 6/12 mL.** 
- **What it is NOT:** **no user reviews, no ratings, no sentiment, no verbatim prose; single-brand; own-brand marketing data; not a general Indian/attar corpus; not Reddit.** **Freshness:** `as_of 2026-10-08`; repo pushed **2026-10-08**. 
- **Verdict: `usable with conditions`** (CC BY 4.0 attribution; own-brand; verify against source; not representative; no reviews; combine carefully). 

### 3.2 Hugging Face `huggingface.co/api/datasets?search=`

- **`GET https://huggingface.co/api/datasets?search=attar`** → HTTP 200, **`count=14`.** **All substring noise; NO perfume-attar dataset.** Breakdown: `attardan/*` (username; LadderDS NER/ML datasets; `attardan/TrialPublicDataSet` tag `license:mit` but **`datasets-server` `/info` → `{"error":"The dataset is empty.","cause_exception":"EmptyDatasetError"...}`, `/first-rows`→`Not found.`;** `attardan/aatest*`,`aatta_LaddderNER`,`TestLadder`,`LadderNew`,`LadderDS_*`,`LadderDS_FULL/HALF/SAMPLE`), `attaran864/example`, `robert-attard3/lerobot_mujoco_so100*` (robotics; **matches `robert-attard3`**), `RayChang987/attar-zoo` (**chip-design/VLSI benchmark "attar-zoo"; `license:other`; NOT attar-perfume**). **No INR, no attar-perfume, no reviews. NOT FOUND.** 
- **`GET https://huggingface.co/api/datasets?search=indian+perfume`** → HTTP 200, **`count=0`. NOT FOUND.** 
- **`GET https://huggingface.co/api/datasets?search=perfumery`** → HTTP 200, **`count=0`. NOT FOUND.** 
- **`GET https://huggingface.co/api/datasets?search=ittar`** → **`count=0`. NOT FOUND.** 
- **(context) `?search=perfume`** returns many general perfume sets (e.g. `MrBob23/perfume-description`, `flossomniferus/fragrantica_corpus`, `doevent/perfume`, `10ml/*`, …; `01` §5.5) — **none INR/attar; many Fragrantica/Parfumo-derived provenance + `Unknown`/`NC` license; not checked here; not the task's queries.** 
- **License/freshness:** per-dataset `license:*` tag or `cardData.license`; many `Unknown`/no tag; `lastModified`; `downloads`,`likes`. No INR/attar here. 

### 3.3 Kaggle `www.kaggle.com/api/v1/datasets/list?search=`

- **`GET https://www.kaggle.com/api/v1/datasets/list?search=attar`** → HTTP 200, **`count=20`** (cap; substring noise; **NO perfume-attar**). Breakdown: COVID-CT (`maedemaftouni`,`mohammadrahimzadeh`,`hgunraj`,`hgunraj CC BY-NC-SA`,…), `jigsaw13/persian-poem-dataset`, **`waszabbyryugami/…` owner `Yoann Attar`**, `mdabbert/…kattar…`(**kattar** surname; Unknown), `attaralfiya/cars-data`(owner `Attar Alfiya`; Unknown), `fahd69/…`(owner `Fahd El Attar`; MIT), `hastiattar/…`(owner `Hasti Kazem Attar`; CC0/CC BY-SA), `mariaattar/fold2dataset`, `soniaattar/brain-tumor`, `osamaat3/…`(owner `Osama Al Attar`; MIT), `fabiodeponte/mattarella…`. **NOT FOUND.** 
- **`GET …?search=indian+perfume`** → **`count=0`. NOT FOUND.** 
- **`GET …?search=perfume+india`** → **`count=1`.** `priyanshubhaskar/perfume-and-psychology` (`https://www.kaggle.com/datasets/priyanshubhaskar/perfume-and-psychology`): *"Some of the important essential oil-bearing plants and their major components."*; **CC0: Public Domain**; **`totalBytes=7164`**; `lastUpdated=2025-11-14T11:03:00.467Z`; `downloadCount=1608`; `voteCount=35`; `ownerName=Priyanshu Bhaskar`. **NOT confirmed INR/attar; fields not verified; not clearly India-specific; download needs token; matched `perfume+india` query.** (`01` §5.4 lists it as `priyanshubhaskar/perfume-and-psychology` CC0.) 
- **`GET …?search=ittar`** → **`count=0`.** **`GET …?search=attar+perfume`** → **`count=0`. NOT FOUND.** 
- **(context `…?search=perfume`** returns perfume sets incl. CC0/CC BY-4.0/CC BY-NC-SA/Unknown; Fragrantica/Parfumo provenance risk; **not INR/attar**; `01` §5.4; not re-derived.) 
- **License/freshness:** per-dataset `licenseName`; many `Unknown`; `totalBytes`,`lastUpdated`,`downloadCount`,`voteCount`; **no NCR/attar INR clean set.** 

### 3.4 License analysis for any INR/attar dataset found

- **Khuloud:** **CC BY 4.0** clean, but **single-brand own-brand**, **no reviews**, **not representative**, attribution + link, verify source; **commercial-OK under CC BY 4.0 in principle** (but perfume brand marks/images separate; own-brand content © Khuloud). 
- **`priyanshubhaskar/perfume-and-psychology`:** **CC0** but **not confirmed INR/attar**; provenance/fields unverified; **download needs token**. 
- **Nothing else found.** 
- **Crucially:** the **INR/attar signals in Arctic Shift are NOT a dataset**; **user-generated Reddit content is NOT licensed** by Arctic Shift; **no clean INR/attar license** attaches; and even clean-licensed perfume sets elsewhere (Kaggle/HF) carry **provenance risk** (scraped Fragrantica/Parfumo whose ToS forbid copying) + per-dataset **NC/Unknown** (`01` §5.4/§5.5/§7; not the INR/attar claim). 

---

## 4. Part 3 — Legality / usability analysis

### 4.1 (a) What Arctic Shift actually grants

- **Unofficial third-party mirror**, **not** the official Reddit API, **not** a licensed dataset. Project text *"Making Reddit data accessible to researchers, moderators and everyone else."* **Data retrieved via the official Reddit API**, then archived + lightly modified + re-crawled 36h; **private/quarantined subs excluded**. 
- **NO LICENSE.** GitHub `license:null`; no `LICENSE`; README no license; site no license text; **Arctic Shift license text `unverified`.** It **grants no rights**; **no relicensing**; **no pass-through**; **no AI-training permission**; **no commercial permission**; **no warranty**; **no uptime/performance guarantee**; **no accuracy guarantee**; **no defined retention/SLA**. (`01` §4.3/§4.4/§9.) 
- **Removal process exists** (not a substitute for rights): **Google Form** `…/viewform?usp=sf_link`; check username at `/search`; contact email `arctic.shift.contact@gmail.com`; Discord; other-archive removal forms; honor `_meta.was_deleted_later`/`_meta.removal_type`/`[removed]`/`[deleted]`. **No SLA on timing stated.** 
- **You still owe Reddit's rules + per-user copyright + privacy + removals + Reddit's own policies.** The subreddit rules (§2.1) apply; **no sales**; **no manipulative marketing**; **anonymize**; **no promotion of scams/legit-check promotion** etc. Reddit itself can change policy / block; **unofficial tools are not immune.** 
- **Not scraping-clean.** Don't circumvent Arctic Shift **or** Reddit rate limits/access; don't bypass; honor robots/ToS; **official unauth `.json`→403**; **official API needs OAuth**. **Using Arctic Shift ≠ permission.** 
- **Not "no scraping against ToS" cleared.** The *safer* path is **official Reddit Data API** (§4.5). 

### 4.2 (b) Is using Arctic Shift content for a **course demo** as **review evidence** defensible? Under what conditions?

**Defensible ONLY as a tightly-scoped, non-commercial, EXPERIMENTAL evidence layer — NOT as a licensed dataset.** Concretely it can support **grounding/abstention + honest `Recall@k` eval** (course 04 §4.4) **if** all conditions below hold; it cannot support **AI training**, **verbatim republishing**, **commercial** claims, or **official-endorsement**. **Course honesty applies but does not erase Reddit legal obligations; course does not teach CJK/INR; commercial-ranking validation is experimental.** 

**Required conditions (all):**
1. **No license → assume all rights reserved + user copyright; get nothing from Arctic Shift.** Keep **EXPERIMENTAL**; document provenance; no claim Arctic Shift/Reddit endorses; no claim "licensed dataset."
2. **No AI training / no fine-tuning** on user content; **no embeddings trained on user content**; no building a shareable trained artifact; **no using user content to train any ML/AI model without express rightsholder permission** (Reddit Data API Terms verbatim §4.4). **If you build a local retrieval index over verbatim user text, treat it conservatively; prefer derived signals.** The task's safe pattern is **derived-only**.
3. **No verbatim republishing** of user reviews; no re-hosting user text; no bulk redistribution; minimal short attributed excerpts only if strictly necessary; **not for commercial**; no modification/adaptation beyond formatting. (Reddit Data API license in §4.5 is only to display in-app to app users via official API — **not** via Arctic Shift, **not** sublicensable; Arctic Shift grants nothing.)
4. **Attribution + provenance:** keep `source=Arctic Shift/r/DesiFragranceAddicts`, `id`,`permalink`,`author`(handle, **not** doxxing),`created_utc`,`score`,`flair`,`retrieved_on`,`_meta`; don't imply official endorsement; **label model output as generated/derived**; keep evidence separate from instruction.
5. **Honor removals/deletions + freshness:** re-scan + purge `[deleted]`/`[removed]`,`removed_by_category`,`_meta.was_deleted_later`,`_meta.removal_type`; honor **Arctic Shift removal form** + Reddit removal escalation; **delete removed content**; **routinely delete stored user data/content (48h recommendation per `01` §4.4 + task; Data API Terms retention says immediately delete what's not required, §4.4)**; re-check before reuse; honor **Reddit account-deletion** (delete `t2_*` + identifiers; `01`); 36h data currency.
6. **No commercial use** without **separate written agreement with Reddit**; no selling/sublicensing; no deriving revenue; no paid product built on user content; **commercial perfume demo/claims not covered**; subreddit no-sales rules. 
7. **Respect source ToS + rate limits + scope:** documented endpoints; no circumvent; **429/timeout backoff**; polite; no excessive calls; no `websearch`-429 workaround; honest eval; no fabricated reviews; **abstain** when evidence insufficient; keep derived signals only; keep **EXPERIMENTAL + non-commercial**; don't claim course-taught INR/CJK. 
8. **Safe handling:** no PII/anonymize; no republishing usernames; no legal/medical/allergy/safety guarantees; `1y7qrtx`-style sensitive prose not reused. 

**If you need clean legal footing for a course demo, prefer official Reddit API (§4.5) or a clean-licensed dataset (Khuloud CC BY 4.0, etc.) — still no AI-training without rightsholder permission + no commercial + honor removals.** 

### 4.3 (c) Do any INR/attar datasets have clean licenses?

- **Khuloud `khuloud-fragrance-data`: CC BY 4.0 — clean, but single-brand own-brand, no reviews, attribution.** (§3.1.1.) 
- **`priyanshubhaskar/perfume-and-psychology` (Kaggle `perfume+india` hit): CC0 — but not confirmed INR/attar; provenance/fields unverified; download needs token.** 
- **No ready-made general INR/attar dataset found (NOT FOUND §3).** 
- **Arctic Shift INR/attar prose: NOT licensed (§4.1).** 
- **Any other perfume Kaggle/HF sets are separate from the INR/attar claim; per-dataset license + provenance risk; not assessed here.** 

### 4.4 Reddit rules + subreddit rules that matter

- **Reddit User Agreement + Public Content Policy + Developer Terms + Data API Terms + Responsible Builder Policy**; user content © users; Reddit owns nothing user-created; honor **Reddit Rules** + **subreddit rules** (§2.1). 
- **Subreddit-specific:** no sales; no seller feedback/recommendation; no manipulative marketing/self-promotion/deceptive practices; no legit-scam promotion; specific titles; **no verbatim shelfie/unreviewed**; anonymize; no transaction promotion; no asking for money; **reviews must include fragrance name**; **"Sale…not allowed"** even though **prices discussed**; community not liable. **Prices/deals in posts are user claims, not verified, not licensed.** 

### 4.4.1 Reddit **Data API Terms** verbatim anchors (live HTTP 200 `https://www.redditinc.com/policies/data-api-terms`, fetched 2026-11-29; short excerpts)

- **User Content owned by Users, not Reddit.** *"Subject to your complete and ongoing compliance… Reddit grants you a **non-exclusive, non-transferable, non-sublicensable, and revocable license** to copy and display the User Content using the Data API **solely**…to develop, deploy, distribute, and run your App to your App Users. You may not modify the User Content except to format it for such display… Except as expressly permitted by this section, **no other rights or licenses are granted or implied, including any right to use User Content for other purposes, such as for training a machine learning or AI model, without the express permission of rightsholders in the applicable User Content.**"* (**Note:** this grant is via the **official Data API**, **not** Arctic Shift.) 
- **§2.5 Removals:** *"You may receive notices or requests to remove User Content pursuant to the Reddit Rules. You will escalate these requests to Reddit…"* 
- **Access:** *"only access…using Access Info…You must use the Access Info…you will **not misrepresent or mask either the user agent or OAuth identity.**"* 
- **Commercial:** *"Reddit reserves the right to charge fees…If you are interested in using the Data APIs for **commercial purposes**, **research in excess of rate limits**, or **any use that is not expressly permitted**…**separate agreement with Reddit.**"* 
- **Prohibited (verbatim incl.):** *"use the Data APIs to encourage or promote illegal activity or violation of third party rights (**including using User Content to train a machine learning or AI model without the express permission of rightsholders in the applicable User Content**);"* *"**circumvent or exceed limitations on calls…**"*; *"interfere with, modify, disrupt, or disable…**defeat, avoid, bypass…any software protection or monitoring mechanism**;"* *"**sell, lease, or sublicense the Data APIs…or derive revenues…unless…express written approval from Reddit;**"* *"**use or retain any User Content…beyond your approved use case, and you must immediately delete any data not required for it;**"* 
- **Termination:** *"immediately stop using…**delete any cached or stored User Content**…stop any further distribution…**This includes any data or models that were derived from User Content…**"* 
- **Rate limits (Reddit Data API Wiki; `01` §4.3 + task; Wiki not re-fetched live, support.reddithelp.com 403):** **100 QPM per OAuth client id**, averaged over **10 min**; `X-Ratelimit-Used/Remaining/Reset`; *"Traffic not using OAuth or login credentials will be blocked"*; `user agent <platform>:<app ID>:<version> (by /u/<user>)`, never lie; **no AI training**; **delete removed**; **"strongly recommend routinely deleting any stored user data and content within **48 hours**"**; **"retention of content and data that has been deleted… is a violation"**; *"You must remove any user content in your possession that has been deleted from Reddit…"*; deleted accounts → delete `t2_*`. **"commercial…separate agreement."** 
- **Responsible Builder Policy** (`support.reddithelp.com/…42728983564564`, **403 here**; `01` §4.3 + task): new **approval process** for new OAuth tokens; responsible use. **Developer Terms** (`www.redditinc.com/policies/developer-terms`, **200**) + **Public Content Policy** (`support.reddithelp.com/…26410290525844`, **403 here**; `01` + task) + contact. 

### 4.5 Official Reddit Data API vs. Arctic Shift

| | **Arctic Shift** | **Official Reddit Data API** |
|---|---|---|
| **Official?** | **No — unofficial mirror** | **Yes** |
| **Auth** | **No auth** | **OAuth2 required**; **not** unauth `.json`; **Responsible Builder approval**; no OAuth→blocked; don't misrepresent UA/identity |
| **License** | **None** | **Limited revocable non-sublicensable license to display in-app**; **no AI-training**; **no commercial** w/o separate agreement |
| **Rate limits** | 429 + dynamic + timeouts; no guarantee | **100 QPM/10-min** + `X-Ratelimit-*`; no exceeding; can be blocked |
| **Removal** | form + contact; `_meta` | §2.5 removals; delete removed; **48h**; immediate delete on termination incl. derived |
| **Coverage** | ~118k+1.39M snapshot; best-effort keyword on active sub; timeouts | live; keyword search limits; no snapshot dumps here |
| **Legal safe path?** | **No** (no license; EXPERIMENTAL) | **Better**, still no AI-training + no-commercial + honor-removals; not a licensed dataset |

---

## 5. Part 4 — Verdicts per candidate + specific guardrails for the perfume demo

### 5.1 Verdict scale
`usable` / `usable with conditions` / `not usable` / `not found`. 

| Candidate | Verdict | Reasons / conditions |
|---|---|---|
| **Arctic Shift + r/DesiFragranceAddicts (Indian review evidence)** | **usable with conditions** (**EXPERIMENTAL**; **not clean-licensed**) | Exists; large; Indian-brand + INR + attar + review prose extractable; **no license**; no AI-training; no verbatim republish; no commercial; honor removals; keyword search best-effort + timeouts; normalization; honest eval; keep EXPERIMENTAL. **Not course-taught INR/CJK.** |
| **Arctic Shift for AI training / fine-tuning** | **not usable** | no rightsholder permission; no license. |
| **Arctic Shift verbatim republishing / re-hosting user reviews** | **not usable** | user copyright + no license + removals; no verbatim; attribution insufficient. |
| **Arctic Shift commercial use** | **not usable** (without separate written Reddit agreement + Arctic Shift terms review + user rights) | no commercial; no sublicense; no revenue; subreddit no-sales. |
| **Arctic Shift `₹/INR/rs/rupees` + brand/price as a *structured* dataset** | **usable with conditions** (as **derived non-verbatim** signals only) / **not usable** as raw | no structured fields; extract + normalize; sarcasm/unverified/dupe; recall; not licensed; not course-taught; EXPERIMENTAL. |
| **Arctic Shift attar/ittar/oil-based/roll-on** | **usable with conditions** (derived flag only) | term variants; no attar field; `rollon` vs `roll-on`; maceration/alcohol-free prose; not licensed; EXPERIMENTAL. |
| **Official Reddit Data API (OAuth)** | **usable with conditions** | OAuth + Responsible Builder approval + UA; 100 QPM; no AI-training; no verbatim; no commercial w/o agreement; honor removals/48h; limited license; **not a licensed dataset**; preferred over Arctic Shift. |
| **Unofficial reddit `.json` / HTML scraping** | **not usable** | `.json`→403; anti-bot; against ToS; `01`. |
| **Ready-made general "INR" dataset (GitHub/HF/Kaggle)** | **not found** | explicit 0; `01`. |
| **Ready-made general "attar" perfume dataset (GitHub/HF/Kaggle)** | **not found** | only substring noise; `01`. |
| **Khuloud `khuloud-fragrance-data` (GitHub)** | **usable with conditions** | **CC BY 4.0** attribution; **single-brand own-brand**; **17 perfumes + 6 attars**; **INR**; no reviews; `as_of 2026-10-08`; verify source. |
| **Kaggle `priyanshubhaskar/perfume-and-psychology`** | **usable with conditions** / **not confirmed INR/attar** | CC0; ~7 KB; lastUpdated 2025-11-14; **fields unverified; not confirmed India/INR/attar; download needs token.** |
| **`attardan/TrialPublicDataSet` (HF)** | **not usable** | tagged `license:mit` but **dataset empty**; no perfume. |
| **`RayChang987/attar-zoo` (HF)** | **not usable** | **chip-design** not perfume; `license:other`. |
| **`boradpreet/Heart_Attarck_Dataset` (GitHub)** | **not usable** | **heart attack** not attar; substring; no license. |
| **`Atmor` / `Miniso House of Fragrance` (attar brands)** | **not found** in this subreddit; retailer not live (`01`); **not re-checked live** | `Atmor`→0; `atmor.com` coming-soon; `Miniso House of Fragrance` not found. |
| **nosetime / Fragrantica / Parfumo / Nykaa / etc. (Indian source alternatives)** | **not usable** / not part of claim | `01` §3/§4/§5/§7; login-gated/ToS/Cloudflare/403/429; **not re-derived here**. |

### 5.2 Specific guardrails for the perfume demo (MUST)

1. **EXPERIMENTAL.** Label "experimental, not course-taught, not licensed, not official, not verified." No `[COURSE-STANDARD]`. **CJK/INR not course-taught (04 §4.3 #2/#14 + task).** 
2. **No commercial claim.** No commercial ranking accuracy, no pricing truth, no "best buy," no medical/allergy/safety, no official endorsement, no inventory; commercial use needs separate written agreement + rights clearance. **No commercial republication.** 
3. **No AI training.** No fine-tuning/training on Reddit user content; no trained artifact; no user-content embeddings trained on users. **Derived-only.** 
4. **No verbatim Reddit text.** Store only **derived signals** (§2.7). Short attributed excerpts only if strictly needed + non-commercial + no adaptation + honor removals. **No verbatim review republication.** 
5. **Derived-schema example.** `brand_mention, brand_alias, is_indian_brand, is_attar, attar_variant, sentiment_label, price_inr_amount, price_token, bottle_ml, retailer, is_dupe_clone, is_unverified, source_id, permalink, created_utc, flair, removed`. 
6. **Honor removals/deletions.** Purge `[deleted]`/`[removed]`,`removed_by_category`,`_meta.was_deleted_later`,`_meta.removal_type`; honor Arctic Shift + Reddit removal; **48h/immediate deletion**; re-scrub; delete derived on termination; honor deleted accounts; submit removal form if applicable. 
7. **Attribution + provenance.** Keep `r/DesiFragranceAddicts`, `Arctic Shift`, `id`,`permalink`,`author`(non-doxxing),`created_utc`,`score`,`flair`,`retrieved_on`,`_meta`, exact **query + limit + sort + run timestamp**; record Arctic Shift no-license + Reddit terms; record any `unverified`/`timeout`. 
8. **Honest eval (04 §4.4).** **Recall@k + appropriate-abstention**, two-stage retrieval-vs-answer, **no leakage**, same conditions, **abstain**, no fabrication, no padding, `[ID]` actual-id citations, label generated summaries, no raw-score cross-method compare, **not commercial ranking**. **Mode E** only past **user** messages unverified; no persistence in course; keep no verbatim. 
9. **Brand normalization.** alias map (`Bal bli blu`,`bella vita`,`Bella Vita Luxury`,`em5`,`MINISO`,`VR7`,`attar`/`ittar`,`Kayaan Classic` clone vs `EM5`,`Poets of Tokyo`,`Wisal`,`Al-Maham`,`The DUA Brand`,…); separate **original vs dupe/clone vs unverified**; **sale vs review vs question vs legit-check**; **scam skepticism**. 
10. **Price normalization.** parse `₹/INR/Rs/Rs./rs/rupees/K/k`, commas,`/100ml`,`/10ml`,`Xml`,`under X`,`budget`, strip sarcasm/questions; **label `price claim` not `price truth`; `unverified`; not commercial.** 
11. **No sales/no promo.** honor no-sales + no manipulative marketing; don't promote sellers/scams; no transaction; no legit-check promotion. 
12. **Rate-limit + polite.** backoff on **429/timeout**; small `limit`; narrow `after`/`before`/`subreddit`; `fields`; snapshot; no circumvent; no excessive calls; **monthly dumps for scale** (not downloaded here). 
13. **No PII.** don't expose/store usernames for reuse; anonymize; minimize. 
14. **Official API preferred.** if legal footing needed, use **official OAuth Reddit API** (still no AI-training + no-commercial + honor removals); Arctic Shift only as a flagged-EXPERIMENTAL research snapshot. 
15. **Keep generated separate from evidence; no fabricated reviews; no official endorsement.** 

### 5.3 Conditions summary for the original claim

- **Arctic Shift exists + usable with conditions** (not clean-licensed; EXPERIMENTAL; no AI-training; no verbatim; no commercial; honor removals; honest eval; derived-only; not course-taught INR/CJK). 
- **"+ INR/attar datasets" NOT found in general.** Only **Khuloud CC BY 4.0 single-brand INR+attar** (+ unconfirmed CC0 `priyanshubhaskar/perfume-and-psychology`). **INR/attar lives inside Arctic Shift prose, not a licensed dataset.** 

---

## 6. Guardrails checklist (copy for the demo README/LICENSES)

```
[ ] EXPERIMENTAL + not course-taught + not licensed + not official
[ ] No commercial use / no commercial ranking claim / no revenue
[ ] No AI training / no fine-tuning / no trained artifact on user content
[ ] No verbatim republishing; derived signals only (brand+price+sentiment…); short attributed non-commercial excerpts only if needed
[ ] Attribution + provenance (source=Arctic Shift/r/DesiFragranceAddicts + id + permalink + created_utc + score + flair + query + run_ts + retrieved_on/_meta)
[ ] Honor removals/deletions: purge [deleted]/[removed]/removed_by_category/_meta.was_deleted_later/_meta.removal_type; Arctic Shift removal form; Reddit removal escalation; 48h/immediate deletion; delete derived; deleted accounts; re-scrub
[ ] Honor Reddit ToS + Reddit Rules + subreddit rules; no scraping vs ToS; no circumvent; no sales/no promo/no scam promotion/anonymize
[ ] Official Reddit API preferred; OAuth + Responsible Builder; UA; 100 QPM; no unauth .json; no misrepresent
[ ] Rate-limit/polite; 429/timeout backoff; small limit; narrow filters; snapshot; dumps for scale; no excessive calls
[ ] Honest eval: Recall@k + abstention; two-stage; no leakage; no fabrication; [ID] citations; abstain; generated vs evidence; no commercial accuracy claim
[ ] No PII; no official endorsement; no medical/allergy/safety claim
[ ] Brand/price/attar normalization; original vs dupe/clone; verified vs unverified; sale vs review
[ ] Separate clean licenses: Khuloud CC BY 4.0 attribution; Kaggle/HF per-dataset + provenance + token; nothing found otherwise
```

---

## 7. Exact errors recorded for blocked calls (no guessing)

| Call | Exact result |
|---|---|
| `websearch` | **429 "Web search rate limited"** (prior + task; a call here returned results but unused for verification). |
| Arctic Shift rapid loop | **HTTP 429 `{"data":null,"error":"Too many requests"}` + `x-ratelimit-reset: 3` + `x-ratelimit-reset-at: <ms>`**. |
| Arctic Shift keyword on active sub | **`{"data":null,"error":"Timeout. Maybe slow down a bit"}`**; doc `"Query timed out"`, `"not supported with very active users or subreddits"`, `"not guaranteed"`. |
| Arctic Shift aggregate | `{"error":"At least one of 'before' or 'after' must be set","data":null}`; then `{"error":"Timeout. Maybe slow down a bit"}`. |
| Official Reddit `.json` | `www.reddit.com/…json` **403**; `old.reddit.com/…json` **302→login→403**; anti-bot (`01`). |
| Reddit policy pages | `support.reddithelp.com` **403**; `www.reddit.com/wiki/api` **200 anti-bot empty**; **Data API Terms 200**; **Developer Terms 200**. |
| Kaggle | listing **200**; **download needs account+token (not verified; nothing downloaded)**. |
| HF `attardan/TrialPublicDataSet` | `{"error":"The dataset is empty.","cause_exception":"EmptyDatasetError"...}`; `Not found.`. |
| GitHub | unauth rate limits; **`license:null`** Arctic Shift; Khuloud `license=Other/NOASSERTION` but LICENSE=CC BY 4.0; search `total_count=0/1/15`. |
| Arctic Shift repo `LICENSE` | **none found**. |

---

## 8. What could not be verified in this session (no fabrication)

- **Arctic Shift license text** — no license found; **"no license" asserted from `license:null` + no LICENSE + no README license; not proof of absence beyond inspection.** 
- **Exact totals** for keyword-filtered `query=`/`body=` on this active subreddit — **capped + timeouts + non-deterministic; not obtainable**; only unfiltered `_meta` totals (§2.1). 
- **`₹` FTS tokenization** (`₹3000` vs `₹ 3000`); **`rs` non-currency collisions**; **`rollon` vs `roll-on` vs `roll on`; `oil-based perfume` exact phrase; `ittar`-comment totals; `VR7`/`Miniso` comment totals** — timed out here. 
- **Atmor / "Miniso House of Fragrance"** in this subreddit — `01` not-found; **not re-checked live**. 
- **`priyanshubhaskar/perfume-and-psychology` fields / INR / attar** — listing only; **download needs token; not downloaded**; not confirmed. 
- **Kaggle dataset download** — needs account+token; **not verified; nothing downloaded.** 
- **`PerfumeDB`/`FragDB`/`BPAL`** — `01`; **not re-derived; not INR/attar.** 
- **Reddit commercial pricing numbers**; **Responsible Builder / Public Content exact wording** (`support.reddithelp.com` **403**; `01` + task; Data API Terms §4.4 captured). **48h** wording from `01` §4.4 + task + Data API Wiki (not re-fetched). 
- **nosetime/Fragrantica/Parfumo/Nykaa/Bella-Vita-retailer/Atmor** — `01`; **not re-derived; not part of this claim; `01` says experimental/not usable.** 
- **`websearch` snippets** — not used for any positive claim. 
- **No package install / no app run / no large download.** 

---

## 9. Single most important condition for using Arctic Shift data (for `worker_done`)

**Arctic Shift grants NO license and is an unofficial mirror: you remain fully bound by Reddit's Terms/Rules and per-user copyright — user content may NOT be used to train AI models without express rightsholder permission, must NOT be republished verbatim, and content that is removed/deleted (including removal requests submitted to Arctic Shift's form) must be deleted.** Conservative operational reading: **store only derived, non-verbatim signals (brand mentions + sentiment + price tokens + source ids), keep it EXPERIMENTAL and non-commercial, honor removals/deletions (48h/immediate) + attribution, and prefer the official OAuth Reddit API.** 

---

## 10. Bottom line

- **User's claim "for the Indian source there's Arctic Shift + INR/attar datasets that can be used for the perfume demo":** **(1) Arctic Shift exists and r/DesiFragranceAddicts is a rich Indian source — `usable with conditions` (EXPERIMENTAL; no license; no AI-training; no verbatim; no commercial; honor removals; honest eval; derived-only);** **(2) ready-made general INR/attar datasets are `not found` — NOT FOUND on GitHub/HF/Kaggle; only single-brand own-brand `Khuloud` CC BY 4.0 INR+attar (17+6) `usable with conditions`; INR/attar otherwise lives inside unlicensed Reddit prose.** 
- **Course (04 §4.4) supports honest eval (`Recall@k`+abstention, two-stage, no leakage, `[ID]` citations, grounding, EXPERIMENTAL labeling, polite acquisition + ToS) but does NOT teach CJK/INR specifics, commercial-ranking validation, or AI-training on scraped content.** 
- **Keep it EXPERIMENTAL and out of any commercial claim.** 
- **Deliverable:** `research_notes/06_indian_sources_validation.md`. **Only this file created; existing files unchanged; no downloads; no installs; no app run.** 
