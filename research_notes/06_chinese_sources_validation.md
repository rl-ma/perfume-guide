# Research Notes — Validating the Claim: "37.8k-row Nosetime snapshot + CC BY 4.0 Chinese localization repos on GitHub"

**Task:** Validate the user's claim that (A) a ~37,800-row **Nosetime/香水时代 perfume snapshot** exists, and (B) **CC BY 4.0 Chinese-localization repos on GitHub** are relevant to perfume (Chinese perfume names, note translations, 前调/中调/后调 glossaries, zh dictionaries), and determine **whether any of it can legally be used in this course demo**. Read `research_notes/01_data_sources.md` first (prior nosetime findings) and `research_notes/04_extended_course_material.md` §4 (corrected course verdict).

**Date:** 2026-11-28 (session). **Verdict in one line:** See §7. **No fabrication:** every URL, quote, count and license string below was fetched or read live in this session unless explicitly marked **unverified** / **not re-counted** / **inferred**. Nothing was downloaded in bulk; no packages installed; no app run; **read-only** on all existing files; **only this file was created.**

---

## 0. Method, tools, honesty, and exact blocked statuses (concrete findings, not guesses)

**Tools used:** direct HTTPS with `curl` (User-Agent set, timeouts, `-w %{http_code}`, HTTP `Range` header to read only first bytes of large files); official APIs only:
- GitHub REST `https://api.github.com/search/repositories`, `/repos/<o>/<r>`, `/repos/<o>/<r>/git/trees/<branch>?recursive=1`, `/repos/<o>/<r>/contents`, `/repos/<o>/<r>/license`, `/search/code`, `/rate_limit`; GitHub **web** search `https://github.com/search?q=...&type=repositories|code`; raw `https://raw.githubusercontent.com/...`.
- Hugging Face `https://huggingface.co/api/datasets?search=...`, `/api/datasets/<id>`, `/api/datasets/<id>/tree/main`, `/resolve/main/...`, `/raw/main/...`, `https://huggingface.co/datasets/...`.
- Kaggle `https://www.kaggle.com/api/v1/datasets/list?search=...`.
- Site fetches `https://www.nosetime.com`, `/robots.txt`, `/terms.htm`, `/app/item.php`, `https://app.nosetime.com/...`, `https://www.fragrantica.com/...` (context from `01`, re-checked where relevant).

**Prior context reused (not re-derived):** `01_data_sources.md` §3 nosetime deep-dive + §8 schema; `04_extended_course_material.md` §4.1–4.4.

**Exact blocked / rate-limited statuses recorded in this session:**
| Surface | Result |
|---|---|
| `websearch` tool (query "nosetime 37800 rows CSV github snapshot") | **HTTP 429 "Web search rate limited"**. Session note: websearch was rate-limited 429; `01` §9 also records this. No claim here rests on search-result snippets. |
| GitHub **code search** API `GET /search/code?q=nosetime` and `q=香水时代` | **HTTP 401 `Requires authentication`** (no `GITHUB_TOKEN`/`GH_TOKEN` in env; unauthenticated). |
| GitHub **web** code search `github.com/search?q=nosetime&type=code` (no login) | **HTTP 200 but `result_count: 0`, `results: []`, `logged_in: false`** (code search requires sign-in; not a proof of absence). |
| GitHub **repo search** API `/search/repositories` | works (**HTTP 200**); **`search.limit = 10 req/min`** unauthenticated; on overuse **HTTP 403 `API rate limit exceeded for <ip>…Authenticated requests get a higher limit…`**; `GET /rate_limit` → `search.used/remaining`, `core.limit=60`. (One batch was rate-limited; results below were re-run paced. No `GITHUB_TOKEN`.) |
| GitHub **web** search `/search?...&type=repositories` | **HTTP 200**; once **HTTP 429** rate-limited mid-batch; re-run paced → **200**. Used as fallback because it shares no limit with the API. |
| Kaggle list API `/api/v1/datasets/list?search=...` | **HTTP 200 anonymous**; **download needs a free Kaggle account + API token** (not verified; `KAGGLE_USERNAME`/token not set; **nothing downloaded**; `01` §9). |
| Hugging Face datasets API | **HTTP 200**, no auth for public; `datasets-server` not needed here. |
| `websearch` vs direct APIs | Web search **not used for any positive finding**; only direct fetches + official APIs. |

**No large downloads:** the largest file inspected is `xinbo-w/Neural-Network-Sniffs` `data/perfumes.csv` at **73,375,525 bytes**; we read **only** its header + first rows via `Range: bytes=0-N` and rely on **repo-recorded metadata** for the row count (see §2.4). **HF `perfume_metadata.csv`** (400,462 B), `t1_rankings.csv` (1,794,858 B) read header-only / not bulk-downloaded. No `git clone`, no `curl -O`, no `wc -l` over full blobs.

---

## 1. Re-statement of prior nosetime facts (from `research_notes/01_data_sources.md`, re-verified where noted)

Source `https://www.nosetime.com` (**香水时代**, Chinese-first perfume DB + community; `<html lang="zh-CN">`, UTF-8; "始自2014年"; homepage **HTTP 200**; must use **www**; bare `nosetime.com` TLS failure per `01`; **no www→app alias**).

- **Access:** **every perfume page `/xiangshui/<id>-<slug>.html` → HTTP 302 → `https://www.nosetime.com/login.php?redirect_to=...`** (re-verified `.../xiangshui/176738-cedrus-intense.html`). `/xiangshui/`, `/top200.php`, `/pinpai/`, `/xiangdiao/`, `/qiwei/`, `/tiaoxiangshi/`, `/member/*`, `/mall/*`, `/report.php`, `/ajax*` → 302→login. Public (200, no login): `/`, `/perfume.php`, `/nosessquare.php`, `/article_list.php`, `/hotqa.php`, `/terms.htm`, `/robots.txt`, `/login.php`, `/certificates.html`, `/downloadapp.php`, static images `img.xssdcdn.com`. Registration needs **captcha (输入验证码)** + agree to 《香水时代使用协议》; login WeChat QR / Weibo OAuth / account. (`01` §3.2–3.4.)
- **No public read API:** `www.nosetime.com/api` **404** (re-verified); `app.nosetime.com/api` **404** (re-verified); `app.nosetime.com/` **404** (re-verified); `api.nosetime.com` **DNS no-resolve, curl (6)** (re-verified); `m.nosetime.com` DNS no-resolve (`01`); no RSS/Atom/sitemap/feed (`/rss|/feed|/sitemap*` 404, `01`); `/ajax` disallowed. (`01` §3.3.)
- **Internal app endpoints (NOT a public API; robots-disallowed):** scraper repos use `https://app.nosetime.com/app/search.php?type=item&in=brandid&word={}&page={}&orderby=hot&desc=-` and `https://www.nosetime.com/app/item.php?id=<id>`. In **this** session both returned **HTTP 200 JSON logged-out** (see §2.5 note vs `01`), but `www.nosetime.com/robots.txt` **Disallows `/app/` and `/item.php`** and `app.nosetime.com/robots.txt` is **404**; this is **not** a documented public API and **not** permission; nosetime ToS forbids copying/mirroring. **Do not scrape.**
- **robots.txt (verbatim, re-fetched 2026-11-28, `https://www.nosetime.com/robots.txt`, HTTP 200):**
  ```
  User-agent: *
  Disallow: /member/
  Disallow: /app/
  Disallow: /report.php
  Disallow: /ajax
  Disallow: /item.php
  Disallow: /mall/
  ```
  Short/permissive for **public** pages; disallows member/app/mall/ajax/item; **does not override login**; **nothing about AI training** (contrast Fragrantica/Parfumo `ai-train=no`, `01` §5). (`01`'s verbatim copy lists `/member /app /report.php /ajax /mall`; live adds `/item.php`.)
- **ToS `https://www.nosetime.com/terms.htm` (香水时代使用协议, HTTP 200, re-fetched 2026-11-28). Verbatim Chinese; brackets = translation.**
  - User content © user; user may authorize third parties: **"用户在香水时代上发表的全部评论和言论，著作权均归用户本人所有。用户可授权第三方以任何方式使用，不需要得到香水时代的同意。"** [all comments/remarks users post on Nosetime are copyrighted by the user; user may authorize third parties to use them any way without Nosetime's consent.] (`01` §3.5 quoted only the first sentence + the grant-to-site below; live page has **both**.)
  - Grant **to nosetime** (not to third parties): **"为了促进知识的分享和传播，用户将其在香水时代上发表的全部内容，授予香水时代免费的、不可撤销的、非独家使用许可，香水时代有权将该内容用于香水时代各种形态的产品和服务上（如官方微博、微信公众号），包括但不限于网站以及发表的应用或其他互联网产品。"** [grants Nosetime a free, irrevocable, non-exclusive license for its own products/services; not a grant to you.]
  - **Third-party reposting of user content — non-commercial only, no adaptation:** **"第三方若出于非商业目的，将用户在香水时代上发表的内容转载在香水时代之外的地方，应当在作品的正文开头的显著位置注明原作者姓名（或原作者在香水时代上使用的帐号名称），给出原始链接，注明「发表于香水时代Nosetime.com」，并不得对作品进行修改演绎。若需要对作品进行修改，或用于商业目的，第三方应当联系用户获得单独授权，按照用户规定的方式使用该内容。"** [non-commercial repost must credit author (name/account) **at start in prominent position** + original link + **「发表于香水时代Nosetime.com」** + **no adaptation/derivatives**; adaptation OR commercial use requires **separate authorization from the user**.] (This is the `01` §3.5 rule; re-confirmed verbatim.)
  - **Site's own content protected:** **"香水时代所有产品设计及其展示形式，独家文字，均已受版权或产权保护。未经相关权利人（含香水时代及其他原始权利人）同意，上述内容均不得在任何平台被直接或间接发布、使用、出于发布或使用目的的改写或再发行，或被用于其他任何商业目的。"** [all designs, exclusive text ©; no use in any platform, no adaptation/redistribution, no commercial use without permission.]
  - **Footer (verbatim, re-fetched homepage 2026-11-28):** **"香水时代网所有产品设计及其展示形式，独家文字，均已受版权或产权保护。官方产品图及商标知识产权归品牌所有。香水评论均为本网用户上传，著作权归原作者所有，不代表本站立场。未经授权禁止转载、摘编、复制或建立镜像，违者将依法追究责任，特此声明。Copyright © 2026 NoseTime.com All rights reserved. contact@nosetime.com"** [site exclusive text ©; product images/trademarks © brands; 香水评论/reviews © original author, nosetime takes no position; **unauthorized reposting, excerpting, copying, or mirroring prohibited; violators will be pursued.**] (`01` also had a slightly shorter variant.)
  - **Reviews © individuals:** **"香水评论均为本网用户上传，著作权归原作者所有"**; nosetime **"不能对用户发表的回答或评论的正确性进行保证"**; **"作为内容的发表者，需自行对所发表内容负责"**; **"用户对任何信息的发表即认可该信息为公开的信息"**; infringement → `contact@nosetime.com`. (`01` §3.5.)
  - **No accuracy/service guarantee.**
- **Prior verdict (`01` §3 + §7 + §10):** **avoid / EXPERIMENTAL** for a clean-license demo; scraping logged-in sessions **EXPERIMENTAL**; ToS forbids copying/mirroring/commercial; user reviews © + conditional non-commercial repost; `intro`/exclusive text © nosetime; images © brands; safe Chinese layer = **Wikidata CC0 `zh` + zh.wikipedia CC BY-SA + self-built `name_zh`/`zh_glossary`**; ask nosetime for written permission. (Not re-litigated here; carried forward.)

---

## 2. PART 1 — Does a ~37.8k-row Nosetime/香水时代 perfume snapshot actually exist?

### 2.1 Direct answer

**Not as a *licensed* dataset, and not as a "CC BY 4.0" artifact.** After exhaustive official-API + web checks (statuses §0):

- **No nosetime/香水时代 dataset on Hugging Face** (§2.3) and **no nosetime match on Kaggle** (§2.3), in any format, any license.
- **No CC BY 4.0 (or any license) nosetime snapshot on GitHub.** The **only real ~37.8k-row nosetime scrape found anywhere is `xinbo-w/Neural-Network-Sniffs`, `data/perfumes.csv`, 37,802 rows, NO LICENSE** (§2.4). The number in the user's claim ("37.8k") **matches this artifact's size**, but **every other part of the claim does not**: it is **not** CC BY 4.0, **not** a Chinese-localization repo, **not** official, **not** scraped cleanly (it scraped robots-disallowed nosetime app endpoints in 2021 against ToS), **not** fresh (snapshot ~2021-06-09), and **contains no review text**.
- The numeric match is a coincidence; the licensing claim is false.

### 2.2 Exact search coverage (all queries actually run; statuses §0)

**GitHub repo search API `/search/repositories?q=...` (HTTP 200; totals returned):**
| Query | total_count / top hits |
|---|---|
| `nosetime` | **5**: `xinbo-w/Neural-Network-Sniffs` (6★, **lic=null**, pushed 2021-06-23, "Scrape, analyze, and model data from nosetime.com…"); `MONN0529/Nosetime` (0★, **lic=null**, pushed 2017-03-02, "产品更新", empty); `junightCode/nosetime` (0★, **lic=null**, pushed 2022-12-13, web-app skeleton); `woshilaoda97/nosetime` (0★, **lic=null**, pushed 2023-01-05, React "nosetime application project", mock `db.json` 12,487 B); `eva1963/eslint-plugin-noSetimeoutTime` (not nosetime). |
| `香水时代` | **18**: all noise (`cirosantilli/x86-bare-metal-examples`, `china-dictatorship`, `china-dictatroship-7`, `mRFWq7LwNPZjaVv5v6eo/cihna-dictattorshrip-8`, `1365843167/-`, `vuquangchien2208/VQC`, `zaohmeing/21-`, `pxvr-official/1`, `panbinibn/OpenPacketFix_`, …). **No perfume snapshot.** |
| `xssd` | **136**: **`hjp/xssd` = "eXtremely Simple SuDo"** (not nosetime!); XSS security tools. (`xssd` ≈ nosetime CDN `img.xssdcdn.com`; no snapshot. `app.nosetime.com/app/...` host in §1.) |
| `香水` | **278**: e.g. `MrBaoboer/FenCun` (AGPL-3.0 perfume app), `5KG-UCAS/CosmeticsKG`, `mori-ari/fragrance`, … **no nosetime 37.8k snapshot**. |
| `perfume chinese` | **5**: `passionfun/PerfumeDiffuser_Beifen_ChineseAPPANV3.1.13`, `roydazhong/Perfume`, `359392475-blue-sky/parrot-perfume-geo-experiment`, `GAVALIMPORTS/gavalimports-tienda`, `api-evangelist/to-summer`. **No snapshot.** |
| `37800` | **36**: SparkFun/Pololu **ACS37800** power-monitor libs, `ITaluone/37800`, … **no nosetime.** |
| `37.8k` | **5**, noise. **No nosetime.** |
| `perfume zh` | **4**, noise. **No nosetime.** |
| `37802 nosetime` (web) | **0**. |
| `nosetime csv` (web) | **0**. |
| `nosetime 香水 snapshot` (web) | **0**. |
| `perfumes.csv` (web) | **7**: `xinbo-w/Neural-Network-Sniffs` (via `data/perfumes.csv`, matched by name), `Casadostremer/CSV-perfumes`, `Scento-com/perfume-dataset`, `nvishnupriya99/Machine_Learning`, `Lufelip3/AutoPreco-Perfumes`, `djigoio/perfume-scrapper`, `Davidparfum/inventario-completo-perfumes`, `MohammadHajjo/Project-Mitilarro-Artisan-Elegance`. (`Scento-com/perfume-dataset` inspected → **not nosetime**, §4.) |
| `PerfumeDB` | **4** + parked sites → **avoid** (`01` §5.3; `schappell02/perfumeDB` SQLite scraped from **BPAL**, **no license**, 2019). |
| `nosetime` **code** search | **401 Requires authentication** (API); web `type=code` **empty, logged_in:false**. **Not proof of absence**, but combined with repo-tree inspection of every nosetime repo (§2.4.2) nothing shows a snapshot. |

**GitHub code search API `/search/code`:** **HTTP 401 `Requires authentication`** for `nosetime`, `香水时代`. **Recorded as exact finding.**

**GitHub rate limiting (exact finding):** `HTTP 403 API rate limit exceeded for <ip>. (But here's the good news: Authenticated requests get a higher rate limit…)`; `GET /rate_limit` → `search.limit=10/min`, `core.limit=60`. **Web search `/search` → HTTP 429** once; re-run paced → 200. `websearch` tool → **HTTP 429**.

**Hugging Face `GET /api/datasets?search=<q>&limit=20` (HTTP 200):** `nosetime`→**0**; `香水时代`→**0**; `香水`→**0**; `xssd`→**12** (XSS-security sets, e.g. `victim822872/xssd*`, `hareramray325/xss-detection-bench`, `0xmoose…/xss-data-viewer-test`; **not nosetime**); `perfume chinese`→**0**; `Chinese perfume`→**0**; `香水名`→**0**; `perfume zh`→**0**; `37800`→**0**; `37.8k`→**0**; `perfume`→**15** (see §4 `MrBob23`, `Scento`, `doevent`, `Andth`, `badwolf256`, `CyberHarem/perfumer_arknights`, …); `perfume zh`/`Chinese perfume`→0. (`01` §5.5 + §9: no nosetime/Chinese-perfume/Indian-perfume match; many unknown-license, Fragrantica-derived.)
**Kaggle `GET /api/v1/datasets/list?search=<q>` (HTTP 200 anonymous):** `nosetime`→**0**; `香水时代`→**0**; `香水`→**2** (`patzer0/16-famous-chinese-dishes` Apache-2.0, `owltechcode/animal-sound-translation-dataset` MIT — keyword noise); `xssd`→**3** XSS; `perfume chinese`→**0**; `37800`→**0**; `37.8k`→**0**. (`01` §5.4: no nosetime, no Chinese-perfume, no Indian-perfume.) **Download needs account+token (unverified).**

### 2.3 The alleged snapshot is NOT on Kaggle / Hugging Face

No Kaggle/HF dataset named nosetime/香水时代; no `37.8k`/`37800`/`37,802` sized perfume set; no Chinese-perfume set. (Also `01` §9.)

### 2.4 THE actual ~37.8k artifact: `xinbo-w/Neural-Network-Sniffs` (the closest real match — NOT CC BY 4.0)

**Repo:** `https://github.com/xinbo-w/Neural-Network-Sniffs`
**License tag verbatim:** **none.** GitHub repo metadata `"license": null`; `GET /repos/xinbo-w/Neural-Network-Sniffs/license` → **HTTP 404 `Not Found`**; **no `LICENSE`/`LICENSE.*`/`COPYING` file** in tree; **no license line in `README.md`**; **no "CC BY", "Creative Commons", "license", "版权", "授权" string** anywhere in `README.md`, `Data Scraper.ipynb`, `Perfume Modeling.ipynb`. **Absence of a license = no permission granted; copyright retained by uploader; cannot be reused (all rights reserved by default). NOT CC BY 4.0.**
**Stars/forks:** 6 / 0. **Default branch:** `main`. **Created:** 2021-06-09T06:54:52Z. **Pushed:** 2021-06-23T14:34:12Z. **Last update:** no commits since 2021-06-23. **Size:** repo 11,676 KB; CSV 73,375,525 bytes. **Language:** Jupyter Notebook. **Topics:** `perfume, python, scraper, neural-network, keras, rnn-lstm, cosine-similarity`. **Homepage:** empty. **Author:** "Hubert Wang" (`xinbo-w`). No CC BY 4.0 anywhere.

#### 2.4.1 Exact repo tree (verified `git/trees/main?recursive=1`, `truncated=false`)
```
Data Scraper.ipynb      7,845 bytes
Perfume Modeling.ipynb  313,927 bytes
README.md               1,848 bytes
best_model.h5           2,876,616 bytes   (trained Keras model, NOT data)
data/perfumes.csv       73,375,525 bytes  (CSV; 73.4 MB; no other files in data/)
```
No `datapackage.json`, no `LICENSE`, no attribution file, no metadata file. **Reviews not included.**

#### 2.4.2 README (verbatim, `https://raw.githubusercontent.com/xinbo-w/Neural-Network-Sniffs/main/README.md`)
> # Neural Network Sniffs
> Hubert Wang … In me the tiger sniffs the rose. …
> ## Intro
> Neural Network Sniffs is a side project that I do for fun. The project is themed around perfumes with data from nosetime.com, a Chinese perfume lover community. Thanks to the work done by nosetime.com and its users, I am able to get free access to data of more than 30k perfumes from more than 1,000 brands. For most of the perfumes nosetime.com provides well-structured info including gender, [fragrance family]…, [notes]… (including top, middle, and base notes), score & duration (rated by users). The fragrance notes data is the main reason… **Can we use the notes to help neural networks sniff the perfumes?**
> … two notebooks: **1. Data Scraper** … code for scraping the data; **2. In Perfume Modeling** … predict a perfume's fragrance family. …

- **README says "more than 30k perfumes from more than 1,000 brands", NOT 37.8k.** The "37.8k" figure is not stated by the repo; it is **derived from the row count** (§2.4.3).
- "data from nosetime.com" + "Thanks to the work done by nosetime.com and its users" = **scraped nosetime data; no clean re-licensing.**

#### 2.4.3 Exact file, format, exact row count, fields, reviews, freshness

**File:** `data/perfumes.csv`. **Format:** **CSV, UTF-8**, comma-separated; quoted fields; **Python-repr (not strict JSON) nested lists/dicts** in several cells; header row + data rows; embedded commas/quotes inside quoted fields; embedded newlines possible in `intro` (counting must use a CSV parser, not `wc -l`). **No `.json`/`.sqlite`/`.parquet`/`.xlsx` variant; no gzip.**

**Header (verbatim, 25 columns; re-fetched first bytes; counted = 25):**
```
iurl,title,ifullname,cnname,enname,s0,s1,isscore,istotal,ptimevote,brand,brandid,attrib,perfumer,fragrance,top,middle,base,mainodor,perfumers,wikidata,poster,intro,tb,odor
```

**Exact row count:** **37,802 data rows + 1 header line** (**raw CSV inferred; see caveat**). Core evidence is repo-recorded metadata + no-download cross-checks; **not independently re-counted end-to-end** to honor the no-large-download rule.
- *Primary evidence (repo-recorded metadata):* `Perfume Modeling.ipynb` saved output, cell 4 `df.info()` after `df = pd.read_csv('data/perfumes.csv')` + `df = df[~df[['top','middle','base']].isna().any(1)]`. **Full saved output verbatim:**
  `<class 'pandas.core.frame.DataFrame'>` `Int64Index: 23907 entries, 0 to 37801` `Data columns (total 25 columns):` then per-column null counts (non-null; total 23,907 each): `iurl 23907`, `title 23907`, `ifullname 23907`, `cnname 23743`, `enname 23907`, `s0 23907`, `s1 23907`, `isscore 23907`, `istotal 23907`, `ptimevote 23907`, `brand 23907`, `brandid 23907`, `attrib 23872`, `perfumer 9709`, `fragrance 22284`, `top 23907`, `middle 23907`, `base 23907`, `mainodor 23907`, `perfumers 9709`, `wikidata 23907`, `poster 12916`, `intro 16278`, `tb 816`, `odor 77`. **FILTERED count = 23,907.**
- *Reasoning for raw `N = 37,802`:* `pd.read_csv` produces a **contiguous `RangeIndex 0..M-1`**; `.to_csv(index=None)` wrote **no index** (`Data Scraper.ipynb` cell 39 `res_df[~res_df.index.isna()].to_csv('data/perfumes.csv', index=None)`; note `res_df.set_index('id')` is used *before* writing, but `index=None` drops it); **max surviving label = `37801`**, and label `37801` **survived** the `top/middle/base` filter, so **M ≥ 37,802**; `M = 37,802` if no trailing rows were dropped.
- *Honesty caveat (NOT verified end-to-end):* the saved `df.info()` prints only the **post-filter** object; it cannot by itself exclude `M = 37,803+` with a trailing row removed. The repo records **no separate raw-count metadata**; **counting rows would require reading the full 73.4 MB file, which this task forbids**; `wc -l` would **overcount embedded newlines** inside quoted `intro`/list cells (CSV must be counted with a real CSV parser). **Reproducible** in a local env with `pd.read_csv('data/perfumes.csv').shape` (record raw **and** filtered shapes). The "**37.8k**" in the user's claim ≈ **37,802**, matching this artifact; **repo itself says "more than 30k"**; **count not stated as 37,800 in any metadata; not verified as exactly 37,800; raw `N` not independently re-counted.**
- *Header + first rows re-verified* via `Range: bytes=0-4095` (first data rows shown; e.g. `aimashi-dadi-hermes-terre-d,爱马仕 大地,"爱马仕 大地 Hermes Terre d'Hermes, 2006",爱马仕 大地,"Hermes Terre d'Hermes, 2006",0,10,9.7,15930,74,爱马仕,10015799,男香,Jean-Claude Ellena,辛辣木质调,"['橙子','葡萄柚']",…`).
- **File size cross-check:** **73,375,525 bytes** (GitHub tree `size`); **25 columns**; no other `data/` files; no `datapackage`/`LICENSE`.
- **Reported 23,907** usable rows after the notebook's own `top/middle/base` non-null filter; the notebook's downstream modeling then uses further subsets (e.g. only families with ≥1,000 samples; 90/10 train/test; `68/68` test batches etc. in saved outputs) — **modeling subsets are NOT separate CSVs.**

**Field list (25; verbatim names; types inferred from saved `df.info()` + sample rows; semantics from `01` + scraper + README):**
1. `iurl` — perfume slug (nosetime `iurl`, e.g. `aimashi-dadi-hermes-terre-d`, `cedrus-intense`); page URL `https://www.nosetime.com/xiangshui/<id>-<iurl>.html`.
2. `title` — Chinese title `<brand-zh> <name-zh>`, e.g. `爱马仕 大地`.
3. `ifullname` — Chinese full title + English + year, e.g. `爱马仕 大地 Hermes Terre d'Hermes, 2006`; brand-zh↔en; trailing `, YYYY`.
4. `cnname` — Chinese name only; **23,743 non-null** (164 null in saved output).
5. `enname` — English name + year; 23,907 non-null.
6. `s0` — scale min (0); saved `int64`.
7. `s1` — scale max (10 in CSV; app JSON shows e.g. `s1:8`); saved `int64`; **exact semantics undocumented**.
8. `isscore` — user rating **x/10** (e.g. `9.7`, `9.5`, `8.3`); nosetime `评分：x/10`; saved `float64`. (Note float artifacts e.g. `8.3000000000000007` in app JSON.)
9. `istotal` — total votes count; saved `int64`. (CSV `15930`,`13912`; app JSON returns string `"1191"`.)
10. `ptimevote` — vote/time count; saved `int64`.
11. `brand` — Chinese brand name, e.g. `爱马仕`, `蔻依`.
12. `brandid` — nosetime numeric brand id; saved `int64`.
13. `attrib` — gender `男香/女飫/中性香` (`男香`=male, `女飫`[sic, likely `女香`]=female, `中性香`=unisex); **23,872 non-null** (35 null).
14. `perfumer` — perfumer name(s); **9,709 non-null** (many null); comma-separated.
15. `fragrance` — nosetime **Chinese fragrance-family** label, e.g. `辛辣木质调`, `花香果香调`, `馥奇香调`, `东方调`, `花香调`, `木质调`, `西普调`, `皮革调`, `柑橘调`, `绿叶调`, `美食调`, `水生调`…; **22,284 non-null**; mapping table from nosetime in notebook; **not** the app's English `family`. **NOT** 前调/中调/后调. (No Chinese→English note translations.)
16. `top` — **Python-repr list** of Chinese **top-note (前调)** names, e.g. `['橙子','葡萄柚']`. Required non-null for modeling.
17. `middle` — Python-repr list of Chinese **heart-note (中调)** names, e.g. `['胡椒','天竺葵']`. Required non-null.
18. `base` — Python-repr list of Chinese **base-note (后调)** names, e.g. `['广藿香','雪松','香根草','安息香脂']`. Required non-null.
19. `mainodor` — Python-repr list of dicts `{'cnt':…,'uoodor':…,'wid':…}` note + community vote count + nosetime word id; e.g. `{'cnt':'2648','uoodor':'橙子','wid':'51575'}`. (Field `uoodor` [sic].)
20. `perfumers` — Python-repr list of perfumer names; **9,709 non-null** (same count as `perfumer`); sample `['Jean-Claude Ellena']`; `wikidata` separate. (`perfumer` field = plain name(s); `perfumers` = list; both 9,709.)
21. `wikidata` — Python-repr list of dicts `{'wid':…,'wname':…,'woriname':…}` linking nosetime ids → **Wikidata** (e.g. `wid 11021766 雪松 Cedar`, brand `10015799 爱马仕 Hermes`, perfumer `12041103`, family `14000038 辛辣木质调 Woody Spicy`). **Cross-reference to Wikidata**; note the underlying perfume entity itself may not be a Wikidata perfume.
22. `poster` — numeric image id; saved **`float64`, 12,916 non-null**; image at `https://img.xssdcdn.com/perfume/<id>.jpg!m`; **image © brand / nosetime; not in CSV bytes.**
23. `intro` — Chinese **perfume-description text** scraped from nosetime `intro`; marketing/百科 style; **`intro` sample = nosetime exclusive Chinese text**; **16,278 non-null** (saved `intro 16278`); **NOT all rows; NOT reviews.** This is **copyrighted prose, NOT reviews.**
24. `tb` — Python-repr dict `{'try': '<url>'}`; saved **816 non-null**; in sample `{'try': 'https://weidian.com/item.html?itemID=...'}`; **third-party shop link; nosetime does not endorse.**
25. `odor` — field name in header; saved **77 non-null** (`odor 77`) in filtered df; **content/semantics NOT inspected** in available samples; not used by modeling. (**Semantics unverified; count from saved `df.info()`.**)

**Review text vs metadata-only:** **METADATA-ONLY. No individual user reviews / 香评.** No `review`, `comment`, `香评`, `reply`, `user_review`, `rating_text`, `sentiment`, `content`-of-review column. What exists: **aggregate community rating `isscore` (x/10) + `istotal` + `ptimevote` + (app-only `istars`, not in CSV)**; `intro` is a **perfume description**, **not** a user review; `mainodor` note counts reflect community voting but are aggregates, not verbatim text; `tb` links out. README: "score & duration (rated by users)", not "user reviews". **A separate hypothetical review-scraper is NOT part of this repo.**

**Freshness / date:** snapshot of nosetime.com taken **~2021-06-09** (notebook `ExecuteTime` `2021-06-09T08:*→09:05:34Z`; scraper cells timed 2021-06-09); repo **created 2021-06-09**, **pushed 2021-06-23**, **no updates since**; `isscore/istotal` reflect nosetime at scrape time; perfume `year` inside names reflects perfume release. **Stale (≈5 years old in 2026); no freshness metadata; no update stream.**

**Provenance (scraper, `Data Scraper.ipynb`, verbatim):**
- markdown: "The data used in this project is from nosetime.com, a Chinese perfume lover community."
- **"Query for all perfumes by brands — Luckily I can use an API (strangely, the website didn't use any protection) to directly request the info."**
- brands from `https://www.nosetime.com/pinpai/` (`div.brandmenu`, `div.odorlist`); perfume ids from `https://app.nosetime.com/app/search.php?type=item&in=brandid&word={b_id}&page={page}&orderby=hot&desc=-` reading `json.loads(search.content)['item']['data']`; details from `https://www.nosetime.com/app/item.php?id=<item_id>` `pd.read_json(...typ='series')`; `res_df[~res_df.index.isna()].to_csv('data/perfumes.csv', index=None)`; multiprocess Pool; browser-spoofing `User-Agent` headers.
- **Against nosetime rules:** `/app/`, `/item.php`, `/ajax` **Disallowed** in nosetime robots.txt; ToS forbids copying/mirroring (§1); scraping a 2021-era API. (See §3.)
- `Perfume Modeling.ipynb` markdown: **"The following mapping [fragrance-family mapping] is found from nosetime.com."**; `best_model.h5` trained on this data; **CC BY 4.0 not asserted.**

### 2.4.4 Note on live `app.*` endpoints vs `01` + robots + ToS (honest correction)
`01` §3.3 records `app.nosetime.com/`→404, `app.nosetime.com/api`→404, `app.nosetime.com/app/...` not tested, and `/app/*` login-gated. **In this session (2026-11-28):** `app.nosetime.com/app/search.php?type=item&in=brandid&word=10015799&page=1&orderby=hot&desc=-` → **HTTP 200 JSON**; `www.nosetime.com/app/item.php?id=176738` → **HTTP 200 JSON** (not login-redirected); `app.nosetime.com/`→**404**; `app.nosetime.com/api`→**404**; `www.nosetime.com/api`→**404**; `api.nosetime.com`→**DNS no-resolve**. **These are UNDOCUMENTED INTERNAL app endpoints; www robots Disallows `/app/`+`/item.php`; app-subdomain robots 404; nosetime ToS forbids copying/mirroring; `01` §1.7 marks scraping EXPERIMENTAL + not a public API. They are NOT a "public API," and this session does NOT change the licensing conclusion.** The `xinbo-w` scraper used them in 2021 ("strangely, the website didn't use any protection"); availability now ≠ permission. Perfume **HTML** pages remain **302→login**. **Still recommend NOT scraping.** (Recorded as a precise finding vs `01`.)

### 2.5 Other nosetime-named GitHub repos (none is a snapshot; none licensed) — inspected trees
| Repo | Verdict |
|---|---|
| `https://github.com/MONN0529/Nosetime` | "产品更新"; **empty (size 0)**; **lic=null**; pushed 2017-03-02. |
| `https://github.com/junightCode/nosetime` | Python web-app skeleton; `handler/handler_connect/nosetime_rds.py` (local **Redis** `127.0.0.1`), Celery/RabbitMQ; local `root:root` test creds in public `setting.py` (NOT reused/leaked); **no data snapshot; lic=null.** (Separately, don't treat any embedded local credentials as valid.) |
| `https://github.com/woshilaoda97/nosetime` | React "nosetime application project"; tiny `mock/db.json` (12,487 B); **no nosetime data; lic=null.** |
| `https://github.com/hjp/xssd` | **NOT nosetime** — "eXtremely Simple SuDo"; **lic=null.** |
| `https://github.com/eva1963/eslint-plugin-noSetimeoutTime` | ESLint plugin `noSetimeoutTime`; **not nosetime; lic=null.** |

### 2.6 Closest **real** alternatives (honest, NOT a match for the claim)

**A. CC BY 4.0 perfume, original, NOT nosetime, NOT Chinese-localization (usable-with-conditions; small):**
- **`https://github.com/jdh8/perfumes`** — `license.key=cc-by-4.0`, `spdx=CC-BY-4.0`, `name=Creative Commons Attribution 4.0 International`, `GET /license` path `LICENSE`, GitHub web `license:cc-by-4.0`. `LICENSE` = **standard full CC BY 4.0 legalcode**, starts `Attribution 4.0 International`, **18,650 bytes**. Description "My perfume formulas". **Only `LICENSE` + `README.md`.** README verbatim: `Chen-Pang He (jdh8)'s perfume formulas … I am a novice … Concentrations are in %v/v. I use MERU perfume base … essential oils are from Florihana … - **Fortran**: sweet orange 7.5%, lavender vera 5.0%, cedarwood atlas 2.5%; - **Lisp**: jasmine sambac 5.0%, cedarwood atlas 5.0%; … name formulas after programming languages…`. **Author's own formulas; NOT scraped; NOT nosetime; NOT Fragrantica; NOT Chinese-localization; English; no zh; ~2 perfumes; pushed 2023-09-28; created 2023-09-27; size 12 KB.** **Reusable under CC BY 4.0 with attribution `Chen-Pang He (jdh8)`, license link, note changes; no reviews; no provenance risk from nosetime.** But it does **not** answer the claim (no 37.8k, no Chinese localization, not nosetime).
- **`https://github.com/Scento-com/perfume-dataset`** — claims CC BY 4.0 in description + `datapackage.licenses` + `LICENSE`. **GitHub license detection = `Other`/`NOASSERTION`.** `LICENSE` verbatim (**188 bytes**, NOT full legalcode): `Creative Commons Attribution 4.0 International (CC BY 4.0)\nFull text: https://creativecommons.org/licenses/by/4.0/legalcode\nAttribution: Scento — https://www.scento.com/perfume-database`. **Not nosetime; NOT Chinese localization; English.** `datapackage.json` `name=scento-perfume-database`, `version=2026.10.29`, `licenses CC-BY-4.0`, `sources Scento`. README: **"Facts are taken from the perfume houses' own pages and from authorized retailers, then checked… Descriptions are written by Scento. No third-party text is reproduced and no source texts are included."** **Snapshot (29 October 2026); pushed 2026-11-01; `perfumes.csv` 1,479 rows + `perfumes.jsonl`; `houses.csv` 160; `materials.csv` 420; `datapackage.json`.** `perfumes` fields: `id,name,house_id,house,year,perfumers,concentration,family,secondary_family,character,seasons,times_of_day,top_notes,heart_notes,base_notes,notes,description,popularity_rank,url`. **Attribute as `Scento — https://www.scento.com/perfume-database`.** **Closest real "CC BY 4.0 perfume" GitHub repo, but NOT a nosetime snapshot, NOT CC-BY-4.0-*Chinese-localization*, NOT 37.8k.** `scento.com` itself not verified. **Note:** claiming CC BY 4.0 via 188-byte stub + GitHub `NOASSERTION` is a **third** real-world example of license-label nuance (vs `jdh8` full text; vs `xinbo-w` nothing; vs `MrBob23` scraped-content tag, §4).
- **Non-GitHub CC BY 4.0 perfume (for provenance contrast, NOT Chinese):** HF `MrBob23/perfume-description` (§4).

**B. CC BY 4.0 Chinese-localization repos (NOT perfume; can't supply perfume zh data):** `https://github.com/laubonghaudoi/Chinese_Rime` (CC-BY-4.0; `收集非普通話漢語和古漢語…拼音方案` input schemas; a Chinese **dictionary** of sorts, **not perfume**; pushed 2026-11-14); `microsoft/TypeScript-Website-Localizations`; `reactjs/zh-hans.react.dev`; `reactjs/zh-hant.react.dev`; `kubernetes-retired/kubernetes-docs-zh`; `dotnetcore/aspnetcore-doc-cn`; `Muyangmin/glide-docs-cn`; `Vonng/ddia`; `discountry/react`; `xingzhou/k8smeetup.github.io`; `mozilla-l10n/styleguides`; `hongju/powerbi-docs.ko-kr`-style siblings; `OfficeDev/office-js-docs-pr.zh-cn`; etc. **None perfume; none nosetime; none a 前调/中调/后调 perfume glossary.** (See §5 full list.)

---

## 3. PART 2 — CC BY 4.0 **Chinese-localization** repos on GitHub relevant to perfume?

### 3.1 Direct answer
**NONE FOUND.** No CC BY 4.0 GitHub repo that is a **Chinese localization / translation** of perfume data: no Chinese perfume-name mapping, no scent-note translation table, no **前调/中调/后调** (top/middle/base) glossary, no zh perfume dictionary, no `name_zh` corpus, no nosetime-derived zh repo with CC BY 4.0. After exhaustive searches (§3.2) the **only** perfume + CC BY 4.0 hits are **not** Chinese-localization: `jdh8/perfumes`, `Scento-com/perfume-dataset`, and HF `MrBob23/perfume-description`. Chinese-localization + CC BY 4.0 hits are **non-perfume** (docs/i18n/dictionaries, §3.3). **Do not invent a match.**

### 3.2 Searches run (GitHub; statuses §0; HTTP 200 unless noted)
**License-filtered (`license:cc-by-4.0`, web `/search?type=repositories`; API repo-search equivalent where paced):**
- `license:cc-by-4.0 perfume` → **1**: `jdh8/perfumes`.
- `license:cc-by-4.0 香水` → **0**.
- `license:cc-by-4.0 perfume chinese` → **0** (API returned **403 rate-limited** on first burst; re-run paced web → **0**; not proof).
- `license:cc-by-4.0 chinese` → **10** docs/i18n (`reactjs/zh-hans.react.dev`, `discountry/react`, `kubernetes-retired/kubernetes-docs-zh`, `dotnetcore/aspnetcore-doc-cn`, `wenweili/AlJabr-1`, `reactjs/zh-hant.react.dev`, `baidu/bfe-book`, `laubonghaudoi/Chinese_Rime`, `zhenbench/z-bench`, `binghe/pcl-cn`). **No perfume.**
- `license:cc-by-4.0 localization` → **10** (`mozilla-l10n/styleguides`, `microsoft/TypeScript-Website-Localizations`, `mozilla-l10n/localizer-documentation`, `hongju/powerbi-docs.ko-kr`, `karinelago/powerbi-docs.pt-br`, …). **No perfume.**
- `license:cc-by-4.0 i18n` → **API 403 rate-limited**; `license:cc-by-4.0 i18n zh` → **1** `LotroDelver/lotro-delver-i18n-zh`. **No perfume.**
- `license:cc-by-4.0 chinese localization` → **3** (`ts-zh-docs/TypeScript-zh-Website`, `neverwin/libuv-docs-chinese`, `bingyao/ZDRArcs_South_China`). **No perfume.**
- `license:cc-by-4.0 zh` → **API 403 rate-limited.**
- `license:cc-by-4.0 dictionary` → **API 403 rate-limited.**
- `license:cc-by-4.0 perfume zh` → **0**; `license:cc-by-4.0 perfume translation` → **0**; `license:cc-by-4.0 perfume notes` → **0**; `license:cc-by-4.0 香水名` → **0**.
- `license:cc-by-4.0 前调` → **1** `Hollis36/PhysicsSimResearch` (match on `前沿`, not perfume). `license:cc-by-4.0 香调` → **0**.
- `license:cc-by-4.0 zh-CN` → **10** Microsoft/docs zh-CN. **No perfume.**
- `license:cc-by-4.0 翻译` → **10** docs/translations. **No perfume.**
- `license:cc-by-4.0 简体中文` → **10**. **No perfume.**
- `license:cc-by-4.0 translation chinese` → **10**. **No perfume.**
- `license:cc-by-4.0 localization` + perfume → nothing perfume.
**Keyword (no license filter):** `前调 中调 后调` → **0**; `香调 glossary` → **0**; `perfume notes chinese translation` → **0**; `香水 术语` → **0**; `perfume zh glossary` → **0**; `香水` (repo) → 278 noise; `perfume chinese` → 5 noise; `perfume zh` → 4; `perfume notes…`. **No perfume zh glossary.**
**Code search:** `nosetime`,`香水时代`,… **401** (API) / **empty logged_in:false** (web).
**Also checked this workspace repo `rl-ma/perfume-guide`** (origin `https://github.com/rl-ma/perfume-guide.git`): **no LICENSE; not CC BY 4.0; not a Chinese-localization repo** (app references `data/zh_glossary.json` + `name_zh`, `01` §8; **not present in this checkout; no reusable licensed content shipped; not independently verified on GitHub here**).

### 3.3 CC BY 4.0 Chinese-localization repos found (NOT perfume — for part-3 context)
- `laubonghaudoi/Chinese_Rime` — **CC-BY-4.0**, full `Attribution 4.0 International`; **zh phonetic-schema dictionary**; **not perfume.**
- `microsoft/TypeScript-Website-Localizations`, `reactjs/zh-hans.react.dev`, `reactjs/zh-hant.react.dev`, `kubernetes-retired/kubernetes-docs-zh`, `dotnetcore/aspnetcore-doc-cn`, `aspnetcore-doc-cn`, `Muyangmin/glide-docs-cn`, `Vonng/ddia`, `discountry/react`, `k8smeetup`, `mozilla-l10n/*`, `neverwin/libuv-docs-chinese`, `OfficeDev/office-js-docs-pr.zh-cn`, etc. **CC BY 4.0 Chinese localization, but NOT perfume.** These could supply general zh **terminology infrastructure** but **not** perfume names/notes; **no 前调/中调/后调 perfume glossary.**

### 3.4 Chinese-language perfume sources that ARE real but are NOT CC BY 4.0 GitHub repos (from `01`, re-checked)
- **nosetime.com 香水时代** — richest Chinese data; **no license; no API; 302→login; robots; ToS; ©; → avoid** (§1, §2.4, §4).
- **Fragrantica `fragrantica.asia` 汉语** (`01` §5.1; `www.fragrantica.asia`, 22 languages; `fragrantica.com` Chinese variant) — **not a GitHub repo; not CC BY 4.0; all rights reserved; `do not copy anything without prior written permission`; robots `ai-train=no`, `Content-Signal search=yes,ai-train=no,use=reference`, blocks scrapers/AI; Cloudflare 403; footer `Copyrights © 2006-2026 Fragrantica.com…All Rights Reserved`.** **Not usable** for re-publishing scraped zh data. (Not re-fetched here; carried from `01`.)
- **Wikidata `zh` + zh.wikipedia.org** (`01` §1,§6) — **CC0 / CC BY-SA 4.0 + GFDL; real multilingual `zh` perfume labels; no notes/ratings/reviews; not a GitHub repo; NOT CC BY 4.0.** The **clean legal Chinese layer**; `name_zh` source. Not "localization repo on GitHub."
- **CJK app extensions (`zh_glossary`, `name_zh`, CJK negation)** in this app = **app-level EXPERIMENTAL**, **not** a licensed GitHub CC BY 4.0 repo; **not course-taught** (§6, `04` §4.3 #2/#14).

---

## 4. PART 3 — License & provenance analysis (the crux)

### 4.1 What CC BY 4.0 actually is (and what it can't do)
- **CC BY 4.0** = Creative Commons Attribution 4.0 International; canonical text `https://creativecommons.org/licenses/by/4.0/legalcode`. GitHub `license.key=cc-by-4.0`, `spdx_id=CC-BY-4.0`, `name=Creative Commons Attribution 4.0 International`. It grants a **worldwide, royalty-free, irrevocable, non-exclusive** license to **Share (copy, redistribute) and Adapt (remix, transform, build upon)** for **any purpose including commercial**, **on condition** of **attribution** (credit; link; license notice; **indicate if changes made**; no implication of endorsement; **no additional restrictions**; honor **NonCommercial/NoDerivatives/share-alike** where applied — plain CC BY has none; **"you may not apply legal terms…that restrict others"**; you can't remove attribution; **you may not license third-party content you don't own**; moral rights/publicity/privacy of third parties unaffected). 
- **CRUX (explicitly asked):** **A CC BY 4.0 badge on a repo does NOT license third-party scraped content if the original site forbids copying and review text is © individual authors.** CC BY only takes effect over material the licensor **has the right to license** (CC BY 4.0 scope; `01` §EXPERIMENTAL #5 "Re-hosting scraped datasets … unlicensed republishing; underlying site ToS; CC BY-NC-SA 'NC' blocks commercial"). A scraper can't grant you rights in nosetime-exclusive text, nosetime's compilation, nosetime user **香评** (© individual users), brand-owned images, or Wikidata-derived… etc. **nosetime + nosetime-user + nosetime-exclusive-text rights remain; upstream ToS still binds.** Contrast:
  - `xinbo-w/Neural-Network-Sniffs`: **no badge at all** + scraped nosetime. 
  - `MrBob23/perfume-description`: **CC BY 4.0 badge** + scraped Fragrantica (+ LLM-generated descriptions it DID author) + no LICENSE file. 
  - `Scento-com/perfume-dataset`: **CC BY 4.0 claim** + NOT scraped + own-written descriptions + GitHub `NOASSERTION`. 
  - `jdh8/perfumes`: **CC BY 4.0 full text** + own content. 
  **Only the last two are clean; only `jdh8` is perfume + CC BY 4.0 + unscraped; NONE are nosetime + Chinese-localization + CC BY 4.0.**
- **nosetime's own scope vs CC BY 4.0:** nosetime grants *users* power to authorize third parties (§1), but **not** nosetime (site exclusive text ©); the **non-commercial, no-adaptation, attribution** rule applies to **user-content** reposting; a third-party repo cannot grant CC BY 4.0 (commercial + adaptation) over user reviews without **each user's separate authorization** (§1); a repo scraper recorded **no user authorizations**. nosetime footer: **"未经授权禁止转载、摘编、复制或建立镜像"** + "no commercial". **A repo's CC BY tag cannot override `terms.htm` or user ©.**
- **(Contrast, from `01`, not re-derived):** Fragrantica `do not copy anything without prior written permission`, robots `ai-train=no`, Cloudflare, © users; Kaggle/HF per-dataset licenses (CC0/CC BY/CC BY-NC(-SA)/Apache/MIT/"Unknown"/"Other") **don't launder upstream nosetime/Fragrantica ©**; Reddit **no AI training w/o permission** (r/DesiFragranceAddicts, off-notice here but cross-ref `01` §4.4).

### 4.2 Per-candidate analysis: (a) what license covers, (b) scraped?, (c) attribution, (d) non-commercial course-demo OK?, (e) disclose/omit

**1. `xinbo-w/Neural-Network-Sniffs` + `data/perfumes.csv` (the ~37.8k nosetime snapshot)**
- **(a) What license covers:** **Nothing.** No `LICENSE`, no `license`, `license:null`, `/license`→404, no CC BY 4.0. Default **all rights reserved**; uploader holds no rights to grant over nosetime content anyway. `best_model.h5` also unlicensed. (See §2.4.)
- **(b) Scraped?** **YES, from nosetime.com.** README "data from nosetime.com"; `Data Scraper.ipynb` scrapes nosetime `/pinpai/`, `app.nosetime.com/app/search.php`, `www.nosetime.com/app/item.php`, spoofed UAs, **robots-disallowed `/app/`+`/item.php`**; snapshot ~2021-06-09. Scraped `intro` exclusive text; aggregate ratings; `wikidata` links; `tb` third-party links. **nosetime ToS forbids copying/mirroring; `/app` disallowed; not "CC BY 4.0 Chinese localization".**
- **(c) Attribution:** none provided/needed since **no reuse right is granted**; even *if* a demo were permitted, you'd need uploader attribution + **nosetime** attribution + per-field original-source attribution + `wikidata.org`/Wikidata attribution + `img.xssdcdn.com`/brand image © + nosetime `/xiangshui/<id>-…` original links + `未经授权禁止转载…`; for any **user-content** parts the nosetime **non-commercial + no-adaptation + `发表于香水时代Nosetime.com` + original-link + author-name** rule + **per-user authorization for adaptation/commercial** would apply. (Here: no reviews to attribute.) **Attribution cannot cure unlicensed reuse.**
- **(d) Non-commercial course demo?** **No — not legally clean.** nosetime forbids copying/mirroring + exclusive-text reuse **even non-commercially**; scraped against robots/ToS; no repo license; `intro` exclusive text; community-© ratings provenance. The **only** nosetime non-commercial exception is **verbatim user-review reposting with attribution + no adaptation + link** (§1), which this dataset **doesn't contain** and **no per-user authorization** was obtained. **Fair-use/educational is not a substitute and is not guaranteed; honest answer = not usable.** A non-commercial McGill course demo does not change that.
- **(e) Disclose/omit if any use were later cleared in writing:** **Omit** verbatim `intro`/exclusive nosetime text; **omit** any `香评`/review text; **omit** `poster` images + `img.xssdcdn.com` (image © brands); **don't** imply nosetime endorsement; keep `tb` third-party links clearly third-party (don't sell); attribute uploader + **nosetime.com** + original `https://www.nosetime.com/xiangshui/<id>-<slug>.html` links + `发表于香水时代Nosetime.com` (if any user-content) + Wikidata; **disclose** scraped provenance, **stale 2021** snapshot, **not official**, **not licensed**, **not commercial**, **not adapted**; if you can get **written permission** from **nosetime (`contact@nosetime.com`)** + affected users, record scope/attribution. **Safest:** use only uncopyrightable **facts** (perfume name, brand, note names, year, family label as facts, Wikidata-linked facts) **without verbatim prose**, still **credit + disclose + not claim official**; **still** the safe recommendation is **don't use** (see §5). Nothing here changes `01`'s "avoid".

**2. `jdh8/perfumes` (CC BY 4.0, original, NOT nosetime, NOT Chinese-localization)**
- **(a)** `LICENSE` full CC BY 4.0; `spdx CC-BY-4.0`. **(b)** NOT scraped; author's own formulas. **(c)** Attribute `Chen-Pang He (jdh8)`, link repo + license, note changes; no endorsement. **(d)** **Usable with conditions** (CC BY 4.0, commercial + non-commercial + adaptation OK with attribution; **nothing says it's a Chinese localization; it's tiny**). **(e)** It's not nosetime; it's not Chinese; **not** what the claim asserts; `meru.com.tw`/`florihana.com` ingredient links are **third-party**, not covered by CC BY. No reviews. 

**3. `Scento-com/perfume-dataset` (claims CC BY 4.0, original, NOT nosetime, NOT Chinese-localization)**
- **(a)** description + `LICENSE` (188-byte stub) + `datapackage.licenses` say **CC BY 4.0**; **GitHub `license=Other`/`NOASSERTION`** because stub lacks full legalcode. **(b)** NOT scraped from nosetime/Fragrantica; README sources house pages + authorized retailers; **"No third-party text is reproduced and no source texts are included."** **(c)** attribute `Scento — https://www.scento.com/perfume-database`, license link, note changes; honor stub's attribution string. **(d)** **Usable with conditions**, hinging on trusting uploader's provenance + license-stub; **not** nosetime; **not** Chinese; **not** 37.8k. **(e)** `url`→scento.com per row; disclose source; not official. **scento.com itself not verified here.**

**4. `MrBob23/perfume-description` (Hugging Face, NOT GitHub; CC BY 4.0 badge; scraped Fragrantica; NOT Chinese)**
- **`https://huggingface.co/datasets/MrBob23/perfume-description`.** `license: cc-by-4.0` (card frontmatter + API); **`language: en`; `size_categories n<1K`; `modalities text+tabular`; `task_categories text-classification,text-ranking`.** **No standalone LICENSE file** in tree (`.gitattributes`, `README.md`, `perfume_description.py`, `perfume_metadata.csv`, `t1_rankings.csv`, `t2_classifications.csv`, `splits.csv`). `perfume_description.py` = `datasets.GeneratorBasedBuilder`, `_CITATION` **`author={[Your names]}`** placeholder, `_HOMEPAGE="https://github.com/[your-repo]"` placeholder. createdAt 2025-10-09; lastModified 2025-10-09. 
- **(a) CC BY 4.0 tag on README only.** **(b) SCRAPED FRAGRANTICA.** README verbatim: `**Source**: [Fragrantica](https://www.fragrantica.com/)`; `**perfume_metadata.csv**: Source perfume information scraped from Fragrantica`; `description: Original Fragrantica description`; perfume `url` = `https://www.fragrantica.com/perfume/...`; `image_url`=`https://fimgs.net/...`. **`perfume_metadata.csv` fields:** `title,url,gender,description,top_notes,middle_notes,base_notes,main_accords,gender_ratings,seasonal_ratings,price_ratings,image_url,scrape_duration_seconds`; **`scrape_duration_seconds`**; 255 perfumes; plus uploader's **LLM-generated descriptions** + **human annotations** (`t1_rankings`,`t2_classifications`,`splits`; 664 T1 + T2; 5 annotators) which **may** be uploader-owned. **(c)** attribution `MrBob23`, CC BY 4.0, **citation placeholder broken**; but **Fragrantica © + "do not copy anything without prior written permission" + robots `ai-train=no`** remain; uploader can't license scraped Fragrantica text/images/ratings. **(d) NOT usable in the demo** as a clean CC BY source; uploader-authored annotations/outputs **maybe usable-with-conditions** in isolation, but **scraped `perfume_metadata` is provenance-tainted** (`01` §EXPERIMENTAL; `01` lists this exact repo). **(e) omit scraped `description`,`top/middle/base`,`main_accords`,`gender/seasonal/price_ratings`,`image_url`,`url`-content; disclose scraped-Fragrantica provenance; don't claim CC-BY covers Fragrantica.** **Not Chinese; not nosetime.**
- **THE KEY ILLUSTRATION of the crux:** a **CC BY 4.0 badge on top of scraped third-party content does not grant rights.**

**5. `laubonghaudoi/Chinese_Rime` (CC BY 4.0 Chinese localization; NOT perfume)** — CC-BY-4.0 full text; usable-with-conditions **for its own content** (attribution), but **contains no perfume data; can't provide perfume-name/note translations; not nosetime-derived.** Relevant only as "a CC BY 4.0 Chinese-localization repo exists" proof. **No license-clean perfume content.**

**6. Direct nosetime scraping (any endpoint, logged-in or app API; NOT a dataset)** — **not usable.** Perfume pages 302→login; internal `/app/...`/`/item.php` **robots-disallowed**; **nosetime ToS forbids copying/mirroring + exclusive-text reuse + commercial**; © nosetime + © users + © brands; no public API; **EXPERIMENTAL** (`01` §7); would need **written permission from nosetime + affected users** + **not** adapt/commercialize without permission + **non-commercial-attribution-no-adaptation** for user reviews. **In a non-commercial course demo, still not clean** (see `xinbo-w` case). 

**7. Other Chinese-localization repos (non-perfume CC BY 4.0 + non-CC-BY zh sources)** — not usable **for perfume data**; only terminology infrastructure; licenses vary; check each; no perfume + CC BY 4.0 + zh combo found (§3.3). **CJK perfume glossary would have to be self-built.**

---

## 5. Full CC BY 4.0 + Chinese-localization list captured (none perfume)
`laubonghaudoi/Chinese_Rime`; `microsoft/TypeScript-Website-Localizations`; `reactjs/zh-hans.react.dev`; `reactjs/zh-hant.react.dev`; `kubernetes-retired/kubernetes-docs-zh`; `dotnetcore/aspnetcore-doc-cn`; `Muyangmin/glide-docs-cn`; `Vonng/ddia`; `discountry/react`; `xingzhou/k8smeetup.github.io`; `mozilla-l10n/styleguides`; `mozilla-l10n/localizer-documentation`; `neverwin/libuv-docs-chinese`; `OfficeDev/office-js-docs-pr.zh-cn`; `WeihanLi/StackExchange.Redis-docs-zh-cn`; `maikebing/sql-docs.zh-cn`; `alexchen2016/mc-docs.zh-cn`; `Remix1993/dotnet-api-docs.zh-cn`; `LiuMangToo/xamarin-docs.zh-cn`; `haidragon/windows-driver-docs-zh`; `MicrosoftDocs/OfficeDocs-SkypeforBusiness-Test-pr.zh-cn`; `sheng-jie/architecture-center.zh-cn`; `LotroDelver/lotro-delver-i18n-zh`; `ts-zh-docs/TypeScript-zh-Website`; `bingyao/ZDRArcs_South_China`; `LenKiMo/CCFAQTrans`; `Youmiel/MinecraftChineseTranslationPatch`; `Shio796/AE2-Chinese-Guidebook`; `bmyjacks/SoftwareIncSimplifiedChinese`; `E-train-Liu/xv6-riscv-book-chinese`; `mayocream/Translations`; `Vonng/tpme`; `wenweili/AlJabr-1`; `baidu/bfe-book`; `binghe/pcl-cn`; `KokunoYumeto/open-logic-zh-hans-cn`; `Cleaner184/ndlocr-lite-zh`; `ManagerMacho/LimbusAITransMod`; `CB604BL-G/CEPO-Doc-Simplified-Chinese`; `violin0622/SICP-zh-cn`; `cheercheung/awesome-motion-animation`. **Plus perfume+CC BY 4.0 non-Chinese:** `jdh8/perfumes`, `Scento-com/perfume-dataset`, HF `MrBob23/perfume-description`. **No perfume + CC BY 4.0 + Chinese-localization intersection.** (List reflects paced search snapshots; **not exhaustive proof**; absence-of-evidence caveat.)

---

## 6. PART 4 — Verdict per candidate

Scale: **usable / usable with conditions / not usable.**

| # | Candidate | Real? | Exact URL | Format / size / rows | License verbatim | Provenance | Verdict | Conditions / reasons |
|---|---|---|---|---|---|---|---|---|
| **1** | **Alleged ~37.8k Nosetime/香水时代 snapshot (CC BY 4.0 + Chinese localization)** | **Numeric match only; NOT licensed; NOT CC BY 4.0; NOT Chinese-localization** | claim has no URL; matching artifact §2.4 | **`data/perfumes.csv`, CSV, 73,375,525 B, 37,802 rows + header, 25 cols; 23,907 after `top/middle/base` filter** | **NONE — no LICENSE; `license:null`; `/license`→404; not CC BY 4.0** | scraped nosetime app endpoints (robots-disallowed; `01` EXPERIMENTAL) 2021; `intro` © nosetime; aggregates © nosetime+users; no reviews | **NOT USABLE** | No license; scraped against ToS; nosetime forbids copying/mirroring + exclusive-text; ©; not Chinese-localization; stale 2021; **claim as stated is FALSE.** Safe fallbacks §7. |
| **2** | **`xinbo-w/Neural-Network-Sniffs`** | YES | `https://github.com/xinbo-w/Neural-Network-Sniffs` ; `…/blob/main/data/perfumes.csv` ; `…/raw/…` `https://raw.githubusercontent.com/xinbo-w/Neural-Network-Sniffs/main/data/perfumes.csv` | CSV UTF-8; 73,375,525 B; **37,802 + header; 25 fields; 23,907 usable**; + `best_model.h5` | **none** | scraped nosetime 2021; `intro` exclusive; `tb` 3rd-party; images © brands; `wikidata` links | **NOT USABLE** | unlicensed + scraped + stale + no reviews + no zh-localization; `01` `avoid`. **EXPERIMENTAL if you get written permission + keep attribution + non-commercial-no-adaptation + no verbatim exclusive text.** |
| **3** | **`MONN0529/Nosetime`** | YES | `https://github.com/MONN0529/Nosetime` | empty | **none** | n/a | **NOT USABLE** | nothing there. |
| **4** | **`junightCode/nosetime`** | YES | `https://github.com/junightCode/nosetime` | Python app skeleton | **none** | not nosetime data | **NOT USABLE** (for data) | no snapshot; local creds not reused. |
| **5** | **`woshilaoda97/nosetime`** | YES | `https://github.com/woshilaoda97/nosetime` | React app + 12,487 B mock | **none** | mock | **NOT USABLE** | no nosetime data. |
| **6** | **`hjp/xssd`** | YES | `https://github.com/hjp/xssd` | C | **none** | NOT nosetime ("eXtremely Simple SuDo") | **NOT USABLE** | irrelevant; `xssd`≠nosetime. |
| **7** | **nosetime.com direct scraping** | site yes | `https://www.nosetime.com` ; `…/xiangshui/<id>-<slug>.html` ; `…/app/item.php` ; `app.nosetime.com/app/search.php` ; `…/robots.txt` ; `…/terms.htm` | HTML→302 login; undocumented JSON app endpoints | **ToS restricts; no license; robots disallows `/app/`,`/item.php`,`/ajax`; ©** | first-party | **NOT USABLE** | no public API; login; **EXPERIMENTAL**; need written permission + user auth + no adaptation + no commercial + attribution + `发表于香水时代Nosetime.com`. |
| **8** | **Any CC BY 4.0 Chinese-localization perfume repo** | **NONE FOUND** | — | — | — | — | **NOT USABLE (doesn't exist)** | no perfume + CC BY 4.0 + zh-localization intersection; **do not invent**; §3. |
| **9** | **`jdh8/perfumes`** | YES | `https://github.com/jdh8/perfumes` ; `…/LICENSE` | `LICENSE`+`README`; 2 perfumes; %v/v | **`Attribution 4.0 International`; `CC-BY-4.0`; `Creative Commons Attribution 4.0 International`; canonical `https://creativecommons.org/licenses/by/4.0/legalcode`** | own; not scraped | **USABLE WITH CONDITIONS** | attribute `Chen-Pang He (jdh8)`, link, note changes; no endorsement; **not Chinese; not nosetime; not 37.8k; tiny.** |
| **10** | **`Scento-com/perfume-dataset`** | YES | `https://github.com/Scento-com/perfume-dataset` | CSV/JSONL+Frictionless; **1,479+160+420**; `datapackage.json` | **`Creative Commons Attribution 4.0 International (CC BY 4.0)…Full text…Attribution: Scento — https://www.scento.com/perfume-database`** + `CC-BY-4.0`; **GitHub `Other`/`NOASSERTION`** | NOT scraped; own descriptions; house+authorized-retailer facts | **USABLE WITH CONDITIONS** | attribute `Scento — https://www.scento.com/perfume-database`, license, note changes; honor stub; **not Chinese; not nosetime; not 37.8k; scento.com unverified.** |
| **11** | **`MrBob23/perfume-description`** (HF, not GitHub) | YES | `https://huggingface.co/datasets/MrBob23/perfume-description` | CSV; 255 + 664/…; **English** | `license: cc-by-4.0` frontmatter; **no LICENSE file** | **scraped Fragrantica + LLM-gen + human** | **NOT USABLE** (scraped parts); uploader-authored bits **maybe usable-with-conditions** | **CC BY ≠ license over scraped Fragrantica**; `do not copy…without prior written permission`, `ai-train=no`, © users; broken `_CITATION`; **not Chinese; not nosetime.** |
| **12** | **`laubonghaudoi/Chinese_Rime`** | YES | `https://github.com/laubonghaudoi/Chinese_Rime` | zh input schemas | **CC-BY-4.0 full** | own | **USABLE WITH CONDITIONS** (own content; attribution) | **not perfume; no perfume zh data; not nosetime.** |
| **13** | **Other CC BY 4.0 Chinese-localization (docs/i18n/dict, §5)** | YES | §5 list | various | **CC-BY-4.0** | own/upstream-check | **USABLE WITH CONDITIONS** for their own content | **not perfume; can't supply perfume zh; check upstream for embedded third-party text.** |
| **14** | **Wikidata `zh` + zh.wikipedia.org** (`01`, re-cited) | YES | `https://query.wikidata.org/sparql`; `…/wiki/Special:EntityData/Q820507.json`; `https://zh.wikipedia.org` | SPARQL/JSON; dumps | **Wikidata CC0; Wikipedia CC BY-SA 4.0 + GFDL** | community; **NOT nosetime-scraped** | **USABLE WITH CONDITIONS** (not CC BY 4.0; not a GitHub localization repo; metadata only) | clean legal zh names (`name_zh`); no perfume notes/ratings/reviews; attribution; no overclaim. (`01`.) |
| **15** | **Self-built `name_zh` + `zh_glossary` / 前调·中调·后调 mapping** | app-level | this repo `data/zh_glossary.json` (app refs `01` §8; **not in this checkout; not a licensed CC BY repo**) | json | **n/a (own work)** | own + derive from clean sources | **USABLE WITH CONDITIONS** (own creation) | **CJK glossary NOT course-taught (`04` §4.3 #2/#14); EXPERIMENTAL; honest-eval; no copied verbatim nosetime; if sourced from nosetime/others, check licenses.** |

---

## 7. FINAL VERDICT on the user's claim + what to actually use

**Claim as stated is NOT supported.**
1. **"~37.8k-row Nosetime snapshot"** — **TRUE only for one unlicensed scrape.** `xinbo-w/Neural-Network-Sniffs`, `data/perfumes.csv`, **37,802 rows + header, 25 cols**, **nosetime-scraped 2021**, **no reviews**, **stale**, **no license**, **not official**. (Not exactly 37,800; repo says ">30k"; saved metadata `0 to 37801`.) **Nothing matching is on Kaggle/HF.**
2. **"CC BY 4.0"** — **FALSE.** Not on the snapshot; no CC BY 4.0 nosetime repo anywhere. The repo has **no license**. And **even where CC BY 4.0 is claimed/set (e.g. `MrBob23`, `Scento`), it cannot override nosetime/Fragrantica © + ToS + user-©; `xinbo-w` has no badge at all.**
3. **"Chinese localization repos"** — **no perfume Chinese-localization repo; no CC BY 4.0 perfume-zh / note-translation / 前调·中调·后调 / zh-perfume-dictionary repo on GitHub.** Only non-perfume CC BY 4.0 Chinese localization exists (§3.3, §5); only non-CC-BY Chinese perfume sources exist (nosetime, `fragrantica.asia`, Wikidata `zh`, app CJK).
4. **"Can be used in this course demo"** — **the claimed artifacts: NO.** Not clean-licensed; scraped; nosetime ToS + © + login + no-API + robots; not Chinese-localization. `01`'s nosetime verdict (`avoid`/`EXPERIMENTAL`) stands. **Non-commercial educational demo ≠ automatic legal safe harbor**; nosetime's non-commercial exception is narrow (verbatim **user reviews** only, with attribution + no adaptation + link + `发表于香水时代Nosetime.com`; §1), and this dataset has **no reviews** + **no per-user grants** + **exclusive text**.

### Single most important licensing conclusion
> **A "CC BY 4.0" badge on a GitHub repo cannot license data scraped from nosetime (whose terms forbid copying/mirroring and reserves exclusive text; user reviews are © individuals; app endpoints are robots-disallowed; no public API) or from Fragrantica (all rights reserved; `do not copy anything without prior written permission`; `ai-train=no`); a repo can only grant rights in content it actually owns, attribution cannot cure upstream infringement, and nosetime's own carve-out is only *non-commercial, unmodified, attributed, linked verbatim user reviews* — which this metadata-only 37,802-row nosetime scrape does not contain. And in fact NO such CC BY 4.0 + Chinese-localization + nosetime snapshot exists: `xinbo-w/Neural-Network-Sniffs` has NO license, and NO CC BY 4.0 Chinese-perfume-localization repo was found on GitHub. Therefore the claimed artifact is NOT usable in this course demo.**
(Concrete cleaner alternatives: `jdh8/perfumes` CC BY 4.0 own-formulas; `Scento-com/perfume-dataset` claimed CC BY 4.0 non-scraped own-descriptions; Wikidata CC0 `zh`; self-built zh glossary; obtain **written permission** from nosetime `contact@nosetime.com` + affected users; `01` §10 pipeline.)

### Course-demo fit (`research_notes/04_extended_course_material.md` §4, corrected verdict — NOT re-derived, just applied)
- **Course-supported:** honest text analytics; **TF-IDF + cosine + KNN**; **RAG** `documents→retrieve top-k→augment→generate`, no fine-tuning; sentence-transformer **`all-MiniLM-L6-v2`, 384-d, L2-normalized, FAISS `IndexFlatIP`, inner-product=cosine**; local **`Qwen/Qwen2.5-0.5B-Instruct`, greedy `do_sample=False`, chat template, grounding + abstention + actual-ID `[ID]` citations**; **Recall@k + appropriate-abstention, two-stage, no leakage, same split, honest limits**; **polite data acquisition (robots/rate-limit/ToS + CSV snapshot!)**; **Flask** `python:3.11-slim` `GET /`,`GET /health`,`GET /sample/<int:i>`,`POST /predict`. (`04` §4.2, §4.4.)
- **Course-*not*-taught / EXPERIMENTAL (`04` §4.3):** **CJK glossary / cross-lingual expansion; `zh_glossary`; `name_zh`; CJK negation; CJK/multilingual corpora; `stop_words='english'` only; no Chinese-CJK in course.** **hybrid RRF;** custom negation-preserving TF-IDF bigrams beyond ASS4-LDA; hand-tuned thresholds; Mode E extras; **commercial-recommender validation / NDCG/MRR** (Recall@k ≠ commercial); **fine-tuning; LLM APIs; non-local Qwen; persisted index; region filtering.** 
- **So even where data were usable-with-conditions (`jdh8`, `Scento`, Wikidata `zh`, self-built glossary):** feed it into **course-supported** pipeline only; any **Chinese handling** stays **app-extension EXPERIMENTAL**; **must NOT mark CJK as `[COURSE-STANDARD]`**; **honest eval** on held-out set; **no leakage**; **no commercial-ranking claims**; **attribution + disclosure + no verbatim scraped provenance-risk text**; **not** cite `04` "CJK not taught" as a data-license question — it's orthogonal. **The licensing conclusion (§7) dominates: don't ship the claimed artifacts.**
- **Correct reading of `04` §4.4 (as instructed):** course **supports** TF-IDF/KNN; **RAG + FAISS + MiniLM + Qwen**; **honest eval**; **CJK glossary expansion is NOT course-taught.** (Not `RAG/FAISS/Flask = experimental`; not `CJK taught`.)

### Recommended safe Chinese layer (not the claimed artifacts)
- **Wikidata `zh`** (CC0) + **zh.wikipedia** (CC BY-SA) for `name_zh`/brand-zh (`01` §8; `04`; app schema `name_zh`); 
- **self-built `zh_glossary`** for 前调/中调/后调→top/middle/base, note-zh→en, family mapping (app-extension, EXPERIMENTAL; not course-taught; own content); 
- **CC BY 4.0 clean sources** `jdh8/perfumes` / `Scento-com/perfume-dataset` for own-content perfume facts with attribution; 
- **never** verbatim nosetime exclusive `intro`, **never** nosetime/Fragrantica scraped corpora, **never** verbatim user reviews/香评 without the nosetime rules + per-user authorization + no-adaptation + non-commercial + `发表于香水时代Nosetime.com`, **never** © images; 
- **if nosetime data is truly needed, obtain written permission** from nosetime (`contact@nosetime.com`) + affected users first (`01`); keep attribution/disclosure; don't adapt; non-commercial only; document.

---

## 8. Explicitly NOT verified / honest caveats
- **No 37,800-exact re-count.** `37,802` is `0..37801`+1 from **repo-recorded `df.info()`** + verified header + `73,375,525 B` size + `to_csv(index=None)`; **not re-counted by downloading the 73.4 MB CSV** (no-large-download rule). `wc -l` would overcount embedded newlines anyway. saved `df.info()` reads `23,907 filtered`; per-column nulls (non-null /23,907) read in full: `cnname 23743`, `attrib 23872`, `perfumer 9709`, `perfumers 9709`, `fragrance 22284`, `poster 12916`, `intro 16278`, `tb 816`, `odor 77`, others `23907`; nulls are reported for the **post-filter** frame; **raw (pre-filter) nulls + raw `N` not separately re-counted.** 
- **`odor` has 77 non-null in filtered df (saved `odor 77`) but its content/semantics are NOT inspected; `odor` not used by modeling.** `s0`/`s1` semantics undocumented; `ptimevote` semantics; `uoodor`[sic]/`woriname`; `女飫`[sic, likely `女香`]; `s1=10`-scale assumption; nosetime `评分 x/10` per `01`; `poster` `float64`+`img.xssdcdn.com`, `tb` `{'try':…}`+`weidian`, `intro` 16,278-non-null exclusive-text; **no machine-readable schema / no JSON-LD logged-out** (`01` §9); app `istars` NOT in CSV; `perfumers`-vs-`perfumer` both 9,709.
- **Code-search incompleteness:** API `/search/code` **401** + web `logged_in:false`; repo-level inspection + `perfumes.csv` name-search done instead; **not proof of absence**.
- **GitHub rate-limit snapshots:** `search` 10/min, `core` 60/hr; `429`/`403 rate limit exceeded` observed; results re-run paced; **not exhaustive**; future searches may surface more. 
- **Scento `scento.com`, `meru.com.tw`, `florihana.com`, `weidian.com`, `fimgs.net`, `img.xssdcdn.com`, `wikidata.org`-linked facts, `fragrantica.asia`, `scento` snapshot freshness, `Scento` license-stub chain not independently verified**; `Scento` GitHub `NOASSERTION` noted. `jdh8` named attribution inferred from repo owner + README (no explicit attribution string).
- **`xinbo-w` author "Hubert Wang"** from README; **"user `香评`-free" verified by header inspection, not by parsing all 73 MB.**
- **nosetime `app/*` live-200 nuance** recorded honestly vs `01`; **still robots-disallowed + ToS**; **no public API.**
- **Prior `01` facts carried forward, not re-fetched here:** Fragrantica verbatim/robots/Cloudflare; Kaggle/HF extra licenses; Wikidata counts; Reddit; `PerfumeDB`/`FragDB`; app-schema; concentration vocab; nosetime FAQ/taxonomy. **`fragrantica.asia` not re-fetched in this task.**
- **No legal advice.** This is provenance + license-text analysis, not a legal opinion; **verify current nosetime `terms.htm` + CC BY 4.0 legalcode + repo `LICENSE` before any use; when unsure, get written permission.** A **non-commercial course demo is not itself a license.**
- **Read-only honored; only `research_notes/05_chinese_sources_validation.md` created; no existing file edited.**

---

## 9. Key evidence URLs (all fetched in-session unless `01`-cited)
**The ~37.8k artifact:** `https://github.com/xinbo-w/Neural-Network-Sniffs`; `https://api.github.com/repos/xinbo-w/Neural-Network-Sniffs`; `…/git/trees/main?recursive=1`; `…/license`→404; `https://raw.githubusercontent.com/xinbo-w/Neural-Network-Sniffs/main/README.md`; `…/main/data/perfumes.csv` (Range `bytes=0-…`); `…/main/Data%20Scraper.ipynb`; `…/main/Perfume%20Modeling.ipynb`; `…/main/best_model.h5`; `…/main/data`. Scraper targets (do-not-scrape): `https://www.nosetime.com/pinpai/`; `https://app.nosetime.com/app/search.php?type=item&in=brandid&word={}&page={}&orderby=hot&desc=-`; `https://www.nosetime.com/app/item.php?id=`; `https://app.nosetime.com/app/item.php`.
**Other nosetime repos:** `https://github.com/MONN0529/Nosetime`; `https://github.com/junightCode/nosetime` (+ `handler/handler_connect/nosetime_rds.py`, `handler/setting.py`); `https://github.com/woshilaoda97/nosetime`; `https://github.com/hjp/xssd`; `https://github.com/eva1963/eslint-plugin-noSetimeoutTime`.
**nosetime site:** `https://www.nosetime.com`; `/robots.txt`; `/terms.htm` (`https://www.nosetime.com/terms.htm`); `/xiangshui/176738-cedrus-intense.html`→302; `/xiangshui/164670-ludanshi-serge-lutens-santal-majuscule.html`→302; `/app/item.php?id=176738`→200 JSON (robots-disallowed); `app.nosetime.com/app/search.php…`→200; `app.nosetime.com/`→404; `app.nosetime.com/api`→404; `www.nosetime.com/api`→404; `api.nosetime.com`→DNS; `www.nosetime.com/app/item.php`→200(robots-disallowed); `img.xssdcdn.com`. (`01`.)
**CC BY 4.0 perfume:** `https://github.com/jdh8/perfumes`; `…/LICENSE`; `…/README.md`; `…/license`. `https://github.com/Scento-com/perfume-dataset`; `…/LICENSE`(188 B); `…/README.md`; `…/datapackage.json`; `…/perfumes.csv`; `…/perfumes.jsonl`; `…/houses.csv`; `…/materials.csv`. **HF:** `https://huggingface.co/datasets/MrBob23/perfume-description`; `…/resolve/main/perfume_metadata.csv`; `…/raw/main/README.md`; `…/resolve/main/perfume_description.py`; `…/tree/main`. 
**CC BY 4.0 Chinese localization:** `https://github.com/laubonghaudoi/Chinese_Rime`; + §5 list. **License text:** `https://creativecommons.org/licenses/by/4.0/legalcode`. 
**Search endpoints (with statuses §0):** `https://api.github.com/search/repositories?q=…`, `/search/code`, `/rate_limit`; `https://github.com/search?q=…&type=repositories`, `type=code`; `https://huggingface.co/api/datasets?search=…`; `https://www.kaggle.com/api/v1/datasets/list?search=…`. `websearch`→429.
**Course context:** `research_notes/01_data_sources.md`; `research_notes/04_extended_course_material.md` §4 (read-only).
