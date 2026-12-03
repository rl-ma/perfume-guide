# PerfumePedia — 150-Row Review Linking Check (Reviewer Guide)

Thanks for helping check our perfume review linker!  
**Time needed:** ~25–35 minutes (about 10–15 seconds per row).  
**File to edit:** `entity_link_audit_150.csv`

---

## What Are We Checking?

We have **57,700 YouTube comments and Reddit posts** about perfumes, and a catalog of **1,496 perfumes**.  
An automated script read each comment/post and tried to figure out **which perfume(s)** the person was talking about.

Before we show these community review stats inside PerfumePedia's AI Advisor, we need a human to check **150 sample rows** to confirm the automated matcher is at least **90% accurate**.

---

## Step 1 — Open the Spreadsheet

1. Open **`entity_link_audit_150.csv`** in **Excel** or **Google Sheets**.
2. Turn on **Freeze Top Row** (`View → Freeze → 1 row`).
3. Turn on **Text Wrapping** for columns **`parent_title`** and **`text_snippet`** so you can read the full text comfortably.

---

## Step 2 — Only Focus on 6 Columns

You can ignore technical columns like `split`, `item_id`, `created_at`, `season`, and `confidence`.  
For each row, just read these **4 input columns**:

| Column | What it shows |
|---|---|
| **`parent_title`** | The YouTube video title or Reddit post title (gives context for short comments). |
| **`text_snippet`** | The actual comment or post text written by the user. |
| **`link_class`** | What our system decided: `catalog_match`, `out_of_catalog_perfume`, or `not_a_perfume`. |
| **`linked_perfume_names`** *(and `linked_brands`)* | The exact perfume name(s) or brand(s) our system matched. |

Then fill in the **2 blank columns** at the far right:

| Column to fill | What to enter |
|---|---|
| **`human_correct_1_or_0`** | Type **`1`** if the match is right, or **`0`** if it's wrong. |
| **`human_notes`** | Leave blank if you typed `1`. If you typed `0`, write a short tag + reason (see below). |

---

## Step 3 — How to Decide `1` (Correct) vs. `0` (Wrong)

### Case A: `link_class` is `catalog_match` *(Rows 2–101)*
Our system says the user is talking about the perfume(s) listed in **`linked_perfume_names`**.

- Enter **`1`** if the comment/post really is talking about **every** perfume listed in `linked_perfume_names`.
  - *Tip for `parent_title_match` rows:* Short YouTube comments like *"This lasted 10 hours on me!"* don't repeat the perfume name. If the video title (`parent_title`) is specifically reviewing that perfume, enter **`1`**.
- Enter **`0`** if:
  - A normal English word/phrase was mistaken for a perfume name (e.g., *"I guess"* matched as brand *Guess*).
  - It linked the **wrong version/flanker** (e.g., user clearly said *Sauvage Elixir*, but it linked *Sauvage EDT*).
  - The YouTube video is a **"Top 10" listicle** and the comment is clearly talking about a different perfume than the one linked.
  - Even **one** perfume in a multi-perfume list is wrong.

### Case B: `link_class` is `out_of_catalog_perfume` *(Rows 102–131)*
Our system found a brand (`linked_brands`), but said the specific perfume isn't in our 1,496-perfume catalog (or the user only mentioned the brand generally).

- Enter **`1`** if that brand really is mentioned, and no obvious major catalog perfume was missed.
- Enter **`0`** if the brand itself was a false match (e.g., *"guess"* used as an everyday verb) OR if a very clear catalog perfume was missed.

### Case C: `link_class` is `not_a_perfume` *(Rows 132–151)*
Our system said this comment is general chatter / not about a catalog perfume.

- Enter **`1`** if it's general chat, creator praise (*"Great video!"*), or off-topic.
- Enter **`0`** if the comment clearly names a well-known perfume or brand that should have been caught.

---

## Step 4 — Quick Error Tags (Only When You Enter `0`)

Whenever you enter **`0`**, add one of these short tags in **`human_notes`** so we know how to fix the script:

- **`false_phrase`** — everyday word mistaken for a perfume/brand *(e.g., `false_phrase: "guess" is a verb`)*
- **`wrong_flanker`** — matched the wrong flanker/concentration *(e.g., `wrong_flanker: meant Sauvage Elixir`)*
- **`listicle_mismatch`** — "Top 10" video title assigned the wrong perfume to a generic comment
- **`missed_alias`** — real perfume missed because of a nickname/abbreviation *(e.g., `missed_alias: BDC = Bleu de Chanel`)*

---

## Step 5 — Quick Examples

| `parent_title` | `text_snippet` | `link_class` | `linked_perfume_names` | Score | `human_notes` |
|---|---|---|---|---|---|
| *My Favorite Summer Perfumes* | *"I want Mojave Ghost in the worst way."* | `catalog_match` | `Byredo — Mojave Ghost` | **`1`** | *(blank)* |
| *Top 10 Worst Blind Buys* | *"Great video as always!"* | `catalog_match` | `Dior — Sauvage Eau de Parfum` | **`0`** | `listicle_mismatch` |
| *Best Cheapies 2025* | *"I guess I'll try a decant first"* | `out_of_catalog_perfume` | *(brand: `guess`)* | **`0`** | `false_phrase: "guess" is a verb` |
| *Dior Sauvage Elixir Full Review* | *"Lasts 12+ hours on my jacket easily"* | `catalog_match` | `Dior — Sauvage Elixir` | **`1`** | *(blank)* |

---

## Step 6 — Send It Back!

1. Double-check that all **150 rows** have either `1` or `0` in `human_correct_1_or_0`.
2. Save the file as **`entity_link_audit_150_graded.csv`** (or keep the same name) and send it back.
3. We'll run a quick check on the precision score (target: **≥ 90% on `catalog_match`**) and patch any recurring `false_phrase` or `missed_alias` items!
