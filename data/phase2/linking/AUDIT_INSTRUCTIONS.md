# PerfumePedia — 150-Row Review Linking Check (Reviewer Guide)

Thanks for helping check our perfume review linker!  
**Time needed:** ~25–35 minutes (about 10–15 seconds per row).  
**File to edit:** `entity_link_audit_150_reviewer.xlsx` *(works in both Excel and Google Sheets, with dropdown menus and an auto-updating scorecard tab; raw CSV is also kept in `entity_link_audit_150.csv`)*

---

## What Are We Checking?

We have **57,700 YouTube comments and Reddit posts** about perfumes, and a catalog of **1,496 perfumes**.  
An automated script read each comment/post and tried to figure out **which perfume(s)** the person was talking about.

Before we show these community review stats inside PerfumePedia's AI Advisor, we need a human to check **150 sample rows** to confirm the automated matcher is at least **90% accurate**.

---

## Step 1 — Open the Workbook

1. Open **`entity_link_audit_150_reviewer.xlsx`** in **Excel** or **Google Sheets** (`File → Import` or upload to Google Drive).
2. Technical columns are already removed, text wrapping and frozen headers are already set, and the **3 columns you fill in (`H`, `I`, `J`) are highlighted in light cream**.

---

## Step 2 — Only Focus on the Cream Columns (`H`, `I`, `J`)

For each row on the **`Audit (150 Rows)`** tab, read:
- **`Video / Post Title`** — YouTube video title or Reddit post title (context).
- **`Comment / Post Text`** — the actual comment or post written by the user.
- **`System Decision`** — `catalog_match`, `out_of_catalog_perfume`, or `not_a_perfume`.
- **`Matched Perfume(s) / Brand(s)`** — exact perfume name(s) or brand(s) matched.

Then fill in the **3 cream columns**:

| Column | What to do |
|---|---|
| **`Correct? (1 or 0)`** (Col `H`) | Use the **dropdown** to pick **`1`** (correct) or **`0`** (wrong). |
| **`Error Tag (if 0)`** (Col `I`) | Leave blank if `1`. If `0`, use the **dropdown** (`false_phrase`, `wrong_flanker`, `listicle_mismatch`, `missed_alias`, `wrong_brand`, `other`). |
| **`Optional Notes`** (Col `J`) | Optional short note (e.g., which nickname was missed or what phrase caused the error). |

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
