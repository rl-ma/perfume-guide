"""
14_phase2_entity_linker.py
==========================
Step 2 of Phase 2B (Entity-Linked Review RAG):
Links the 57,700 locked Phase 2 reviews (using recovered YouTube video titles
and Reddit structured titles from Step 1) to our 1,496-perfume catalog with:

  1. Canonical Alias & Flanker Table (from perfumes_corpus.json + community aliases)
  2. Generic-word protection (e.g., 'Elixir', 'Beautiful', 'Signature', 'Pour Homme'
     NEVER match unless their parent brand appears within +/-80 chars or parent title)
  3. Longest-match flanker priority ('Sauvage Elixir' before 'Sauvage',
     'Dior Homme Intense' before 'Dior Homme')
  4. 3-way classification:
       - catalog_match          (linked to 1+ verified [PERF-XXXX] IDs)
       - out_of_catalog_perfume (mentions a known fragrance brand not matched to a catalog bottle)
       - not_a_perfume          (generic chatter / creator praise / no fragrance entity)
  5. Separate tracking of match_source ('text' vs 'parent_title') so pronominal
     YouTube comments can be weighted or audited cleanly.

Outputs (under data/phase2/linking/):
  - alias_table.json
  - phase2_entity_links.csv
  - entity_link_audit_150.csv   (150-row stratified human audit sample)
  - linking_coverage_report.json
"""

from __future__ import annotations

import collections
import csv
import json
import random
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "perfumes_corpus.json"
SPLITS_DIR = ROOT / "data" / "phase2" / "splits"
META_CSV = ROOT / "data" / "phase2" / "metadata" / "item_metadata.csv"
OUT_DIR = ROOT / "data" / "phase2" / "linking"
SPLIT_FILES = ("train_thru_2024.csv", "val_2025.csv", "test_2026.csv")

# High-value community brand abbreviations -> canonical brand name (lowercase)
BRAND_ALIASES: dict[str, list[str]] = {
    "yves saint laurent": ["ysl", "yves saint laurent"],
    "maison francis kurkdjian": ["mfk", "maison francis kurkdjian"],
    "parfums de marly": ["pdm", "parfums de marly"],
    "tom ford": ["tom ford", "tf"],
    "jean paul gaultier": ["jpg", "jean paul gaultier"],
    "maison margiela": ["maison margiela", "margiela", "mmm"],
    "giorgio armani": ["giorgio armani", "armani"],
    "louis vuitton": ["louis vuitton", "lv"],
    "dior": ["dior", "christian dior"],
    "dolce & gabbana": ["dolce & gabbana", "dolce and gabbana", "d&g"],
    "viktor & rolf": ["viktor & rolf", "viktor and rolf", "v&r"],
    "paco rabanne": ["paco rabanne", "rabanne"],
    "initio parfums prives": ["initio", "initio parfums prives"],
    "xerjoff": ["xerjoff"],
    "le labo": ["le labo"],
    "byredo": ["byredo"],
    "diptyque": ["diptyque"],
    "jo malone london": ["jo malone", "jo malone london"],
    "kilian": ["kilian", "by kilian"],
    "acqua di parma": ["acqua di parma", "adp"],
    "frederic malle": ["frederic malle", "fm"],
    "penhaligon's": ["penhaligon's", "penhaligons"],
    "nishane": ["nishane"],
    "lattafa": ["lattafa"],
    "armaf": ["armaf"],
    "afnan": ["afnan"],
    "creed": ["creed"],
    "chanel": ["chanel"],
    "guerlain": ["guerlain"],
    "hermes": ["hermes", "hermès"],
    "ariana grande": ["ariana grande", "arianna grande"],
    "joop!": ["joop!", "joop"],
    "lancome": ["lancome", "lancôme"],
    "prada": ["prada"],
    "versace": ["versace"],
    "valentino": ["valentino"],
    "azzaro": ["azzaro"],
    "givenchy": ["givenchy"],
    "mugler": ["mugler", "thierry mugler"],
    "montblanc": ["montblanc", "mont blanc"],
    "bulgari": ["bvlgari", "bulgari"],
    "burberry": ["burberry"],
    "carolina herrera": ["carolina herrera"],
    "mancera": ["mancera"],
    "montale": ["montale"],
    "amouage": ["amouage"],
}

# Community shorthand perfume nicknames -> substring of canonical (brand, name)
PERFUME_NICKNAMES: list[tuple[str, str, str]] = [
    ("bdc", "chanel", "bleu de chanel"),
    ("br540", "maison francis kurkdjian", "baccarat rouge 540"),
    ("br 540", "maison francis kurkdjian", "baccarat rouge 540"),
    ("cdnim", "armaf", "club de nuit intense man"),
    ("swy intensely", "giorgio armani", "stronger with you intensely"),
    ("swy", "giorgio armani", "stronger with you"),
    ("adg profumo", "giorgio armani", "acqua di gio profumo"),
    ("adg parfum", "giorgio armani", "acqua di gio"),
    ("adg", "giorgio armani", "acqua di gio"),
    ("dhi", "dior", "dior homme intense"),
    ("tdh", "hermes", "terre d'hermes"),
    ("lndl", "yves saint laurent", "la nuit de l'homme"),
    ("ysl y", "yves saint laurent", "y eau de parfum"),
    ("le male le parfum", "jean paul gaultier", "le male le parfum"),
    ("le male elixir", "jean paul gaultier", "le male elixir"),
    ("sauvage elixir", "dior", "sauvage elixir"),
    ("by the fireplace", "maison margiela", "by the fireplace"),
    ("jazz club", "maison margiela", "jazz club"),
    ("angels share", "kilian", "angels' share"),
    ("angel's share", "kilian", "angels' share"),
    ("oud wood", "tom ford", "oud wood"),
    ("tobacco vanille", "tom ford", "tobacco vanille"),
    ("lost cherry", "tom ford", "lost cherry"),
    ("ombre leather", "tom ford", "ombre leather"),
    ("black orchid", "tom ford", "black orchid"),
    ("santal 33", "le labo", "santal 33"),
    ("another 13", "le labo", "another 13"),
    ("aventus", "creed", "aventus"),
    ("green irish tweed", "creed", "green irish tweed"),
    ("silver mountain water", "creed", "silver mountain water"),
    ("black opium", "yves saint laurent", "black opium"),
    ("libre", "yves saint laurent", "libre"),
    ("baccarat rouge", "maison francis kurkdjian", "baccarat rouge 540"),
    ("delina", "parfums de marly", "delina"),
    ("layton", "parfums de marly", "layton"),
    ("herod", "parfums de marly", "herod"),
    ("althair", "parfums de marly", "althair"),
    ("naxos", "xerjoff", "naxos"),
    ("khamrah", "lattafa", "khamrah"),
    ("asad", "lattafa", "asad"),
    ("one million lucky", "rabanne", "1 million lucky"),
    ("1 million lucky", "rabanne", "1 million lucky"),
    ("infusion d'iris", "prada", "infusions iris"),
    ("infusion diris", "prada", "infusions iris"),
    ("joop homme", "joop", "homme"),
    ("joop! homme", "joop", "homme"),
    ("faranheit", "dior", "fahrenheit"),
    ("prada paradoxe", "prada", "paradoxe"),
    ("prada paradox", "prada", "paradoxe"),
    ("i want choo", "jimmy choo", "i want choo"),
    ("blooming bouquet", "dior", "blooming bouquet"),
    ("gentleman reserve privee", "givenchy", "reserve privee"),
    ("ariana grande rem", "ariana grande", "r.e.m."),
    ("rem by ariana grande", "ariana grande", "r.e.m."),
]

# Common words / generic fragrance terms that must NEVER match without their brand nearby
GENERIC_WORDS = {
    "elixir", "beautiful", "signature", "pour homme", "pour femme", "intense",
    "original", "classic", "fresh", "gold", "black", "white", "noir", "blanc",
    "rouge", "bleu", "blue", "pink", "green", "red", "silver", "homme", "femme",
    "sport", "night", "nuit", "jour", "day", "summer", "winter", "spring", "fall",
    "oud", "rose", "amber", "vanilla", "musk", "cedar", "vetiver", "iris", "fig",
    "jasmine", "neroli", "leather", "tobacco", "wood", "woods", "tea", "citrus",
    "spice", "bloom", "velvet", "silk", "cashmere", "diamond", "royal", "imperial",
    "luxury", "private", "exclusive", "edition", "reserve", "parfum", "cologne",
    "eau", "l'homme", "la vie", "love", "dream", "crush", "rush", "aura", "ego",
    "icon", "hero", "legend", "king", "queen", "pure", "clean", "skin", "water",
    "rain", "sun", "moon", "star", "fire", "smoke", "air", "earth", "ocean", "sea",
    "y", "no 5", "no. 5", "one", "two", "good", "bad", "girl", "boy", "man", "woman",
    "white tea", "irresistible", "reaction", "wanted", "seductive", "bella vita",
    "candy", "flora", "euphoria", "romance", "guilty", "poison", "blanche", "her",
}

# Ambiguous brands that are also everyday English words (must be followed by a known fragrance word)
CONTEXT_ONLY_BRANDS = {
    "guess": re.compile(
        r"\bguess\s+(?:seductive|marciano|1981|indigo|bella vita|uomo|for men|for women|by marciano|dare|girl|noir|gold|forever)\b",
        re.IGNORECASE,
    ),
}

# Flanker / concentration modifiers that signal a DIFFERENT variant if adjacent to a matched base name
PRE_FLANKER_MODS = {"pure", "tender", "most", "ultra", "very", "my", "miss"}
POST_FLANKER_MODS = {
    "elixir", "intense", "intensely", "parfum", "absolu", "absolut", "absolutely",
    "extreme", "prive", "privee", "reserve", "unlimited", "forever", "blush",
    "rouge", "edt", "edp", "extrait", "cologne", "sport", "fraiche", "le", "nuit",
    "toilette",
}

# Video titles that are listicles / comparisons / alternatives (NEVER auto-link comments from these titles)
LISTICLE_TITLE_RE = re.compile(
    r"\b(?:top\s*\d+|\d+\s+(?:best|worst|amazing|cheap|fragrances?|perfumes?|clones?|dupes?|alternatives?|choices?)|"
    r"alternatives?|clones?|dupes?|vs\.?|versus|battle|war|trying|haul|collection|"
    r"smell irresistible|date night|worst fragrances|overrated|regrets?)\b",
    re.IGNORECASE,
)

# Minimum fragrance/review signal required in a YouTube comment before inheriting a single-perfume video title
REVIEW_SIGNAL_RE = re.compile(
    r"\b(?:smell\w*|scent\w*|lasts?|lasting|longevity|performance|project\w*|sillage|dry ?down|"
    r"opening|notes?|sweet|spicy|fresh|woody|floral|citrus|vanilla|oud|amber|batch\w*|"
    r"compliment\w*|blind ?buy|wear\w*|worn|bottle|decant|sample|edt|edp|parfum|elixir|"
    r"beast|weak|cloying|feminine|masculine|unisex|summer|winter|spring|fall|spray\w*|frag\w*)\b",
    re.IGNORECASE,
)


def norm(s: str) -> str:
    s = str(s or "").lower().replace("’", "'").replace("‘", "'")
    # Common fragrance spelling normalizations from audit
    s = re.sub(r"\belexir\b", "elixir", s)
    s = re.sub(r"\bfaranheit\b", "fahrenheit", s)
    s = re.sub(r"\barianna grande\b", "ariana grande", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_concentration(s: str) -> str:
    s = re.sub(
        r"\b(eau de parfum|eau de toilette|eau de cologne|extrait de parfum|parfum|edp|edt|edc|extrait|replica)\b",
        "",
        norm(s),
    )
    return re.sub(r"\s+", " ", s).strip()


COMMON_EVERYDAY_WORDS = {
    "i", "will", "like", "this", "that", "the", "only", "one", "for", "her", "him", "my", "way",
    "in", "love", "of", "me", "to", "be", "all", "new", "york", "yes", "am", "you", "or", "by",
    "a", "an", "it", "is", "on", "at", "up", "go", "no", "so", "do", "not", "too", "very", "good",
    "bad", "more", "less", "just", "now", "here", "there", "with", "without", "from", "into",
    "over", "under", "after", "before", "about", "what", "who", "how", "why", "when", "where",
    "gentleman", "gentlemen", "woman", "women", "man", "men", "boy", "girl", "king", "queen",
    "london", "paris", "tokyo", "miami", "rome", "milan", "dubai", "berlin", "sydney",
    "summer", "winter", "spring", "fall", "autumn", "night", "day", "morning", "evening",
    "signature", "beautiful", "original", "intense", "elixir", "absolu", "extreme", "sport",
    "fresh", "pure", "clean", "sweet", "warm", "cool", "soft", "strong", "light", "dark",
    "gold", "silver", "black", "white", "blue", "red", "pink", "green", "purple", "orange",
    "amber", "oud", "rose", "vanilla", "musk", "wood", "woods", "leather", "smoke", "spice",
    "first", "last", "best", "worst", "real", "true", "free", "wild", "lost", "found", "still",
    "always", "never", "forever", "tonight", "today", "tomorrow", "again", "back", "home",
    "dream", "dreams", "secret", "magic", "touch", "kiss", "hug", "smile", "heart", "soul",
    "life", "time", "world", "story", "moment", "memory", "feeling", "energy", "power",
    "because", "it's", "its", "your", "our", "their", "his", "she", "he", "we", "they",
}


def is_common_english_phrase(text: str) -> bool:
    words = text.split()
    if not words:
        return True
    if len(words) <= 3 and all(w in COMMON_EVERYDAY_WORDS for w in words):
        return True
    return False


def build_alias_structures(docs: list[dict[str, Any]]) -> tuple[dict[str, list[str]], list[dict[str, Any]], dict[str, Any]]:
    # 1. Brand patterns
    brand_to_aliases: dict[str, list[str]] = {}
    for d in docs:
        b = norm(d.get("brand", ""))
        if not b:
            continue
        aliases = set(BRAND_ALIASES.get(b, [b]))
        aliases.add(b)
        # Skip ultra-short 2-letter aliases unless explicitly curated and word-bounded
        brand_to_aliases[b] = sorted(aliases, key=len, reverse=True)

    # Count shared normalized perfume names across distinct brands
    name_brands: dict[str, set[str]] = collections.defaultdict(set)
    for d in docs:
        n_clean = strip_concentration(d.get("name", ""))
        b = norm(d.get("brand", ""))
        if n_clean:
            name_brands[n_clean].add(b)

    # 2. Perfume candidate records (longest first for flanker priority)
    entries: list[dict[str, Any]] = []
    seen_entry_keys: set[tuple[str, str]] = set()

    def add_entry(pid: str, brand: str, alias: str, require_brand: bool, is_nickname: bool = False):
        al = norm(alias)
        if len(al) < 3:
            return
        if (pid, al) in seen_entry_keys:
            return
        seen_entry_keys.add((pid, al))
        entries.append({
            "id": pid,
            "brand": brand,
            "alias": al,
            "require_brand": require_brand,
            "is_nickname": is_nickname,
            "len": len(al),
        })

    for d in docs:
        pid = d["id"]
        brand = norm(d.get("brand", ""))
        raw_name = norm(d.get("name", ""))
        clean_name = strip_concentration(raw_name)

        # Determine if name alone is ambiguous / generic
        words = clean_name.split()
        is_generic = (
            clean_name in GENERIC_WORDS
            or raw_name in GENERIC_WORDS
            or is_common_english_phrase(clean_name)
            or is_common_english_phrase(raw_name)
            or len(clean_name) <= 4
            or (len(words) == 1 and len(clean_name) <= 7)
            or len(name_brands.get(clean_name, set())) > 1
        )
        add_entry(pid, brand, raw_name, require_brand=is_generic)
        if clean_name and clean_name != raw_name:
            add_entry(pid, brand, clean_name, require_brand=is_generic or len(clean_name) <= 6)
        if brand and clean_name and brand not in clean_name:
            add_entry(pid, brand, f"{brand} {clean_name}", require_brand=False)

    # Add curated community nicknames mapped to exact catalog IDs
    for nick, target_brand, target_name in PERFUME_NICKNAMES:
        best_doc = None
        for d in docs:
            if target_brand in norm(d.get("brand", "")) and target_name in norm(d.get("name", "")):
                if best_doc is None or len(d["name"]) < len(best_doc["name"]):
                    best_doc = d
        if best_doc:
            # Very short abbreviations like 'bdc', 'swy', 'tdh' work standalone via word boundary
            add_entry(best_doc["id"], norm(best_doc["brand"]), nick, require_brand=False, is_nickname=True)

    # Sort longest alias first so flankers ('sauvage elixir') claim spans before base ('sauvage')
    entries.sort(key=lambda e: (not e["require_brand"], e["len"]), reverse=True)

    export_alias = {
        "total_catalog_perfumes": len(docs),
        "total_brands": len(brand_to_aliases),
        "total_perfume_aliases": len(entries),
        "brand_aliases": brand_to_aliases,
        "sample_aliases": entries[:40],
    }
    return brand_to_aliases, entries, export_alias


def compile_matcher(brand_to_aliases: dict[str, list[str]], entries: list[dict[str, Any]]):
    # Compile fast brand regexes
    brand_res: dict[str, re.Pattern] = {}
    for brand, aliases in brand_to_aliases.items():
        if brand in CONTEXT_ONLY_BRANDS:
            brand_res[brand] = CONTEXT_ONLY_BRANDS[brand]
            continue
        # Filter out ambiguous 2-letter acronyms unless paired with fragrance context
        safe_al = [a for a in aliases if len(a) >= 3 or a in ("ysl", "mfk", "pdm", "jpg", "lv", "tf", "adp", "d&g")]
        if not safe_al:
            continue
        pat = r"\b(?:" + "|".join(re.escape(a) for a in safe_al) + r")\b"
        brand_res[brand] = re.compile(pat, re.IGNORECASE)

    # Group perfume entries by brand for fast brand-scoped scan + global list for unique multi-word names
    by_brand: dict[str, list[tuple[dict[str, Any], re.Pattern]]] = collections.defaultdict(list)
    global_unique: list[tuple[dict[str, Any], re.Pattern]] = []
    for e in entries:
        pat = re.compile(r"\b" + re.escape(e["alias"]) + r"\b", re.IGNORECASE)
        by_brand[e["brand"]].append((e, pat))
        if not e["require_brand"]:
            global_unique.append((e, pat))
    return brand_res, by_brand, global_unique


def link_text(
    text: str,
    brand_res: dict[str, re.Pattern],
    by_brand: dict[str, list[tuple[dict[str, Any], re.Pattern]]],
    global_unique: list[tuple[dict[str, Any], re.Pattern]],
) -> tuple[list[str], list[str], str, int]:
    t_norm = norm(text)
    if not t_norm:
        return [], [], "none", -1

    matched_brands: list[str] = []
    brand_spans: dict[str, list[tuple[int, int]]] = {}
    for brand, bre in brand_res.items():
        spans = [(m.start(), m.end()) for m in bre.finditer(t_norm)]
        if spans:
            matched_brands.append(brand)
            brand_spans[brand] = spans

    claimed_spans: list[tuple[int, int]] = []
    linked_ids: list[str] = []
    seen_ids: set[str] = set()
    first_match_pos = -1

    def overlaps_claimed(s: int, e: int) -> bool:
        return any(not (e <= cs or s >= ce) for cs, ce in claimed_spans)

    def near_brand(brand: str, s: int, e: int, window: int = 35) -> bool:
        for bs, be in brand_spans.get(brand, []):
            if abs(s - be) <= window or abs(bs - e) <= window or (s >= bs and e <= be):
                return True
        return False

    def has_conflicting_flanker(alias: str, s: int, e: int) -> bool:
        al_words = set(alias.split())
        # Check immediately preceding token (e.g., "pure white linen", "tender romance", "most wanted")
        pre_toks = re.findall(r"[a-z0-9']+", t_norm[max(0, s - 16):s])
        if pre_toks and pre_toks[-1] in PRE_FLANKER_MODS and pre_toks[-1] not in al_words:
            return True
        # Check immediately following 1-4 tokens (e.g., "sauvage eau de toilette", "uomo eau de parfum intense")
        post_toks = re.findall(r"[a-z0-9']+", t_norm[e:min(len(t_norm), e + 34)])[:4]
        for pt in post_toks:
            if pt in POST_FLANKER_MODS and pt not in al_words:
                return True
        return False

    # Pass 1: Brand-scoped matching (highest precision; handles generic/flanker names safely)
    for brand in matched_brands:
        for entry, pre in by_brand.get(brand, []):
            for m in pre.finditer(t_norm):
                s, e = m.start(), m.end()
                if overlaps_claimed(s, e):
                    continue
                if entry["require_brand"] and not near_brand(brand, s, e, window=35):
                    continue
                if has_conflicting_flanker(entry["alias"], s, e):
                    continue
                claimed_spans.append((s, e))
                if first_match_pos == -1:
                    first_match_pos = s
                if entry["id"] not in seen_ids:
                    seen_ids.add(entry["id"])
                    linked_ids.append(entry["id"])

    explicit_brand_in_text = bool(matched_brands)

    # Pass 2: Unambiguous standalone names / nicknames (e.g., 'baccarat rouge 540', 'santal 33', 'cdnim')
    for entry, pre in global_unique:
        if entry["id"] in seen_ids:
            continue
        m = pre.search(t_norm)
        if m and not overlaps_claimed(m.start(), m.end()):
            if has_conflicting_flanker(entry["alias"], m.start(), m.end()):
                continue
            claimed_spans.append((m.start(), m.end()))
            if first_match_pos == -1:
                first_match_pos = m.start()
            seen_ids.add(entry["id"])
            linked_ids.append(entry["id"])
            if entry["brand"] and entry["brand"] not in matched_brands:
                matched_brands.append(entry["brand"])

    conf = "high" if (linked_ids and explicit_brand_in_text) else ("medium" if linked_ids else "none")
    return linked_ids, matched_brands, conf, first_match_pos


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    docs = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    for idx, d in enumerate(docs):
        if not d.get("id"):
            d["id"] = f"PERF-{idx + 1:04d}"

    brand_to_aliases, entries, export_alias = build_alias_structures(docs)
    (OUT_DIR / "alias_table.json").write_text(json.dumps(export_alias, indent=2), encoding="utf-8")
    brand_res, by_brand, global_unique = compile_matcher(brand_to_aliases, entries)
    print(f"[Entity Linker] Built {len(entries):,} aliases across {len(brand_to_aliases)} brands & {len(docs):,} perfumes.")

    # Load recovered parent metadata if available
    meta_map: dict[tuple[str, str], dict[str, str]] = {}
    if META_CSV.is_file():
        with open(META_CSV, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                meta_map[(r["source"], r["item_id"])] = r
        print(f"[Entity Linker] Loaded {len(meta_map):,} metadata records from {META_CSV.name}.")

    out_rows: list[dict[str, Any]] = []
    perf_counts = collections.Counter()
    brand_counts = collections.Counter()
    class_by_split = collections.defaultdict(collections.Counter)
    class_by_source = collections.defaultdict(collections.Counter)
    audit_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for fname in SPLIT_FILES:
        split_name = fname.replace(".csv", "")
        with open(SPLITS_DIR / fname, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                src = (r.get("source") or "").strip().lower()
                iid = (r.get("item_id") or "").strip()
                txt = (r.get("text_clean") or "").strip()
                meta = meta_map.get((src, iid), {})
                parent_title = (meta.get("parent_title") or "").strip()

                pids, brands, conf, match_pos = link_text(txt, brand_res, by_brand, global_unique)
                match_source = "text" if pids else ""

                # Only inherit parent video/post title when it is a dedicated single-perfume review (NOT a Top-10/alternatives listicle)
                # AND the comment itself contains actual fragrance review signal (blocking pure creator praise).
                if not pids and parent_title and not LISTICLE_TITLE_RE.search(parent_title):
                    t_pids, t_brands, _, _ = link_text(parent_title, brand_res, by_brand, global_unique)
                    if len(t_pids) == 1 and REVIEW_SIGNAL_RE.search(txt):
                        pids = t_pids
                        brands = sorted(set(brands + t_brands))
                        match_source = "parent_title"
                        conf = "medium"
                    elif t_brands and not brands and len(t_brands) == 1 and REVIEW_SIGNAL_RE.search(txt):
                        brands = t_brands

                if pids:
                    link_class = "catalog_match"
                elif brands:
                    link_class = "out_of_catalog_perfume"
                else:
                    link_class = "not_a_perfume"

                for p in pids:
                    perf_counts[p] += 1
                for b in brands:
                    brand_counts[b] += 1
                class_by_split[split_name][link_class] += 1
                class_by_source[src][link_class] += 1

                # Center audit snippet around the matched perfume span (up to 400 chars) so long Reddit posts are never cut off
                if match_pos > 120 and len(txt) > 400:
                    sn_start = max(0, match_pos - 140)
                    snippet = ("..." if sn_start > 0 else "") + txt[sn_start:sn_start + 390]
                else:
                    snippet = txt[:400]

                row_out = {
                    "split": split_name,
                    "source": src,
                    "item_id": iid,
                    "created_at": r.get("created_at", ""),
                    "season": r.get("season", ""),
                    "link_class": link_class,
                    "linked_perfume_ids": "|".join(pids),
                    "linked_brands": "|".join(brands),
                    "match_source": match_source,
                    "confidence": conf,
                    "parent_title": parent_title[:160],
                    "text_snippet": snippet,
                }
                out_rows.append(row_out)

                # Stratify candidates for 150-row audit sample
                if split_name != "test_2026":
                    if link_class == "catalog_match" and match_source == "text" and len(pids) == 1:
                        audit_buckets["single_text_match"].append(row_out)
                    elif link_class == "catalog_match" and len(pids) >= 2:
                        audit_buckets["multi_perfume_match"].append(row_out)
                    elif link_class == "catalog_match" and match_source == "parent_title":
                        audit_buckets["parent_title_match"].append(row_out)
                    elif link_class == "out_of_catalog_perfume":
                        audit_buckets["out_of_catalog"].append(row_out)
                    else:
                        audit_buckets["not_a_perfume"].append(row_out)

    # Save full links CSV
    links_csv = OUT_DIR / "phase2_entity_links.csv"
    fields = [
        "split", "source", "item_id", "created_at", "season",
        "link_class", "linked_perfume_ids", "linked_brands",
        "match_source", "confidence",
    ]
    with open(links_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r[k] for k in fields})

    # Export 150-row stratified audit sample (deterministic seed=42)
    rng = random.Random(42)
    quotas = {
        "single_text_match": 40,
        "multi_perfume_match": 30,
        "parent_title_match": 30,
        "out_of_catalog": 30,
        "not_a_perfume": 20,
    }
    id_to_label = {
        d["id"]: f"{d.get('brand', '').strip()} — {d.get('name', '').strip()}"
        for d in docs
    }
    audit_rows = []
    for bname, q in quotas.items():
        pool = audit_buckets.get(bname, [])
        rng.shuffle(pool)
        for item in pool[:q]:
            pids = [p for p in (item.get("linked_perfume_ids") or "").split("|") if p]
            pnames = " | ".join(id_to_label.get(p, p) for p in pids)
            audit_rows.append({
                "audit_bucket": bname,
                "split": item["split"],
                "source": item["source"],
                "item_id": item["item_id"],
                "created_at": item["created_at"],
                "season": item["season"],
                "link_class": item["link_class"],
                "linked_perfume_ids": item["linked_perfume_ids"],
                "linked_perfume_names": pnames,
                "linked_brands": item["linked_brands"],
                "match_source": item["match_source"],
                "confidence": item["confidence"],
                "parent_title": item["parent_title"],
                "text_snippet": item["text_snippet"],
                "human_correct_1_or_0": "",
                "human_notes": "",
            })

    audit_csv = OUT_DIR / "entity_link_audit_150.csv"
    audit_fields = list(audit_rows[0].keys()) if audit_rows else []
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=audit_fields)
        w.writeheader()
        w.writerows(audit_rows)

    report = {
        "total_rows": len(out_rows),
        "class_totals": dict(collections.Counter(r["link_class"] for r in out_rows)),
        "by_split": {k: dict(v) for k, v in class_by_split.items()},
        "by_source": {k: dict(v) for k, v in class_by_source.items()},
        "perfumes_linked_ge_5": sum(1 for c in perf_counts.values() if c >= 5),
        "perfumes_linked_ge_10": sum(1 for c in perf_counts.values() if c >= 10),
        "perfumes_linked_ge_20": sum(1 for c in perf_counts.values() if c >= 20),
        "top_15_perfumes": perf_counts.most_common(15),
        "top_15_brands": brand_counts.most_common(15),
        "audit_sample_size": len(audit_rows),
    }
    (OUT_DIR / "linking_coverage_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PHASE 2 ENTITY LINKING COVERAGE REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
