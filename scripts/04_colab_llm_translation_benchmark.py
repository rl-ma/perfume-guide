"""
04_colab_llm_translation_benchmark.py
[EXPERIMENTAL] Scaled 60-Query Cross-Lingual Side Benchmark on Colab Tesla T4 GPU:
  25 direct-note + 25 nuanced/cultural/occasion Chinese fragrance queries + 10 abstention queries
  Evaluated on 1,502 real fragrances (perfumes_corpus.json) across 4 arms:
    Arm 1: Glossary Keyword Expansion + all-MiniLM-L6-v2
    Arm 2: LLM Fluent Translation (Qwen/Qwen2.5-1.5B-Instruct) + all-MiniLM-L6-v2
    Arm 3: Native Multilingual Embeddings (paraphrase-multilingual-MiniLM-L12-v2, no translation)
    Arm 4: Human English Upper-Bound + all-MiniLM-L6-v2
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

try:
    import faiss
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"])
    import faiss

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"=== Runtime: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}) ===\n")

docs = json.loads(Path("/content/perfumes_corpus.json").read_text(encoding="utf-8"))
doc_texts = [
    f"{d['name']} by {d['brand']}. Family: {d.get('family','')}. Accords: {', '.join(d.get('accords',[]))}. "
    f"Notes: {', '.join(d.get('top_notes',[]) + d.get('middle_notes',[]) + d.get('base_notes',[]))}. "
    f"Seasons: {', '.join(d.get('seasons',[]))}. {d.get('description','')}"
    for d in docs
]

ZH_GLOSSARY = {
    "清冷": "cool calm", "书卷气": "bookish dry woody", "木质": "woody cedarwood sandalwood",
    "茶香": "tea green tea oolong", "不要太甜": "not sweet dry", "不甜": "not sweet dry",
    "柑橘": "citrus bergamot lemon", "香根草": "vetiver", "夏天": "summer fresh",
    "冬天": "winter warm", "香草": "vanilla", "琥珀": "amber", "零陵香豆": "tonka",
    "乌木": "oud", "沉香": "oud", "皮革": "leather", "玫瑰": "rose", "茉莉": "jasmine",
    "无花果": "fig", "办公室": "office clean", "檀香": "sandalwood", "薰衣草": "lavender",
    "海洋": "marine aquatic", "海盐": "sea salt", "焚香": "incense", "雪松": "cedar",
    "佛手柑": "bergamot", "广藿香": "patchouli", "麝香": "musk", "咖啡": "coffee",
    "烟草": "tobacco", "鸢尾": "iris", "橙花": "neroli orange blossom", "桃子": "peach",
    "椰子": "coconut", "蜂蜜": "honey", "肉桂": "cinnamon", "胡椒": "pepper",
    "薄荷": "mint", "橡木苔": "oakmoss", "松木": "pine", "樱桃": "cherry",
    "杏仁": "almond", "葡萄柚": "grapefruit", "柠檬": "lemon", "鼠尾草": "sage",
}

def glossary_translate(q: str) -> str:
    hits = [en for zh, en in sorted(ZH_GLOSSARY.items(), key=lambda x: len(x[0]), reverse=True) if zh in q]
    return f"{q} {' '.join(hits)}".strip() if hits else q

# 60 queries: 25 direct-note + 25 nuanced/cultural/occasion + 10 abstention
QUERIES = [
    # --- 25 Direct Note Queries ---
    ("direct", "柑橘香根草，适合夏天办公室", "citrus vetiver for summer office", ["citrus", "vetiver"], False),
    ("direct", "冬天温暖香草琥珀零陵香豆", "warm winter vanilla amber tonka", ["vanilla", "amber"], False),
    ("direct", "沉香乌木皮革烟熏夜晚香水", "smoky oud leather evening fragrance", ["oud", "leather"], False),
    ("direct", "温柔玫瑰茉莉春天花香", "soft rose jasmine spring floral perfume", ["rose", "jasmine"], False),
    ("direct", "薰衣草雪松干净清爽男香", "clean fresh lavender cedarwood masculine scent", ["lavender", "cedar"], False),
    ("direct", "咖啡香草广藿香秋冬美食调", "coffee vanilla patchouli gourmand winter scent", ["coffee", "vanilla"], False),
    ("direct", "烟草蜂蜜琥珀冬季浓香", "tobacco honey amber winter fragrance", ["tobacco", "honey"], False),
    ("direct", "佛手柑橙花清新古龙水", "bergamot neroli fresh cologne", ["bergamot", "neroli"], False),
    ("direct", "鸢尾花白麝香粉感优雅女香", "iris white musk powdery elegant perfume", ["iris", "musk"], False),
    ("direct", "粉红胡椒玫瑰木质中性香", "pink pepper rose woody unisex fragrance", ["pepper", "rose"], False),
    ("direct", "椰子香草海盐热带度假香", "coconut vanilla sea salt tropical beach scent", ["coconut", "vanilla"], False),
    ("direct", "樱桃杏仁零陵香豆甜美美食调", "cherry almond tonka sweet gourmand perfume", ["cherry", "almond"], False),
    ("direct", "葡萄柚薄荷清爽夏日运动香", "grapefruit mint fresh summer sporty cologne", ["grapefruit", "mint"], False),
    ("direct", "檀香雪松沉稳木质调", "sandalwood cedarwood calm woody fragrance", ["sandalwood", "cedar"], False),
    ("direct", "广藿香橡木苔复古西普调", "patchouli oakmoss classic chypre perfume", ["patchouli", "oakmoss"], False),
    ("direct", "肉桂香草苹果秋冬暖辛辣", "cinnamon vanilla warm spicy autumn fragrance", ["cinnamon", "vanilla"], False),
    ("direct", "柠檬罗勒鼠尾草草本清新香", "lemon sage herbal fresh fragrance", ["lemon", "sage"], False),
    ("direct", "黑加仑玫瑰广藿香成熟女香", "rose patchouli mature feminine perfume", ["rose", "patchouli"], False),
    ("direct", "焚香没药树脂神秘东方调", "incense resin mysterious amber oriental fragrance", ["incense", "amber"], False),
    ("direct", "桃子茉莉白花甜美春夏香", "peach jasmine white floral spring summer perfume", ["peach", "jasmine"], False),
    ("direct", "松木雪松森林绿意木质香", "pine cedar forest green woody scent", ["pine", "cedar"], False),
    ("direct", "皮革藏红花乌木奢华晚宴香", "leather oud luxury evening perfume", ["leather", "oud"], False),
    ("direct", "橘子佛手柑活力柑橘调", "mandarin bergamot bright citrus fragrance", ["bergamot", "citrus"], False),
    ("direct", "蜂蜜橙花温暖花香调", "honey orange blossom warm floral perfume", ["honey", "blossom"], False),
    ("direct", "香根草葡萄柚干净商业男香", "vetiver grapefruit clean office masculine cologne", ["vetiver", "grapefruit"], False),

    # --- 25 Nuanced / Cultural / Negated Queries ---
    ("nuanced", "清冷书卷气木质茶香，不要太甜", "cool dry bookish woody tea scent, not sweet", ["wood", "tea"], False),
    ("nuanced", "清爽无花果绿茶日常通勤香", "fresh green tea fig everyday scent", ["tea", "fig"], False),
    ("nuanced", "寺庙禅意焚香檀香，安静独处穿", "meditative temple incense sandalwood calm scent", ["incense", "sandalwood"], False),
    ("nuanced", "夏日海风海盐清爽海洋调，不闷不腻", "breezy summer sea salt marine aquatic scent, light", ["sea", "salt"], False),
    ("nuanced", "伪体香干净白麝香贴肤皂感", "clean skin-like white musk soapy subtle scent", ["musk", "clean"], False),
    ("nuanced", "适合约会的微醺酒香琥珀暖木质", "boozy warm amber woody date night fragrance", ["amber", "wood"], False),
    ("nuanced", "雨后潮湿森林泥土香根草绿叶感", "wet forest rain earthy vetiver green scent", ["vetiver", "green"], False),
    ("nuanced", "温柔富家千金粉感玫瑰鸢尾", "elegant powdery rose iris refined feminine perfume", ["rose", "iris"], False),
    ("nuanced", "壁炉烤木头烟熏香草冬夜围炉感", "cozy fireplace smoky wood vanilla winter night scent", ["wood", "vanilla"], False),
    ("nuanced", "刚洗完澡的干净白衬衫橙花皂香", "fresh out of shower clean white shirt neroli soap", ["neroli", "clean"], False),
    ("nuanced", "暗黑哥特风干枯玫瑰广藿香", "dark gothic dried rose patchouli moody fragrance", ["rose", "patchouli"], False),
    ("nuanced", "阳光晒过的棉被干净麝香微甜", "sun-dried linen clean soft musk cozy scent", ["musk", "soft"], False),
    ("nuanced", "高冷职场大女主干练木质皮革", "confident executive boss woody leather fragrance", ["wood", "leather"], False),
    ("nuanced", "像剥开一颗新鲜多汁的冰镇柑橘", "freshly peeled juicy chilled citrus burst", ["citrus", "fresh"], False),
    ("nuanced", "慵懒周末咖啡馆焦糖香草拿铁", "cozy weekend cafe coffee vanilla gourmand", ["coffee", "vanilla"], False),
    ("nuanced", "深秋落叶枯木微苦雪松烟熏感", "autumn fallen leaves dry cedarwood smoky scent", ["cedar", "wood"], False),
    ("nuanced", "清甜多汁白桃气泡水少女感", "juicy sweet peach sparkling youthful perfume", ["peach", "sweet"], False),
    ("nuanced", "低调不扰人的图书馆旧书纸张檀木", "quiet library old paper dry sandalwood subtle", ["sandalwood", "wood"], False),
    ("nuanced", "酷暑高温出汗也不腻的冰爽薄荷柠檬", "icy mint lemon refreshing for extreme summer heat", ["mint", "lemon"], False),
    ("nuanced", "充满异域风情的浓郁香料琥珀沉香", "exotic rich spicy amber oud oriental fragrance", ["amber", "oud"], False),
    ("nuanced", "温柔奶香无花果椰奶不腻人", "creamy soft fig coconut milk subtle scent", ["fig", "coconut"], False),
    ("nuanced", "成熟稳重老钱风烟草皮革雪松", "mature old money tobacco leather cedarwood", ["tobacco", "leather"], False),
    ("nuanced", "清晨带露水的绿意茉莉花园", "dewy morning green jasmine garden floral", ["jasmine", "green"], False),
    ("nuanced", "微甜不呛人的冬天暖暖肉桂琥珀", "softly sweet warm cinnamon amber winter cozy", ["cinnamon", "amber"], False),
    ("nuanced", "极简主义干燥矿物盐感雪松", "minimalist dry mineral salty cedarwood", ["cedar", "wood"], False),

    # --- 10 Unanswerable / Abstention Queries ---
    ("abstention", "拆封的香水60天内可以退货退款吗？", "Can I return an opened perfume within 60 days?", [], True),
    ("abstention", "你们卖防水登山鞋或冬季滑雪服吗？", "Do you sell waterproof hiking boots or ski jackets?", [], True),
    ("abstention", "这款香水保证对哮喘患者不过敏吗？", "Is this perfume medically guaranteed safe for asthma?", [], True),
    ("abstention", "请问多伦多门店现在有现货吗？", "Is this bottle currently in stock at your Toronto store?", [], True),
    ("abstention", "你们支持国际快递三天送达吗？", "Do you offer 3-day international express shipping?", [], True),
    ("abstention", "我的订单号12345什么时候发货？", "When will my order number 12345 ship?", [], True),
    ("abstention", "孕妇使用这款香水有医学安全认证吗？", "Is this perfume medically certified safe for pregnancy?", [], True),
    ("abstention", "你们有卖机械键盘和降噪耳机吗？", "Do you sell mechanical keyboards or noise-canceling headphones?", [], True),
    ("abstention", "黑五促销折扣码可以叠加会员积分吗？", "Can Black Friday promo codes stack with loyalty points?", [], True),
    ("abstention", "如果快递丢件你们会全额赔付吗？", "Will you issue a full refund if the courier loses my package?", [], True),
]

# Load LLM translator (Qwen/Qwen3-4B on T4 FP16, non-thinking mode for fast direct translation)
LLM_ID = "Qwen/Qwen3-4B"
print(f"Loading LLM translator ({LLM_ID})...")
tok = AutoTokenizer.from_pretrained(LLM_ID)
llm = AutoModelForCausalLM.from_pretrained(
    LLM_ID, dtype=torch.float16 if device == "cuda" else torch.float32
).to(device).eval()

llm_cache = {}
for _cat, zh_q, _en_q, _, _ in QUERIES:
    msgs = [
        {"role": "system", "content": "Translate the Chinese perfume search query into a concise, natural English perfume search query. Output ONLY the English translation, nothing else."},
        {"role": "user", "content": zh_q},
    ]
    try:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt").to(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = llm.generate(**inp, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
    ms = (time.perf_counter() - t0) * 1000
    en = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    llm_cache[zh_q] = (en, ms)

del llm
if device == "cuda":
    torch.cuda.empty_cache()

# Build English & Multilingual FAISS indices
en_enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
en_embs = en_enc.encode(doc_texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
en_idx = faiss.IndexFlatIP(en_embs.shape[1]); en_idx.add(en_embs)

mu_enc = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device=device)
mu_embs = mu_enc.encode(doc_texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
mu_idx = faiss.IndexFlatIP(mu_embs.shape[1]); mu_idx.add(mu_embs)

def eval_arm(name, enc, index, q_fn, min_s):
    direct_h, nuanced_h, mrrs, abst_h, lats = [], [], [], [], []
    for cat, zh_q, en_q, must, exp_abst in QUERIES:
        q, extra_ms = q_fn(zh_q, en_q)
        t0 = time.perf_counter()
        qv = enc.encode([q], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")
        sc, inds = index.search(qv, 5)
        lats.append((time.perf_counter() - t0) * 1000 + extra_ms)
        hits = [int(i) for s, i in zip(sc[0], inds[0]) if int(i) >= 0 and float(s) >= min_s]
        if exp_abst:
            abst_h.append(1.0 if len(hits) == 0 else 0.0)
        else:
            rr = 0.0
            for rank, i in enumerate(hits, 1):
                if sum(1 for t in must if t in doc_texts[i].lower()) >= min(2, len(must)):
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)
            (direct_h if cat == "direct" else nuanced_h).append(1.0 if rr > 0 else 0.0)
    all_ans = direct_h + nuanced_h
    row = {
        "arm": name,
        "direct_r5": round(float(np.mean(direct_h)), 4),
        "nuanced_r5": round(float(np.mean(nuanced_h)), 4),
        "overall_r5": round(float(np.mean(all_ans)), 4),
        "mrr_at_5": round(float(np.mean(mrrs)), 4),
        "abstention": round(float(np.mean(abst_h)), 4),
        "latency_ms": round(float(np.mean(lats)), 1),
    }
    print(
        f"  {name:38s} | Direct: {row['direct_r5']:.1%} | Nuanced: {row['nuanced_r5']:.1%} | "
        f"Overall R@5: {row['overall_r5']:.1%} | MRR@5: {row['mrr_at_5']:.3f} | "
        f"Abst: {row['abstention']:.1%} | Lat: {row['latency_ms']:.1f}ms"
    )
    return row

print("\n=== SCALED 60-QUERY CROSS-LINGUAL BENCHMARK (25 Direct + 25 Nuanced + 10 Abstention) ===")
rows = [
    eval_arm("Arm 1: Glossary + MiniLM-EN", en_enc, en_idx, lambda zh, en: (glossary_translate(zh), 0.0), 0.30),
    eval_arm("Arm 2: Qwen3-4B Translate + MiniLM-EN", en_enc, en_idx, lambda zh, en: llm_cache[zh], 0.30),
    eval_arm("Arm 3: Native Multilingual MiniLM-L12", mu_enc, mu_idx, lambda zh, en: (zh, 0.0), 0.35),
    eval_arm("Arm 4: English Reference + MiniLM-EN", en_enc, en_idx, lambda zh, en: (en, 0.0), 0.30),
]

df = pd.DataFrame(rows)
x = np.arange(len(df))
fig, ax = plt.subplots(figsize=(9.0, 4.6))
ax.bar(x - 0.27, df["direct_r5"] * 100, width=0.18, label="Direct Notes R@5", color="#2B5B84")
ax.bar(x - 0.09, df["nuanced_r5"] * 100, width=0.18, label="Nuanced/Cultural R@5", color="#3D9970")
ax.bar(x + 0.09, df["mrr_at_5"] * 100, width=0.18, label="MRR@5 (x100)", color="#F2CC8F")
ax.bar(x + 0.27, df["abstention"] * 100, width=0.18, label="Abstention Acc", color="#E07A5F")
ax.set_xticks(x)
ax.set_xticklabels(["Glossary\n+ MiniLM-EN", "Qwen3-4B Translate\n+ MiniLM-EN", "Native Multilingual\nMiniLM-L12", "English Ref\n+ MiniLM-EN"])
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 118)
ax.set_title("[EXPERIMENTAL] Scaled 60-Query Cross-Lingual Benchmark (1,502 Perfumes)", fontsize=10.5, fontweight="bold")
ax.legend(ncol=4, loc="upper center", fontsize=8.5)
plt.tight_layout()
Path("/content/figures").mkdir(parents=True, exist_ok=True)
plt.savefig("/content/figures/05_cross_lingual_benchmark.png", dpi=180)
plt.close()
print("\nSaved scaled 60-query chart to /content/figures/05_cross_lingual_benchmark.png")
