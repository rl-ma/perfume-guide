"""
app.py — Flask Web Application for Perfume Guide RAG Studio
McGill MMA · INSY 669 / 670 Text Analytics & Deployment

Course References:
- INSY670 app.py (Flask service structure, startup initialization,
  GET /, GET /health with socket.gethostname(), GET /sample/<int:i>, POST /predict,
  and 0.0.0.0:5050 container binding)
- Northstar_RAG_FAISS_Revised_Lab.ipynb (Document RAG, MiniLM+FAISS, Mode E Memory,
  and Two-Stage Recall@k + Abstention Evaluation)
"""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from rag_engine import DOCS, SUPPORTED_MODES, evaluate_retrievers, get_engine

# ============================================================================
# [COURSE-STANDARD: INSY670 app.py — Flask initialization & startup indexing]
# Build TF-IDF and MiniLM+FAISS indices once at startup; warm up Qwen2.5-0.5B
# asynchronously in a background daemon thread so HTTP starts in <3 seconds.
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_INDEX = BASE_DIR / "templates" / "index.html"

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

_start_bg_llm = os.environ.get("PERFUME_SKIP_BG_LLM", "0") != "1"
engine = get_engine(start_llm_in_background=_start_bg_llm)
print(
    f"[Perfume Guide] Indexed {len(DOCS)} fragrance documents "
    f"(mock_fallback={engine.using_mock_corpus}, cache_hit={engine.embedding_cache_hit})."
)


def _parse_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return default


# ============================================================================
# [COURSE-STANDARD: INSY670 app.py / route]
# Serves templates/index.html when present, with safe fallback HTML otherwise.
# ============================================================================
@app.route("/", methods=["GET"])
def home() -> Any:
    if TEMPLATE_INDEX.is_file():
        return render_template("index.html")
    snap = engine.health_snapshot()
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Perfume Guide RAG API</title></head><body>"
        "<h1>Find Me a Perfume — INSY 669/670 RAG Backend</h1>"
        f"<p>Indexed corpus size: <strong>{snap['corpus_size']}</strong> fragrances | "
        f"Pod: <code>{socket.gethostname()}</code> | "
        f"LLM status: <code>{snap['models']['llm_status']}</code></p>"
        "<p>Endpoints: <code>GET /health</code>, <code>GET /sample/0</code>, "
        "<code>GET /api/catalog</code>, <code>GET /api/eval</code>, "
        "<code>POST /predict</code>, <code>POST /api/recommend</code></p>"
        "</body></html>"
    )


# ============================================================================
# [COURSE-STANDARD: INSY670 app.py /health route]
# Reports pod hostname, indexed corpus counts, and MiniLM/FAISS/Qwen telemetry.
# ============================================================================
@app.route("/health", methods=["GET"])
def health() -> Any:
    snap = engine.health_snapshot()
    models = snap["models"]
    models_payload = {
        **models,
        "cache_path": models["embedding_cache_path"],
        "llm_cache_status": "cached" if models["llm_cached_on_disk"] else "not_cached",
        "embedder_cache_status": "cached" if models["embedder_cached_on_disk"] else "not_cached",
    }
    return jsonify(
        status="ok",
        pod=socket.gethostname(),
        corpus_size=snap["corpus_size"],
        using_mock_corpus=snap["using_mock_corpus"],
        region_counts=snap["region_counts"],
        glossary_terms=snap["glossary_terms"],
        stopword_source=snap["stopword_source"],
        models=models_payload,
        supported_modes=snap["supported_modes"],
    )


# ============================================================================
# [COURSE-STANDARD: INSY670 app.py /sample/<i> route]
# Returns a single indexed fragrance document by modular index.
# ============================================================================
@app.route("/sample/<int:i>", methods=["GET"])
def sample(i: int) -> Any:
    engine.maybe_reload_from_disk()
    if not DOCS:
        return jsonify(error="Corpus is empty"), 404
    return jsonify(DOCS[i % len(DOCS)])


# ============================================================================
# [EXPERIMENTAL: Multi-source Catalog Explorer API for interactive UI filtering]
# ============================================================================
@app.route("/api/catalog", methods=["GET"])
def api_catalog() -> Any:
    region = request.args.get("region", "all")
    q = request.args.get("q", "")
    try:
        limit = int(request.args.get("limit", 24))
    except (TypeError, ValueError):
        limit = 24
    try:
        offset = int(request.args.get("offset", 0))
    except (TypeError, ValueError):
        offset = 0

    result = engine.search_catalog(region=region, q=q, limit=limit, offset=offset)
    return jsonify(
        **result,
        catalog=result["items"],
        region_counts=engine.region_counts(),
    )


# ============================================================================
# [COURSE-STANDARD: Northstar_RAG_FAISS_Revised_Lab Cell 11]
# Live Two-Stage Retriever Evaluation: Recall@k and Abstention Accuracy.
# ============================================================================
@app.route("/api/eval", methods=["GET"])
def api_eval() -> Any:
    try:
        top_k = int(request.args.get("k", 5))
    except (TypeError, ValueError):
        top_k = 5
    report = evaluate_retrievers(top_k=top_k)
    return jsonify(report)


# ============================================================================
# [COURSE-STANDARD: INSY670 app.py /predict route + /api/recommend alias]
# Executes lexical, semantic FAISS, or experimental RRF RAG + Mode E memory.
# ============================================================================
@app.route("/predict", methods=["POST"])
@app.route("/api/recommend", methods=["POST"])
def recommend_handler() -> Any:
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Expected a JSON object body."), 400

    query = str(payload.get("query") or "").strip()
    if not query:
        return jsonify(error="Field 'query' must be a non-empty string."), 400

    mode = str(payload.get("mode") or "faiss").strip()
    if mode not in SUPPORTED_MODES:
        return (
            jsonify(
                error=f"Invalid mode {mode!r}. Expected one of {list(SUPPORTED_MODES)}."
            ),
            400,
        )

    try:
        top_k = int(payload.get("top_k", 4))
    except (TypeError, ValueError):
        top_k = 4

    use_llm = _parse_bool(payload.get("use_llm"), default=True)
    use_memory = _parse_bool(payload.get("use_memory"), default=True)
    region_filter = str(payload.get("region_filter") or "all").strip() or "all"
    history = payload.get("history") if isinstance(payload.get("history"), list) else []

    response = engine.recommend(
        query=query,
        mode=mode,
        top_k=top_k,
        use_llm=use_llm,
        use_memory=use_memory,
        region_filter=region_filter,
        history=history,
    )
    return jsonify(response)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    app.run(host="0.0.0.0", port=port)
