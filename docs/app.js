"use strict";

(function () {
  let CORPUS = [];

  const statusPill = document.getElementById("status-pill");
  const queryInput = document.getElementById("query-input");
  const apiUrlInput = document.getElementById("api-url");
  const regionSelect = document.getElementById("region-select");
  const answerBox = document.getElementById("answer-box");
  const resultsGrid = document.getElementById("results-grid");
  const catalogFilter = document.getElementById("catalog-filter");
  const catalogRegion = document.getElementById("catalog-region");
  const catalogCount = document.getElementById("catalog-count");
  const catalogGrid = document.getElementById("catalog-grid");

  // Tab switching
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // Demo chips
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      queryInput.value = chip.dataset.q;
      runSearch(chip.dataset.q);
    });
  });

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderCard(doc, scoreText) {
    const notes = [...(doc.top_notes || []), ...(doc.middle_notes || []), ...(doc.base_notes || [])].slice(0, 8);
    const regions = (doc.region_tags || []).map((r) => `<span class="badge">${esc(r)}</span>`).join("");
    return `
      <article class="perfume-card">
        <div class="badge-row">
          <span class="badge">${esc(doc.id)}</span>
          ${regions}
          ${scoreText ? `<span class="badge">${esc(scoreText)}</span>` : ""}
        </div>
        <h3>${esc(doc.name)}</h3>
        <p class="muted"><strong>${esc(doc.brand)}</strong> · ${esc(doc.family || "Fragrance")} · ${esc(doc.price_info || "Catalog")}</p>
        ${notes.length ? `<p class="muted"><strong>Notes:</strong> ${esc(notes.join(", "))}</p>` : ""}
        ${doc.description ? `<p class="muted">${esc(doc.description.slice(0, 180))}${doc.description.length > 180 ? "…" : ""}</p>` : ""}
      </article>
    `;
  }

  function clientSearch(query, region, topK = 6) {
    const tokens = query.toLowerCase().split(/[^a-z0-9]+/).filter((t) => t.length >= 2);
    if (!tokens.length) return [];
    const scored = [];
    for (const doc of CORPUS) {
      if (region !== "all" && !(doc.region_tags || []).includes(region)) continue;
      const hay = [
        doc.name, doc.brand, doc.family,
        ...(doc.accords || []), ...(doc.top_notes || []),
        ...(doc.middle_notes || []), ...(doc.base_notes || []),
        ...(doc.seasons || []), doc.description,
      ].join(" ").toLowerCase();
      let score = 0;
      for (const t of tokens) {
        if (hay.includes(t)) score += 1;
      }
      if (score > 0) scored.push({ doc, score: score / tokens.length });
    }
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, topK);
  }

  async function runSearch(query) {
    const clean = query.trim();
    if (!clean) return;
    const region = regionSelect.value;
    const apiBase = apiUrlInput.value.trim().replace(/\/+$/, "");

    if (apiBase) {
      answerBox.classList.remove("hidden");
      answerBox.innerHTML = `<p class="muted">Querying live RAG backend at <code>${esc(apiBase)}/api/recommend</code>…</p>`;
      try {
        const resp = await fetch(`${apiBase}/api/recommend`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: clean, mode: "faiss", top_k: 4, region_filter: region, use_llm: true }),
        });
        const data = await resp.json();
        answerBox.innerHTML = `<strong>Grounded RAG Answer (${esc(data.model_info?.llm_model || "Backend")}):</strong><p>${esc(data.answer)}</p>`;
        resultsGrid.innerHTML = (data.retrieved || []).map((d) => renderCard(d, `score: ${d.score}`)).join("");
        return;
      } catch (err) {
        answerBox.innerHTML = `<p class="muted">Could not reach live backend (${esc(err.message)}). Falling back to client-side search.</p>`;
      }
    }

    const hits = clientSearch(clean, region, 6);
    answerBox.classList.remove("hidden");
    if (!hits.length) {
      answerBox.innerHTML = `<strong>Abstained (No Catalog Match):</strong><p class="muted">No verified fragrances matched "${esc(clean)}" in the local catalog.</p>`;
      resultsGrid.innerHTML = "";
      return;
    }
    const top = hits[0].doc;
    answerBox.innerHTML = `<strong>Client-Side Catalog Match (Static GitHub Pages Mode):</strong>
      <p>Top match is <strong>${esc(top.name)}</strong> by ${esc(top.brand)} [${esc(top.id)}] (${esc(top.family)}). Connect a live Colab/Flask backend URL above for full <code>MiniLM + FAISS + Qwen3-4B</code> synthesis.</p>`;
    resultsGrid.innerHTML = hits.map((h) => renderCard(h.doc, `match: ${Math.round(h.score * 100)}%`)).join("");
  }

  function renderCatalog() {
    const q = catalogFilter.value.trim().toLowerCase();
    const region = catalogRegion.value;
    const filtered = CORPUS.filter((d) => {
      if (region !== "all" && !(d.region_tags || []).includes(region)) return false;
      if (!q) return true;
      const hay = `${d.id} ${d.name} ${d.brand} ${d.family} ${(d.top_notes || []).join(" ")} ${(d.base_notes || []).join(" ")}`.toLowerCase();
      return hay.includes(q);
    });
    catalogCount.textContent = `Showing ${Math.min(filtered.length, 36)} of ${filtered.length} fragrances`;
    catalogGrid.innerHTML = filtered.slice(0, 36).map((d) => renderCard(d, "")).join("");
  }

  document.getElementById("search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch(queryInput.value);
  });
  catalogFilter.addEventListener("input", renderCatalog);
  catalogRegion.addEventListener("change", renderCatalog);

  fetch("perfumes_corpus.json")
    .then((r) => r.json())
    .then((data) => {
      CORPUS = Array.isArray(data) ? data : [];
      statusPill.textContent = `${CORPUS.length.toLocaleString()} Fragrances Ready`;
      renderCatalog();
    })
    .catch(() => {
      statusPill.textContent = "Catalog load failed";
    });
})();
