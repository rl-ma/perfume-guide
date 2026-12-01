"use strict";

(function () {
  // Optional Qwen3-4B backend hook for teammate integration (leave empty for static GitHub Pages mode)
  const QWEN_API_ENDPOINT = "";

  let CORPUS = [];
  let CHAT_HISTORY = [];

  const statusPill = document.getElementById("status-pill");
  const queryInput = document.getElementById("query-input");
  const regionSelect = document.getElementById("region-select");
  const chatLog = document.getElementById("chat-log");
  const btnClearChat = document.getElementById("btn-clear-chat");
  const resultsSection = document.getElementById("results-section");
  const resultsList = document.getElementById("results-list");
  const catalogFilter = document.getElementById("catalog-filter");
  const catalogRegion = document.getElementById("catalog-region");
  const catalogCount = document.getElementById("catalog-count");
  const catalogTbody = document.getElementById("catalog-tbody");

  function activateTab(tabName) {
    document.querySelectorAll(".wiki-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".panel").forEach((p) => {
      p.classList.toggle("active", p.id === "tab-" + tabName);
    });
  }

  document.querySelectorAll(".wiki-tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  document.querySelectorAll("[data-nav]").forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      activateTab(link.dataset.nav);
    });
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", (e) => {
      e.preventDefault();
      queryInput.value = chip.dataset.q;
      sendChatMessage(chip.dataset.q);
    });
  });

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function appendChat(role, htmlBody) {
    const div = document.createElement("div");
    div.className = "chat-msg " + role;
    div.innerHTML = `<div class="chat-role">${role === "user" ? "You" : "Qwen3-4B Advisor"}</div><div class="chat-body">${htmlBody}</div>`;
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function renderEntry(doc, scoreText) {
    const notes = [...(doc.top_notes || []), ...(doc.middle_notes || []), ...(doc.base_notes || [])].slice(0, 10);
    const regions = (doc.region_tags || []).join(", ");
    return `
      <div class="wiki-entry">
        <div class="wiki-entry-title">
          ${esc(doc.name)}
          <span class="muted" style="font-weight:400;">— ${esc(doc.brand)}</span>
          ${scoreText ? `<code style="margin-left:6px;">${esc(scoreText)}</code>` : ""}
        </div>
        <p class="wiki-entry-meta">
          <strong>Family:</strong> ${esc(doc.family || "Fragrance")} ·
          <strong>Region:</strong> ${esc(regions || "Global")} ·
          <strong>Price:</strong> ${esc(doc.price_info || "Catalog")}
          ${notes.length ? ` · <strong>Notes:</strong> ${esc(notes.join(", "))}` : ""}
        </p>
        ${doc.description ? `<p class="wiki-entry-desc">${esc(doc.description.slice(0, 240))}${doc.description.length > 240 ? "…" : ""}</p>` : ""}
      </div>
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

  async function sendChatMessage(query) {
    const clean = query.trim();
    if (!clean) return;
    queryInput.value = "";
    appendChat("user", esc(clean));
    CHAT_HISTORY.push({ role: "user", content: clean });

    const region = regionSelect.value;

    if (QWEN_API_ENDPOINT) {
      try {
        const resp = await fetch(QWEN_API_ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: clean, mode: "faiss", top_k: 4, region_filter: region, use_llm: true, history: CHAT_HISTORY }),
        });
        const data = await resp.json();
        appendChat("assistant", esc(data.answer));
        CHAT_HISTORY.push({ role: "assistant", content: data.answer });
        resultsSection.classList.remove("hidden");
        resultsList.innerHTML = (data.retrieved || []).map((d) => renderEntry(d, `score ${d.score}`)).join("");
        return;
      } catch (_err) {
        // Fall through to client-side catalog matching
      }
    }

    const hits = clientSearch(clean, region, 6);
    if (!hits.length) {
      const msg = `I could not confirm a matching fragrance in our verified catalog for "${clean}". Try describing specific notes, seasons, or accords.`;
      appendChat("assistant", esc(msg));
      CHAT_HISTORY.push({ role: "assistant", content: msg });
      resultsSection.classList.add("hidden");
      resultsList.innerHTML = "";
      return;
    }

    const top = hits[0].doc;
    const alts = hits.slice(1, 3).map((h) => `<strong>${esc(h.doc.name)}</strong> (${esc(h.doc.brand)})`).join(" and ");
    const topNotes = [...(top.top_notes || []), ...(top.middle_notes || []), ...(top.base_notes || [])].slice(0, 5).join(", ");
    const replyHtml =
      `Top catalog match is <strong>${esc(top.name)}</strong> by ${esc(top.brand)} (${esc(top.family)})` +
      (topNotes ? ` featuring notes of <em>${esc(topNotes)}</em>` : "") + "." +
      (alts ? ` Other strong matches include ${alts}.` : "");

    appendChat("assistant", replyHtml);
    CHAT_HISTORY.push({ role: "assistant", content: `${top.name} by ${top.brand}` });
    resultsSection.classList.remove("hidden");
    resultsList.innerHTML = hits.map((h) => renderEntry(h.doc, `${Math.round(h.score * 100)}% match`)).join("");
  }

  function renderCatalog() {
    const q = catalogFilter.value.trim().toLowerCase();
    const region = catalogRegion.value;
    const filtered = CORPUS.filter((d) => {
      if (region !== "all" && !(d.region_tags || []).includes(region)) return false;
      if (!q) return true;
      const hay = `${d.name} ${d.brand} ${d.family} ${(d.top_notes || []).join(" ")} ${(d.middle_notes || []).join(" ")} ${(d.base_notes || []).join(" ")}`.toLowerCase();
      return hay.includes(q);
    });
    catalogCount.textContent = `Showing ${Math.min(filtered.length, 60)} of ${filtered.length} entries`;
    catalogTbody.innerHTML = filtered.slice(0, 60).map((d) => {
      const notes = [...(d.top_notes || []), ...(d.middle_notes || []), ...(d.base_notes || [])].slice(0, 8).join(", ");
      return `
        <tr>
          <td><strong>${esc(d.name)}</strong></td>
          <td>${esc(d.brand)}</td>
          <td>${esc(d.family || "—")}</td>
          <td>${esc(notes || "—")}</td>
          <td>${esc((d.region_tags || []).join(", "))}</td>
        </tr>
      `;
    }).join("");
  }

  document.getElementById("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage(queryInput.value);
  });
  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendChatMessage(queryInput.value);
    }
  });
  btnClearChat.addEventListener("click", () => {
    CHAT_HISTORY = [];
    chatLog.innerHTML = `<div class="chat-msg assistant"><div class="chat-role">Qwen3-4B Advisor</div><div class="chat-body">Chat cleared. Ask me for a fragrance by notes, season, occasion, or mood.</div></div>`;
    resultsSection.classList.add("hidden");
    resultsList.innerHTML = "";
  });

  catalogFilter.addEventListener("input", renderCatalog);
  catalogRegion.addEventListener("change", renderCatalog);

  fetch("perfumes_corpus.json")
    .then((r) => r.json())
    .then((data) => {
      CORPUS = Array.isArray(data) ? data : [];
      statusPill.textContent = `${CORPUS.length.toLocaleString()} articles indexed`;
      renderCatalog();
    })
    .catch(() => {
      statusPill.textContent = "Catalog load failed";
    });
})();
