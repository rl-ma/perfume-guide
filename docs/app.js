"use strict";

(function () {
  const STORAGE_KEY = "perfumepedia_llm_endpoint";

  let CORPUS = [];
  let CHAT_HISTORY = [];
  let LLM_BASE_URL = "";
  let LLM_META = null;

  const statusPill = document.getElementById("status-pill");
  const advisorModeLabel = document.getElementById("advisor-mode-label");
  const btnToggleLlm = document.getElementById("btn-toggle-llm");
  const llmConnectBar = document.getElementById("llm-connect-bar");
  const llmUrlInput = document.getElementById("llm-url-input");
  const btnConnectLlm = document.getElementById("btn-connect-llm");
  const btnDisconnectLlm = document.getElementById("btn-disconnect-llm");
  const llmConnectStatus = document.getElementById("llm-connect-status");
  const queryInput = document.getElementById("query-input");
  const replyBoxContent = document.getElementById("reply-box-content");
  const replyTelemetry = document.getElementById("reply-telemetry");
  const chatLog = document.getElementById("chat-log");
  const btnClearChat = document.getElementById("btn-clear-chat");
  const resultsSection = document.getElementById("results-section");
  const resultsList = document.getElementById("results-list");
  const catalogFilter = document.getElementById("catalog-filter");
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

  const FAMILY_MAP = {
    "Wood & Root": "Woody",
    "Oud Court": "Woody (Oud)",
    "White Bloom": "White Floral",
    "Petal Garden": "Floral",
    "Green Leaf": "Green / Aromatic",
    "Velvet Sweet": "Gourmand",
    "Sunlit Citrus": "Citrus",
    "Spice Route": "Spicy",
    "Orchard Fruit": "Fruity",
    "Amber & Resin": "Amber",
    "Powder Veil": "Powdery / Soft Floral",
    "Skin Musk": "Musk",
    "Smoke & Leather": "Leather / Smoky",
    "Salt & Mineral": "Aquatic / Mineral",
  };

  function formatFamily(raw) {
    if (!raw) return "Fragrance";
    if (FAMILY_MAP[raw]) return FAMILY_MAP[raw];
    return raw.replace(/\b[a-z]/g, (c) => c.toUpperCase());
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatCitations(rawText) {
    return esc(rawText).replace(/\[(PERF-\d+)\]/g, `<code class="cite-id">[$1]</code>`);
  }

  function normalizeBaseUrl(raw) {
    let url = String(raw || "").trim();
    if (!url) return "";
    url = url.replace(/\/+(api\/recommend|predict|health)\/?$/i, "").replace(/\/+$/, "");
    if (!/^https?:\/\//i.test(url)) url = "https://" + url;
    return url;
  }

  function updateConnectionUI(connected, meta) {
    if (connected && meta) {
      const shortModel = String(meta.llm || "Qwen3-4B").split("/").pop();
      const shortGpu = String(meta.device || "GPU").replace(/NVIDIA\s+/i, "");
      statusPill.textContent = `Live LLM · ${shortModel} (${shortGpu})`;
      statusPill.classList.add("is-live");
      advisorModeLabel.textContent = `(Live 3-Stage RAG · ${shortModel} + bge-reranker-v2-m3)`;
      btnToggleLlm.textContent = "Live LLM Connected";
      btnDisconnectLlm.classList.remove("hidden");
      llmConnectStatus.innerHTML =
        `<span style="color:#7aa689;font-weight:600;">Connected</span> to <code>${esc(LLM_BASE_URL)}</code> · ` +
        `Encoder: <code>${esc(meta.encoder)}</code> · Reranker: <code>${esc(meta.reranker)}</code> · Decoder: <code>${esc(meta.llm)}</code>`;
    } else {
      statusPill.textContent = CORPUS.length
        ? `${CORPUS.length.toLocaleString()} perfumes indexed`
        : "Loading catalog…";
      statusPill.classList.remove("is-live");
      advisorModeLabel.textContent = `(static catalog mode · ${CORPUS.length ? CORPUS.length.toLocaleString() : "1,496"} perfumes)`;
      btnToggleLlm.textContent = "Connect Live LLM";
      btnDisconnectLlm.classList.add("hidden");
    }
  }

  async function connectToLlm(rawUrl, silent) {
    const base = normalizeBaseUrl(rawUrl);
    if (!base) return false;
    if (!silent) {
      llmConnectStatus.textContent = `Connecting to ${base}/health…`;
    }
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 8000);
      const resp = await fetch(`${base}/health`, { signal: controller.signal });
      clearTimeout(timer);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const meta = await resp.json();
      LLM_BASE_URL = base;
      LLM_META = meta;
      llmUrlInput.value = base;
      try { localStorage.setItem(STORAGE_KEY, base); } catch (_e) {}
      updateConnectionUI(true, meta);
      return true;
    } catch (err) {
      LLM_BASE_URL = "";
      LLM_META = null;
      updateConnectionUI(false, null);
      if (!silent) {
        llmConnectStatus.innerHTML =
          `<span style="color:#e58b7b;font-weight:600;">Could not reach ${esc(base)}/health.</span> ` +
          `Make sure <code>scripts/serve_colab_rag_api.py</code> is running on Colab L4/T4.`;
      }
      return false;
    }
  }

  btnToggleLlm.addEventListener("click", () => {
    llmConnectBar.classList.toggle("hidden");
  });
  btnConnectLlm.addEventListener("click", () => {
    connectToLlm(llmUrlInput.value, false);
  });
  llmUrlInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      connectToLlm(llmUrlInput.value, false);
    }
  });
  btnDisconnectLlm.addEventListener("click", () => {
    LLM_BASE_URL = "";
    LLM_META = null;
    llmUrlInput.value = "";
    try { localStorage.removeItem(STORAGE_KEY); } catch (_e) {}
    updateConnectionUI(false, null);
    llmConnectStatus.textContent = "Disconnected. Running in static catalog fallback mode.";
  });

  function appendChat(role, htmlBody) {
    chatLog.classList.remove("hidden");
    const div = document.createElement("div");
    div.className = "chat-msg " + role;
    div.innerHTML = `<div class="chat-role">${role === "user" ? "You" : "Fragrance Advisor"}</div><div class="chat-body">${htmlBody}</div>`;
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function renderEntry(doc, scoreText) {
    const notes = [...(doc.top_notes || []), ...(doc.middle_notes || []), ...(doc.base_notes || [])].slice(0, 10);
    const idTag = doc.id ? `<code class="cite-id">[${esc(doc.id)}]</code> ` : "";
    return `
      <div class="wiki-entry">
        <div class="wiki-entry-title">
          ${idTag}${esc(doc.name)}
          <span class="muted" style="font-weight:400;">— ${esc(doc.brand)}</span>
          ${scoreText ? `<code style="margin-left:6px;">${esc(scoreText)}</code>` : ""}
        </div>
        <p class="wiki-entry-meta">
          <strong>Family:</strong> ${esc(formatFamily(doc.family))} ·
          <strong>Price:</strong> ${esc(doc.price_info || "Catalog")}
          ${notes.length ? ` · <strong>Notes:</strong> ${esc(notes.join(", "))}` : ""}
        </p>
        ${doc.description ? `<p class="wiki-entry-desc">${esc(doc.description.slice(0, 240))}${doc.description.length > 240 ? "…" : ""}</p>` : ""}
      </div>
    `;
  }

  // Policy / allergy / off-domain abstention detector for offline static fallback
  const POLICY_RE = /\b(refund|return|returns|shipping|delivery|next-day|warranty|allergy|allergic|hypoallergenic|rash|medical|stock|inventory|laptop|snowboard|bitcoin|weather)\b/i;

  function clientSearch(query, topK = 6) {
    if (POLICY_RE.test(query)) return { abstained: true, hits: [] };

    const lower = query.toLowerCase();
    // Extract simple negated words ("not sweet", "no vanilla", "without oud")
    const negated = new Set();
    const negRe = /\b(?:not|no|without|avoid)\s+(?:too\s+)?([a-z]{3,})\b/g;
    let m;
    while ((m = negRe.exec(lower)) !== null) {
      negated.add(m[1]);
    }

    const stop = new Set(["for", "the", "and", "with", "that", "this", "want", "find", "perfume", "fragrance", "scent", "not", "too", "without", "avoid", "something"]);
    const tokens = lower
      .split(/[^a-z0-9]+/)
      .filter((t) => t.length >= 2 && !stop.has(t) && !negated.has(t));
    if (!tokens.length) return { abstained: false, hits: [] };

    const scored = [];
    for (const doc of CORPUS) {
      const hay = [
        doc.name, doc.brand, doc.family, formatFamily(doc.family),
        ...(doc.accords || []), ...(doc.top_notes || []),
        ...(doc.middle_notes || []), ...(doc.base_notes || []),
        ...(doc.seasons || []), doc.description,
      ].join(" ").toLowerCase();

      let score = 0;
      for (const t of tokens) {
        if (hay.includes(t)) score += 1;
      }
      for (const neg of negated) {
        if (hay.includes(neg)) score -= 0.75;
      }
      if (score > 0) scored.push({ doc, score: Math.max(0, score / tokens.length) });
    }
    scored.sort((a, b) => b.score - a.score);
    return { abstained: false, hits: scored.slice(0, topK) };
  }

  function showTelemetry(html) {
    if (!html) {
      replyTelemetry.classList.add("hidden");
      replyTelemetry.innerHTML = "";
      return;
    }
    replyTelemetry.innerHTML = html;
    replyTelemetry.classList.remove("hidden");
  }

  async function sendChatMessage(query) {
    const clean = query.trim();
    if (!clean) return;
    queryInput.value = "";
    appendChat("user", esc(clean));
    CHAT_HISTORY.push({ role: "user", content: clean });

    if (LLM_BASE_URL) {
      replyBoxContent.innerHTML = `<span class="muted">Running Encoder → Cross-Encoder → Qwen3-4B…</span>`;
      showTelemetry("");
      try {
        const resp = await fetch(`${LLM_BASE_URL}/api/recommend`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: clean, top_k: 4, history: CHAT_HISTORY.slice(-6) }),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        const safeHtml = formatCitations(data.answer || "");
        replyBoxContent.innerHTML = safeHtml;
        appendChat("assistant", safeHtml);
        CHAT_HISTORY.push({ role: "assistant", content: data.answer || "" });

        const decName = String(data.pipeline?.decoder || "Qwen3-4B").split("/").pop();
        const gateTag = data.abstained
          ? `<span class="tele-pill tele-abstain">Cross-Encoder Abstained</span>`
          : `<span class="tele-pill tele-ok">Grounded · ${esc(data.latency_sec)}s</span>`;
        showTelemetry(
          `${gateTag} <span class="tele-pill">${esc(decName)}</span> ` +
          `<span class="tele-pill">Rerank: ${esc(data.top_rerank_score)}</span>`
        );

        const recs = data.retrieved || [];
        if (recs.length) {
          resultsSection.classList.remove("hidden");
          resultsList.innerHTML = recs.map((d) => renderEntry(d, `rerank ${Number(d.score).toFixed(3)}`)).join("");
        } else {
          resultsSection.classList.add("hidden");
          resultsList.innerHTML = "";
        }
        return;
      } catch (_err) {
        showTelemetry(`<span class="tele-pill tele-abstain">Live LLM unreachable — using static fallback</span>`);
      }
    }

    const { abstained, hits } = clientSearch(clean, 6);
    if (abstained || !hits.length) {
      const msg = abstained
        ? `I cannot confirm store return policies, shipping guarantees, or medical/allergy guarantees from PerfumePedia's verified 1,496-perfume catalog. Try describing the scent notes, season, or occasion you are looking for.`
        : `I could not confirm a matching fragrance in our verified catalog for "${clean}". Try describing specific notes, seasons, or accords.`;
      replyBoxContent.innerHTML = esc(msg);
      appendChat("assistant", esc(msg));
      CHAT_HISTORY.push({ role: "assistant", content: msg });
      showTelemetry(`<span class="tele-pill tele-abstain">Abstained (Static Mode)</span>`);
      resultsSection.classList.add("hidden");
      resultsList.innerHTML = "";
      return;
    }

    const top = hits[0].doc;
    const alts = hits.slice(1, 3).map((h) => `<strong>${esc(h.doc.name)}</strong> (${esc(h.doc.brand)})`).join(" and ");
    const topNotes = [...(top.top_notes || []), ...(top.middle_notes || []), ...(top.base_notes || [])].slice(0, 5).join(", ");
    const topId = top.id ? `<code class="cite-id">[${esc(top.id)}]</code> ` : "";
    const replyHtml =
      `Top catalog match is ${topId}<strong>${esc(top.name)}</strong> by ${esc(top.brand)} (${esc(formatFamily(top.family))})` +
      (topNotes ? ` featuring notes of <em>${esc(topNotes)}</em>` : "") + "." +
      (alts ? ` Other strong matches include ${alts}.` : "");

    replyBoxContent.innerHTML = replyHtml;
    appendChat("assistant", replyHtml);
    CHAT_HISTORY.push({ role: "assistant", content: `${top.name} by ${top.brand}` });
    showTelemetry(`<span class="tele-pill">Static Catalog Match</span>`);
    resultsSection.classList.remove("hidden");
    resultsList.innerHTML = hits.map((h) => renderEntry(h.doc, `${Math.round(h.score * 100)}% match`)).join("");
  }

  function renderCatalog() {
    const q = catalogFilter.value.trim().toLowerCase();
    const filtered = CORPUS.filter((d) => {
      if (!q) return true;
      const hay = `${d.name} ${d.brand} ${d.family} ${formatFamily(d.family)} ${(d.top_notes || []).join(" ")} ${(d.middle_notes || []).join(" ")} ${(d.base_notes || []).join(" ")}`.toLowerCase();
      return hay.includes(q);
    });
    catalogCount.textContent = `Showing ${Math.min(filtered.length, 60)} of ${filtered.length} entries`;
    catalogTbody.innerHTML = filtered.slice(0, 60).map((d) => {
      const notes = [...(d.top_notes || []), ...(d.middle_notes || []), ...(d.base_notes || [])].slice(0, 8).join(", ");
      return `
        <tr>
          <td><strong>${esc(d.name)}</strong></td>
          <td>${esc(d.brand)}</td>
          <td>${esc(formatFamily(d.family))}</td>
          <td>${esc(notes || "—")}</td>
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
    chatLog.innerHTML = "";
    chatLog.classList.add("hidden");
    showTelemetry("");
    replyBoxContent.innerHTML = `Chat cleared. Ask for a fragrance by notes, season, occasion, or mood.`;
    resultsSection.classList.add("hidden");
    resultsList.innerHTML = "";
  });

  catalogFilter.addEventListener("input", renderCatalog);

  fetch("perfumes_corpus.json")
    .then((r) => r.json())
    .then((data) => {
      CORPUS = Array.isArray(data) ? data : [];
      if (!LLM_BASE_URL) {
        updateConnectionUI(false, null);
      }
      renderCatalog();
    })
    .catch(() => {
      if (!LLM_BASE_URL) statusPill.textContent = "Catalog load failed";
    });

  // Auto-connect priority: 1) ?api= URL param, 2) docs/live_endpoint.json (for QR code), 3) localStorage
  const params = new URLSearchParams(window.location.search);
  const paramApi = params.get("api");
  let savedApi = "";
  try { savedApi = localStorage.getItem(STORAGE_KEY) || ""; } catch (_e) {}
  if (paramApi) {
    llmConnectBar.classList.remove("hidden");
    connectToLlm(paramApi, false);
  } else {
    fetch("live_endpoint.json?t=" + Date.now(), { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((cfg) => {
        const cfgApi = cfg && cfg.api ? String(cfg.api).trim() : "";
        if (cfgApi) {
          connectToLlm(cfgApi, true);
        } else if (savedApi) {
          connectToLlm(savedApi, true);
        }
      })
      .catch(() => {
        if (savedApi) connectToLlm(savedApi, true);
      });
  }
})();
