"use strict";

(function () {
  const STORAGE_KEY = "perfumepedia_llm_endpoint";

  let CORPUS = [];
  let REVIEW_CARDS = { perfumes: {}, brands: {} };
  let CHAT_HISTORY = [];
  let LLM_BASE_URL = "";
  let LLM_META = null;

  const statusPill = document.getElementById("status-pill");
  const chatPanel = document.getElementById("chat-panel");
  const chatMatteOverlay = document.getElementById("chat-matte-overlay");
  const matteConnectForm = document.getElementById("matte-connect-form");
  const matteUrlInput = document.getElementById("matte-url-input");
  const matteStatus = document.getElementById("matte-status");
  const btnMobileMenu = document.getElementById("btn-mobile-menu");
  const wikiSidebar = document.querySelector(".wiki-sidebar");
  const advisorModeLabel = document.getElementById("advisor-mode-label");
  const pipeEncoder = document.getElementById("pipe-encoder");
  const pipeReranker = document.getElementById("pipe-reranker");
  const pipeDecoder = document.getElementById("pipe-decoder");
  const queryInput = document.getElementById("query-input");
  const replyBoxContent = document.getElementById("reply-box-content");
  const replyTelemetry = document.getElementById("reply-telemetry");
  const chatLog = document.getElementById("chat-log");
  const btnClearChat = document.getElementById("btn-clear-chat");
  const resultsSection = document.getElementById("results-section");
  const resultsSourceBadge = document.getElementById("results-source-badge");
  const resultsList = document.getElementById("results-list");
  const catalogBrandFilter = document.getElementById("catalog-brand-filter");
  const catalogFilter = document.getElementById("catalog-filter");
  const catalogCount = document.getElementById("catalog-count");
  const catalogTbody = document.getElementById("catalog-tbody");
  const catalogPagination = document.getElementById("catalog-pagination");
  const queuePrompt = document.getElementById("queue-prompt");
  const queuePromptText = document.getElementById("queue-prompt-text");
  const btnQueueMsg = document.getElementById("btn-queue-msg");
  const btnAbortNow = document.getElementById("btn-abort-now");
  const btnCancelPending = document.getElementById("btn-cancel-pending");

  let IS_GENERATING = false;
  let ACTIVE_ABORT_CONTROLLER = null;
  let MESSAGE_QUEUE = [];
  let PENDING_QUERY = "";
  let CATALOG_PAGE = 1;
  const CATALOG_PAGE_SIZE = 50;

  function setMobileMenuOpen(isOpen) {
    if (!wikiSidebar || !btnMobileMenu) return;
    wikiSidebar.classList.toggle("mobile-open", isOpen);
    btnMobileMenu.setAttribute("aria-expanded", String(isOpen));
    btnMobileMenu.textContent = isOpen ? "✕" : "☰";
  }

  if (btnMobileMenu && wikiSidebar) {
    btnMobileMenu.addEventListener("click", () => {
      setMobileMenuOpen(!wikiSidebar.classList.contains("mobile-open"));
    });
  }

  function activateTab(tabName) {
    document.querySelectorAll("[data-nav]").forEach((link) => {
      link.classList.toggle("active", link.dataset.nav === tabName);
    });
    document.querySelectorAll(".panel").forEach((p) => {
      p.classList.toggle("active", p.id === "tab-" + tabName);
    });
    setMobileMenuOpen(false);
  }

  document.querySelectorAll("[data-nav]").forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      activateTab(link.dataset.nav);
    });
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", (e) => {
      e.preventDefault();
      handleUserSubmit(chip.dataset.q);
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
    return esc(rawText)
      .replace(/\[(PERF-\d+)\]/g, `<code class="cite-id">[$1]</code>`)
      .replace(/\[((?:REV|BRAND)-[A-Z0-9]+)\]/g, `<code class="cite-id cite-rev">[$1]</code>`);
  }

  function normalizeBaseUrl(raw) {
    let url = String(raw || "").trim();
    if (!url) return "";
    url = url.replace(/\/+(api\/recommend|predict|health)\/?$/i, "").replace(/\/+$/, "");
    if (!/^https?:\/\//i.test(url)) url = "https://" + url;
    return url;
  }

  function setChatUnlocked(unlocked) {
    if (chatPanel) chatPanel.classList.toggle("is-locked", !unlocked);
    if (chatMatteOverlay) chatMatteOverlay.classList.toggle("hidden", unlocked);
  }

  function updateConnectionUI(connected, meta) {
    setChatUnlocked(Boolean(connected && meta));
    if (connected && meta) {
      const shortModel = String(meta.llm || "Qwen3-4B").split("/").pop();
      const shortGpu = String(meta.device || "GPU").replace(/NVIDIA\s+/i, "");
      statusPill.textContent = `Live LLM · ${shortModel} (${shortGpu})`;
      statusPill.classList.add("is-live");
      advisorModeLabel.textContent = `(Live 3-Stage RAG · ${CORPUS.length ? CORPUS.length.toLocaleString() : "1,496"} perfumes)`;
      if (pipeEncoder && meta.encoder) pipeEncoder.textContent = meta.encoder;
      if (pipeReranker && meta.reranker) pipeReranker.textContent = meta.reranker;
      if (pipeDecoder && meta.llm) pipeDecoder.textContent = meta.llm;
      if (matteStatus) {
        matteStatus.textContent = "Connected!";
        matteStatus.classList.remove("is-error");
      }
    } else {
      statusPill.textContent = "Live LLM Offline · Launch Colab";
      statusPill.classList.remove("is-live");
      advisorModeLabel.textContent = "(connect live LLM to chat)";
      if (matteStatus && !matteStatus.classList.contains("is-error")) {
        matteStatus.textContent = "Catalog Explorer, Analytics & Slides remain available anytime.";
      }
    }
  }

  async function connectToLlm(rawUrl) {
    const base = normalizeBaseUrl(rawUrl);
    if (!base) return false;
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 8000);
      const resp = await fetch(`${base}/health`, { signal: controller.signal });
      clearTimeout(timer);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const meta = await resp.json();
      LLM_BASE_URL = base;
      LLM_META = meta;
      try { localStorage.setItem(STORAGE_KEY, base); } catch (_e) {}
      updateConnectionUI(true, meta);
      return true;
    } catch (_err) {
      LLM_BASE_URL = "";
      LLM_META = null;
      updateConnectionUI(false, null);
      return false;
    }
  }

  function showMatchedEntries(entriesHtml, isPrevious) {
    if (!entriesHtml) {
      resultsSection.classList.add("hidden");
      resultsList.innerHTML = "";
      if (resultsSourceBadge) resultsSourceBadge.classList.add("hidden");
      return;
    }
    resultsSection.classList.remove("hidden");
    resultsList.innerHTML = entriesHtml;
    if (resultsSourceBadge) {
      resultsSourceBadge.classList.toggle("hidden", !isPrevious);
    }
  }

  function appendChat(role, htmlBody, entriesHtml) {
    chatLog.classList.remove("hidden");
    const div = document.createElement("div");
    div.className = "chat-msg " + role;
    const roleLabel = role === "user" ? "You" : "Fragrance Advisor";
    const viewBtn = (role === "assistant" && entriesHtml)
      ? `<button type="button" class="wiki-btn-secondary history-view-btn">View Matches</button>`
      : "";
    div.innerHTML =
      `<div class="chat-msg-head"><div class="chat-role">${roleLabel}</div>${viewBtn}</div>` +
      `<div class="chat-body">${htmlBody}</div>`;
    if (role === "assistant" && entriesHtml) {
      const btn = div.querySelector(".history-view-btn");
      if (btn) {
        btn.addEventListener("click", () => {
          showMatchedEntries(entriesHtml, true);
          resultsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
        });
      }
    }
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function renderReviewBadge(doc) {
    const card = doc.review_card || (doc.id && REVIEW_CARDS.perfumes[doc.id]) || null;
    const bcard = !card ? (doc.brand_review_card || REVIEW_CARDS.brands[String(doc.brand || "").trim()] || null) : null;
    const active = card || bcard;
    if (!active || !active.all_time) return "";
    const at = active.all_time;
    const cid = active.card_id || "";
    const isBrand = active.entity_type === "brand";
    if (at.support_tier === "full") {
      const pct = Math.round((at.source_adj_pos_rate || 0) * 100);
      const srcNote = at.source_adjusted ? "YT & Reddit" : ((at.sources && at.sources.youtube >= at.sources.reddit) ? "YouTube" : "Reddit");
      const aspLabels = { scent: "Scent", longevity: "Longevity", projection: "Projection", price_value: "Value" };
      const chips = Object.entries(at.aspects || {})
        .filter(([, v]) => v && typeof v.pos_rate === "number")
        .slice(0, 3)
        .map(([k, v]) => `<span class="rev-chip">${esc(aspLabels[k] || k)} ${Math.round(v.pos_rate * 100)}%</span>`)
        .join("");
      const quote = (at.quotes && at.quotes[0] && at.quotes[0].text)
        ? `<div class="rev-quote">“${esc(at.quotes[0].text)}” <span class="muted">— ${esc(at.quotes[0].source)}</span></div>`
        : "";
      return `
        <div class="rev-strip">
          <div class="rev-head">
            <code class="cite-id cite-rev">[${esc(cid)}]</code>
            <strong>${isBrand ? `House Signal (${esc(active.brand)})` : "Community Verdict"}:</strong>
            <span class="rev-score">${pct}% positive</span>
            <span class="muted">(n=${at.n} · ${esc(srcNote)})</span>
            ${chips ? `<span class="rev-chips">${chips}</span>` : ""}
          </div>
          ${quote}
        </div>
      `;
    }
    return `
      <div class="rev-strip">
        <div class="rev-head">
          <code class="cite-id cite-rev">[${esc(cid)}]</code>
          <strong>Community Signal:</strong>
          <span class="muted">Limited feedback (n=${at.n})</span>
        </div>
      </div>
    `;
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
        ${renderReviewBadge(doc)}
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

  let LAST_TURN = null;

  function archivePreviousAnswer() {
    if (!LAST_TURN) return;
    appendChat("assistant", LAST_TURN.aHtml, LAST_TURN.entriesHtml);
    LAST_TURN = null;
  }

  function showQueuePrompt(query) {
    PENDING_QUERY = query;
    const preview = query.length > 65 ? query.slice(0, 65) + "…" : query;
    const qNote = MESSAGE_QUEUE.length ? ` (${MESSAGE_QUEUE.length} already queued)` : "";
    queuePromptText.textContent = `Still answering your previous question${qNote}. What would you like to do with "${preview}"?`;
    queuePrompt.classList.remove("hidden");
  }

  function hideQueuePrompt() {
    PENDING_QUERY = "";
    queuePrompt.classList.add("hidden");
  }

  function handleUserSubmit(rawQuery) {
    const clean = String(rawQuery || "").trim();
    if (!clean) return;
    queryInput.value = "";
    if (IS_GENERATING) {
      showQueuePrompt(clean);
      return;
    }
    sendChatMessage(clean);
  }

  btnQueueMsg.addEventListener("click", () => {
    if (!PENDING_QUERY) return;
    MESSAGE_QUEUE.push(PENDING_QUERY);
    hideQueuePrompt();
    showTelemetry(`<span class="tele-pill">Queued (${MESSAGE_QUEUE.length}) · will answer next</span>`);
  });

  btnAbortNow.addEventListener("click", () => {
    const nextQ = PENDING_QUERY;
    hideQueuePrompt();
    if (!nextQ) return;
    if (ACTIVE_ABORT_CONTROLLER) {
      ACTIVE_ABORT_CONTROLLER.abort();
      ACTIVE_ABORT_CONTROLLER = null;
    }
    IS_GENERATING = false;
    sendChatMessage(nextQ);
  });

  btnCancelPending.addEventListener("click", () => {
    if (PENDING_QUERY && !queryInput.value) queryInput.value = PENDING_QUERY;
    hideQueuePrompt();
  });

  async function sendChatMessage(query) {
    const clean = query.trim();
    if (!clean) return;
    IS_GENERATING = true;
    archivePreviousAnswer();
    // Show user's question in history immediately on Send
    appendChat("user", esc(clean), "");
    CHAT_HISTORY.push({ role: "user", content: clean });

    const finishAndDrainQueue = () => {
      IS_GENERATING = false;
      ACTIVE_ABORT_CONTROLLER = null;
      if (MESSAGE_QUEUE.length > 0) {
        const nextQueued = MESSAGE_QUEUE.shift();
        sendChatMessage(nextQueued);
      }
    };

    if (LLM_BASE_URL) {
      replyBoxContent.innerHTML = `<span class="muted">Running Encoder → Cross-Encoder → Qwen3-4B…</span>`;
      showTelemetry(MESSAGE_QUEUE.length ? `<span class="tele-pill">Queued: ${MESSAGE_QUEUE.length}</span>` : "");
      const controller = new AbortController();
      ACTIVE_ABORT_CONTROLLER = controller;
      try {
        const resp = await fetch(`${LLM_BASE_URL}/api/recommend`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: clean, top_k: 4, history: CHAT_HISTORY.slice(-6) }),
          signal: controller.signal,
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        const safeHtml = formatCitations(data.answer || "");
        replyBoxContent.innerHTML = safeHtml;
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
        const entriesHtml = recs.length
          ? recs.map((d) => renderEntry(d, `rerank ${Number(d.score).toFixed(3)}`)).join("")
          : "";
        LAST_TURN = { q: clean, aHtml: safeHtml, entriesHtml };
        showMatchedEntries(entriesHtml, false);
        finishAndDrainQueue();
        return;
      } catch (err) {
        if (err && err.name === "AbortError") {
          return;
        }
        showTelemetry(`<span class="tele-pill tele-abstain">Live LLM unreachable — using static fallback</span>`);
      }
    }

    const { abstained, hits } = clientSearch(clean, 6);
    if (abstained || !hits.length) {
      const msg = abstained
        ? `I cannot confirm store return policies, shipping guarantees, or medical/allergy guarantees from PerfumePedia's verified 1,496-perfume catalog. Try describing the scent notes, season, or occasion you are looking for.`
        : `I could not confirm a matching fragrance in our verified catalog for "${clean}". Try describing specific notes, seasons, or accords.`;
      replyBoxContent.innerHTML = esc(msg);
      LAST_TURN = { q: clean, aHtml: esc(msg), entriesHtml: "" };
      CHAT_HISTORY.push({ role: "assistant", content: msg });
      showTelemetry(`<span class="tele-pill tele-abstain">Abstained (Static Mode)</span>`);
      showMatchedEntries("", false);
      finishAndDrainQueue();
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

    const entriesHtml = hits.map((h) => renderEntry(h.doc, `${Math.round(h.score * 100)}% match`)).join("");
    replyBoxContent.innerHTML = replyHtml;
    LAST_TURN = { q: clean, aHtml: replyHtml, entriesHtml };
    CHAT_HISTORY.push({ role: "assistant", content: `${top.name} by ${top.brand}` });
    showTelemetry(`<span class="tele-pill">Static Catalog Match</span>`);
    showMatchedEntries(entriesHtml, false);
    finishAndDrainQueue();
  }

  function populateBrandFilter() {
    if (!catalogBrandFilter) return;
    const brands = Array.from(new Set(CORPUS.map((d) => String(d.brand || "").trim()).filter(Boolean)))
      .sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
    catalogBrandFilter.innerHTML =
      `<option value="">All Brands (${brands.length})</option>` +
      brands.map((b) => `<option value="${esc(b)}">${esc(b)}</option>`).join("");
  }

  function renderPagination(totalPages) {
    if (!catalogPagination) return;
    if (totalPages <= 1) {
      catalogPagination.innerHTML = "";
      return;
    }
    const pages = new Set([1, totalPages, CATALOG_PAGE - 1, CATALOG_PAGE, CATALOG_PAGE + 1]);
    const sorted = Array.from(pages).filter((p) => p >= 1 && p <= totalPages).sort((a, b) => a - b);

    let html = `<button type="button" class="page-btn" data-page="${CATALOG_PAGE - 1}" ${CATALOG_PAGE <= 1 ? "disabled" : ""}>← Prev</button>`;
    let prev = 0;
    for (const p of sorted) {
      if (prev && p - prev > 1) html += `<span class="page-ellipsis">…</span>`;
      html += `<button type="button" class="page-btn ${p === CATALOG_PAGE ? "active" : ""}" data-page="${p}">${p}</button>`;
      prev = p;
    }
    html += `<button type="button" class="page-btn" data-page="${CATALOG_PAGE + 1}" ${CATALOG_PAGE >= totalPages ? "disabled" : ""}>Next →</button>`;
    catalogPagination.innerHTML = html;

    catalogPagination.querySelectorAll(".page-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = Number(btn.dataset.page);
        if (target >= 1 && target <= totalPages && target !== CATALOG_PAGE) {
          CATALOG_PAGE = target;
          renderCatalog();
        }
      });
    });
  }

  function renderCatalog() {
    const selectedBrand = catalogBrandFilter ? catalogBrandFilter.value : "";
    const terms = catalogFilter.value
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean);

    const filtered = CORPUS.filter((d) => {
      if (selectedBrand && String(d.brand || "").trim() !== selectedBrand) return false;
      if (!terms.length) return true;
      const hay = [
        d.brand, d.name, d.family, formatFamily(d.family),
        ...(d.accords || []), ...(d.top_notes || []),
        ...(d.middle_notes || []), ...(d.base_notes || []),
        ...(d.seasons || []),
      ].join(" ").toLowerCase();
      return terms.every((t) => hay.includes(t));
    });

    filtered.sort((a, b) => {
      const brandCmp = String(a.brand || "").localeCompare(String(b.brand || ""), undefined, { sensitivity: "base" });
      if (brandCmp !== 0) return brandCmp;
      return String(a.name || "").localeCompare(String(b.name || ""), undefined, { sensitivity: "base" });
    });

    const totalPages = Math.max(1, Math.ceil(filtered.length / CATALOG_PAGE_SIZE));
    if (CATALOG_PAGE > totalPages) CATALOG_PAGE = totalPages;
    const startIdx = (CATALOG_PAGE - 1) * CATALOG_PAGE_SIZE;
    const pageItems = filtered.slice(startIdx, startIdx + CATALOG_PAGE_SIZE);

    catalogCount.textContent = filtered.length
      ? `Showing ${startIdx + 1}–${startIdx + pageItems.length} of ${filtered.length} entries (Page ${CATALOG_PAGE}/${totalPages})`
      : "0 matching entries";

    catalogTbody.innerHTML = pageItems.map((d) => {
      const notes = [...(d.top_notes || []), ...(d.middle_notes || []), ...(d.base_notes || [])].slice(0, 8).join(", ");
      return `
        <tr>
          <td data-label="Brand"><strong>${esc(d.brand)}</strong></td>
          <td data-label="Fragrance">${esc(d.name)}</td>
          <td data-label="Family">${esc(formatFamily(d.family))}</td>
          <td data-label="Notes">${esc(notes || "—")}</td>
        </tr>
      `;
    }).join("");

    renderPagination(totalPages);
  }

  if (matteConnectForm && matteUrlInput) {
    matteConnectForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const raw = matteUrlInput.value.trim();
      if (!raw) return;
      if (matteStatus) {
        matteStatus.textContent = "Connecting to live LLM…";
        matteStatus.classList.remove("is-error");
      }
      const ok = await connectToLlm(raw);
      if (!ok && matteStatus) {
        matteStatus.textContent = "Could not reach /health at that URL. Check that Cell 2 is running in Colab.";
        matteStatus.classList.add("is-error");
      }
    });
  }

  document.getElementById("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    handleUserSubmit(queryInput.value);
  });
  queryInput.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.keyCode === 13) && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      handleUserSubmit(queryInput.value);
    }
  });
  btnClearChat.addEventListener("click", () => {
    if (ACTIVE_ABORT_CONTROLLER) {
      ACTIVE_ABORT_CONTROLLER.abort();
      ACTIVE_ABORT_CONTROLLER = null;
    }
    IS_GENERATING = false;
    MESSAGE_QUEUE = [];
    hideQueuePrompt();
    CHAT_HISTORY = [];
    LAST_TURN = null;
    chatLog.innerHTML = "";
    chatLog.classList.add("hidden");
    showTelemetry("");
    replyBoxContent.innerHTML = `Chat cleared. Ask for a fragrance by notes, season, occasion, or mood.`;
    resultsSection.classList.add("hidden");
    resultsList.innerHTML = "";
  });

  catalogFilter.addEventListener("input", () => {
    CATALOG_PAGE = 1;
    renderCatalog();
  });
  if (catalogBrandFilter) {
    catalogBrandFilter.addEventListener("change", () => {
      CATALOG_PAGE = 1;
      renderCatalog();
    });
  }

  fetch("review_cards.json")
    .then((r) => (r.ok ? r.json() : null))
    .then((rc) => {
      if (rc && rc.perfumes) {
        REVIEW_CARDS = { perfumes: rc.perfumes || {}, brands: rc.brands || {} };
      }
    })
    .catch(() => {});

  fetch("perfumes_corpus.json")
    .then((r) => r.json())
    .then((data) => {
      CORPUS = Array.isArray(data) ? data : [];
      if (!LLM_BASE_URL) {
        updateConnectionUI(false, null);
      }
      populateBrandFilter();
      renderCatalog();
    })
    .catch(() => {
      if (!LLM_BASE_URL) statusPill.textContent = "Catalog load failed";
    });

  // Auto-connect priority: 1) ?api= URL param, 2) same-origin /health (HF Spaces / self-hosted), 3) live_endpoint.json, 4) localStorage
  const params = new URLSearchParams(window.location.search);
  const paramApi = params.get("api");
  let savedApi = "";
  try { savedApi = localStorage.getItem(STORAGE_KEY) || ""; } catch (_e) {}

  async function autoConnect() {
    if (paramApi) {
      await connectToLlm(paramApi);
      return;
    }
    if (window.location.protocol === "http:" || window.location.protocol === "https:") {
      const sameOriginOk = await connectToLlm(window.location.origin);
      if (sameOriginOk) return;
    }
    try {
      const r = await fetch("live_endpoint.json?t=" + Date.now(), { cache: "no-store" });
      const cfg = r.ok ? await r.json() : null;
      const cfgApi = cfg && cfg.api ? String(cfg.api).trim() : "";
      if (cfgApi) {
        await connectToLlm(cfgApi);
        return;
      }
    } catch (_e) {}
    if (savedApi) await connectToLlm(savedApi);
  }
  autoConnect();
})();
