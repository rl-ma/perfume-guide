/**
 * Find Me a Perfume — INSY 669/670 RAG Studio
 * Vanilla JS Frontend Controller (Zero Build Step · Strict XSS Hygiene)
 */
(function () {
  "use strict";

  /* ========================================================================
   * 1. Constants & Canonical Labels
   * ======================================================================== */

  const MODE_META = {
    tfidf: {
      key: "tfidf",
      shortLabel: "Keyword (TF-IDF)",
      fullLabel: "Keyword: TF-IDF + Cosine",
      badgeText: "COURSE STANDARD",
      isExperimental: false,
      barClass: "bar-fill-tfidf",
    },
    faiss: {
      key: "faiss",
      shortLabel: "Semantic (FAISS)",
      fullLabel: "Semantic: MiniLM-L6 + FAISS IndexFlatIP",
      badgeText: "COURSE STANDARD",
      isExperimental: false,
      barClass: "bar-fill-faiss",
    },
    hybrid_rrf: {
      key: "hybrid_rrf",
      shortLabel: "Hybrid (RRF)",
      fullLabel: "Hybrid: Reciprocal Rank Fusion (RRF)",
      badgeText: "EXPERIMENTAL",
      isExperimental: true,
      barClass: "bar-fill-hybrid",
    },
  };

  const REGION_LABELS = {
    all: "All Sources",
    Global: "Global",
    "CN-Nosetime": "CN · Nosetime",
    "IN-DFA": "IN · r/DesiFragranceAddicts",
  };

  /* ========================================================================
   * 2. Application State
   * ======================================================================== */

  const state = {
    activeTab: "advisor",
    mode: "faiss",
    regionFilter: "all",
    topK: 4,
    useLlm: true,
    useMemory: true,

    // Multi-turn history sent to POST /api/recommend
    history: [],
    turnCounter: 0,
    sessionEpoch: 0,
    isSubmitting: false,

    // Turn snapshots for inspecting evidence from any turn
    turnSnapshots: new Map(),
    activeEvidenceTurnId: null,
    latestExperimentalNotes: [],
    latestIsExperimental: false,

    // Health telemetry & conditional 4s polling
    healthPollTimer: null,
    healthData: null,

    // Benchmark state
    evalData: null,
    evalK: 5,
    evalFilter: "all",
    isRunningEval: false,

    // Catalog Explorer state
    catalogLoadedOnce: false,
    catalogRegion: "all",
    catalogQuery: "",
    catalogLimit: 24,
    catalogTotal: 0,
    catalogDebounceTimer: null,
  };

  /* ========================================================================
   * 3. XSS-Safe Escaping & Pure DOM Builders
   * ======================================================================== */

  /**
   * Explicit HTML entity escaper for untrusted strings.
   */
  function escapeHtml(raw) {
    const str = String(raw ?? "");
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  /**
   * Safe DOM element factory — strings in `children` are always inserted
   * via `document.createTextNode`, preventing HTML injection by construction.
   */
  function el(tag, props, children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [k, v] of Object.entries(props)) {
        if (v === undefined || v === null || v === false) continue;
        if (k === "className") {
          node.className = String(v);
        } else if (k === "textContent") {
          node.textContent = String(v);
        } else if (k === "dataset" && typeof v === "object") {
          for (const [dk, dv] of Object.entries(v)) {
            if (dv !== undefined && dv !== null) {
              node.dataset[dk] = String(dv);
            }
          }
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else if (v === true) {
          node.setAttribute(k, "");
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (children !== undefined && children !== null) {
      appendChildren(node, children);
    }
    return node;
  }

  function appendChildren(parent, children) {
    if (Array.isArray(children)) {
      for (const child of children) {
        appendChildren(parent, child);
      }
    } else if (children instanceof Node) {
      parent.appendChild(children);
    } else if (children !== undefined && children !== null && children !== false) {
      parent.appendChild(document.createTextNode(String(children)));
    }
  }

  function clearElement(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  /* ========================================================================
   * 4. Data Normalization Helpers
   * ======================================================================== */

  function toStringList(val) {
    if (!val) return [];
    if (Array.isArray(val)) {
      return val
        .map((item) => {
          if (typeof item === "string") return item.trim();
          if (item && typeof item === "object") {
            return String(item.name ?? item.label ?? item.note ?? "").trim();
          }
          return String(item ?? "").trim();
        })
        .filter(Boolean);
    }
    if (typeof val === "string") {
      return val
        .split(/[,;|•/]+/)
        .map((s) => s.trim())
        .filter(Boolean);
    }
    return [];
  }

  function normalizeReviews(rawReviews) {
    if (!rawReviews) return [];
    const arr = Array.isArray(rawReviews) ? rawReviews : [rawReviews];
    return arr
      .map((r) => {
        if (typeof r === "string") return r.trim();
        if (r && typeof r === "object") {
          const text = String(r.text ?? r.review ?? r.body ?? r.comment ?? "").trim();
          const source = String(r.source ?? r.platform ?? r.subreddit ?? "").trim();
          if (!text) return "";
          return source ? `[${source}] ${text}` : text;
        }
        return "";
      })
      .filter(Boolean);
  }

  function normalizePerfId(rawId) {
    const clean = String(rawId ?? "").trim();
    if (!clean) return "PERF-0000";
    return clean.toUpperCase().startsWith("PERF-") ? clean.toUpperCase() : `PERF-${clean}`;
  }

  function shortenModelName(name, fallback) {
    if (!name) return fallback;
    const str = String(name).trim();
    const parts = str.split("/");
    return parts[parts.length - 1] || str;
  }

  function formatRegionBadgeInfo(tag) {
    const raw = String(tag ?? "").trim();
    const lower = raw.toLowerCase();
    if (lower.includes("cn") || lower.includes("nosetime") || lower.includes("china")) {
      return { label: raw === "CN-Nosetime" ? "CN · Nosetime" : raw, cls: "region-badge region-cn" };
    }
    if (lower.includes("in-dfa") || lower === "in" || lower.includes("desi") || lower.includes("india")) {
      return {
        label: raw === "IN-DFA" ? "IN · r/DesiFragranceAddicts" : raw,
        cls: "region-badge region-in",
      };
    }
    return { label: raw || "Global", cls: "region-badge region-global" };
  }

  function formatScore(score, scoreType) {
    if (score === undefined || score === null || Number.isNaN(Number(score))) {
      return { display: "—", pct: 0, label: scoreType || "score" };
    }
    const num = Number(score);
    const st = String(scoreType ?? "").toLowerCase();
    // RRF scores with k=60 are typically in ~0.015 - 0.035 range
    if (st.includes("rrf") || (num > 0 && num < 0.06)) {
      const pct = Math.min(100, Math.max(12, (num / 0.0335) * 100));
      return { display: num.toFixed(4), pct, label: scoreType || "RRF" };
    }
    const pct = Math.min(100, Math.max(6, num * 100));
    return { display: num.toFixed(3), pct, label: scoreType || "cosine" };
  }

  /* ========================================================================
   * 5. Health Telemetry & Conditional 4s Polling
   * ======================================================================== */

  async function fetchHealth() {
    try {
      const resp = await fetch("/health", { headers: { Accept: "application/json" } });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.healthData = data;
      renderHealthTelemetry(data);
      manageHealthPolling(data?.models?.llm_status);
    } catch (err) {
      const dot = document.getElementById("model-status-dot");
      const stateEl = document.getElementById("telemetry-llm-state");
      if (dot) dot.className = "status-dot status-error";
      if (stateEl) stateEl.textContent = "Backend offline (/health unreachable)";
      stopHealthPolling();
    }
  }

  function manageHealthPolling(llmStatus) {
    const normalized = String(llmStatus ?? "").trim().toLowerCase();
    if (normalized === "loading") {
      if (!state.healthPollTimer) {
        state.healthPollTimer = window.setInterval(fetchHealth, 4000);
      }
    } else {
      stopHealthPolling();
    }
  }

  function stopHealthPolling() {
    if (state.healthPollTimer) {
      window.clearInterval(state.healthPollTimer);
      state.healthPollTimer = null;
    }
  }

  function renderHealthTelemetry(data) {
    if (!data || typeof data !== "object") return;

    // Corpus counts
    const corpusEl = document.getElementById("corpus-count");
    if (corpusEl && data.corpus_size !== undefined) {
      corpusEl.textContent = Number(data.corpus_size).toLocaleString();
    }

    const rc = data.region_counts || {};
    const globalCount = rc["Global"] ?? rc["global"];
    const cnCount = rc["CN-Nosetime"] ?? rc["CN"] ?? rc["cn_nosetime"];
    const inCount = rc["IN-DFA"] ?? rc["IN"] ?? rc["in_dfa"];

    const elGlobal = document.getElementById("count-region-global");
    const elCn = document.getElementById("count-region-cn");
    const elIn = document.getElementById("count-region-in");
    if (elGlobal && globalCount !== undefined) elGlobal.textContent = String(globalCount);
    if (elCn && cnCount !== undefined) elCn.textContent = String(cnCount);
    if (elIn && inCount !== undefined) elIn.textContent = String(inCount);

    // Models & readiness
    const models = data.models || {};
    const embedFull = models.embed_model || "sentence-transformers/all-MiniLM-L6-v2";
    const llmFull = models.llm_model || "Qwen/Qwen2.5-0.5B-Instruct";
    const faissIdx = models.faiss_index || "faiss.IndexFlatIP(384)";
    const llmStatus = String(models.llm_status || "ready").trim();
    const statusLower = llmStatus.toLowerCase();
    const device = String(models.device || "cpu").toUpperCase();

    const embedLabel = document.getElementById("telemetry-embed-label");
    const llmLabel = document.getElementById("telemetry-llm-label");
    const stateBadge = document.getElementById("telemetry-llm-state");
    const deviceChip = document.getElementById("telemetry-device");
    const podChip = document.getElementById("telemetry-pod");
    const dot = document.getElementById("model-status-dot");

    if (embedLabel) embedLabel.textContent = `${shortenModelName(embedFull, "MiniLM-L6")} + FAISS`;
    if (llmLabel) llmLabel.textContent = shortenModelName(llmFull, "Qwen2.5-0.5B-Instruct");
    if (deviceChip) deviceChip.textContent = device;

    if (podChip) {
      if (data.pod && String(data.pod).trim()) {
        podChip.textContent = String(data.pod).trim();
        podChip.hidden = false;
      } else {
        podChip.hidden = true;
      }
    }

    if (dot && stateBadge) {
      if (statusLower === "ready" || statusLower === "loaded" || statusLower === "ok") {
        dot.className = "status-dot status-ready";
        stateBadge.textContent = "Embed + Qwen Ready";
      } else if (statusLower === "loading" || statusLower === "initializing") {
        dot.className = "status-dot status-loading";
        stateBadge.textContent = "Loading Qwen2.5 weights (polling 4s)…";
      } else if (statusLower.includes("error") || statusLower.includes("fail")) {
        dot.className = "status-dot status-fallback";
        stateBadge.textContent = `Extractive Ready (LLM: ${llmStatus})`;
      } else {
        dot.className = "status-dot status-fallback";
        stateBadge.textContent = `LLM Status: ${llmStatus}`;
      }
    }

    // Update Tab 3 Architecture Spec Strip
    const specEmbed = document.getElementById("spec-embed-model");
    const specFaiss = document.getElementById("spec-faiss-index");
    const specLlm = document.getElementById("spec-llm-model");
    const specDevice = document.getElementById("spec-device-status");
    const archSummary = document.getElementById("arch-runtime-summary");

    if (specEmbed) specEmbed.textContent = embedFull;
    if (specFaiss) specFaiss.textContent = String(faissIdx);
    if (specLlm) specLlm.textContent = llmFull;
    if (specDevice) specDevice.textContent = `${device} · LLM ${llmStatus}`;
    if (archSummary) {
      archSummary.textContent = `Local ${device} · ${data.corpus_size ?? "—"} Perfumes Indexed`;
    }
  }

  /* ========================================================================
   * 6. Primary Tab Switching
   * ======================================================================== */

  function switchTab(tabKey) {
    state.activeTab = tabKey;
    const buttons = document.querySelectorAll(".tab-btn[data-tab]");
    buttons.forEach((btn) => {
      const isMatch = btn.dataset.tab === tabKey;
      btn.classList.toggle("is-active", isMatch);
      btn.setAttribute("aria-selected", isMatch ? "true" : "false");
    });

    const panels = {
      advisor: document.getElementById("panel-advisor"),
      eval: document.getElementById("panel-eval"),
      catalog: document.getElementById("panel-catalog"),
    };

    for (const [k, panel] of Object.entries(panels)) {
      if (!panel) continue;
      const active = k === tabKey;
      panel.classList.toggle("is-active", active);
      panel.hidden = !active;
    }

    if (tabKey === "catalog" && !state.catalogLoadedOnce) {
      fetchCatalog({ resetLimit: true });
    }
  }

  /* ========================================================================
   * 7. Pedagogical State Reset & Experimental Callout Banner
   * ======================================================================== */

  function handleModeChange(newMode) {
    if (!MODE_META[newMode] || newMode === state.mode) return;
    const prevMeta = MODE_META[state.mode];
    const nextMeta = MODE_META[newMode];
    const hadPriorTurns = state.history.length > 0 || state.turnCounter > 0;

    state.mode = newMode;

    // Sync retriever radio card styling
    document.querySelectorAll(".retriever-card[data-mode-card]").forEach((card) => {
      card.classList.toggle("is-selected", card.dataset.modeCard === newMode);
    });

    const hintEl = document.getElementById("composer-mode-hint");
    if (hintEl) {
      hintEl.textContent = `Active: ${nextMeta.fullLabel}`;
    }

    // Pedagogical State Reset Rule (from Chatbot_Complete_Classroom_Lab.ipynb):
    // Reset conversation history whenever retriever mode changes!
    resetConversationWorkspace({ silent: true });

    const resetBanner = document.getElementById("state-reset-banner");
    const resetText = document.getElementById("state-reset-text");
    if (resetBanner && resetText) {
      clearElement(resetText);
      appendChildren(resetText, [
        el("strong", { textContent: "Pedagogical State Reset (Chatbot_Complete_Classroom_Lab Rule): " }),
        `Switched retriever from ${prevMeta.shortLabel} to ${nextMeta.shortLabel}. `,
        hadPriorTurns
          ? "Cleared prior multi-turn conversation history ("
          : "Initialized clean conversation state (",
        el("code", { textContent: "history = []" }),
        ") so earlier turns cannot bias or contaminate controlled side-by-side retrieval comparisons.",
      ]);
      resetBanner.hidden = false;
    }

    updateExperimentalBanner();
  }

  function resetConversationWorkspace(opts) {
    const options = opts || {};
    state.sessionEpoch += 1;
    state.history = [];
    state.turnCounter = 0;
    state.turnSnapshots.clear();
    state.activeEvidenceTurnId = null;
    state.latestExperimentalNotes = [];
    state.latestIsExperimental = false;
    state.isSubmitting = false;

    updateTurnCounterBadge();
    updateMemoryIndicator([]);
    setSubmittingState(false);

    // Restore welcome card in chat log
    const chatLog = document.getElementById("chat-log");
    if (chatLog) {
      Array.from(chatLog.children).forEach((child) => {
        if (child.id !== "chat-welcome-card") {
          child.remove();
        } else {
          child.hidden = false;
        }
      });
    }

    // Restore empty state in evidence column
    renderEmptyEvidenceState();

    if (!options.silent) {
      const resetBanner = document.getElementById("state-reset-banner");
      if (resetBanner) resetBanner.hidden = true;
    }

    updateExperimentalBanner();
  }

  function updateExperimentalBanner() {
    const banner = document.getElementById("experimental-banner");
    const notesList = document.getElementById("experimental-notes-list");
    if (!banner || !notesList) return;

    const isHybrid = state.mode === "hybrid_rrf";
    const hasRegionFilter = state.regionFilter !== "all";
    const backendExp = Boolean(state.latestIsExperimental);
    const backendNotes = Array.isArray(state.latestExperimentalNotes)
      ? state.latestExperimentalNotes.filter(Boolean)
      : [];

    const shouldShow = isHybrid || hasRegionFilter || backendExp || backendNotes.length > 0;
    banner.hidden = !shouldShow;
    if (!shouldShow) return;

    clearElement(notesList);
    const synthesizedNotes = [];

    if (isHybrid) {
      synthesizedNotes.push(
        "Active Mode: Hybrid Reciprocal Rank Fusion (RRF) — experimental extension beyond the two INSY 669/670 course-standard baselines (TF-IDF & MiniLM-L6 + FAISS)."
      );
    } else {
      synthesizedNotes.push(
        `Active Retriever (${MODE_META[state.mode].shortLabel}) is Course-Standard, paired with experimental pre/post-retrieval extensions below.`
      );
    }

    if (hasRegionFilter) {
      synthesizedNotes.push(
        `Regional Corpus Filter Active: restricting candidates to "${REGION_LABELS[state.regionFilter] || state.regionFilter}".`
      );
    }

    for (const note of backendNotes) {
      const str = String(note).trim();
      if (str && !synthesizedNotes.includes(str)) {
        synthesizedNotes.push(str);
      }
    }

    for (const item of synthesizedNotes) {
      notesList.appendChild(el("li", { textContent: item }));
    }
  }

  function updateTurnCounterBadge() {
    const badge = document.getElementById("turn-counter-badge");
    if (!badge) return;
    const n = state.turnCounter;
    badge.textContent = `Session: ${n} ${n === 1 ? "turn" : "turns"}`;
  }

  function updateMemoryIndicator(memoryHits) {
    const pill = document.getElementById("active-memory-indicator");
    if (!pill) return;
    if (!state.useMemory) {
      pill.textContent = "Mode E Memory: Off";
      pill.classList.remove("has-memory");
      return;
    }
    const count = Array.isArray(memoryHits) ? memoryHits.length : 0;
    if (count > 0) {
      pill.textContent = `Mode E Memory: ${count} ${count === 1 ? "signal" : "signals"}`;
      pill.classList.add("has-memory");
    } else {
      pill.textContent = "Mode E Memory: Active";
      pill.classList.remove("has-memory");
    }
  }

  /* ========================================================================
   * 8. Advisor Consultation: POST /api/recommend
   * ======================================================================== */

  function setSubmittingState(busy) {
    state.isSubmitting = busy;
    const submitBtn = document.getElementById("btn-submit-query");
    const submitLabel = document.getElementById("submit-btn-label");
    const chips = document.querySelectorAll(".demo-chip");

    if (submitBtn) submitBtn.disabled = busy;
    if (submitLabel) {
      submitLabel.textContent = busy ? "Consulting Corpus…" : "Consult Advisor";
    }
    chips.forEach((c) => {
      c.disabled = busy;
    });
  }

  async function submitAdvisorQuery(rawQuery) {
    const query = String(rawQuery ?? "").trim();
    if (!query || state.isSubmitting) return;

    const welcomeCard = document.getElementById("chat-welcome-card");
    if (welcomeCard) welcomeCard.hidden = true;

    const requestEpoch = state.sessionEpoch;
    const historySnapshot = state.useMemory ? state.history.slice() : state.history.slice();
    const requestPayload = {
      query,
      mode: state.mode,
      top_k: Number(state.topK),
      use_llm: Boolean(state.useLlm),
      use_memory: Boolean(state.useMemory),
      region_filter: state.regionFilter,
      history: historySnapshot,
    };

    appendUserTurn(query);
    const loadingNode = appendLoadingTurn(MODE_META[state.mode]?.shortLabel || state.mode);
    setSubmittingState(true);

    try {
      const resp = await fetch("/api/recommend", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(requestPayload),
      });

      let data = null;
      try {
        data = await resp.json();
      } catch (_parseErr) {
        data = null;
      }

      // Discard response if user reset conversation or switched retriever mode mid-flight
      if (requestEpoch !== state.sessionEpoch) {
        loadingNode.remove();
        return;
      }

      loadingNode.remove();

      if (!resp.ok || !data) {
        const errMsg =
          data?.error || data?.message || `Recommendation request failed (HTTP ${resp.status}).`;
        appendErrorTurn(errMsg);
        return;
      }

      // Commit multi-turn history
      const answerText = String(data.answer ?? "");
      state.history.push({ role: "user", content: query });
      state.history.push({ role: "assistant", content: answerText });
      state.turnCounter += 1;
      updateTurnCounterBadge();

      // Store turn snapshot
      const turnId = `turn-${state.sessionEpoch}-${state.turnCounter}`;
      const retrievedList = Array.isArray(data.retrieved) ? data.retrieved : [];
      state.turnSnapshots.set(turnId, {
        turnId,
        turnNumber: state.turnCounter,
        mode: data.mode || requestPayload.mode,
        query: data.query || query,
        retrieved: retrievedList,
      });

      // Sync experimental flags & model telemetry
      state.latestIsExperimental = Boolean(data.is_experimental_mode);
      state.latestExperimentalNotes = Array.isArray(data.experimental_notes)
        ? data.experimental_notes
        : [];
      updateExperimentalBanner();
      updateMemoryIndicator(data.memory_hits);

      if (data.model_info && typeof data.model_info === "object") {
        if (state.healthData) {
          state.healthData.models = Object.assign({}, state.healthData.models, data.model_info);
          renderHealthTelemetry(state.healthData);
        }
        manageHealthPolling(data.model_info.llm_status);
      }

      // Render assistant turn & right-hand evidence dossier
      appendAssistantTurn(data, turnId);
      setActiveEvidenceTurn(turnId);
    } catch (networkErr) {
      if (requestEpoch === state.sessionEpoch) {
        loadingNode.remove();
        appendErrorTurn(
          `Network error while contacting /api/recommend: ${networkErr?.message || "Connection refused"}`
        );
      }
    } finally {
      if (requestEpoch === state.sessionEpoch) {
        setSubmittingState(false);
      }
    }
  }

  /* ========================================================================
   * 9. Rendering Chat Turns & Safe Citation Tokenization
   * ======================================================================== */

  function scrollChatToBottom() {
    const chatLog = document.getElementById("chat-log");
    if (chatLog) {
      chatLog.scrollTop = chatLog.scrollHeight;
    }
  }

  function appendUserTurn(queryText) {
    const chatLog = document.getElementById("chat-log");
    if (!chatLog) return;

    const turnEl = el("div", { className: "chat-turn turn-user" }, [
      el("div", { className: "turn-meta-row" }, [
        el("span", { className: "turn-role-label", textContent: "Client Inquiry" }),
      ]),
      el("div", { className: "turn-bubble", textContent: queryText }),
    ]);

    chatLog.appendChild(turnEl);
    scrollChatToBottom();
  }

  function appendLoadingTurn(modeLabel) {
    const chatLog = document.getElementById("chat-log");
    const node = el("div", { className: "chat-turn turn-assistant turn-loading" }, [
      el("div", { className: "turn-meta-row" }, [
        el("span", { className: "turn-role-label", textContent: "Fragrance Advisor" }),
        el("span", { className: "turn-mode-tag", textContent: modeLabel }),
      ]),
      el(
        "div",
        { className: "turn-bubble" },
        "Retrieving candidate fragrances & synthesizing grounded explanation…"
      ),
    ]);
    if (chatLog) {
      chatLog.appendChild(node);
      scrollChatToBottom();
    }
    return node;
  }

  function appendErrorTurn(errText) {
    const chatLog = document.getElementById("chat-log");
    if (!chatLog) return;
    const node = el("div", { className: "chat-turn turn-assistant turn-error" }, [
      el("div", { className: "turn-meta-row" }, [
        el("span", { className: "turn-role-label", textContent: "System Notice" }),
      ]),
      el("div", { className: "turn-bubble", textContent: errText }),
    ]);
    chatLog.appendChild(node);
    scrollChatToBottom();
  }

  /**
   * Parses inline text safely into DOM nodes:
   * - Converts `[PERF-XXXX]` (including multi-ID brackets like `[PERF-0012, PERF-0045]`)
   *   into interactive `.citation-badge` buttons.
   * - Supports `**bold**` segments cleanly via `<strong>` + `textContent`.
   */
  function buildFormattedInlineNodes(lineText, turnId) {
    const nodes = [];
    // Match bracketed citations containing one or more PERF-IDs, or standalone PERF-XXXX tokens, or **bold**
    const tokenRegex = /\[([^\]]*PERF-[A-Za-z0-9_-]+[^\]]*)\]|\b(PERF-[A-Za-z0-9_-]+)\b|\*\*([^*]+)\*\*/gi;
    let lastIdx = 0;
    let match;

    while ((match = tokenRegex.exec(lineText)) !== null) {
      if (match.index > lastIdx) {
        nodes.push(document.createTextNode(lineText.slice(lastIdx, match.index)));
      }

      if (match[1]) {
        // Bracketed citation(s), e.g. [PERF-0012] or [PERF-0012, PERF-0034]
        const inner = match[1];
        const ids = inner.match(/PERF-[A-Za-z0-9_-]+/gi) || [];
        ids.forEach((rawId, idx) => {
          const normId = normalizePerfId(rawId);
          if (idx > 0) nodes.push(document.createTextNode(" "));
          nodes.push(createCitationButton(normId, turnId));
        });
      } else if (match[2]) {
        const normId = normalizePerfId(match[2]);
        nodes.push(createCitationButton(normId, turnId));
      } else if (match[3]) {
        nodes.push(el("strong", { textContent: match[3] }));
      }

      lastIdx = tokenRegex.lastIndex;
    }

    if (lastIdx < lineText.length) {
      nodes.push(document.createTextNode(lineText.slice(lastIdx)));
    }
    return nodes;
  }

  function createCitationButton(perfId, turnId) {
    return el(
      "button",
      {
        type: "button",
        className: "citation-badge",
        title: `Scroll to retrieved evidence card ${perfId}`,
        dataset: { perfId, turnId },
        onClick: () => spotlightEvidenceCard(perfId, turnId),
      },
      `[${perfId}]`
    );
  }

  /**
   * Renders multi-paragraph / bulleted assistant text safely into DOM elements.
   */
  function renderAnswerBody(answerText, turnId) {
    const container = el("div", { className: "assistant-answer-body" });
    const raw = String(answerText ?? "").trim();
    if (!raw) {
      container.appendChild(
        el("p", { className: "answer-para", textContent: "(No response text returned.)" })
      );
      return container;
    }

    const lines = raw.split(/\r?\n/);
    let currentList = null;

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (!trimmed) {
        currentList = null;
        continue;
      }

      const bulletMatch = trimmed.match(/^(?:[-*•]|\d+\.)\s+(.*)$/);
      if (bulletMatch) {
        if (!currentList) {
          currentList = el("ul", { className: "answer-list" });
          container.appendChild(currentList);
        }
        currentList.appendChild(el("li", null, buildFormattedInlineNodes(bulletMatch[1], turnId)));
      } else {
        currentList = null;
        container.appendChild(
          el("p", { className: "answer-para" }, buildFormattedInlineNodes(trimmed, turnId))
        );
      }
    }

    return container;
  }

  function appendAssistantTurn(data, turnId) {
    const chatLog = document.getElementById("chat-log");
    if (!chatLog) return;

    const modeKey = data.mode || state.mode;
    const modeMeta = MODE_META[modeKey] || { shortLabel: modeKey, isExperimental: false };
    const isExp =
      Boolean(data.is_experimental_mode) ||
      modeMeta.isExperimental ||
      (Array.isArray(data.experimental_notes) && data.experimental_notes.length > 0);

    const retrievedCount = Array.isArray(data.retrieved) ? data.retrieved.length : 0;

    // Header metadata row
    const metaRow = el("div", { className: "turn-meta-row" }, [
      el("span", { className: "turn-role-label", textContent: "Fragrance Advisor" }),
      el("span", { className: "turn-mode-tag", textContent: modeMeta.shortLabel }),
      isExp ? el("span", { className: "turn-experimental-tag", textContent: "Experimental" }) : null,
      el(
        "button",
        {
          type: "button",
          className: "turn-view-evidence-btn is-current",
          dataset: { evidenceTurnBtn: turnId },
          onClick: () => setActiveEvidenceTurn(turnId),
        },
        `Evidence (${retrievedCount})`
      ),
    ]);

    const bubbleChildren = [renderAnswerBody(data.answer, turnId)];

    // Expanded Query callout if glossary/synonym expansion fired
    if (
      data.expanded_query &&
      String(data.expanded_query).trim() &&
      String(data.expanded_query).trim() !== String(data.query ?? "").trim()
    ) {
      bubbleChildren.push(
        el("div", { className: "expanded-query-box" }, [
          el("strong", { textContent: "Expanded Retrieval Query: " }),
          String(data.expanded_query).trim(),
        ])
      );
    }

    // Latency & Generator Breakdown Strip
    const timings = data.timings_ms || {};
    const retMs =
      timings.retrieval_ms !== undefined ? `${Number(timings.retrieval_ms).toFixed(1)} ms` : "—";
    const genMs =
      timings.generation_ms !== undefined ? `${Number(timings.generation_ms).toFixed(1)} ms` : "—";
    const totalMs =
      timings.total_ms !== undefined ? `${Number(timings.total_ms).toFixed(1)} ms` : null;
    const usedLlm = Boolean(data.used_llm);

    bubbleChildren.push(
      el("div", { className: "latency-strip" }, [
        el("span", {
          className: usedLlm ? "latency-chip latency-chip-llm" : "latency-chip latency-chip-fallback",
          textContent: usedLlm
            ? "Generator: Qwen2.5-0.5B-Instruct"
            : "Generator: Grounded Extractive Synthesis",
        }),
        el("span", { className: "latency-chip", textContent: `Retrieval: ${retMs}` }),
        el("span", { className: "latency-chip", textContent: `Qwen Generation: ${genMs}` }),
        totalMs ? el("span", { className: "latency-chip", textContent: `Total: ${totalMs}` }) : null,
      ])
    );

    // Collapsible Grounded Prompt & Memory Inspector (Course AI Policy)
    const memoryHits = Array.isArray(data.memory_hits) ? data.memory_hits.filter(Boolean) : [];
    const promptPreview = String(
      data.prompt_preview ?? "(Grounded prompt preview not provided for this turn.)"
    );

    const memorySection = el("div", null, [
      el("div", {
        className: "inspector-subhead",
        textContent: `Mode E Customer Memory Hits (${memoryHits.length})`,
      }),
      memoryHits.length > 0
        ? el(
            "div",
            { className: "memory-hits-wrap" },
            memoryHits.map((hit) => el("span", { className: "memory-hit-pill", textContent: String(hit) }))
          )
        : el("div", {
            className: "memory-empty-note",
            textContent: state.useMemory
              ? "No prior customer preference memory triggered on this turn."
              : "Mode E Customer Memory was disabled for this turn.",
          }),
    ]);

    const promptSection = el("div", null, [
      el("div", {
        className: "inspector-subhead",
        textContent: "Exact Grounded Prompt Preview (Course AI Policy Verification)",
      }),
      el("pre", { className: "prompt-pre", textContent: promptPreview }),
    ]);

    bubbleChildren.push(
      el("details", { className: "prompt-inspector" }, [
        el("summary", {
          className: "prompt-inspector-summary",
          textContent: "Inspect Grounded Prompt & Memory (Course AI Policy)",
        }),
        el("div", { className: "prompt-inspector-content" }, [memorySection, promptSection]),
      ])
    );

    const turnEl = el(
      "div",
      {
        className: isExp
          ? "chat-turn turn-assistant is-experimental-turn"
          : "chat-turn turn-assistant",
      },
      [metaRow, el("div", { className: "turn-bubble" }, bubbleChildren)]
    );

    chatLog.appendChild(turnEl);
    scrollChatToBottom();
  }

  /* ========================================================================
   * 10. Right Column: Retrieved Fragrance Evidence Cards & Citation Spotlight
   * ======================================================================== */

  function renderEmptyEvidenceState() {
    const listEl = document.getElementById("evidence-list");
    const badgeEl = document.getElementById("evidence-meta-badge");
    const subEl = document.getElementById("evidence-subtitle");
    if (badgeEl) badgeEl.textContent = "Awaiting query";
    if (subEl) subEl.textContent = "Top-K retrieved dossier cards & olfactory pyramids";
    if (!listEl) return;

    clearElement(listEl);
    listEl.appendChild(
      el("div", { className: "evidence-empty-state", id: "evidence-empty-state" }, [
        el("div", { className: "specimen-emblem", "aria-hidden": "true", textContent: "No. 00" }),
        el("h4", { textContent: "No Active Evidence Dossier" }),
        el("p", null, [
          "Submit a natural-language fragrance query or select one of the five curated pedagogical demo chips above to inspect retrieved ",
          el("code", { textContent: "[PERF-XXXX]" }),
          " records, similarity scores, olfactory note pyramids, main accords, and community reviews.",
        ]),
      ])
    );
  }

  function setActiveEvidenceTurn(turnId) {
    const snap = state.turnSnapshots.get(turnId);
    if (!snap) return;
    state.activeEvidenceTurnId = turnId;

    // Highlight active turn button in chat log
    document.querySelectorAll("[data-evidence-turn-btn]").forEach((btn) => {
      btn.classList.toggle("is-current", btn.dataset.evidenceTurnBtn === turnId);
    });

    const listEl = document.getElementById("evidence-list");
    const badgeEl = document.getElementById("evidence-meta-badge");
    const subEl = document.getElementById("evidence-subtitle");
    if (!listEl) return;

    const modeMeta = MODE_META[snap.mode] || { shortLabel: snap.mode };
    const items = snap.retrieved || [];

    if (badgeEl) {
      badgeEl.textContent = `Turn #${snap.turnNumber} · ${items.length} ${
        items.length === 1 ? "Card" : "Cards"
      }`;
    }
    if (subEl) {
      subEl.textContent = `Retriever: ${modeMeta.shortLabel}`;
    }

    clearElement(listEl);

    if (items.length === 0) {
      listEl.appendChild(
        el("div", { className: "abstention-evidence-card" }, [
          el("div", { className: "specimen-emblem", textContent: "0 Matches" }),
          el("h4", { textContent: "Grounded Abstention / Zero Evidence Returned" }),
          el("p", {
            textContent:
              "No fragrance records cleared the retrieval relevance gate (or the query requested out-of-corpus store policy details). Per INSY 669/670 Course AI Policy, the Advisor abstains rather than fabricating ungrounded claims.",
          }),
        ])
      );
      return;
    }

    items.forEach((item, idx) => {
      listEl.appendChild(buildFragranceCard(item, { rank: idx + 1, isCatalogView: false }));
    });
  }

  function spotlightEvidenceCard(perfId, turnId) {
    const normalized = normalizePerfId(perfId);
    if (turnId && state.activeEvidenceTurnId !== turnId && state.turnSnapshots.has(turnId)) {
      setActiveEvidenceTurn(turnId);
    }

    const listEl = document.getElementById("evidence-list");
    if (!listEl) return;

    const target = listEl.querySelector(`[data-perf-id="${CSS.escape(normalized)}"]`);
    if (!target) return;

    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    target.classList.remove("is-highlighted");
    // Force reflow so repeat clicks re-trigger highlight cleanly
    void target.offsetWidth;
    target.classList.add("is-highlighted");
    window.setTimeout(() => {
      target.classList.remove("is-highlighted");
    }, 2200);
  }

  /**
   * Builds a rich apothecary Fragrance Card used in both Tab 1 Evidence Dossier
   * and Tab 3 Catalog Explorer (100% XSS-safe via `el` + `textContent`).
   */
  function buildFragranceCard(item, opts) {
    const options = opts || {};
    const isCatalog = Boolean(options.isCatalogView);
    const perfId = normalizePerfId(item.id);
    const brand = String(item.brand || "Independent House").trim();
    const name = String(item.name || "Untitled Fragrance").trim();
    const nameZh = String(item.name_zh || "").trim();

    // Score header (Evidence view) or ID + Action header (Catalog view)
    const topLeft = el("div", { className: "ev-rank-id" }, [
      !isCatalog && options.rank
        ? el("span", { className: "ev-rank-num", textContent: `#${options.rank}` })
        : null,
      el("span", { className: "ev-id-code", textContent: `[${perfId}]` }),
    ]);

    let topRight = null;
    if (!isCatalog && item.score !== undefined && item.score !== null) {
      const sc = formatScore(item.score, item.score_type);
      const fill = el("div", { className: "ev-score-fill" });
      fill.style.width = `${sc.pct.toFixed(0)}%`;
      topRight = el("div", { className: "ev-score-box" }, [
        el("span", { className: "ev-score-val", textContent: sc.display }),
        el("span", { className: "ev-score-type", textContent: `(${sc.label})` }),
        el("div", { className: "ev-score-meter", "aria-hidden": "true" }, [fill]),
      ]);
    } else if (item.family) {
      topRight = el("span", { className: "source-badge", textContent: String(item.family) });
    }

    // Sub-metadata line (family, gender, year, rating)
    const subMetaParts = [];
    if (!isCatalog && item.family) subMetaParts.push(String(item.family));
    if (item.gender) subMetaParts.push(String(item.gender));
    if (item.year) subMetaParts.push(String(item.year));
    if (item.rating !== undefined && item.rating !== null && String(item.rating) !== "") {
      const rNum = Number(item.rating);
      subMetaParts.push(Number.isFinite(rNum) && rNum > 0 ? `★ ${rNum.toFixed(2)}` : `★ ${item.rating}`);
    }

    // Region & Source tags
    const regionTags = toStringList(item.region_tags);
    const sources = toStringList(item.sources);
    const tagNodes = [];
    regionTags.forEach((rt) => {
      const info = formatRegionBadgeInfo(rt);
      tagNodes.push(el("span", { className: info.cls, textContent: info.label }));
    });
    sources.forEach((src) => {
      tagNodes.push(el("span", { className: "source-badge", textContent: src }));
    });

    // Notes Pyramid (Top / Heart / Base)
    const topNotes = toStringList(item.top_notes);
    const heartNotes = toStringList(item.middle_notes);
    const baseNotes = toStringList(item.base_notes);
    const hasNotes = topNotes.length > 0 || heartNotes.length > 0 || baseNotes.length > 0;

    const pyramidNode = hasNotes
      ? el("div", { className: "pyramid-box" }, [
          el("div", { className: "pyramid-row" }, [
            el("span", { className: "pyramid-tier-label", textContent: "Top" }),
            el("span", {
              className: "pyramid-notes",
              textContent: topNotes.length ? topNotes.join(" · ") : "—",
            }),
          ]),
          el("div", { className: "pyramid-row" }, [
            el("span", { className: "pyramid-tier-label", textContent: "Heart" }),
            el("span", {
              className: "pyramid-notes",
              textContent: heartNotes.length ? heartNotes.join(" · ") : "—",
            }),
          ]),
          el("div", { className: "pyramid-row" }, [
            el("span", { className: "pyramid-tier-label", textContent: "Base" }),
            el("span", {
              className: "pyramid-notes",
              textContent: baseNotes.length ? baseNotes.join(" · ") : "—",
            }),
          ]),
        ])
      : null;

    // Main Accords pills
    const accords = toStringList(item.accords);
    const accordsNode =
      accords.length > 0
        ? el(
            "div",
            { className: "accords-row" },
            accords.slice(0, 8).map((acc) => el("span", { className: "accord-pill", textContent: acc }))
          )
        : null;

    // Seasons & Performance strip
    const seasons = toStringList(item.seasons);
    const metricCells = [];
    if (seasons.length > 0) {
      metricCells.push(buildPerfMetric("Seasons", seasons.join(", ")));
    }
    if (item.longevity) {
      metricCells.push(buildPerfMetric("Longevity", String(item.longevity)));
    }
    if (item.sillage) {
      metricCells.push(buildPerfMetric("Sillage", String(item.sillage)));
    }
    if (item.price_info) {
      metricCells.push(buildPerfMetric("Price Tier", String(item.price_info)));
    }

    const metricsStrip =
      metricCells.length > 0 ? el("div", { className: "perf-metrics-strip" }, metricCells) : null;

    // Descriptions (EN + ZH)
    const descEn = String(item.description || "").trim();
    const descZh = String(item.description_zh || "").trim();

    // Expandable Community Reviews
    const reviews = normalizeReviews(item.reviews);
    const reviewsAccordion =
      reviews.length > 0
        ? el("details", { className: "reviews-accordion" }, [
            el("summary", {
              className: "reviews-summary",
              textContent: `Community & Editorial Reviews (${reviews.length})`,
            }),
            el(
              "ul",
              { className: "reviews-list" },
              reviews.map((revText) => el("li", { className: "review-item", textContent: revText }))
            ),
          ])
        : null;

    // Optional Catalog Footer ("Find Similar in Advisor")
    const catalogFooter = isCatalog
      ? el("div", { className: "cat-card-footer" }, [
          el("span", {
            className: "pq-gold-id",
            textContent: subMetaParts.join(" · ") || "Indexed Dossier",
          }),
          el(
            "button",
            {
              type: "button",
              className: "btn-ask-similar",
              onClick: () => {
                const prompt = `Similar to ${brand} ${name}, with comparable accords or seasonal profile`;
                jumpToAdvisorWithQuery(prompt, true);
              },
            },
            "Ask Advisor Similar →"
          ),
        ])
      : null;

    return el(
      "article",
      {
        className: isCatalog ? "catalog-card" : "evidence-card",
        id: isCatalog ? undefined : `evidence-card-${perfId}`,
        dataset: { perfId },
      },
      [
        el("div", { className: "ev-top-bar" }, [topLeft, topRight]),
        el("div", { className: "ev-header" }, [
          el("div", { className: "ev-brand", textContent: brand }),
          el("div", { className: "ev-name-row" }, [
            el("h4", { className: "ev-name", textContent: name }),
            nameZh ? el("span", { className: "ev-name-zh", textContent: nameZh }) : null,
          ]),
          !isCatalog && subMetaParts.length > 0
            ? el("div", { className: "ev-submeta", textContent: subMetaParts.join(" · ") })
            : null,
        ]),
        tagNodes.length > 0 ? el("div", { className: "ev-tags-row" }, tagNodes) : null,
        pyramidNode,
        accordsNode,
        metricsStrip,
        descEn ? el("p", { className: "ev-description", textContent: descEn }) : null,
        descZh ? el("p", { className: "ev-description-zh", textContent: descZh }) : null,
        reviewsAccordion,
        catalogFooter,
      ]
    );
  }

  function buildPerfMetric(label, value) {
    return el("div", { className: "perf-metric-item" }, [
      el("span", { className: "perf-metric-key", textContent: label }),
      el("span", { className: "perf-metric-val", textContent: value }),
    ]);
  }

  /* ========================================================================
   * 11. Tab 2: Retrieval Experiment Benchmark (GET /api/eval?k=5)
   * ======================================================================== */

  async function runLiveBenchmark() {
    if (state.isRunningEval) return;
    const kSelect = document.getElementById("eval-k-select");
    const k = Number(kSelect?.value || 5);
    state.evalK = k;
    state.isRunningEval = true;

    const runBtn = document.getElementById("btn-run-eval");
    const statusBox = document.getElementById("eval-status-box");
    const emptyState = document.getElementById("eval-empty-state");

    if (runBtn) {
      runBtn.disabled = true;
      runBtn.textContent = `Running Recall@${k}…`;
    }
    if (statusBox) {
      statusBox.hidden = false;
      statusBox.textContent = `Evaluating Keyword (TF-IDF), Semantic (FAISS), and Hybrid (RRF) on data/eval_queries.json at k = ${k}…`;
    }

    try {
      const resp = await fetch(`/api/eval?k=${encodeURIComponent(k)}`, {
        headers: { Accept: "application/json" },
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const rawData = await resp.json();

      const normalized = normalizeEvalPayload(rawData, k);
      state.evalData = normalized;

      if (emptyState) emptyState.hidden = true;
      if (statusBox) statusBox.hidden = true;

      renderEvalResults(normalized);
    } catch (err) {
      if (statusBox) {
        statusBox.hidden = false;
        statusBox.textContent = `Benchmark request failed: ${
          err?.message || "Unable to reach /api/eval"
        }`;
      }
    } finally {
      state.isRunningEval = false;
      if (runBtn) {
        runBtn.disabled = false;
        runBtn.textContent = "Run Live Benchmark";
      }
    }
  }

  /**
   * Normalizes `/api/eval` payload across any minor backend schema variations
   * into a uniform `{ k, summaryRows, perQueryRows }` structure.
   */
  function normalizeEvalPayload(raw, k) {
    const modeOrder = ["tfidf", "faiss", "hybrid_rrf"];
    const rawSummary = raw?.summary || raw?.modes || {};

    // Extract raw metric values first to check 0..1 vs 0..100 scale
    const extracted = modeOrder.map((modeKey) => {
      let entry = null;
      if (Array.isArray(rawSummary)) {
        entry = rawSummary.find((m) => m?.mode === modeKey) || {};
      } else {
        entry = rawSummary[modeKey] || {};
      }

      const rawRecall = Number(
        entry.recall_at_k ?? entry[`recall_at_${k}`] ?? entry.recall_at_5 ?? entry.recall ?? 0
      );
      const rawAbstain = Number(
        entry.abstention_accuracy ?? entry.abstain_accuracy ?? entry.abstention_rate ?? 0
      );
      const latency = Number(
        entry.avg_latency_ms ?? entry.mean_latency_ms ?? entry.latency_ms ?? 0
      );
      const isExp =
        entry.is_experimental !== undefined
          ? Boolean(entry.is_experimental)
          : MODE_META[modeKey].isExperimental;

      return { modeKey, rawRecall, rawAbstain, latency, isExp };
    });

    const recallLooksFractional = extracted.every((e) => e.rawRecall <= 1.0001);
    const abstainLooksFractional = extracted.every((e) => e.rawAbstain <= 1.0001);

    const summaryRows = extracted.map((e) => ({
      modeKey: e.modeKey,
      meta: MODE_META[e.modeKey],
      isExperimental: e.isExp,
      recallPct: recallLooksFractional ? e.rawRecall * 100 : e.rawRecall,
      abstainPct: abstainLooksFractional ? e.rawAbstain * 100 : e.rawAbstain,
      latencyMs: e.latency,
    }));

    // Normalize per_query
    const rawPerQuery = raw?.per_query ?? raw?.queries ?? raw?.details ?? [];
    let perQueryRows = [];

    if (Array.isArray(rawPerQuery)) {
      perQueryRows = rawPerQuery.map((row, idx) => normalizeSingleQueryRow(row, idx, k));
    } else if (rawPerQuery && typeof rawPerQuery === "object") {
      // Handle object keyed by mode: { tfidf: [...], faiss: [...], hybrid_rrf: [...] }
      const baseArr = rawPerQuery.faiss || rawPerQuery.tfidf || rawPerQuery.hybrid_rrf || [];
      perQueryRows = baseArr.map((baseItem, idx) => {
        const merged = {
          id: baseItem?.id ?? `Q${idx + 1}`,
          query: baseItem?.query ?? "",
          category: baseItem?.category ?? baseItem?.type ?? "",
          expected_ids:
            baseItem?.expected_ids ?? baseItem?.relevant_ids ?? baseItem?.gold_ids ?? [],
          should_abstain:
            baseItem?.should_abstain ?? baseItem?.is_abstention ?? baseItem?.expected_abstain,
          modes: {
            tfidf: (rawPerQuery.tfidf || [])[idx] || {},
            faiss: (rawPerQuery.faiss || [])[idx] || {},
            hybrid_rrf: (rawPerQuery.hybrid_rrf || [])[idx] || {},
          },
        };
        return normalizeSingleQueryRow(merged, idx, k);
      });
    }

    return { k: Number(raw?.k || k), summaryRows, perQueryRows };
  }

  function normalizeSingleQueryRow(row, idx, k) {
    const id = String(row?.id ?? `Q${idx + 1}`);
    const query = String(row?.query ?? "");
    const category = String(row?.category ?? row?.type ?? row?.tag ?? "general");
    const goldIds = toStringList(
      row?.expected_ids ?? row?.relevant_ids ?? row?.gold_ids ?? row?.target_ids
    );
    const isAbstention = Boolean(
      row?.should_abstain ??
        row?.is_abstention ??
        row?.expected_abstain ??
        row?.abstain ??
        category.toLowerCase().includes("abstain") ??
        false
    );

    const modesContainer = row?.modes || row?.results || row?.per_mode || row || {};
    const modeOutcomes = {};

    ["tfidf", "faiss", "hybrid_rrf"].forEach((mKey) => {
      const cell = modesContainer[mKey] || {};
      modeOutcomes[mKey] = interpretModeCell(cell, isAbstention, goldIds, k);
    });

    const passFlags = ["tfidf", "faiss", "hybrid_rrf"].map((m) => modeOutcomes[m].passed);
    const hasDisagreement = new Set(passFlags).size > 1;

    return {
      index: idx + 1,
      id,
      query,
      category,
      goldIds,
      isAbstention,
      modeOutcomes,
      hasDisagreement,
    };
  }

  function interpretModeCell(cell, isAbstention, goldIds, k) {
    if (cell === null || cell === undefined || typeof cell !== "object") {
      const boolVal = Boolean(cell);
      return {
        passed: boolVal,
        partial: false,
        badgeLabel: boolVal ? (isAbstention ? "✓ ABSTAINED" : "✓ HIT") : "✕ MISS",
        subDetail: "",
      };
    }

    const retrievedIds = toStringList(
      cell.retrieved_ids ?? cell.top_ids ?? cell.predicted_ids ?? cell.ids
    );

    if (isAbstention) {
      const passed = Boolean(
        cell.abstain_correct ??
          cell.abstained ??
          cell.passed ??
          cell.pass ??
          cell.correct ??
          cell.hit ??
          retrievedIds.length === 0
      );
      return {
        passed,
        partial: false,
        badgeLabel: passed ? "✓ ABSTAINED" : "✕ FALSE POS",
        subDetail:
          cell.top_score !== undefined
            ? `max=${Number(cell.top_score).toFixed(3)}`
            : retrievedIds.slice(0, 2).join(", "),
      };
    }

    // Standard retrieval query
    let recallVal =
      cell.recall_at_k ?? cell[`recall_at_${k}`] ?? cell.recall ?? cell.score_recall ?? null;
    if (recallVal !== null && recallVal !== undefined) {
      recallVal = Number(recallVal);
      if (recallVal > 1.0001) recallVal = recallVal / 100;
    }

    let hitBool =
      cell.hit ??
      cell.passed ??
      cell.pass ??
      cell.correct ??
      (typeof cell.hits === "number" ? cell.hits > 0 : null) ??
      (Array.isArray(cell.hits) ? cell.hits.length > 0 : null);

    if (hitBool === null || hitBool === undefined) {
      if (recallVal !== null) {
        hitBool = recallVal > 0;
      } else if (goldIds.length > 0 && retrievedIds.length > 0) {
        const goldSet = new Set(goldIds.map((g) => normalizePerfId(g)));
        hitBool = retrievedIds.some((r) => goldSet.has(normalizePerfId(r)));
      } else {
        hitBool = false;
      }
    }

    const partial = Boolean(hitBool && recallVal !== null && recallVal > 0 && recallVal < 0.999);
    let subDetail = "";
    if (recallVal !== null && Number.isFinite(recallVal)) {
      subDetail = `R@${k}: ${(recallVal * 100).toFixed(0)}%`;
      if (retrievedIds.length > 0) {
        subDetail += ` · ${retrievedIds[0]}`;
      }
    } else if (retrievedIds.length > 0) {
      subDetail = retrievedIds.slice(0, 2).join(", ");
    }

    return {
      passed: Boolean(hitBool),
      partial,
      badgeLabel: hitBool ? (partial ? "◐ PARTIAL HIT" : "✓ HIT") : "✕ MISS",
      subDetail,
    };
  }

  function renderEvalResults(normalized) {
    const wrap = document.getElementById("eval-results-container");
    const thRecall = document.getElementById("th-recall-k");
    const countPill = document.getElementById("eval-query-count-pill");
    const summaryTbody = document.getElementById("eval-summary-tbody");
    const barsGrid = document.getElementById("eval-bars-grid");

    if (!wrap || !summaryTbody || !barsGrid) return;
    wrap.hidden = false;

    const k = normalized.k;
    if (thRecall) thRecall.textContent = `Recall@${k}`;
    if (countPill) {
      countPill.textContent = `k = ${k} · ${normalized.perQueryRows.length} Benchmark Queries`;
    }

    const rows = normalized.summaryRows;
    const maxRecall = Math.max(...rows.map((r) => r.recallPct), 0);
    const maxAbstain = Math.max(...rows.map((r) => r.abstainPct), 0);
    const positiveLatencies = rows.map((r) => r.latencyMs).filter((v) => v > 0);
    const minLatency = positiveLatencies.length ? Math.min(...positiveLatencies) : 0;
    const maxLatency = Math.max(...rows.map((r) => r.latencyMs), 1);

    // 1. Render Summary Table
    clearElement(summaryTbody);
    rows.forEach((r) => {
      const isRecallWin = maxRecall > 0 && Math.abs(r.recallPct - maxRecall) < 0.05;
      const isAbstainWin = maxAbstain > 0 && Math.abs(r.abstainPct - maxAbstain) < 0.05;
      const isLatWin = minLatency > 0 && Math.abs(r.latencyMs - minLatency) < 0.05;

      summaryTbody.appendChild(
        el("tr", null, [
          el("td", null, [el("strong", { textContent: r.meta.fullLabel })]),
          el("td", null, [
            el("span", {
              className: r.isExperimental ? "arch-badge badge-experimental" : "arch-badge badge-standard",
              textContent: r.isExperimental ? "EXPERIMENTAL" : "COURSE STANDARD",
            }),
          ]),
          el("td", {
            className: isRecallWin ? "metric-num cell-winner" : "metric-num",
            textContent: `${r.recallPct.toFixed(1)}%`,
          }),
          el("td", {
            className: isAbstainWin ? "metric-num cell-winner" : "metric-num",
            textContent: `${r.abstainPct.toFixed(1)}%`,
          }),
          el("td", {
            className: isLatWin ? "metric-num cell-winner" : "metric-num",
            textContent: `${r.latencyMs.toFixed(2)} ms`,
          }),
        ])
      );
    });

    // 2. Render Horizontal CSS Score Bars
    clearElement(barsGrid);
    barsGrid.appendChild(
      buildBarGroup(
        `Recall@${k} (Retrieval Coverage %)`,
        rows.map((r) => ({
          label: r.meta.shortLabel,
          pct: Math.min(100, Math.max(2, r.recallPct)),
          valueText: `${r.recallPct.toFixed(1)}%`,
          barClass: r.meta.barClass,
        }))
      )
    );

    barsGrid.appendChild(
      buildBarGroup(
        "Out-of-Scope Abstention Accuracy (%)",
        rows.map((r) => ({
          label: r.meta.shortLabel,
          pct: Math.min(100, Math.max(2, r.abstainPct)),
          valueText: `${r.abstainPct.toFixed(1)}%`,
          barClass: r.meta.barClass,
        }))
      )
    );

    barsGrid.appendChild(
      buildBarGroup(
        "Average Retrieval Latency (ms · Shorter is Faster)",
        rows.map((r) => ({
          label: r.meta.shortLabel,
          pct: Math.min(100, Math.max(4, (r.latencyMs / maxLatency) * 100)),
          valueText: `${r.latencyMs.toFixed(1)} ms`,
          barClass: r.meta.barClass,
        }))
      )
    );

    // 3. Render Per-Query Breakdown
    renderPerQueryTable();
  }

  function buildBarGroup(title, items) {
    return el("div", { className: "bar-metric-group" }, [
      el("div", { className: "bar-group-title", textContent: title }),
      ...items.map((item) => {
        const fill = el("div", { className: `bar-fill ${item.barClass}` });
        fill.style.width = `${item.pct.toFixed(1)}%`;
        return el("div", { className: "bar-row" }, [
          el("span", { className: "bar-row-label", textContent: item.label }),
          el("div", { className: "bar-track" }, [fill]),
          el("span", { className: "bar-value", textContent: item.valueText }),
        ]);
      }),
    ]);
  }

  function renderPerQueryTable() {
    const tbody = document.getElementById("eval-per-query-tbody");
    if (!tbody || !state.evalData) return;

    clearElement(tbody);
    const filter = state.evalFilter;
    const rows = state.evalData.perQueryRows.filter((row) => {
      if (filter === "retrieval") return !row.isAbstention;
      if (filter === "abstention") return row.isAbstention;
      if (filter === "diff") return row.hasDisagreement;
      return true;
    });

    if (rows.length === 0) {
      tbody.appendChild(
        el("tr", null, [
          el("td", {
            colspan: "6",
            textContent: "No benchmark queries match the selected filter.",
          }),
        ])
      );
      return;
    }

    rows.forEach((row) => {
      const goldText = row.isAbstention
        ? "Expected: Grounded Abstention"
        : row.goldIds.length > 0
        ? `Gold: ${row.goldIds.slice(0, 4).join(", ")}${row.goldIds.length > 4 ? "…" : ""}`
        : "In-Corpus Retrieval";

      tbody.appendChild(
        el("tr", null, [
          el("td", { className: "metric-num", textContent: row.id }),
          el("td", null, [
            el("div", { className: "pq-query-text", textContent: row.query }),
            el("div", { className: "pq-meta-row" }, [
              el("span", { className: "pq-cat-badge", textContent: row.category }),
              el("span", { className: "pq-gold-id", textContent: goldText }),
            ]),
          ]),
          renderVerdictCell(row.modeOutcomes.tfidf),
          renderVerdictCell(row.modeOutcomes.faiss),
          renderVerdictCell(row.modeOutcomes.hybrid_rrf),
          el("td", null, [
            el(
              "button",
              {
                type: "button",
                className: "btn-try-query",
                onClick: () => jumpToAdvisorWithQuery(row.query, true),
              },
              "Test in Advisor →"
            ),
          ]),
        ])
      );
    });
  }

  function renderVerdictCell(outcome) {
    let cls = "verdict-pill verdict-fail";
    if (outcome.passed && outcome.partial) {
      cls = "verdict-pill verdict-partial";
    } else if (outcome.passed) {
      cls = "verdict-pill verdict-pass";
    }

    return el("td", null, [
      el("span", { className: cls, textContent: outcome.badgeLabel }),
      outcome.subDetail
        ? el("div", { className: "pq-subdetail", textContent: outcome.subDetail })
        : null,
    ]);
  }

  /* ========================================================================
   * 12. Tab 3: Multi-Source Catalog Explorer (GET /api/catalog)
   * ======================================================================== */

  async function fetchCatalog(opts) {
    const options = opts || {};
    if (options.resetLimit) {
      state.catalogLimit = 24;
    }

    const countLabel = document.getElementById("catalog-count-label");
    const grid = document.getElementById("catalog-grid");
    const moreWrap = document.getElementById("catalog-load-more-wrap");

    if (countLabel) {
      countLabel.textContent = "Querying multi-source fragrance catalog…";
    }

    const params = new URLSearchParams({
      region: state.catalogRegion,
      q: state.catalogQuery,
      limit: String(state.catalogLimit),
    });

    try {
      const resp = await fetch(`/api/catalog?${params.toString()}`, {
        headers: { Accept: "application/json" },
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();

      state.catalogLoadedOnce = true;
      const items = Array.isArray(data.items)
        ? data.items
        : Array.isArray(data.results)
        ? data.results
        : [];
      const total = Number(data.total ?? items.length);
      state.catalogTotal = total;

      if (countLabel) {
        const regionName = REGION_LABELS[state.catalogRegion] || state.catalogRegion;
        countLabel.textContent = state.catalogQuery
          ? `Showing ${items.length} of ${total} fragrances matching “${state.catalogQuery}” in ${regionName}`
          : `Showing ${items.length} of ${total} fragrances in ${regionName}`;
      }

      if (grid) {
        clearElement(grid);
        if (items.length === 0) {
          grid.appendChild(
            el("div", { className: "evidence-empty-state" }, [
              el("h4", { textContent: "No Matching Fragrances Found" }),
              el("p", {
                textContent:
                  "Try clearing your search filter or switching regional corpus tabs above.",
              }),
            ])
          );
        } else {
          items.forEach((item) => {
            grid.appendChild(buildFragranceCard(item, { isCatalogView: true }));
          });
        }
      }

      if (moreWrap) {
        moreWrap.hidden = items.length >= total || items.length === 0;
      }
    } catch (err) {
      if (countLabel) {
        countLabel.textContent = `Unable to load catalog: ${err?.message || "Connection error"}`;
      }
    }
  }

  function jumpToAdvisorWithQuery(queryStr, autoSubmit) {
    switchTab("advisor");
    const input = document.getElementById("query-input");
    if (input) {
      input.value = queryStr;
      input.focus();
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (autoSubmit) {
      submitAdvisorQuery(queryStr);
    }
  }

  /* ========================================================================
   * 13. Event Wiring & Initialization
   * ======================================================================== */

  function bindEvents() {
    // Primary Navigation Tabs
    document.querySelectorAll(".tab-btn[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        switchTab(btn.dataset.tab);
      });
    });

    // Header Regional Source Pills -> jump to Catalog Explorer filtered by region
    document.querySelectorAll(".source-region-pill[data-jump-region]").forEach((pill) => {
      pill.addEventListener("click", () => {
        const targetRegion = pill.dataset.jumpRegion || "all";
        state.catalogRegion = targetRegion;
        document.querySelectorAll(".catalog-region-btn[data-cat-region]").forEach((b) => {
          b.classList.toggle("is-active", b.dataset.catRegion === targetRegion);
        });
        switchTab("catalog");
        fetchCatalog({ resetLimit: true });
      });
    });

    // Retriever Architecture Radio Selector
    document.querySelectorAll('input[name="retriever-mode"]').forEach((radio) => {
      radio.addEventListener("change", (e) => {
        if (e.target.checked) {
          handleModeChange(e.target.value);
        }
      });
    });

    // Dismiss Pedagogical State Reset Banner
    const dismissResetBtn = document.getElementById("btn-dismiss-reset");
    if (dismissResetBtn) {
      dismissResetBtn.addEventListener("click", () => {
        const banner = document.getElementById("state-reset-banner");
        if (banner) banner.hidden = true;
      });
    }

    // Advisor Controls
    const regionSelect = document.getElementById("control-region");
    if (regionSelect) {
      regionSelect.addEventListener("change", () => {
        state.regionFilter = regionSelect.value;
        updateExperimentalBanner();
      });
    }

    const topkSelect = document.getElementById("control-topk");
    if (topkSelect) {
      topkSelect.addEventListener("change", () => {
        state.topK = Number(topkSelect.value) || 4;
      });
    }

    const useLlmToggle = document.getElementById("control-use-llm");
    if (useLlmToggle) {
      useLlmToggle.addEventListener("change", () => {
        state.useLlm = useLlmToggle.checked;
      });
    }

    const useMemToggle = document.getElementById("control-use-memory");
    if (useMemToggle) {
      useMemToggle.addEventListener("change", () => {
        state.useMemory = useMemToggle.checked;
        updateMemoryIndicator([]);
      });
    }

    const clearChatBtn = document.getElementById("btn-clear-chat");
    if (clearChatBtn) {
      clearChatBtn.addEventListener("click", () => {
        resetConversationWorkspace({ silent: false });
      });
    }

    // 5 Clickable Demo Query Chips
    document.querySelectorAll(".demo-chip[data-query]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const q = chip.dataset.query || "";
        const input = document.getElementById("query-input");
        if (input) input.value = q;
        submitAdvisorQuery(q);
      });
    });

    // Chat Composer Form & Enter-to-Submit
    const chatForm = document.getElementById("chat-form");
    const queryInput = document.getElementById("query-input");

    if (chatForm && queryInput) {
      chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const q = queryInput.value.trim();
        if (!q) return;
        queryInput.value = "";
        submitAdvisorQuery(q);
      });

      queryInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
          e.preventDefault();
          const q = queryInput.value.trim();
          if (!q || state.isSubmitting) return;
          queryInput.value = "";
          submitAdvisorQuery(q);
        }
      });
    }

    // Tab 2: Benchmark Controls & Filter Pills
    const runEvalBtn = document.getElementById("btn-run-eval");
    if (runEvalBtn) {
      runEvalBtn.addEventListener("click", runLiveBenchmark);
    }

    document.querySelectorAll(".mini-filter-pill[data-eval-filter]").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.evalFilter = pill.dataset.evalFilter || "all";
        document.querySelectorAll(".mini-filter-pill[data-eval-filter]").forEach((p) => {
          p.classList.toggle("is-active", p === pill);
        });
        renderPerQueryTable();
      });
    });

    // Tab 3: Catalog Region Tabs, Debounced Search & Load More
    document.querySelectorAll(".catalog-region-btn[data-cat-region]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.catalogRegion = btn.dataset.catRegion || "all";
        document.querySelectorAll(".catalog-region-btn[data-cat-region]").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
        fetchCatalog({ resetLimit: true });
      });
    });

    const catSearch = document.getElementById("catalog-search-input");
    const catClear = document.getElementById("catalog-search-clear");

    if (catSearch) {
      catSearch.addEventListener("input", () => {
        const val = catSearch.value.trim();
        if (catClear) catClear.hidden = val.length === 0;
        if (state.catalogDebounceTimer) {
          window.clearTimeout(state.catalogDebounceTimer);
        }
        state.catalogDebounceTimer = window.setTimeout(() => {
          state.catalogQuery = val;
          fetchCatalog({ resetLimit: true });
        }, 260);
      });
    }

    if (catClear && catSearch) {
      catClear.addEventListener("click", () => {
        catSearch.value = "";
        catClear.hidden = true;
        state.catalogQuery = "";
        fetchCatalog({ resetLimit: true });
        catSearch.focus();
      });
    }

    const loadMoreBtn = document.getElementById("btn-catalog-more");
    if (loadMoreBtn) {
      loadMoreBtn.addEventListener("click", () => {
        state.catalogLimit += 24;
        fetchCatalog({ resetLimit: false });
      });
    }
  }

  // Expose escapeHtml helper on window namespace for auditability
  window.PerfumeStudioUtils = { escapeHtml };

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    updateExperimentalBanner();
    fetchHealth();
  });
})();
