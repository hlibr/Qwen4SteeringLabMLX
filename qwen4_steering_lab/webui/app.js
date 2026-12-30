(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const POLL_INTERVAL_MS = 2000;
  const STEERING_SAVE_DELAY_MS = 450;
  const LIVE_PATCH_DELAY_MS = 280;
  const RESTART_TIMEOUT_MS = 240000;

  const state = {
    initialized: false,
    loadingAll: false,
    offline: false,
    status: null,
    settings: null,
    active: null,
    restartRequired: [],
    maxTokensLimit: null,
    models: [],
    modelRoots: [],
    vectors: [],
    steering: {
      terms: [],
      scope: "all",
      decodeTokens: 32,
    },
    nextTermId: 1,
    liveTargetId: "",
    liveTargetSeenActive: false,
    liveTargetSig: "",
    liveAutoApply: true,
    livePatchTimer: null,
    livePatchInFlight: false,
    livePatchQueued: false,
    steeringSaveTimer: null,
    steeringSaving: false,
    steeringSaveAgain: false,
    playgroundMode: "chat",
    playground: {
      running: false,
      controller: null,
      requestId: null,
      follow: true,
      reasonEl: null,
      replyEl: null,
      stopSuffix: false,
    },
    createVectorBusy: false,
    statusInFlight: false,
    restarting: false,
    modalVectorName: null,
    modalPreviousFocus: null,
    pollTimer: null,
  };

  // ---------------------------------------------------------------------
  // Small helpers
  // ---------------------------------------------------------------------

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => {
      switch (ch) {
        case "&":
          return "&amp;";
        case "<":
          return "&lt;";
        case ">":
          return "&gt;";
        case '"':
          return "&quot;";
        case "'":
          return "&#39;";
        default:
          return ch;
      }
    });
  }

  function setText(id, value) {
    const el = $(id);
    if (el) el.textContent = value;
  }

  function fmtNumber(value, digits = 2) {
    const num = Number(value);
    if (!Number.isFinite(num)) return String(value);
    return String(Number(num.toFixed(digits)));
  }

  function fmtStat(value, digits = 4) {
    if (value === null || value === undefined) return "—";
    const num = Number(value);
    if (!Number.isFinite(num)) return String(value);
    if (num !== 0 && (Math.abs(num) < 0.001 || Math.abs(num) >= 100000)) {
      return num.toExponential(2);
    }
    return String(Number(num.toFixed(digits)));
  }

  function fmtDuration(seconds) {
    const total = Math.max(0, Number(seconds) || 0);
    if (total < 60) return `${total.toFixed(total < 10 ? 1 : 0)}s`;
    if (total < 3600) {
      const minutes = Math.floor(total / 60);
      const secs = Math.floor(total % 60);
      return `${minutes}m ${secs}s`;
    }
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    return `${hours}h ${minutes}m`;
  }

  function fmtMemory(mb) {
    const value = Number(mb);
    if (!Number.isFinite(value)) return "—";
    if (value >= 1024) return `${(value / 1024).toFixed(1)} GB`;
    return `${Math.round(value)} MB`;
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function pathBase(path) {
    const parts = String(path || "").split("/").filter(Boolean);
    return parts.length ? parts[parts.length - 1] : String(path || "");
  }

  function parseSentenceLines(text) {
    return String(text || "")
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
  }

  function parseLayersText(text) {
    const trimmed = String(text || "").trim();
    if (!trimmed) return { ok: true, layers: null };
    const parts = trimmed.split(",");
    const layers = [];
    const seen = new Set();
    for (const part of parts) {
      const piece = part.trim();
      if (!/^\d+$/.test(piece)) {
        return {
          ok: false,
          error: "Layers must be comma-separated non-negative integers.",
        };
      }
      const value = Number(piece);
      if (!Number.isSafeInteger(value) || value < 0 || value > 4095) {
        return {
          ok: false,
          error: "Layers must be between 0 and 4095.",
        };
      }
      if (seen.has(value)) {
        return { ok: false, error: `Duplicate layer ${value}.` };
      }
      seen.add(value);
      layers.push(value);
    }
    if (!layers.length) {
      return { ok: false, error: "Enter layer indices or leave blank for all layers." };
    }
    return { ok: true, layers };
  }

  function formatLayers(layers) {
    return Array.isArray(layers) ? layers.join(", ") : "";
  }

  function parseScale(raw) {
    const trimmed = String(raw ?? "").trim();
    if (!trimmed) return { ok: false, error: "Scale is required." };
    const value = Number(trimmed);
    if (!Number.isFinite(value)) {
      return { ok: false, error: "Scale must be a finite number." };
    }
    if (Math.abs(value) > 100) {
      return { ok: false, error: "Scale must satisfy -100 <= scale <= 100." };
    }
    return { ok: true, value };
  }

  function setSaveStatus(elOrId, text, className = "") {
    const el = typeof elOrId === "string" ? $(elOrId) : elOrId;
    if (!el) return;
    el.textContent = text;
    el.className = "save-status";
    if (className) el.classList.add(className);
  }

  function toast(message, type = "info", duration = null) {
    const container = $("toast-container");
    if (!container) return;
    const node = document.createElement("div");
    node.className = "toast";
    if (type === "success") node.classList.add("is-success");
    else if (type === "error") node.classList.add("is-error");
    else if (type === "warn") node.classList.add("is-warn");
    node.textContent = String(message);
    const remove = () => {
      if (node.parentNode) node.parentNode.removeChild(node);
    };
    node.addEventListener("click", remove);
    container.appendChild(node);
    const timeout =
      duration === null ? (type === "error" ? 7500 : 4300) : duration;
    if (timeout > 0) setTimeout(remove, timeout);
  }

  // ---------------------------------------------------------------------
  // HTTP helpers
  // ---------------------------------------------------------------------

  async function api(path, options = {}) {
    const fetchOptions = {
      method: options.method || "GET",
      headers: { ...(options.headers || {}) },
      cache: "no-store",
    };
    if (options.body !== undefined) {
      fetchOptions.headers["Content-Type"] = "application/json";
      fetchOptions.body = JSON.stringify(options.body);
    }
    if (options.signal) fetchOptions.signal = options.signal;

    let response;
    try {
      response = await fetch(path, fetchOptions);
    } catch (err) {
      const error = new Error(
        err && err.message ? err.message : "network request failed"
      );
      error.network = true;
      throw error;
    }

    let text = "";
    try {
      text = await response.text();
    } catch (err) {
      text = "";
    }
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (err) {
        data = text;
      }
    }
    if (!response.ok) {
      let message = `HTTP ${response.status}`;
      if (data && data.error && data.error.message) {
        message = data.error.message;
      } else if (typeof data === "string" && data.trim()) {
        message = data.trim();
      }
      const error = new Error(message);
      error.status = response.status;
      error.data = data;
      throw error;
    }
    return data;
  }

  async function responseErrorMessage(response) {
    let text = "";
    try {
      text = await response.text();
    } catch (err) {
      text = "";
    }
    if (text) {
      try {
        const parsed = JSON.parse(text);
        if (parsed && parsed.error && parsed.error.message) {
          return parsed.error.message;
        }
      } catch (err) {
        // fall through to raw text
      }
      return text.trim() || `HTTP ${response.status}`;
    }
    return `HTTP ${response.status}`;
  }

  // ---------------------------------------------------------------------
  // Offline / restart indicators
  // ---------------------------------------------------------------------

  function setOffline(offline, message = "") {
    state.offline = offline;
    const banner = $("offline-banner");
    if (offline) {
      banner.hidden = false;
      $("offline-banner-text").textContent = `Cannot reach server: ${message}. Retrying…`;
      const pill = $("conn-pill");
      pill.className = "pill pill-error";
      pill.textContent = "Offline";
      const statusPill = $("status-pill");
      if (statusPill) {
        statusPill.className = "pill pill-error";
        statusPill.textContent = "Offline";
      }
    } else {
      banner.hidden = true;
    }
  }

  function renderRestartIndicators() {
    const fields = Array.isArray(state.restartRequired)
      ? state.restartRequired
      : [];
    const note = $("restart-note");
    const topButton = $("top-restart-button");
    if (fields.length) {
      note.hidden = false;
      note.textContent =
        `Restart required to apply: ${fields.join(", ")}. ` +
        "The running process keeps serving the previous endpoint/model until it is restarted.";
      topButton.hidden = false;
      topButton.textContent = "Apply & restart";
    } else {
      note.hidden = true;
      note.textContent = "";
      topButton.hidden = true;
    }
  }

  // ---------------------------------------------------------------------
  // Steering model helpers
  // ---------------------------------------------------------------------

  function makeTerm(vector, scale = 1.0, layers = null) {
    const numericScale = Number(scale);
    return {
      _id: state.nextTermId++,
      vector: String(vector),
      scale: Number.isFinite(numericScale) ? numericScale : 1.0,
      layers: Array.isArray(layers) ? layers.map((x) => Number(x)) : null,
    };
  }

  function findTermById(id) {
    return state.steering.terms.find((term) => String(term._id) === String(id));
  }

  function vectorByName(name) {
    return state.vectors.find((item) => item.name === name) || null;
  }

  function vectorCompatible(manifest) {
    if (!manifest) return false;
    const model = state.status && state.status.model;
    if (!model) return true;
    const manifestModel = manifest.model || {};
    if (
      manifestModel.config_sha256 &&
      model.config_sha256 &&
      manifestModel.config_sha256 !== model.config_sha256
    ) {
      return false;
    }
    if (
      Number.isInteger(manifest.num_layers) &&
      Number.isInteger(model.num_layers) &&
      manifest.num_layers !== model.num_layers
    ) {
      return false;
    }
    if (
      Number.isInteger(manifest.hidden_size) &&
      Number.isInteger(model.hidden_size) &&
      manifest.hidden_size !== model.hidden_size
    ) {
      return false;
    }
    return true;
  }

  function steeringPayload() {
    return {
      steering: state.steering.terms.map((term) => {
        const item = { vector: term.vector, scale: Number(term.scale) };
        if (Array.isArray(term.layers)) item.layers = term.layers.slice();
        return item;
      }),
      steering_scope: state.steering.scope,
      steering_decode_tokens: state.steering.decodeTokens,
    };
  }

  function steeringSettingsPayload() {
    return {
      terms: state.steering.terms.map((term) => ({
        vector: term.vector,
        scale: Number(term.scale),
        layers: Array.isArray(term.layers) ? term.layers.slice() : null,
      })),
      scope: state.steering.scope,
      decode_tokens: state.steering.decodeTokens,
    };
  }

  // ---------------------------------------------------------------------
  // Status and requests
  // ---------------------------------------------------------------------

  function applyGenMaxTokensLimit() {
    const input = $("gen-max-tokens");
    if (Number.isInteger(state.maxTokensLimit)) {
      input.max = String(state.maxTokensLimit);
    } else {
      input.removeAttribute("max");
    }
  }

  function applyStatusData(status) {
    state.status = status;
    state.maxTokensLimit = Number.isInteger(status.max_tokens_limit)
      ? status.max_tokens_limit
      : null;
    if (Array.isArray(status.restart_required)) {
      state.restartRequired = status.restart_required;
    }
    $("conn-pill").className = "pill pill-ok";
    $("conn-pill").textContent = "Online";
    $("top-model").textContent =
      (status.model && status.model.model_id) || "—";
    applyGenMaxTokensLimit();

    renderStatusCard();
    renderRestartIndicators();
    syncLiveTargetsFromStatus(status);
    renderRequests();
  }

  function renderStatusCard() {
    const status = state.status;
    if (!status) return;
    const model = status.model || {};
    const savedServer = (state.settings && state.settings.server) ||
      status.saved_server || {};
    const activeServer = status.active_server || {};

    const pill = $("status-pill");
    pill.className = "pill pill-ok";
    pill.textContent = "Running";

    setText("status-model-id", model.model_id || "—");
    setText("status-uptime", fmtDuration(status.uptime_seconds));
    setText("status-model-path", model.path || "—");

    if (model.num_layers || model.hidden_size) {
      const bits = [];
      if (model.num_layers) bits.push(`${model.num_layers} layers`);
      if (model.hidden_size) bits.push(`hidden ${model.hidden_size}`);
      if (model.context_length) {
        bits.push(`context ${Number(model.context_length).toLocaleString()}`);
      }
      if (model.model_type) bits.push(model.model_type);
      if (model.branch_counts) {
        bits.push(
          `${model.branch_counts.linear_attn || 0} linear / ${
            model.branch_counts.self_attn || 0
          } self`
        );
      }
      setText("status-arch", bits.join(" · "));
    } else {
      setText("status-arch", "—");
    }

    setText("status-memory", fmtMemory(status.memory_max_rss_mb));

    if (activeServer.host && activeServer.port) {
      let host = activeServer.host;
      if (host === "0.0.0.0" || host === "::" || host === "[::]") {
        host = `${host} (all interfaces)`;
      }
      setText("status-active-endpoint", `${host}:${activeServer.port}`);
    } else {
      setText("status-active-endpoint", "—");
    }
    if (savedServer.host && savedServer.port) {
      setText("status-saved-endpoint", `${savedServer.host}:${savedServer.port}`);
    } else {
      setText("status-saved-endpoint", "—");
    }

    const activeCount = Array.isArray(status.active_requests)
      ? status.active_requests.length
      : 0;
    setText("status-requests", String(activeCount));
    const vectorCount =
      status.vectors_count !== undefined
        ? status.vectors_count
        : state.vectors.length;
    setText("status-vectors", String(vectorCount));
    setText("status-vectors-dir", status.vectors_dir || "—");

    const hash = model.config_sha256 || "";
    setText("status-hash", hash ? `${hash.slice(0, 12)}…` : "—");
    $("status-hash").title = hash;

    setText(
      "status-pid",
      `${status.pid ?? "—"} / ${status.boot_id ? status.boot_id.slice(0, 8) : "—"}`
    );
  }

  function requestSteeringSummary(request) {
    const terms = Array.isArray(request.steering) ? request.steering : [];
    let summary;
    if (!terms.length) {
      summary = "steering off";
    } else {
      summary = terms
        .map((term) => {
          const layers = Array.isArray(term.layers)
            ? ` [${term.layers.join(",")}]`
            : "";
          return `${term.vector} ×${fmtNumber(term.scale, 2)}${layers}`;
        })
        .join(", ");
    }
    const scope = request.steering_scope || "all";
    const epoch = request.steering_epoch ?? 0;
    const applied = request.steering_applied || {};
    const appliedText =
      `prefill ${applied.prefill ? "yes" : "no"}, ` +
      `decode ${applied.decode_steps ?? 0}`;
    return `${summary} · scope ${scope} · epoch ${epoch} · ${appliedText}`;
  }

  function renderRequests() {
    const status = state.status;
    const active = (status && status.active_requests) || [];
    const recent = (status && status.recent_requests) || [];

    setText("requests-summary", `${active.length} active`);
    const summaryPill = $("requests-summary");
    summaryPill.className = `pill ${active.length ? "pill-info" : "pill-muted"}`;

    const activeEl = $("active-requests");
    if (!active.length) {
      activeEl.innerHTML = '<p class="empty-state">No active requests.</p>';
    } else {
      activeEl.innerHTML = active
        .map((request) => {
          const targeted = state.liveTargetId === request.request_id;
          const statusClass =
            request.status === "running" ? "badge-info" : "badge-warn";
          const error = request.error
            ? `<div class="request-steering-line" style="color: var(--danger)">error: ${esc(request.error)}</div>`
            : "";
          return `
            <div class="request-row ${targeted ? "is-targeted" : ""}">
              <div class="request-top">
                <span class="request-id">${esc(request.request_id)}</span>
                <span class="badge ${statusClass}">${esc(request.status)}</span>
                <span class="badge">${esc(request.endpoint)}</span>
              </div>
              <div class="request-meta-line">
                ${fmtDuration(request.elapsed_seconds)} ·
                ${esc(request.prompt_tokens ?? 0)} in /
                ${esc(request.completion_tokens ?? 0)} out ·
                ${esc(request.model || "")}
              </div>
              <div class="request-steering-line">${esc(requestSteeringSummary(request))}</div>
              ${error}
              <div class="request-actions">
                <button type="button"
                        class="btn btn-tiny ${targeted ? "btn-primary" : "btn-secondary"}"
                        data-request-target="${esc(request.request_id)}">
                  ${targeted ? "Targeted" : "Target live"}
                </button>
              </div>
            </div>
          `;
        })
        .join("");
    }

    const recentEl = $("recent-requests");
    if (!recent.length) {
      recentEl.innerHTML = '<p class="empty-state">No completed requests yet.</p>';
    } else {
      recentEl.innerHTML = recent
        .map((request) => {
          let statusBadge = "badge-ok";
          if (request.status === "error") statusBadge = "badge-warn";
          else if (request.status === "cancelled") statusBadge = "badge-purple";
          const error = request.error
            ? `<div class="request-steering-line" style="color: var(--danger)">error: ${esc(request.error)}</div>`
            : "";
          return `
            <div class="request-row">
              <div class="request-top">
                <span class="request-id">${esc(request.request_id)}</span>
                <span class="badge ${statusBadge}">${esc(request.status)}</span>
                <span class="badge">${esc(request.endpoint)}</span>
                ${request.finish_reason ? `<span class="badge">${esc(request.finish_reason)}</span>` : ""}
              </div>
              <div class="request-meta-line">
                ${fmtDuration(request.elapsed_seconds)} ·
                ${esc(request.prompt_tokens ?? 0)} in /
                ${esc(request.completion_tokens ?? 0)} out ·
                ${esc(request.model || "")}
              </div>
              <div class="request-steering-line">${esc(requestSteeringSummary(request))}</div>
              ${error}
            </div>
          `;
        })
        .join("");
    }
  }

  // ---------------------------------------------------------------------
  // Live steering target
  // ---------------------------------------------------------------------

  function setLiveStatus(text, kind = "") {
    const el = $("live-steering-status");
    if (!el) return;
    el.textContent = text;
    el.className = "hint";
    if (kind === "ok") el.classList.add("is-ok");
    else if (kind === "warn") el.classList.add("is-warn");
    else if (kind === "error") el.classList.add("is-error");
    else if (kind === "info") el.classList.add("is-info");
  }

  function syncLiveTargetSelect() {
    const active = (state.status && state.status.active_requests) || [];
    const select = $("live-target-select");
    const sig =
      active
        .map((r) => `${r.request_id}:${r.status}:${r.endpoint}`)
        .join("|") +
      "||" +
      state.liveTargetId;
    if (sig === state.liveTargetSig) {
      $("apply-live-button").disabled = !state.liveTargetId;
      return;
    }
    state.liveTargetSig = sig;

    const ids = new Set(active.map((r) => r.request_id));
    select.innerHTML = "";
    select.add(new Option("No live target (new requests only)", ""));
    for (const request of active) {
      select.add(
        new Option(
          `${request.request_id} · ${request.endpoint} · ${request.status}`,
          request.request_id
        )
      );
    }
    if (state.liveTargetId && !ids.has(state.liveTargetId)) {
      select.add(
        new Option(`${state.liveTargetId} (starting…)`, state.liveTargetId)
      );
    }
    select.value = state.liveTargetId;
  }

  function setLiveTarget(requestId) {
    const target = requestId ? String(requestId) : "";
    if (state.liveTargetId !== target) {
      clearTimeout(state.livePatchTimer);
      state.livePatchTimer = null;
      state.livePatchQueued = false;
    }
    state.liveTargetId = target;
    const active = (state.status && state.status.active_requests) || [];
    state.liveTargetSeenActive = target
      ? active.some((r) => r.request_id === target)
      : false;
    syncLiveTargetSelect();
    $("apply-live-button").disabled = !target;
    if (target) {
      if (state.liveAutoApply) {
        setLiveStatus(
          `Targeting ${target}. Steering edits apply on the next decode forward automatically.`,
          "info"
        );
      } else {
        setLiveStatus(
          `Targeting ${target}. Click "Apply now" to send steering edits.`,
          "info"
        );
      }
    } else {
      setLiveStatus("No active request selected.", "");
    }
    renderRequests();
  }

  function syncLiveTargetsFromStatus(status) {
    const active = status.active_requests || [];
    const ids = new Set(active.map((r) => r.request_id));
    if (state.liveTargetId) {
      if (ids.has(state.liveTargetId)) {
        state.liveTargetSeenActive = true;
      } else if (state.liveTargetSeenActive) {
        state.liveTargetId = "";
        state.liveTargetSeenActive = false;
        setLiveStatus("Selected request is no longer active.", "warn");
      }
    }
    syncLiveTargetSelect();
    $("apply-live-button").disabled = !state.liveTargetId;
  }

  function scheduleLivePatch(delay = LIVE_PATCH_DELAY_MS) {
    if (!state.liveTargetId || !state.liveAutoApply) return;
    clearTimeout(state.livePatchTimer);
    state.livePatchTimer = setTimeout(() => {
      state.livePatchTimer = null;
      applyLivePatch(false);
    }, delay);
  }

  async function applyLivePatch(explicit = false) {
    const targetId = state.liveTargetId;
    if (!targetId) {
      if (explicit) toast("Select an active request first.", "warn");
      return;
    }
    if (state.livePatchInFlight) {
      state.livePatchQueued = true;
      return;
    }
    state.livePatchInFlight = true;
    try {
      const result = await api(
        `/v1/requests/${encodeURIComponent(targetId)}/steering`,
        { method: "PATCH", body: steeringPayload() }
      );
      if (state.liveTargetId === targetId) {
        setLiveStatus(
          `Applied steering epoch ${result.steering_epoch} to ${targetId}.`,
          "ok"
        );
      }
      if (explicit) {
        toast(`Live steering applied to ${targetId}`, "success");
      }
    } catch (err) {
      if (err.status === 409 || err.status === 404) {
        if (state.liveTargetId === targetId) {
          setLiveStatus("Request finished; live target cleared.", "warn");
          setLiveTarget("");
        }
      } else {
        if (state.liveTargetId === targetId) {
          setLiveStatus(`Live update failed: ${err.message}`, "error");
        }
        if (explicit) toast(`Live update failed: ${err.message}`, "error");
      }
    } finally {
      state.livePatchInFlight = false;
      if (state.livePatchQueued) {
        state.livePatchQueued = false;
        applyLivePatch(false);
      }
    }
  }

  // ---------------------------------------------------------------------
  // Settings: server/model and generation defaults
  // ---------------------------------------------------------------------

  function updateModelHint() {
    const path = $("model-path").value.trim();
    const hint = $("model-path-hint");
    if (!path) {
      hint.textContent = "Choose a Qwen4 MLX checkpoint directory.";
      return;
    }
    const record = state.models.find((item) => item.path === path);
    const activePath = state.status && state.status.model && state.status.model.path;
    if (record) {
      const bits = [record.model_type || "Qwen4"];
      if (record.num_layers) bits.push(`${record.num_layers} layers`);
      if (record.hidden_size) bits.push(`hidden ${record.hidden_size}`);
      let text = `${bits.join(" · ")} — compatible checkpoint`;
      if (activePath && activePath === path) text += " (loaded)";
      hint.textContent = text;
    } else {
      hint.textContent =
        "Custom path — validated as a compatible Qwen4 checkpoint when saved.";
    }
  }

  function populateModelSelect() {
    const select = $("model-select");
    const currentPath = $("model-path").value.trim();
    const byPath = new Map();
    for (const model of state.models) byPath.set(model.path, { ...model });
    const extras = [
      state.settings && state.settings.model && state.settings.model.path,
      state.status && state.status.model && state.status.model.path,
    ];
    for (const extra of extras) {
      if (extra && !byPath.has(extra)) {
        byPath.set(extra, {
          path: extra,
          model_id: pathBase(extra),
          model_type: "Qwen4",
          num_layers: null,
          hidden_size: null,
          custom: true,
        });
      }
    }
    select.innerHTML = "";
    for (const model of byPath.values()) {
      const label =
        `${model.model_id || pathBase(model.path)} · ` +
        `${model.model_type || "Qwen4"}` +
        (model.num_layers ? ` · ${model.num_layers}L` : "") +
        (model.custom ? " (saved)" : "");
      select.add(new Option(label, model.path));
    }
    const custom = new Option(
      byPath.size ? "Custom path…" : "No discovered models — custom path",
      ""
    );
    select.add(custom);
    if (currentPath && byPath.has(currentPath)) {
      select.value = currentPath;
    } else {
      select.value = "";
    }
  }

  function populateServerForm() {
    const settings = state.settings || {};
    const model = settings.model || {};
    const server = settings.server || {};
    $("model-path").value = model.path || "";
    $("model-id").value = model.id || "";
    $("server-host").value = server.host || "127.0.0.1";
    $("server-port").value = server.port ?? 8000;
    $("model-roots").value = (state.modelRoots || []).join("\n");
    populateModelSelect();
    updateModelHint();
    setSaveStatus("server-form-status", "Saved", "");
    $("model-path").classList.remove("is-invalid");
    $("server-host").classList.remove("is-invalid");
    $("server-port").classList.remove("is-invalid");
  }

  function markServerDirty() {
    setSaveStatus("server-form-status", "Unsaved changes", "");
  }

  async function loadModels() {
    const data = await api("/api/models");
    state.models = data.models || [];
    state.modelRoots = data.roots || [];
    populateModelSelect();
    updateModelHint();
    $("model-roots").value = state.modelRoots.join("\n");
  }

  function readServerForm() {
    const path = $("model-path").value.trim();
    const host = $("server-host").value.trim();
    const portRaw = $("server-port").value.trim();
    const modelId = $("model-id").value.trim();
    const fields = [
      ["model-path", path.length > 0, "Model path is required."],
      ["server-host", host.length > 0, "Host is required."],
      [
        "server-port",
        /^\d+$/.test(portRaw) &&
          Number(portRaw) >= 1 &&
          Number(portRaw) <= 65535,
        "Port must be an integer between 1 and 65535.",
      ],
    ];
    for (const [id, ok, message] of fields) {
      const el = $(id);
      el.classList.toggle("is-invalid", !ok);
      if (!ok) {
        el.focus();
        return { ok: false, error: message };
      }
    }
    return {
      ok: true,
      values: {
        server: { host, port: Number(portRaw) },
        model: { path, id: modelId ? modelId : null },
      },
    };
  }

  async function saveServerSettings(restartAfter) {
    const parsed = readServerForm();
    if (!parsed.ok) {
      setSaveStatus("server-form-status", "Invalid value", "is-error");
      toast(parsed.error, "error");
      return;
    }
    const saveBtn = $("save-server-button");
    const restartBtn = $("save-restart-button");
    saveBtn.disabled = true;
    restartBtn.disabled = true;
    setSaveStatus("server-form-status", "Saving…", "is-saving");
    try {
      const data = await api("/api/settings", {
        method: "PATCH",
        body: parsed.values,
      });
      state.settings = data.settings;
      state.active = data.active;
      state.restartRequired = data.restart_required || [];
      if (state.status) state.status.restart_required = state.restartRequired;

      $("model-path").value = data.settings.model.path || "";
      $("model-id").value = data.settings.model.id || "";
      $("server-host").value = data.settings.server.host;
      $("server-port").value = data.settings.server.port;
      try {
        await loadModels();
      } catch (err) {
        // The save itself succeeded; a discovery refresh failure is non-fatal.
      }
      renderStatusCard();
      renderRestartIndicators();
      setSaveStatus("server-form-status", "Saved", "is-saved");

      if (restartAfter) {
        if (!confirmRestart()) {
          setSaveStatus(
            "server-form-status",
            "Saved — restart when ready",
            ""
          );
          return;
        }
        await requestRestartViaUi();
      } else if (state.restartRequired.length) {
        toast(
          `Saved. Restart required to apply: ${state.restartRequired.join(", ")}`,
          "info",
          5200
        );
      } else {
        toast("Model and endpoint settings saved.", "success");
      }
    } catch (err) {
      setSaveStatus("server-form-status", "Save failed", "is-error");
      toast(err.message, "error");
    } finally {
      saveBtn.disabled = false;
      restartBtn.disabled = false;
    }
  }

  async function saveModelRoots() {
    const roots = parseSentenceLines($("model-roots").value);
    const button = $("save-roots-button");
    button.disabled = true;
    try {
      const data = await api("/api/settings", {
        method: "PATCH",
        body: { model_dirs: roots },
      });
      state.settings = data.settings;
      state.active = data.active;
      state.restartRequired = data.restart_required || [];
      await loadModels();
      renderStatusCard();
      renderRestartIndicators();
      toast("Model search roots saved and rescanned.", "success");
    } catch (err) {
      toast(`Could not save model roots: ${err.message}`, "error");
    } finally {
      button.disabled = false;
    }
  }

  function populateGenerationForm() {
    const gen = (state.settings && state.settings.generation) || {};
    $("gen-temperature").value = gen.temperature ?? 1.0;
    $("gen-top-p").value = gen.top_p ?? 0.95;
    $("gen-top-k").value = gen.top_k ?? 20;
    $("gen-min-p").value = gen.min_p ?? 0.0;
    $("gen-repetition-penalty").value = gen.repetition_penalty ?? 1.0;
    $("gen-presence-penalty").value = gen.presence_penalty ?? 0.0;
    $("gen-frequency-penalty").value = gen.frequency_penalty ?? 0.0;
    $("gen-max-tokens").value = gen.max_tokens ?? 16384;
    $("gen-enable-thinking").checked = Boolean(gen.enable_thinking);
    applyGenMaxTokensLimit();
    for (const id of [
      "gen-temperature",
      "gen-top-p",
      "gen-top-k",
      "gen-min-p",
      "gen-repetition-penalty",
      "gen-presence-penalty",
      "gen-frequency-penalty",
      "gen-max-tokens",
    ]) {
      $(id).classList.remove("is-invalid");
    }
    setSaveStatus("generation-status", "Saved", "");
    updatePlaygroundDefaults();
  }

  function markGenerationDirty() {
    setSaveStatus("generation-status", "Unsaved changes", "");
  }

  function readGenerationForm() {
    const specs = [
      {
        id: "gen-temperature",
        key: "temperature",
        integer: false,
        min: 0,
        max: null,
        label: "Temperature",
      },
      {
        id: "gen-top-p",
        key: "top_p",
        integer: false,
        min: 0,
        minExclusive: true,
        max: 1,
        label: "Top P",
      },
      {
        id: "gen-top-k",
        key: "top_k",
        integer: true,
        min: 0,
        max: null,
        label: "Top K",
      },
      {
        id: "gen-min-p",
        key: "min_p",
        integer: false,
        min: 0,
        max: 1,
        label: "Min P",
      },
      {
        id: "gen-repetition-penalty",
        key: "repetition_penalty",
        integer: false,
        min: 0,
        minExclusive: true,
        max: null,
        label: "Repetition penalty",
      },
      {
        id: "gen-presence-penalty",
        key: "presence_penalty",
        integer: false,
        min: null,
        max: null,
        label: "Presence penalty",
      },
      {
        id: "gen-frequency-penalty",
        key: "frequency_penalty",
        integer: false,
        min: null,
        max: null,
        label: "Frequency penalty",
      },
      {
        id: "gen-max-tokens",
        key: "max_tokens",
        integer: true,
        min: 1,
        max: state.maxTokensLimit,
        label: "Max tokens",
      },
    ];
    const values = {};
    for (const spec of specs) {
      const el = $(spec.id);
      el.classList.remove("is-invalid");
      const raw = el.value.trim();
      if (raw === "") {
        el.classList.add("is-invalid");
        el.focus();
        return { ok: false, error: `${spec.label} is required.` };
      }
      const value = Number(raw);
      let error = null;
      if (!Number.isFinite(value)) {
        error = `${spec.label} must be a number.`;
      } else if (spec.integer && !Number.isInteger(value)) {
        error = `${spec.label} must be an integer.`;
      } else if (spec.min !== null && spec.min !== undefined) {
        if (spec.minExclusive && !(value > spec.min)) {
          error = `${spec.label} must be greater than ${spec.min}.`;
        } else if (!spec.minExclusive && value < spec.min) {
          error = `${spec.label} must be >= ${spec.min}.`;
        }
      }
      if (!error && spec.max !== null && spec.max !== undefined && value > spec.max) {
        error = `${spec.label} must be <= ${spec.max}.`;
      }
      if (error) {
        el.classList.add("is-invalid");
        el.focus();
        return { ok: false, error };
      }
      values[spec.key] = value;
    }
    values.enable_thinking = $("gen-enable-thinking").checked;
    return { ok: true, values };
  }

  async function saveGenerationDefaults() {
    const parsed = readGenerationForm();
    if (!parsed.ok) {
      setSaveStatus("generation-status", "Invalid value", "is-error");
      toast(parsed.error, "error");
      return;
    }
    const saveBtn = $("save-generation-button");
    saveBtn.disabled = true;
    setSaveStatus("generation-status", "Saving…", "is-saving");
    try {
      const data = await api("/api/settings", {
        method: "PATCH",
        body: { generation: parsed.values },
      });
      state.settings = data.settings;
      state.active = data.active;
      state.maxTokensLimit = Number.isInteger(data.max_tokens_limit)
        ? data.max_tokens_limit
        : null;
      applyGenMaxTokensLimit();
      state.restartRequired = data.restart_required || [];
      if (state.status) {
        state.status.generation_defaults = data.settings.generation;
        state.status.restart_required = state.restartRequired;
        state.status.saved_server = data.settings.server;
      }
      renderRestartIndicators();
      setSaveStatus("generation-status", "Saved", "is-saved");
      updatePlaygroundDefaults();
      toast("Inference defaults saved.", "success");
    } catch (err) {
      setSaveStatus("generation-status", "Save failed", "is-error");
      toast(err.message, "error");
    } finally {
      saveBtn.disabled = false;
    }
  }

  function updatePlaygroundDefaults() {
    const gen = state.settings && state.settings.generation;
    const pill = $("playground-defaults-pill");
    const line = $("playground-defaults-line");
    if (!gen) {
      pill.textContent = "Defaults";
      line.textContent = "";
      return;
    }
    pill.textContent = `temp ${fmtNumber(gen.temperature, 2)} · max ${gen.max_tokens} tokens`;
    line.textContent =
      `Uses saved defaults when omitted: temp ${fmtNumber(gen.temperature, 2)}, ` +
      `top_p ${fmtNumber(gen.top_p, 2)}, top_k ${gen.top_k}, min_p ${fmtNumber(gen.min_p, 2)}, ` +
      `rep_p ${fmtNumber(gen.repetition_penalty, 2)}, pres_p ${fmtNumber(gen.presence_penalty, 2)}, ` +
      `freq_p ${fmtNumber(gen.frequency_penalty, 2)}, thinking ${gen.enable_thinking ? "on" : "off"}, ` +
      `max_tokens ${gen.max_tokens}.`;
  }

  // ---------------------------------------------------------------------
  // Steering workspace UI
  // ---------------------------------------------------------------------

  function initializeSteeringFromSettings() {
    const saved =
      (state.settings && state.settings.steering) || {
        terms: [],
        scope: "all",
        decode_tokens: 32,
      };
    const available = new Set(state.vectors.map((item) => item.name));
    let dropped = false;
    const terms = [];
    for (const raw of Array.isArray(saved.terms) ? saved.terms : []) {
      if (!raw || typeof raw.vector !== "string") continue;
      const manifest = vectorByName(raw.vector);
      if (!available.has(raw.vector) || !manifest || !vectorCompatible(manifest)) {
        dropped = true;
        continue;
      }
      terms.push(
        makeTerm(
          raw.vector,
          raw.scale === undefined || raw.scale === null ? 1.0 : Number(raw.scale),
          Array.isArray(raw.layers) ? raw.layers : null
        )
      );
    }
    state.steering.terms = terms;
    state.steering.scope = ["all", "prefill", "prefill+k"].includes(saved.scope)
      ? saved.scope
      : "all";
    state.steering.decodeTokens = Number.isInteger(saved.decode_tokens)
      ? saved.decode_tokens
      : 32;
    $("steering-scope").value = state.steering.scope;
    $("steering-k").value = String(state.steering.decodeTokens);
    $("steering-k").classList.remove("is-invalid");
    syncSteeringKField();
    if (dropped) scheduleSteeringSave(0);
  }

  function syncSteeringKField() {
    const isK = state.steering.scope === "prefill+k";
    $("steering-k").disabled = !isK;
    $("steering-k-field").title = isK
      ? "Number of decode forwards to steer"
      : "Only used when scope is prefill+k";
  }

  function updateSteeringSummary() {
    const count = state.steering.terms.length;
    const pill = $("steering-summary");
    if (!count) {
      pill.textContent = "Baseline";
      pill.className = "pill pill-muted";
    } else {
      pill.textContent = `${count} term${count === 1 ? "" : "s"} injected`;
      pill.className = "pill pill-info";
    }
    $("deinject-all-button").disabled = count === 0;
  }

  function updateAddVectorSelect() {
    const select = $("add-vector-select");
    const previous = select.value;
    select.innerHTML = "";
    if (!state.vectors.length) {
      select.add(new Option("No vectors available", ""));
      select.disabled = true;
      $("add-term-button").disabled = true;
      return;
    }
    select.disabled = false;
    for (const manifest of state.vectors) {
      const compatible = vectorCompatible(manifest);
      const option = new Option(
        `${manifest.name}${compatible ? "" : " (incompatible)"}`,
        manifest.name
      );
      option.disabled = !compatible;
      select.add(option);
    }
    if (
      previous &&
      state.vectors.some(
        (item) => item.name === previous && vectorCompatible(item)
      )
    ) {
      select.value = previous;
    }
    const chosen = state.vectors.find((item) => item.name === select.value);
    $("add-term-button").disabled = !chosen || !vectorCompatible(chosen);
  }

  function updatePlaygroundSteeringInfo() {
    const terms = state.steering.terms;
    const info = $("playground-steering-info");
    if (!terms.length) {
      info.textContent =
        "Steering: baseline (workspace empty — the workspace applies to every request)";
      return;
    }
    const incompatible = terms.some((term) => {
      const manifest = vectorByName(term.vector);
      return !manifest || !vectorCompatible(manifest);
    });
    const summary = terms
      .map((term) => `${term.vector} ×${fmtNumber(term.scale, 2)}`)
      .join(", ");
    const scopeText =
      state.steering.scope === "prefill+k"
        ? `prefill+k (k=${state.steering.decodeTokens})`
        : state.steering.scope;
    info.textContent =
      `Steering: ${summary} · scope ${scopeText} (applies to every request)` +
      (incompatible ? " · includes vectors from another model" : "");
  }

  function renderSteeringTerms() {
    const container = $("steering-terms");
    if (!state.steering.terms.length) {
      container.innerHTML =
        '<p class="empty-state">No steering vectors injected. Requests run as baseline. Inject a vector from the library or add one above.</p>';
      return;
    }
    container.innerHTML = state.steering.terms
      .map((term) => {
        const manifest = vectorByName(term.vector);
        const compatible = manifest ? vectorCompatible(manifest) : false;
        const rangeMax = Math.max(10, Math.ceil(Math.abs(term.scale) / 5) * 5);
        const scaleText = fmtNumber(term.scale, 4);
        return `
          <div class="term-row ${compatible ? "" : "is-incompatible"}" data-term-id="${esc(term._id)}">
            <div class="term-vector">
              <span class="term-vector-name" title="${esc(term.vector)}">${esc(term.vector)}</span>
              <span class="term-vector-meta">${compatible ? "injected" : "incompatible with loaded model"}</span>
            </div>
            <div class="term-field term-scale">
              <label>Intensity</label>
              <div class="term-scale-controls">
                <input type="number" data-term-scale min="-100" max="100" step="0.1"
                       value="${esc(scaleText)}" aria-label="Intensity for ${esc(term.vector)}">
                <input type="range" data-term-range min="${-rangeMax}" max="${rangeMax}" step="0.1"
                       value="${esc(term.scale)}" aria-label="Intensity slider for ${esc(term.vector)}">
              </div>
            </div>
            <div class="term-field term-layers">
              <label>Layers <span class="hint-inline">(blank = all)</span></label>
              <input type="text" class="term-layers-input" data-term-layers
                     value="${esc(formatLayers(term.layers))}" placeholder="e.g. 20, 21"
                     aria-label="Layer mask for ${esc(term.vector)}" spellcheck="false">
            </div>
            <button type="button" class="btn btn-tiny btn-danger-ghost term-remove"
                    data-remove-term title="De-inject ${esc(term.vector)}">De-inject</button>
            ${
              compatible
                ? ""
                : '<div class="term-warning">This vector was extracted on a different model config. Requests using it will be rejected until it is re-extracted for the loaded model.</div>'
            }
          </div>
        `;
      })
      .join("");
  }

  function renderSteeringDependentViews() {
    updateSteeringSummary();
    renderVectorList();
    updateAddVectorSelect();
    updatePlaygroundSteeringInfo();
  }

  function renderSteering() {
    $("steering-scope").value = state.steering.scope;
    $("steering-k").value = String(state.steering.decodeTokens);
    $("steering-k").classList.remove("is-invalid");
    syncSteeringKField();
    renderSteeringTerms();
    renderSteeringDependentViews();
  }

  function scheduleSteeringSave(delay = STEERING_SAVE_DELAY_MS) {
    clearTimeout(state.steeringSaveTimer);
    state.steeringSaveTimer = setTimeout(() => {
      state.steeringSaveTimer = null;
      saveSteeringDefaults();
    }, delay);
  }

  async function saveSteeringDefaults() {
    if (state.steeringSaving) {
      state.steeringSaveAgain = true;
      return;
    }
    state.steeringSaving = true;
    setSaveStatus("steering-save-status", "Saving…", "is-saving");
    try {
      const data = await api("/api/settings", {
        method: "PATCH",
        body: { steering: steeringSettingsPayload() },
      });
      state.settings = data.settings;
      state.active = data.active;
      state.restartRequired = data.restart_required || [];
      renderRestartIndicators();
      setSaveStatus("steering-save-status", "Saved", "is-saved");
    } catch (err) {
      setSaveStatus("steering-save-status", "Save failed", "is-error");
      toast(`Could not save steering defaults: ${err.message}`, "error");
    } finally {
      state.steeringSaving = false;
      if (state.steeringSaveAgain) {
        state.steeringSaveAgain = false;
        scheduleSteeringSave(60);
      }
    }
  }

  async function flushSteeringSave() {
    // Persist the current steering workspace before the server applies it to
    // a new request (the playground no longer sends steering itself).
    for (let attempt = 0; attempt < 20; attempt++) {
      if (state.steeringSaveTimer) {
        clearTimeout(state.steeringSaveTimer);
        state.steeringSaveTimer = null;
      }
      if (state.steeringSaving) {
        await new Promise((resolve) => setTimeout(resolve, 25));
        continue;
      }
      state.steeringSaveAgain = false;
      await saveSteeringDefaults();
      return;
    }
  }

  function steeringEditedAfterChange() {
    scheduleSteeringSave();
    if (state.liveTargetId) {
      if (state.liveAutoApply) {
        scheduleLivePatch();
      } else {
        setLiveStatus(
          'Steering edited. Click "Apply now" to send it to the active request.',
          "warn"
        );
      }
    }
  }

  function structureChanged() {
    renderSteering();
    setSaveStatus("steering-save-status", "Unsaved changes", "");
    steeringEditedAfterChange();
  }

  function injectVector(name) {
    const manifest = vectorByName(name);
    if (!manifest) return;
    if (!vectorCompatible(manifest)) {
      toast(
        `Vector '${name}' was extracted on a different model config and cannot be injected into the loaded model.`,
        "warn"
      );
      return;
    }
    state.steering.terms.push(makeTerm(name, 1.0, null));
    structureChanged();
  }

  function deinjectVector(name) {
    const before = state.steering.terms.length;
    state.steering.terms = state.steering.terms.filter(
      (term) => term.vector !== name
    );
    if (state.steering.terms.length === before) return;
    structureChanged();
  }

  function addVectorTermFromSelect() {
    const select = $("add-vector-select");
    const name = select.value;
    if (!name) {
      toast("Select a vector to add.", "warn");
      return;
    }
    injectVector(name);
  }

  // ---------------------------------------------------------------------
  // Vectors library / creation / modal
  // ---------------------------------------------------------------------

  function renderVectorList() {
    const list = $("vector-list");
    const count = state.vectors.length;
    const countPill = $("vectors-count");
    countPill.textContent = `${count} vector${count === 1 ? "" : "s"}`;
    countPill.className = `pill ${count ? "pill-info" : "pill-muted"}`;

    if (!count) {
      list.innerHTML =
        '<p class="empty-state">No vectors yet. Create one with positive and negative sentences on the left.</p>';
      return;
    }

    list.innerHTML = state.vectors
      .map((manifest) => {
        const terms = state.steering.terms.filter(
          (term) => term.vector === manifest.name
        );
        const injected = terms.length > 0;
        const compatible = vectorCompatible(manifest);
        const extraction = manifest.extraction || {};
        const format = extraction.format || "raw";
        const validLayers =
          manifest.stats && Array.isArray(manifest.stats.valid_layers)
            ? manifest.stats.valid_layers.length
            : null;
        const cosine =
          manifest.split_half_cosine &&
          manifest.split_half_cosine.mean_cosine !== null &&
          manifest.split_half_cosine.mean_cosine !== undefined
            ? fmtNumber(manifest.split_half_cosine.mean_cosine, 3)
            : null;
        const scaleText = terms.map((t) => fmtNumber(t.scale, 2)).join(", ");
        const positiveCount = extraction.positive_count ?? "?";
        const negativeCount = extraction.negative_count ?? "?";
        return `
          <div class="vector-item ${injected ? "is-injected" : ""}" data-vector="${esc(manifest.name)}">
            <div class="vector-main">
              <div class="vector-name-row">
                <span class="vector-name">${esc(manifest.name)}</span>
                ${injected ? `<span class="badge badge-info">injected ×${esc(scaleText)}</span>` : ""}
                <span class="badge">${esc(format)}</span>
                <span class="badge">${esc(manifest.num_layers)}×${esc(manifest.hidden_size)}</span>
                ${validLayers !== null ? `<span class="badge badge-ok">${validLayers}/${esc(manifest.num_layers)} layers</span>` : ""}
                ${compatible ? '<span class="badge badge-ok">compatible</span>' : '<span class="badge badge-warn">different model</span>'}
              </div>
              <div class="vector-meta">
                <span>${esc(positiveCount)} pos / ${esc(negativeCount)} neg</span>
                ${cosine !== null ? `<span>split-half cos ${esc(cosine)}</span>` : ""}
                ${manifest.created_utc ? `<span>${esc(manifest.created_utc)}</span>` : ""}
              </div>
            </div>
            <div class="vector-actions">
              ${
                injected
                  ? `<button type="button" class="btn btn-tiny btn-danger-ghost" data-action="deinject" data-name="${esc(manifest.name)}">De-inject</button>`
                  : `<button type="button" class="btn btn-tiny btn-secondary" data-action="inject" data-name="${esc(manifest.name)}" ${
                      compatible
                        ? ""
                        : 'disabled title="Extracted on a different model config"'
                    }>Inject</button>`
              }
              <button type="button" class="btn btn-tiny btn-secondary" data-action="view" data-name="${esc(manifest.name)}">View</button>
              <button type="button" class="btn btn-tiny btn-ghost" data-action="delete" data-name="${esc(manifest.name)}">Delete</button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  async function loadVectors() {
    const data = await api("/v1/vectors");
    state.vectors = data.vectors || [];
    renderVectorList();
    updateAddVectorSelect();
    updatePlaygroundSteeringInfo();
    const countPill = $("vectors-count");
    countPill.textContent = `${state.vectors.length} vector${
      state.vectors.length === 1 ? "" : "s"
    }`;
    countPill.className = `pill ${state.vectors.length ? "pill-info" : "pill-muted"}`;
  }

  function syncVectorFormatOptions() {
    const isChat = $("vector-format").value === "chat";
    $("vector-chat-options").hidden = !isChat;
  }

  function markFieldInvalid(el, invalid) {
    if (!el) return;
    el.classList.toggle("is-invalid", Boolean(invalid));
  }

  async function createVector(ev) {
    if (ev) ev.preventDefault();
    if (state.createVectorBusy) return;
    const nameEl = $("vector-name");
    const posEl = $("vector-positive");
    const negEl = $("vector-negative");
    const format = $("vector-format").value;
    const name = nameEl.value.trim();
    const positive = parseSentenceLines(posEl.value);
    const negative = parseSentenceLines(negEl.value);

    markFieldInvalid(nameEl, false);
    markFieldInvalid(posEl, false);
    markFieldInvalid(negEl, false);
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(name)) {
      markFieldInvalid(nameEl, true);
      nameEl.focus();
      toast(
        "Vector name must start with a letter or digit and use only letters, digits, '.', '_' or '-' (max 64 characters).",
        "error"
      );
      return;
    }
    if (!positive.length) {
      markFieldInvalid(posEl, true);
      posEl.focus();
      toast("Enter at least one positive sentence (one per line).", "error");
      return;
    }
    if (!negative.length) {
      markFieldInvalid(negEl, true);
      negEl.focus();
      toast("Enter at least one negative or neutral sentence (one per line).", "error");
      return;
    }

    const payload = {
      name,
      positive,
      negative,
      format,
      overwrite: $("vector-overwrite").checked,
    };
    if (format === "chat") {
      payload.enable_thinking = $("vector-thinking").checked;
      const system = $("vector-system").value.trim();
      if (system) payload.system = system;
    }

    state.createVectorBusy = true;
    const button = $("create-vector-button");
    button.disabled = true;
    button.textContent = "Extracting…";
    $("vector-busy-note").hidden = false;
    setSaveStatus("vector-create-status", "Extracting activations…", "is-saving");

    try {
      const manifest = await api("/v1/vectors", {
        method: "POST",
        body: payload,
      });
      toast(`Vector '${manifest.name}' created.`, "success");
      nameEl.value = "";
      $("vector-overwrite").checked = false;
      setSaveStatus("vector-create-status", "Created", "is-saved");
      await Promise.all([loadVectors(), refreshStatusQuietly()]);
      renderSteering();
    } catch (err) {
      setSaveStatus("vector-create-status", "Failed", "is-error");
      toast(err.message, "error");
    } finally {
      state.createVectorBusy = false;
      button.disabled = false;
      button.textContent = "Create vector";
      $("vector-busy-note").hidden = true;
    }
  }

  async function deleteVector(name) {
    if (
      !window.confirm(
        `Delete steering vector '${name}'? This removes its .npz and .json files from disk.`
      )
    ) {
      return;
    }
    try {
      await api(`/v1/vectors/${encodeURIComponent(name)}`, { method: "DELETE" });
      toast(`Vector '${name}' deleted.`, "success");
      const before = state.steering.terms.length;
      state.steering.terms = state.steering.terms.filter(
        (term) => term.vector !== name
      );
      await Promise.all([loadVectors(), refreshStatusQuietly()]);
      if (state.steering.terms.length !== before) {
        structureChanged();
      } else {
        renderSteering();
      }
      if (state.modalVectorName === name) closeModal();
    } catch (err) {
      toast(`Could not delete vector '${name}': ${err.message}`, "error");
    }
  }

  function modalDetail(label, value) {
    return `<div><dt>${esc(label)}</dt><dd>${value}</dd></div>`;
  }

  function renderVectorModal(manifest) {
    const model = manifest.model || {};
    const extraction = manifest.extraction || {};
    const stats = manifest.stats || {};
    const split = manifest.split_half_cosine || null;
    const compatible = vectorCompatible(manifest);
    const positive = Array.isArray(extraction.positive) ? extraction.positive : [];
    const negative = Array.isArray(extraction.negative) ? extraction.negative : [];
    const validLayers = Array.isArray(stats.valid_layers)
      ? stats.valid_layers.length
      : null;
    const zeroLayers = Array.isArray(stats.zero_layers)
      ? stats.zero_layers.length
      : null;

    const modelSection = `
      <div class="modal-section">
        <h3>Identity</h3>
        <dl class="detail-grid">
          ${modalDetail("Name", `<span class="mono">${esc(manifest.name)}</span>`)}
          ${modalDetail(
            "Compatibility",
            compatible
              ? '<span class="badge badge-ok">compatible with loaded model</span>'
              : '<span class="badge badge-warn">different model config</span>'
          )}
          ${modalDetail("Layers × hidden", `${esc(manifest.num_layers)} × ${esc(manifest.hidden_size)}`)}
          ${modalDetail("Created (UTC)", esc(manifest.created_utc || "—"))}
          ${modalDetail("Vectors SHA-256", `<span class="mono wrap">${esc(manifest.vectors_sha256 || "—")}</span>`)}
          ${modalDetail("Model type", esc(model.model_type || "—"))}
          ${modalDetail("Model ID", esc(model.model_id || "—"))}
          ${modalDetail("Config SHA-256", `<span class="mono wrap">${esc(model.config_sha256 || "—")}</span>`)}
        </dl>
      </div>
    `;

    const extractionSection = `
      <div class="modal-section">
        <h3>Extraction</h3>
        <dl class="detail-grid">
          ${modalDetail("Format", esc(extraction.format || "—"))}
          ${modalDetail("Enable thinking", extBool(extraction.enable_thinking))}
          ${modalDetail("System prompt", extraction.system ? esc(extraction.system) : "—")}
          ${modalDetail("Positive count", esc(extraction.positive_count ?? positive.length))}
          ${modalDetail("Negative count", esc(extraction.negative_count ?? negative.length))}
          ${modalDetail("Encode", esc(extraction.encode || "—"))}
          ${modalDetail("Hook", esc(extraction.hook || "—"))}
          ${modalDetail("Operation", esc(extraction.operation || "—"))}
          ${modalDetail("Activation position", esc(extraction.activation_position || "—"))}
          ${modalDetail("Checkpoint", `<span class="mono wrap">${esc(model.path || "—")}</span>`)}
        </dl>
      </div>
    `;

    const statsSection = `
      <div class="modal-section">
        <h3>Stats &amp; stability</h3>
        <dl class="detail-grid">
          ${modalDetail("Valid layers", validLayers === null ? "—" : `${validLayers} / ${esc(manifest.num_layers)}`)}
          ${modalDetail("Zero layers", zeroLayers === null ? "—" : String(zeroLayers))}
          ${modalDetail("Positive mean activation norm", fmtStat(stats.positive_mean_activation_norm))}
          ${modalDetail("Negative mean activation norm", fmtStat(stats.negative_mean_activation_norm))}
          ${modalDetail("Difference norm min", fmtStat(stats.difference_norm_min))}
          ${modalDetail("Difference norm mean", fmtStat(stats.difference_norm_mean))}
          ${modalDetail("Difference norm max", fmtStat(stats.difference_norm_max))}
          ${modalDetail(
            "Split-half cosine",
            split
              ? split.mean_cosine === null || split.mean_cosine === undefined
                ? "—"
                : `mean ${fmtStat(split.mean_cosine, 3)} · min ${fmtStat(split.min_cosine, 3)} · max ${fmtStat(split.max_cosine, 3)} (${esc(split.layers)} layers)`
              : "—"
          )}
        </dl>
      </div>
    `;

    const sentencesSection = `
      <div class="modal-section">
        <h3>Positive sentences (${positive.length})</h3>
        ${
          positive.length
            ? `<ul class="sentence-list">${positive.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`
            : '<p class="hint">No source sentences recorded.</p>'
        }
      </div>
      <div class="modal-section">
        <h3>Negative / neutral sentences (${negative.length})</h3>
        ${
          negative.length
            ? `<ul class="sentence-list">${negative.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`
            : '<p class="hint">No source sentences recorded.</p>'
        }
      </div>
    `;

    return (
      `<div class="modal-section"><p class="hint" style="margin-bottom:0">${esc(manifest.description || "")}</p></div>` +
      modelSection +
      extractionSection +
      statsSection +
      sentencesSection
    );
  }

  function extBool(value) {
    if (value === true) return "yes";
    if (value === false) return "no";
    return "—";
  }

  async function openVectorModal(name) {
    state.modalVectorName = name;
    state.modalPreviousFocus = document.activeElement;
    $("modal-title").textContent = `Vector: ${name}`;
    $("modal-body").innerHTML = '<p class="empty-state">Loading vector details…</p>';
    $("modal-backdrop").hidden = false;
    document.body.style.overflow = "hidden";
    $("modal-close").focus();
    try {
      const manifest = await api(`/v1/vectors/${encodeURIComponent(name)}`);
      if (state.modalVectorName !== name) return;
      $("modal-body").innerHTML = renderVectorModal(manifest);
    } catch (err) {
      if (state.modalVectorName !== name) return;
      $("modal-body").innerHTML = `<p class="notice notice-error">Could not load vector details: ${esc(err.message)}</p>`;
    }
  }

  function closeModal() {
    if ($("modal-backdrop").hidden) return;
    state.modalVectorName = null;
    $("modal-backdrop").hidden = true;
    document.body.style.overflow = "";
    const previous = state.modalPreviousFocus;
    state.modalPreviousFocus = null;
    if (previous && typeof previous.focus === "function") {
      try {
        previous.focus();
      } catch (err) {
        // Ignore focus restoration errors.
      }
    }
  }

  // ---------------------------------------------------------------------
  // Playground / SSE
  // ---------------------------------------------------------------------

  function setPlaygroundMode(mode) {
    state.playgroundMode = mode === "completion" ? "completion" : "chat";
    const buttons = $("playground-mode-group").querySelectorAll("button[data-mode]");
    for (const button of buttons) {
      const active = button.dataset.mode === state.playgroundMode;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    }
    const isChat = state.playgroundMode === "chat";
    $("playground-system-field").hidden = !isChat;
    $("playground-prompt-label").textContent = isChat
      ? "User message"
      : "Raw completion prompt";
    $("playground-prompt").placeholder = isChat
      ? "Ask the local model something…"
      : "Prompt text to continue (raw tokenizer, no chat template)…";
  }

  function updatePlaygroundButtons() {
    const running = state.playground.running;
    $("send-button").disabled = running;
    $("send-button").textContent = running ? "Generating…" : "Send request";
    $("stop-button").hidden = !running;
  }

  function resetPlaygroundOutput() {
    const out = $("playground-output");
    out.textContent = "";
    out.classList.remove("is-placeholder", "is-error");
    state.playground.reasonEl = null;
    state.playground.replyEl = null;
    state.playground.stopSuffix = false;
    $("playground-finish").textContent = "";
    $("playground-usage").textContent = "";
    $("playground-request-meta").textContent = "";
  }

  // Reasoning and reply share the single output box: the reasoning is an
  // italic <span>, then a blank line, then the reply span.
  function appendPlaygroundText(channel, piece) {
    if (!piece) return null;
    const out = $("playground-output");
    if (channel === "reasoning") {
      if (!state.playground.reasonEl) {
        const span = document.createElement("span");
        span.className = "reasoning-text";
        out.appendChild(span);
        state.playground.reasonEl = span;
      }
      state.playground.reasonEl.textContent += piece;
      return out;
    }
    if (!state.playground.replyEl) {
      if (state.playground.reasonEl) {
        out.appendChild(document.createTextNode("\n\n"));
      }
      const span = document.createElement("span");
      out.appendChild(span);
      state.playground.replyEl = span;
    }
    state.playground.replyEl.textContent += piece;
    return out;
  }

  async function consumeSSE(response, onEvent) {
    if (!response.body) {
      throw new Error("Streaming response body is unavailable.");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const processBlock = (block) => {
      const lines = block.split(/\r?\n/);
      const dataLines = [];
      for (const line of lines) {
        if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).replace(/^ /, ""));
        }
      }
      if (!dataLines.length) return false;
      const data = dataLines.join("\n");
      if (data.trim() === "[DONE]") return true;
      let event;
      try {
        event = JSON.parse(data);
      } catch (err) {
        return false;
      }
      onEvent(event);
      return false;
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        while (true) {
          const match = buffer.match(/\r?\n\r?\n/);
          if (!match) break;
          const index = match.index;
          const block = buffer.slice(0, index);
          buffer = buffer.slice(index + match[0].length);
          if (processBlock(block)) {
            return;
          }
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        processBlock(buffer);
      }
    } finally {
      try {
        await reader.cancel();
      } catch (err) {
        // Already closed.
      }
    }
  }

  function setPlaygroundOutputPlaceholder(text) {
    const out = $("playground-output");
    out.textContent = text;
    out.classList.add("is-placeholder");
    out.classList.remove("is-error");
  }

  async function sendPlaygroundRequest() {
    if (state.playground.running) return;
    const promptEl = $("playground-prompt");
    const prompt = promptEl.value;
    if (!prompt.trim()) {
      promptEl.classList.add("is-invalid");
      promptEl.focus();
      toast("Enter a prompt first.", "warn");
      return;
    }
    promptEl.classList.remove("is-invalid");

    const mode = state.playgroundMode;
    const endpoint =
      mode === "chat" ? "/v1/chat/completions" : "/v1/completions";
    const stream = $("playground-stream").checked;
    const payload = {};
    if (state.status && state.status.model && state.status.model.model_id) {
      payload.model = state.status.model.model_id;
    }
    if (mode === "chat") {
      const messages = [];
      const system = $("playground-system").value.trim();
      if (system) messages.push({ role: "system", content: system });
      messages.push({ role: "user", content: prompt });
      payload.messages = messages;
    } else {
      payload.prompt = prompt;
    }
    payload.stream = stream;
    if (stream) payload.stream_options = { include_usage: true };
    // Steering is not sent per request: the server applies the saved steering
    // workspace to every request as its base steering.

    resetPlaygroundOutput();
    setPlaygroundOutputPlaceholder(stream ? "Connecting…" : "Generating…");
    $("playground-finish").textContent = stream ? "streaming…" : "generating…";

    state.playground.running = true;
    state.playground.follow = true;
    const controller = new AbortController();
    state.playground.controller = controller;
    state.playground.requestId = null;
    updatePlaygroundButtons();

    let requestId = null;
    try {
      await flushSteeringSave();
      let response;
      try {
        response = await fetch(endpoint, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: "Bearer local",
          },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });
      } catch (err) {
        if (err && err.name === "AbortError") throw err;
        throw new Error(`Cannot reach server: ${err.message || err}`);
      }

      if (!response.ok) {
        const message = await responseErrorMessage(response);
        throw new Error(message);
      }

      requestId = response.headers.get("X-Request-Id");
      state.playground.requestId = requestId;
      $("playground-request-meta").textContent = requestId
        ? `request ${requestId}`
        : "";

      if (stream) {
        if (requestId) setLiveTarget(requestId);
        let text = "";
        let reasonText = "";
        let finishReason = null;
        let usage = null;
        let firstChunk = true;

        await consumeSSE(response, (event) => {
          if (event && event.error) {
            throw new Error(
              (event.error && event.error.message) || JSON.stringify(event.error)
            );
          }
          if (event && event.usage) usage = event.usage;
          const choices = event && event.choices;
          if (!Array.isArray(choices) || !choices.length) return;
          const choice = choices[0];
          if (choice.finish_reason) finishReason = choice.finish_reason;
          let piece = "";
          let channel = "content";
          if (mode === "chat") {
            const delta = choice.delta || {};
            if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
              piece = delta.reasoning_content;
              channel = "reasoning";
            } else {
              piece = typeof delta.content === "string" ? delta.content : "";
            }
          } else {
            piece = typeof choice.text === "string" ? choice.text : "";
          }
          if (!piece) return;
          if (firstChunk) {
            const out = $("playground-output");
            out.textContent = "";
            out.classList.remove("is-placeholder", "is-error");
            firstChunk = false;
          }
          const target = appendPlaygroundText(channel, piece);
          if (channel === "reasoning") {
            reasonText += piece;
          } else {
            text += piece;
          }
          // Only keep the view pinned to the bottom while the user is
          // following the stream; scrolling up detaches until they
          // scroll back to the bottom (see the scroll listeners in init).
          if (target && state.playground.follow) {
            target.scrollTop = target.scrollHeight;
          }
        });

        if (!text && !reasonText) {
          setPlaygroundOutputPlaceholder("(empty response)");
        }
        $("playground-finish").textContent = finishReason
          ? `finish: ${finishReason}`
          : "finish: —";
        $("playground-usage").textContent = usage
          ? `tokens: ${usage.prompt_tokens} in / ${usage.completion_tokens} out`
          : "";
      } else {
        let body;
        try {
          body = await response.json();
        } catch (err) {
          throw new Error("Server returned an invalid JSON response.");
        }
        const choice = body.choices && body.choices[0];
        const message = mode === "chat" ? choice && choice.message : null;
        const reasoning = message && message.reasoning_content;
        const text = mode === "chat" ? message && message.content : choice && choice.text;
        const out = $("playground-output");
        out.textContent = "";
        out.classList.remove("is-placeholder", "is-error");
        appendPlaygroundText("reasoning", reasoning || "");
        appendPlaygroundText("content", text || "");
        if (!reasoning && !text) {
          setPlaygroundOutputPlaceholder("(empty response)");
        }
        const finishReason = choice && choice.finish_reason;
        $("playground-finish").textContent = finishReason
          ? `finish: ${finishReason}`
          : "finish: —";
        const usage = body.usage;
        $("playground-usage").textContent = usage
          ? `tokens: ${usage.prompt_tokens} in / ${usage.completion_tokens} out`
          : "";
      }
    } catch (err) {
      const out = $("playground-output");
      if (err && err.name === "AbortError") {
        if (!out.textContent || out.classList.contains("is-placeholder")) {
          setPlaygroundOutputPlaceholder("[Request stopped]");
        } else if (!state.playground.stopSuffix) {
          state.playground.stopSuffix = true;
          out.appendChild(document.createTextNode("\n\n[stopped by user]"));
        }
        $("playground-finish").textContent = "stopped by user";
      } else {
        const message = (err && err.message) || String(err);
        const hasPartial =
          out.textContent && !out.classList.contains("is-placeholder");
        if (hasPartial) {
          out.textContent += `\n\n[error: ${message}]`;
          out.classList.add("is-error");
        } else {
          out.textContent = `Error: ${message}`;
          out.classList.remove("is-placeholder");
          out.classList.add("is-error");
        }
        $("playground-finish").textContent = "error";
        toast(message, "error");
      }
    } finally {
      const finishedTarget =
        state.liveTargetId && state.liveTargetId === state.playground.requestId;
      state.playground.running = false;
      state.playground.controller = null;
      updatePlaygroundButtons();
      if (finishedTarget) {
        setLiveTarget("");
      }
      refreshStatusQuietly();
    }
  }

  // ---------------------------------------------------------------------
  // Overall data loading and polling
  // ---------------------------------------------------------------------

  async function refreshStatusQuietly() {
    try {
      await pollStatus();
    } catch (err) {
      // pollStatus handles errors internally
    }
  }

  async function pollStatus() {
    if (state.restarting || state.statusInFlight) return null;
    state.statusInFlight = true;
    try {
      const data = await api("/api/status");
      setOffline(false);
      applyStatusData(data);
      return data;
    } catch (err) {
      setOffline(true, err.message);
      return null;
    } finally {
      state.statusInFlight = false;
    }
  }

  function renderAll() {
    populateServerForm();
    populateGenerationForm();
    syncVectorFormatOptions();
    initializeSteeringFromSettings();
    renderStatusCard();
    renderRestartIndicators();
    renderSteering();
    renderRequests();
    syncLiveTargetSelect();
    updatePlaygroundDefaults();
    updatePlaygroundButtons();
    setPlaygroundMode(state.playgroundMode);
    state.initialized = true;
  }

  async function refreshEverything() {
    if (state.loadingAll || state.restarting) return;
    state.loadingAll = true;
    const refreshBtn = $("refresh-button");
    refreshBtn.disabled = true;
    refreshBtn.textContent = "Refreshing…";
    try {
      if (state.steeringSaveTimer) {
        clearTimeout(state.steeringSaveTimer);
        state.steeringSaveTimer = null;
        await saveSteeringDefaults();
      }
      const [statusData, settingsData, modelsData, vectorsData] =
        await Promise.all([
          api("/api/status"),
          api("/api/settings"),
          api("/api/models"),
          api("/v1/vectors"),
        ]);
      state.status = statusData;
      state.settings = settingsData.settings;
      state.active = settingsData.active;
      state.restartRequired = settingsData.restart_required || [];
      state.maxTokensLimit = Number.isInteger(settingsData.max_tokens_limit)
        ? settingsData.max_tokens_limit
        : null;
      state.models = modelsData.models || [];
      state.modelRoots = modelsData.roots || [];
      state.vectors = vectorsData.vectors || [];
      setOffline(false);
      renderAll();
      await pollStatus();
    } catch (err) {
      setOffline(true, err.message);
      toast(`Refresh failed: ${err.message}`, "error");
    } finally {
      state.loadingAll = false;
      refreshBtn.disabled = false;
      refreshBtn.textContent = "Refresh";
    }
  }

  // ---------------------------------------------------------------------
  // Restart flow
  // ---------------------------------------------------------------------

  function computeTargetOrigin(target) {
    const rawHost = String((target && target.host) || "127.0.0.1").trim();
    const port = Number(target && target.port) || 8000;
    let host = rawHost;
    if (host === "0.0.0.0") {
      host = window.location.hostname || "127.0.0.1";
    } else if (host === "::" || host === "[::]") {
      host = window.location.hostname || "[::1]";
    }
    if (host.includes(":") && !host.startsWith("[")) {
      host = `[${host}]`;
    }
    const protocol = window.location.protocol === "https:" ? "https:" : "http:";
    return `${protocol}//${host}:${port}`;
  }

  function confirmRestart() {
    const active =
      (state.status &&
        Array.isArray(state.status.active_requests) &&
        state.status.active_requests.length) ||
      0;
    if (active > 0) {
      return window.confirm(
        `Restarting the server will interrupt ${active} active request${
          active === 1 ? "" : "s"
        } and reload the model. Continue?`
      );
    }
    return true;
  }

  async function requestRestartViaUi() {
    if (state.restarting) return;
    const oldBootId = state.status && state.status.boot_id;
    let response;
    try {
      response = await api("/api/server/restart", { method: "POST" });
    } catch (err) {
      toast(`Restart failed: ${err.message}`, "error");
      return;
    }

    state.restarting = true;
    const target = response.target || {
      host: state.settings && state.settings.server.host,
      port: state.settings && state.settings.server.port,
    };
    const targetOrigin = computeTargetOrigin(target);
    $("restart-spinner").hidden = false;
    $("restart-title").textContent = "Restarting server…";
    $("restart-message").textContent =
      "Stopping the old process and loading the model with saved settings. This can take 20–60 seconds.";
    $("restart-target").textContent = targetOrigin;
    $("restart-link").hidden = true;
    $("restart-overlay").hidden = false;

    const started = Date.now();
    while (Date.now() - started < RESTART_TIMEOUT_MS) {
      await sleep(1000);
      try {
        const resp = await fetch(`${targetOrigin}/api/status`, {
          cache: "no-store",
        });
        if (resp.ok) {
          const data = await resp.json();
          if (
            data &&
            data.status === "ok" &&
            (!oldBootId || data.boot_id !== oldBootId)
          ) {
            const newOrigin = new URL(targetOrigin).origin;
            if (newOrigin !== window.location.origin) {
              window.location.href = `${targetOrigin}/`;
            } else {
              window.location.reload();
            }
            return;
          }
        }
      } catch (err) {
        // The old server is shutting down or the new one is still loading.
      }
    }

    $("restart-spinner").hidden = true;
    $("restart-title").textContent = "Could not confirm the restarted server";
    $("restart-message").textContent =
      "The server may still be loading, failed to start, or moved to an address this browser cannot reach. Check the terminal output, or open the target URL below.";
    const link = $("restart-link");
    link.href = `${targetOrigin}/`;
    link.textContent = `Open ${targetOrigin}`;
    link.hidden = false;
    state.restarting = false;
  }

  // ---------------------------------------------------------------------
  // Steering term event handlers
  // ---------------------------------------------------------------------

  function updateTermScaleRange(term, numberInput) {
    const range = numberInput
      .closest(".term-scale-controls")
      .querySelector("input[data-term-range]");
    if (!range) return;
    const max = Math.max(10, Math.ceil(Math.abs(term.scale) / 5) * 5);
    range.min = String(-max);
    range.max = String(max);
    range.value = String(term.scale);
  }

  function handleTermInput(event) {
    const target = event.target;
    if (!(target instanceof HTMLElement)) return;
    const row = target.closest("[data-term-id]");
    if (!row) return;
    const term = findTermById(row.dataset.termId);
    if (!term) return;

    if (target.matches("input[data-term-scale]")) {
      const raw = target.value.trim();
      if (raw === "" || raw === "-" || raw === "+" || raw === ".") return;
      const parsed = parseScale(raw);
      if (!parsed.ok) {
        target.classList.add("is-invalid");
        return;
      }
      target.classList.remove("is-invalid");
      term.scale = parsed.value;
      updateTermScaleRange(term, target);
      setSaveStatus("steering-save-status", "Unsaved changes", "");
      steeringEditedAfterChange();
      renderSteeringDependentViews();
      return;
    }

    if (target.matches("input[data-term-range]")) {
      const value = Number(target.value);
      if (!Number.isFinite(value)) return;
      const numberInput = row.querySelector("input[data-term-scale]");
      if (numberInput) {
        numberInput.value = value.toFixed(1).replace(/\.0$/, "");
        numberInput.classList.remove("is-invalid");
      }
      term.scale = value;
      setSaveStatus("steering-save-status", "Unsaved changes", "");
      steeringEditedAfterChange();
      renderSteeringDependentViews();
    }
  }

  function handleTermChange(event) {
    const target = event.target;
    if (!(target instanceof HTMLElement)) return;
    const row = target.closest("[data-term-id]");
    if (!row) return;
    const term = findTermById(row.dataset.termId);
    if (!term) return;

    if (target.matches("input[data-term-scale]")) {
      const parsed = parseScale(target.value);
      if (!parsed.ok) {
        target.value = fmtNumber(term.scale, 4);
        target.classList.remove("is-invalid");
        updateTermScaleRange(term, target);
        toast(parsed.error, "warn");
      } else if (parsed.value !== term.scale) {
        term.scale = parsed.value;
        target.value = fmtNumber(term.scale, 4);
        target.classList.remove("is-invalid");
        updateTermScaleRange(term, target);
        setSaveStatus("steering-save-status", "Unsaved changes", "");
        steeringEditedAfterChange();
        renderSteeringDependentViews();
      } else {
        target.value = fmtNumber(term.scale, 4);
      }
      return;
    }

    if (target.matches("input[data-term-layers]")) {
      const parsed = parseLayersText(target.value);
      if (!parsed.ok) {
        target.classList.add("is-invalid");
        target.title = parsed.error;
        toast(parsed.error, "error");
        return;
      }
      target.classList.remove("is-invalid");
      target.title = "";
      term.layers = parsed.layers;
      target.value = formatLayers(term.layers);
      setSaveStatus("steering-save-status", "Unsaved changes", "");
      steeringEditedAfterChange();
      renderSteeringDependentViews();
    }
  }

  function handleTermClick(event) {
    const target = event.target;
    if (!(target instanceof HTMLElement)) return;
    const button = target.closest("button[data-remove-term]");
    if (!button) return;
    const row = button.closest("[data-term-id]");
    if (!row) return;
    const id = row.dataset.termId;
    const before = state.steering.terms.length;
    state.steering.terms = state.steering.terms.filter(
      (term) => String(term._id) !== String(id)
    );
    if (state.steering.terms.length !== before) structureChanged();
  }

  // ---------------------------------------------------------------------
  // Event bindings
  // ---------------------------------------------------------------------

  function bindEvents() {
    window.addEventListener("beforeunload", () => {
      if (state.steeringSaveTimer) {
        clearTimeout(state.steeringSaveTimer);
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !$("modal-backdrop").hidden) {
        closeModal();
      }
    });

    $("refresh-button").addEventListener("click", () => {
      refreshEverything();
    });

    $("top-restart-button").addEventListener("click", async () => {
      if (!confirmRestart()) return;
      await requestRestartViaUi();
    });

    $("server-form").addEventListener("submit", (event) => {
      event.preventDefault();
      saveServerSettings(false);
    });
    for (const id of [
      "model-id",
      "server-host",
      "server-port",
      "model-path",
    ]) {
      $(id).addEventListener("input", () => {
        markServerDirty();
        $(id).classList.remove("is-invalid");
        if (id === "model-path") updateModelHint();
      });
    }
    $("model-select").addEventListener("change", () => {
      const value = $("model-select").value;
      if (value) {
        $("model-path").value = value;
        markServerDirty();
      }
      updateModelHint();
    });
    $("save-server-button").addEventListener("click", () => {
      saveServerSettings(false);
    });
    $("save-restart-button").addEventListener("click", () => {
      saveServerSettings(true);
    });
    $("save-roots-button").addEventListener("click", () => {
      saveModelRoots();
    });

    $("generation-form").addEventListener("submit", (event) => {
      event.preventDefault();
      saveGenerationDefaults();
    });
    $("reset-generation-button").addEventListener("click", () => {
      populateGenerationForm();
    });
    for (const id of [
      "gen-temperature",
      "gen-top-p",
      "gen-top-k",
      "gen-min-p",
      "gen-repetition-penalty",
      "gen-presence-penalty",
      "gen-frequency-penalty",
      "gen-max-tokens",
      "gen-enable-thinking",
    ]) {
      const el = $(id);
      const evt = el.type === "checkbox" ? "change" : "input";
      el.addEventListener(evt, () => {
        if (el.type !== "checkbox") el.classList.remove("is-invalid");
        markGenerationDirty();
      });
    }

    $("steering-scope").addEventListener("change", () => {
      state.steering.scope = $("steering-scope").value;
      syncSteeringKField();
      setSaveStatus("steering-save-status", "Unsaved changes", "");
      updateSteeringSummary();
      updatePlaygroundSteeringInfo();
      steeringEditedAfterChange();
    });
    $("steering-k").addEventListener("input", () => {
      const el = $("steering-k");
      const raw = el.value.trim();
      el.classList.remove("is-invalid");
      if (!/^\d+$/.test(raw)) {
        el.classList.add("is-invalid");
        return;
      }
      const value = Number(raw);
      if (!Number.isInteger(value) || value < 1 || value > 4096) {
        el.classList.add("is-invalid");
        return;
      }
      state.steering.decodeTokens = value;
      setSaveStatus("steering-save-status", "Unsaved changes", "");
      updatePlaygroundSteeringInfo();
      steeringEditedAfterChange();
    });
    $("steering-k").addEventListener("change", () => {
      const el = $("steering-k");
      el.value = String(state.steering.decodeTokens);
      el.classList.remove("is-invalid");
    });
    $("steering-terms").addEventListener("input", handleTermInput);
    $("steering-terms").addEventListener("change", handleTermChange);
    $("steering-terms").addEventListener("click", handleTermClick);

    $("add-vector-select").addEventListener("change", () => {
      const chosen = state.vectors.find(
        (item) => item.name === $("add-vector-select").value
      );
      $("add-term-button").disabled = !chosen || !vectorCompatible(chosen);
    });
    $("add-term-button").addEventListener("click", addVectorTermFromSelect);
    $("deinject-all-button").addEventListener("click", () => {
      if (!state.steering.terms.length) return;
      state.steering.terms = [];
      structureChanged();
    });

    $("live-auto-apply").addEventListener("change", () => {
      state.liveAutoApply = $("live-auto-apply").checked;
      if (state.liveTargetId) {
        if (state.liveAutoApply) {
          setLiveStatus(
            `Targeting ${state.liveTargetId}. Steering edits apply on the next decode forward automatically.`,
            "info"
          );
        } else {
          setLiveStatus(
            `Targeting ${state.liveTargetId}. Click "Apply now" to send steering edits.`,
            "info"
          );
        }
      }
    });
    $("live-target-select").addEventListener("change", () => {
      setLiveTarget($("live-target-select").value);
    });
    $("apply-live-button").addEventListener("click", () => {
      clearTimeout(state.livePatchTimer);
      state.livePatchTimer = null;
      applyLivePatch(true);
    });

    $("playground-mode-group").addEventListener("click", (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const button = target.closest("button[data-mode]");
      if (!button) return;
      setPlaygroundMode(button.dataset.mode);
    });
    $("send-button").addEventListener("click", sendPlaygroundRequest);
    $("playground-output").addEventListener("scroll", () => {
      const el = $("playground-output");
      const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 8;
      // Programmatic pinning lands at the bottom (follow stays true);
      // a user scroll upward detaches auto-scroll until they return.
      state.playground.follow = atBottom;
    });
    $("stop-button").addEventListener("click", () => {
      if (state.playground.controller) {
        state.playground.controller.abort();
      }
    });
    $("playground-prompt").addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        sendPlaygroundRequest();
      }
    });
    $("playground-prompt").addEventListener("input", () => {
      $("playground-prompt").classList.remove("is-invalid");
    });

    $("vector-format").addEventListener("change", syncVectorFormatOptions);
    $("vector-form").addEventListener("submit", createVector);
    for (const id of ["vector-name", "vector-positive", "vector-negative"]) {
      $(id).addEventListener("input", () => {
        $(id).classList.remove("is-invalid");
      });
    }
    $("vector-list").addEventListener("click", (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const button = target.closest("button[data-action]");
      if (!button) return;
      const name = button.dataset.name;
      const action = button.dataset.action;
      if (action === "inject") injectVector(name);
      else if (action === "deinject") deinjectVector(name);
      else if (action === "view") openVectorModal(name);
      else if (action === "delete") deleteVector(name);
    });

    $("active-requests").addEventListener("click", (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const button = target.closest("button[data-request-target]");
      if (!button) return;
      setLiveTarget(button.dataset.requestTarget);
    });

    $("modal-close").addEventListener("click", closeModal);
    $("modal-backdrop").addEventListener("click", (event) => {
      if (event.target === $("modal-backdrop")) closeModal();
    });
  }

  // ---------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------

  async function boot() {
    bindEvents();
    setPlaygroundMode("chat");
    await refreshEverything();
    if (!state.pollTimer) {
      state.pollTimer = setInterval(() => {
        if (!state.restarting && state.initialized) {
          pollStatus();
        }
      }, POLL_INTERVAL_MS);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
