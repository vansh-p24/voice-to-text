/* Embeddable voice-to-text widget (Shadow DOM isolated, zero dependencies).

   Inline mode (default — styled pill right after target input/textarea):
     <script src="https://YOUR-SERVER/voice.js" data-target="#msg"></script>

   Floating mode (bottom-right mic button over any page; uses data-target or last focused field):
     <script src="https://YOUR-SERVER/voice.js" data-mode="floating" data-position="bottom-right"></script>

   Optional attributes:
     data-api="https://YOUR-SITE/api/transcribe"  (recommended: your backend proxy so no key is exposed)
     data-key="..."                               (optional API key; omit when using a backend proxy)
     data-language="hi"                           (ISO code, empty = auto-detect)
     data-engine="auto"                           (auto | whisper | indic)
     data-task="transcribe"                       (transcribe | translate)
     data-mode="inline"                           (inline | floating)
     data-position="bottom-right"                 (floating only: bottom-right | bottom-left)
     data-theme="auto"                            (auto | light | dark)
     data-label="Speak"                           (button label text)
     data-timeout-ms="60000"                      (fetch timeout)
     data-max-seconds="120"                       (max recording length)
*/
(() => {
  const script = document.currentScript;
  if (!script) {
    console.error("voice.js: document.currentScript is unavailable (avoid type='module' or dynamic async loading).");
    return;
  }

  const ds = script.dataset;
  const key = ds.key || "";
  const targetSelector = ds.target || "";
  const mode = (ds.mode || "inline").trim().toLowerCase() === "floating" ? "floating" : "inline";
  const position = (ds.position || "bottom-right").trim().toLowerCase() === "bottom-left" ? "bottom-left" : "bottom-right";
  const rawTheme = (ds.theme || "auto").trim().toLowerCase();
  const theme = ["light", "dark", "auto"].includes(rawTheme) ? rawTheme : "auto";
  const language = (ds.language || "").trim();
  const engine = (ds.engine || "").trim().toLowerCase();
  const task = (ds.task || "").trim().toLowerCase();
  const label = (ds.label || "Speak").trim() || "Speak";
  const api = ds.api || new URL("/v1/transcribe", script.src).href;
  const timeoutMs = Number(ds.timeoutMs) > 0 ? Number(ds.timeoutMs) : 60000;
  const maxSeconds = Number(ds.maxSeconds) > 0 ? Number(ds.maxSeconds) : 120;

  if (mode === "inline" && !targetSelector) {
    console.error("voice.js: missing required data-target attribute for inline mode.");
    return;
  }

  const MIC_SVG =
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="9" y="2" width="6" height="12" rx="3"></rect>' +
    '<path d="M5 10a7 7 0 0 0 14 0"></path>' +
    '<line x1="12" y1="17" x2="12" y2="21"></line>' +
    '<line x1="8" y1="21" x2="16" y2="21"></line>' +
    "</svg>";

  const STOP_SVG =
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true">' +
    '<rect x="5" y="5" width="14" height="14" rx="2.5"></rect>' +
    "</svg>";

  const SPIN_SVG =
    '<svg class="vtt-spin" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="9" opacity="0.25"></circle>' +
    '<path d="M21 12a9 9 0 0 0-9-9" stroke-linecap="round"></path>' +
    "</svg>";

  const STYLES = `
    :host {
      --vtt-bg: #ffffff;
      --vtt-fg: #0f172a;
      --vtt-border: #cbd5e1;
      --vtt-hover: #f1f5f9;
      --vtt-muted: #475569;
      --vtt-accent: #0284c7;
      --vtt-accent-fg: #ffffff;
      --vtt-rec: #dc2626;
      --vtt-rec-bg: #fef2f2;
      --vtt-shadow: 0 2px 8px rgba(15, 23, 42, 0.12);
      --vtt-fab-shadow: 0 10px 26px rgba(15, 23, 42, 0.24);
      all: initial;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      font-size: 14px;
      line-height: 1.4;
      color: var(--vtt-fg);
      display: inline-block;
    }
    @media (prefers-color-scheme: dark) {
      :host([data-theme="auto"]) {
        --vtt-bg: #1e293b;
        --vtt-fg: #f1f5f9;
        --vtt-border: #475569;
        --vtt-hover: #334155;
        --vtt-muted: #cbd5e1;
        --vtt-rec: #ef4444;
        --vtt-rec-bg: rgba(239, 68, 68, 0.18);
        --vtt-shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
        --vtt-fab-shadow: 0 12px 28px rgba(0, 0, 0, 0.45);
      }
    }
    :host([data-theme="dark"]) {
      --vtt-bg: #1e293b;
      --vtt-fg: #f1f5f9;
      --vtt-border: #475569;
      --vtt-hover: #334155;
      --vtt-muted: #cbd5e1;
      --vtt-rec: #ef4444;
      --vtt-rec-bg: rgba(239, 68, 68, 0.18);
      --vtt-shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
      --vtt-fab-shadow: 0 12px 28px rgba(0, 0, 0, 0.45);
    }
    :host([data-mode="floating"]) {
      position: fixed;
      bottom: 20px;
      z-index: 2147483000;
      display: block;
    }
    :host([data-mode="floating"][data-position="bottom-right"]) { right: 20px; }
    :host([data-mode="floating"][data-position="bottom-left"]) { left: 20px; }

    .vtt-wrap {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      vertical-align: middle;
    }
    :host([data-mode="floating"]) .vtt-wrap {
      flex-direction: column;
      align-items: flex-end;
    }
    :host([data-mode="floating"][data-position="bottom-left"]) .vtt-wrap {
      align-items: flex-start;
    }

    .vtt-btn {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 7px 14px;
      border-radius: 999px;
      border: 1px solid var(--vtt-border);
      background: var(--vtt-bg);
      color: var(--vtt-fg);
      font: inherit;
      font-weight: 600;
      font-size: 13.5px;
      cursor: pointer;
      box-shadow: var(--vtt-shadow);
      transition: background 140ms ease, border-color 140ms ease, transform 100ms ease, color 140ms ease;
      user-select: none;
    }
    :host([data-mode="floating"]) .vtt-btn {
      padding: 11px 18px;
      font-size: 14px;
      background: var(--vtt-accent);
      border-color: var(--vtt-accent);
      color: var(--vtt-accent-fg);
      box-shadow: var(--vtt-fab-shadow);
    }
    .vtt-btn:hover:not(:disabled) { background: var(--vtt-hover); }
    :host([data-mode="floating"]) .vtt-btn:hover:not(:disabled) {
      filter: brightness(1.06);
      background: var(--vtt-accent);
    }
    .vtt-btn:active:not(:disabled) { transform: scale(0.97); }
    .vtt-btn:focus-visible { outline: 2px solid var(--vtt-accent); outline-offset: 2px; }
    .vtt-btn:disabled { opacity: 0.65; cursor: not-allowed; }

    .vtt-btn.recording,
    :host([data-mode="floating"]) .vtt-btn.recording {
      background: var(--vtt-rec-bg);
      border-color: var(--vtt-rec);
      color: var(--vtt-rec);
      animation: vtt-pulse 1.4s ease-in-out infinite;
    }
    :host([data-mode="floating"]) .vtt-btn.recording {
      background: var(--vtt-rec);
      color: #fff;
    }

    .vtt-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
      display: none;
    }
    .vtt-btn.recording .vtt-dot { display: inline-block; }

    .vtt-status {
      font-size: 12.5px;
      color: var(--vtt-muted);
      min-height: 1em;
    }
    .vtt-status.error { color: var(--vtt-rec); }
    :host([data-mode="floating"]) .vtt-status:not(:empty) {
      background: var(--vtt-bg);
      border: 1px solid var(--vtt-border);
      border-radius: 10px;
      padding: 6px 10px;
      max-width: 280px;
      box-shadow: var(--vtt-shadow);
      word-break: break-word;
    }

    .vtt-toast {
      background: var(--vtt-bg);
      color: var(--vtt-fg);
      border: 1px solid var(--vtt-border);
      border-radius: 10px;
      padding: 10px 12px;
      max-width: 300px;
      box-shadow: var(--vtt-fab-shadow);
      font-size: 13px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .vtt-toast-actions {
      display: flex;
      gap: 8px;
      justify-content: flex-end;
    }
    .vtt-toast-btn {
      font: inherit;
      font-size: 12px;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 6px;
      border: 1px solid var(--vtt-border);
      background: transparent;
      color: var(--vtt-fg);
      cursor: pointer;
    }
    .vtt-toast-btn:hover { background: var(--vtt-hover); }

    @keyframes vtt-pulse {
      0%, 100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.35); }
      50% { box-shadow: 0 0 0 6px rgba(220, 38, 38, 0); }
    }
    .vtt-spin { animation: vtt-rotate 0.8s linear infinite; }
    @keyframes vtt-rotate { to { transform: rotate(360deg); } }
  `;

  function filenameForMime(mime) {
    const m = (mime || "").toLowerCase();
    if (m.includes("webm")) return "audio.webm";
    if (m.includes("mp4") || m.includes("m4a") || m.includes("aac")) return "audio.mp4";
    if (m.includes("ogg")) return "audio.ogg";
    if (m.includes("wav")) return "audio.wav";
    return "audio";
  }

  function formatTime(sec) {
    const s = Math.max(0, Math.floor(sec));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }

  function isEditable(el) {
    if (!el || el.nodeType !== 1) return false;
    const tag = el.tagName;
    if (tag === "TEXTAREA" && !el.disabled && !el.readOnly) return true;
    if (tag === "INPUT" && !el.disabled && !el.readOnly) {
      const t = (el.type || "text").toLowerCase();
      return ["text", "search", "email", "url", "tel", "password"].includes(t);
    }
    return Boolean(el.isContentEditable);
  }

  function insertText(el, text) {
    if (el.isContentEditable) {
      const sep = el.textContent ? " " : "";
      el.textContent = (el.textContent || "") + sep + text;
    } else {
      const sep = el.value ? " " : "";
      el.value = (el.value || "") + sep + text;
    }
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }

  function init() {
    let fixedTarget = null;
    if (targetSelector) {
      fixedTarget = document.querySelector(targetSelector);
      if (!fixedTarget && mode === "inline") {
        console.error("voice.js: target not found:", targetSelector);
        return;
      }
    }

    let lastFocused = null;
    if (mode === "floating" && !fixedTarget) {
      document.addEventListener(
        "focusin",
        (e) => {
          if (isEditable(e.target)) lastFocused = e.target;
        },
        true
      );
    }

    // Build Shadow DOM host
    const host = document.createElement("span");
    host.setAttribute("data-mode", mode);
    host.setAttribute("data-position", position);
    host.setAttribute("data-theme", theme);
    const shadow = host.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = STYLES;
    shadow.appendChild(style);

    const wrap = document.createElement("span");
    wrap.className = "vtt-wrap";

    const toastSlot = document.createElement("div");
    const status = document.createElement("span");
    status.className = "vtt-status";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "vtt-btn";
    btn.setAttribute("aria-label", label);
    btn.setAttribute("aria-pressed", "false");

    const iconSpan = document.createElement("span");
    iconSpan.style.display = "inline-flex";
    const dotSpan = document.createElement("span");
    dotSpan.className = "vtt-dot";
    const textSpan = document.createElement("span");
    btn.append(iconSpan, dotSpan, textSpan);

    if (mode === "floating") {
      wrap.append(toastSlot, status, btn);
      document.body.appendChild(host);
    } else {
      wrap.append(btn, status);
      fixedTarget.after(host);
    }
    shadow.appendChild(wrap);

    function setStatus(text, isError = false) {
      status.textContent = text;
      status.classList.toggle("error", Boolean(isError));
    }

    function showToast(text) {
      toastSlot.innerHTML = "";
      const box = document.createElement("div");
      box.className = "vtt-toast";
      const p = document.createElement("div");
      p.textContent = text;
      const actions = document.createElement("div");
      actions.className = "vtt-toast-actions";
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "vtt-toast-btn";
      copyBtn.textContent = "Copy";
      copyBtn.onclick = async () => {
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.textContent = "Copied!";
        } catch {
          copyBtn.textContent = "Select & copy";
        }
      };
      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "vtt-toast-btn";
      closeBtn.textContent = "Close";
      closeBtn.onclick = () => {
        toastSlot.innerHTML = "";
      };
      actions.append(copyBtn, closeBtn);
      box.append(p, actions);
      toastSlot.appendChild(box);
    }

    let recorder = null;
    let timerId = null;
    let stopTimerId = null;
    let busy = false;

    const clearTimers = () => {
      if (timerId !== null) {
        clearInterval(timerId);
        timerId = null;
      }
      if (stopTimerId !== null) {
        clearTimeout(stopTimerId);
        stopTimerId = null;
      }
    };

    const setIdle = () => {
      clearTimers();
      busy = false;
      btn.disabled = false;
      btn.classList.remove("recording");
      btn.setAttribute("aria-pressed", "false");
      iconSpan.innerHTML = MIC_SVG;
      textSpan.textContent = label;
    };

    const setRecording = () => {
      btn.disabled = false;
      btn.classList.add("recording");
      btn.setAttribute("aria-pressed", "true");
      iconSpan.innerHTML = STOP_SVG;
      textSpan.textContent = "Stop";
    };

    const setTranscribing = () => {
      btn.disabled = true;
      btn.classList.remove("recording");
      btn.setAttribute("aria-pressed", "false");
      iconSpan.innerHTML = SPIN_SVG;
      textSpan.textContent = "Transcribing...";
    };

    setIdle();

    async function send(chunks, type) {
      const blob = new Blob(chunks, { type });
      if (!blob.size) {
        setStatus("No audio captured", true);
        setIdle();
        return;
      }

      setTranscribing();
      const controller = new AbortController();
      const abortId = setTimeout(() => controller.abort(), timeoutMs);

      try {
        const form = new FormData();
        form.append("file", blob, filenameForMime(type));
        form.append("language", language);
        if (engine) form.append("engine", engine);
        if (task) form.append("task", task);

        const headers = key ? { "X-API-Key": key } : {};
        const res = await fetch(api, {
          method: "POST",
          headers,
          body: form,
          signal: controller.signal,
        });

        const raw = await res.text();
        let body = null;
        if (raw) {
          try {
            body = JSON.parse(raw);
          } catch {
            body = null;
          }
        }

        if (!res.ok) {
          const detail = body && body.detail;
          const msg = Array.isArray(detail)
            ? detail.map((d) => d.msg || String(d)).join("; ")
            : detail || `HTTP ${res.status}`;
          throw new Error(msg);
        }
        if (!body || typeof body !== "object") {
          throw new Error("Invalid response from server");
        }

        if (body.text) {
          const targetEl = fixedTarget || (targetSelector ? document.querySelector(targetSelector) : lastFocused);
          if (targetEl && isEditable(targetEl)) {
            insertText(targetEl, body.text);
            setStatus("");
          } else {
            showToast(body.text);
            setStatus("");
          }
        } else {
          setStatus("No speech heard");
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          setStatus("Failed: Request timed out", true);
        } else {
          setStatus("Failed: " + (err && err.message ? err.message : String(err)), true);
        }
      } finally {
        clearTimeout(abortId);
      }
      setIdle();
    }

    btn.onclick = async () => {
      if (recorder && recorder.state === "recording") {
        clearTimers();
        btn.disabled = true;
        recorder.stop();
        return;
      }
      if (busy) return;
      busy = true;
      setStatus("");

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStatus("Microphone unavailable in this browser/context", true);
        setIdle();
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const chunks = [];
        const startedAt = Date.now();
        recorder = new MediaRecorder(stream);
        recorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) chunks.push(e.data);
        };
        recorder.onstop = () => {
          clearTimers();
          stream.getTracks().forEach((t) => t.stop());
          send(chunks, recorder.mimeType);
        };
        recorder.start();
        setRecording();

        const maxLabel = formatTime(maxSeconds);
        setStatus(`Recording 0:00 / ${maxLabel}`);
        timerId = setInterval(() => {
          const elapsed = (Date.now() - startedAt) / 1000;
          setStatus(`Recording ${formatTime(elapsed)} / ${maxLabel}`);
        }, 500);

        stopTimerId = setTimeout(() => {
          if (recorder && recorder.state === "recording") {
            setStatus(`Max length (${maxLabel}) reached, transcribing...`);
            btn.disabled = true;
            recorder.stop();
          }
        }, maxSeconds * 1000);
      } catch (err) {
        setStatus("Microphone unavailable: " + err.message, true);
        setIdle();
      }
    };
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
