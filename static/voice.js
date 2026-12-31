/* Embeddable voice-to-text button.
   <script src="https://YOUR-SERVER/voice.js" data-target="#msg" data-key="..."></script>
   Optional:
     data-language="hi"
     data-api="https://.../v1/transcribe"
     data-timeout-ms="60000"
     data-max-seconds="120"
   Note: When exposing publicly, point data-api at your own backend proxy and omit data-key. */
(() => {
  const script = document.currentScript;
  if (!script) {
    console.error("voice.js: document.currentScript is unavailable (avoid type='module' or dynamic async loading).");
    return;
  }

  const { key = "", target = "", language = "" } = script.dataset;
  if (!target) {
    console.error("voice.js: missing required data-target attribute.");
    return;
  }

  const api = script.dataset.api || new URL("/v1/transcribe", script.src).href;
  const timeoutMs = Number(script.dataset.timeoutMs) > 0 ? Number(script.dataset.timeoutMs) : 60000;
  const maxSeconds = Number(script.dataset.maxSeconds) > 0 ? Number(script.dataset.maxSeconds) : 120;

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

  function init() {
    const box = document.querySelector(target);
    if (!box) return console.error("voice.js: target not found:", target);

    const btn = document.createElement("button");
    btn.type = "button";
    const note = document.createElement("span");
    note.setAttribute("role", "status");
    note.style.marginLeft = "8px";
    box.after(btn, note);

    let recorder = null;
    let timerId = null;
    let stopTimerId = null;
    let busy = false;

    const clearTimers = () => {
      if (timerId !== null) { clearInterval(timerId); timerId = null; }
      if (stopTimerId !== null) { clearTimeout(stopTimerId); stopTimerId = null; }
    };

    const idle = () => {
      clearTimers();
      busy = false;
      btn.disabled = false;
      btn.textContent = "🎤 Speak";
    };
    idle();

    async function send(chunks, type) {
      const blob = new Blob(chunks, { type });
      if (!blob.size) {
        note.textContent = "No audio captured";
        idle();
        return;
      }

      btn.disabled = true;
      btn.textContent = "Transcribing...";
      const controller = new AbortController();
      const abortId = setTimeout(() => controller.abort(), timeoutMs);

      try {
        const form = new FormData();
        form.append("file", blob, filenameForMime(type));
        form.append("language", language);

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
          const msg = (body && body.detail) || `HTTP ${res.status}`;
          throw new Error(msg);
        }
        if (!body || typeof body !== "object") {
          throw new Error("Invalid response from server");
        }

        if (body.text) {
          box.value += (box.value ? " " : "") + body.text;
          box.dispatchEvent(new Event("input", { bubbles: true }));
          note.textContent = "";
        } else {
          note.textContent = "No speech heard";
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          note.textContent = "Failed: Request timed out";
        } else {
          note.textContent = "Failed: " + (err && err.message ? err.message : String(err));
        }
      } finally {
        clearTimeout(abortId);
      }
      idle();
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
      note.textContent = "";

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        note.textContent = "Microphone unavailable in this browser/context";
        idle();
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
        btn.textContent = "⏹ Stop";

        const maxLabel = formatTime(maxSeconds);
        note.textContent = `Recording 0:00 / ${maxLabel}`;
        timerId = setInterval(() => {
          const elapsed = (Date.now() - startedAt) / 1000;
          note.textContent = `Recording ${formatTime(elapsed)} / ${maxLabel}`;
        }, 500);

        stopTimerId = setTimeout(() => {
          if (recorder && recorder.state === "recording") {
            note.textContent = `Max length (${maxLabel}) reached, transcribing...`;
            btn.disabled = true;
            recorder.stop();
          }
        }, maxSeconds * 1000);
      } catch (err) {
        note.textContent = "Microphone unavailable: " + err.message;
        idle();
      }
    };
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
