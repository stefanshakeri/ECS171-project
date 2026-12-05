/* Local stand-in for the claude.ai page runtime, used only by webapp/local_artifact.py.
   It gives the page the same `claude.use("sample")` function it gets on claude.ai, backed by
   this server's POST /api/sample (the Claude API, with the key from .env). Nothing else in
   the page changes. */
(function () {
  "use strict";
  if (window.claude) return;  // a real runtime is present: leave it alone

  const LOCAL_NOTE = "Claude runs through this server's Claude API key (ANTHROPIC_API_KEY in .env), so each trial spends a little of its credit. Claude thinks before it answers, so a trial can take 10–60 seconds.";

  async function sample(input, opts) {
    opts = opts || {};
    let res;
    try {
      res = await fetch("api/sample", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: opts.signal,
        body: JSON.stringify({ input, model: opts.model, effort: opts.effort }),
      });
    } catch (e) {
      if (e && e.name === "AbortError") throw { code: "cancelled", message: "Cancelled" };
      throw { code: "unavailable", message: String(e) };
    }
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      throw { code: j.error || "unavailable", message: j.message || res.statusText };
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "", last = null;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
          if (!line.trim()) continue;
          last = JSON.parse(line);
          if (last.error) throw { code: last.error, message: last.message, text: last.text };
          if (!last.done && opts.onText) opts.onText({ text: last.text });
        }
      }
    } catch (e) {
      if (e && e.name === "AbortError") throw { code: "cancelled", message: "Cancelled" };
      throw e;
    }
    if (!last || !last.done) throw { code: "unavailable", message: "The reply ended early" };
    return { text: last.text, truncated: !!last.truncated, modelApplied: last.model, modelTierApplied: null };
  }

  let ready = null;
  window.claude = Object.freeze({
    use(name) {
      if (name !== "sample") return Promise.resolve(null);
      ready = ready || fetch("api/local-config").then((r) => r.json()).then((cfg) => {
        if (!cfg.llm_available) return null;
        // The page then writes its claude.ai note; swap in one that matches this setup.
        setTimeout(() => { const n = document.getElementById("r-note"); if (n) n.textContent = LOCAL_NOTE; }, 0);
        return sample;
      }).catch(() => null);
      return ready;
    },
  });
})();
