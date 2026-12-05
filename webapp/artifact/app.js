/* Page logic for the browser version of the demo. Training runs in worker.js; Claude is
   asked through the page's `sample` capability, on the viewer's own Claude account. The
   prompt is the experiment's own (src/prompts/system.txt + error.txt or flag.txt), with
   the same history format and the same validation of the reply. */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const LN10 = Math.log(10);
  const COLORS = { random: "var(--random)", llm: "var(--llm)" };
  const NAMES = { random: "Random search", llm: "Claude" };
  const MODEL = "claude-opus-5-5";
  const FAILURES = {
    diverged: "Diverged: the loss became NaN or infinite",
    high_loss: "Loss ended above ln 10, worse than uniform guessing",
    below_chance: "Validation accuracy at or below 15% (chance is 10%)",
    exception: "Training crashed with an error",
    invalid_proposal: "The proposal was outside the allowed ranges or unreadable",
  };
  const SHORT_FAIL = { diverged: "diverged", high_loss: "loss > ln 10", below_chance: "at chance",
                       exception: "error", invalid_proposal: "invalid proposal" };
  const DATASET_NAMES = { mnist: "MNIST", fashion_mnist: "Fashion-MNIST" };
  let EXP = null;          // search space + prompt templates (data/experiment.json)
  let sample = null;       // Claude, when this view can ask it

  const pct = (v) => (v === null || v === undefined ? "\u2013" : (v * 100).toFixed(1) + "%");
  const num = (v) => Charts.fmt(v);
  const fmtL2 = (v) => (v === 0 ? "0 (off)" : Number(v).toExponential(1));
  const fmtCfgVal = (k, v) => (k === "learning_rate" ? String(+(+v).toPrecision(2))
    : k === "l2_penalty" ? fmtL2(+v) : String(v));
  const CFG_LABELS = { learning_rate: "lr", hidden_units: "hidden", batch_size: "batch",
                       l2_penalty: "L2", activation: "act" };

  function node(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const k in props || {}) {
      if (k === "class") e.className = props[k];
      else if (k === "text") e.textContent = props[k];
      else e.setAttribute(k, props[k]);
    }
    for (const c of kids) if (c !== null && c !== undefined) e.append(c);
    return e;
  }
  function cfgChips(cfg) {
    const wrap = node("div", { class: "cfg" });
    for (const k of Object.keys(CFG_LABELS)) {
      if (cfg && k in cfg) wrap.append(node("span", {}, node("b", { text: CFG_LABELS[k] }), fmtCfgVal(k, cfg[k])));
    }
    return wrap;
  }
  function badge(failed, type, extra) {
    if (failed) return node("span", { class: "badge fail", text: "\u2715 " + (SHORT_FAIL[type] || "failed") });
    return node("span", { class: "badge ok", text: "\u2713 " + (extra || "ok") });
  }
  function fillSelect(sel, values, label, chosen) {
    sel.replaceChildren(...values.map((v) => {
      const o = node("option", { value: v, text: label ? label(v) : v });
      if (v === chosen) o.selected = true;
      return o;
    }));
  }

  /* ================================================================ training engine */
  const Engine = {
    worker: null, meta: {}, pixels: {}, sent: {}, pending: new Map(), nextId: 1, loading: {},

    start() {
      this.worker = new Worker("worker.js");
      this.sent = {};
      this.worker.onmessage = (e) => {
        const m = e.data;
        const p = this.pending.get(m.id);
        if (m.type === "progress" && p && p.onProgress) p.onProgress(m);
        else if (m.type === "done" && p) { this.pending.delete(m.id); p.resolve(m.result); }
      };
    },

    /* Fetch a dataset's PNG sheet once and decode it to one row of 784 pixels per image. */
    async load(dataset, onStatus) {
      if (this.pixels[dataset]) return;
      if (!this.loading[dataset]) {
        this.loading[dataset] = (async () => {
          onStatus && onStatus(`Downloading ${DATASET_NAMES[dataset]} images...`);
          const meta = await (await fetch(`data/${dataset}.json`)).json();
          const img = new Image();
          img.src = `data/${dataset}.png`;
          await img.decode();
          const cv = document.createElement("canvas");
          cv.width = img.naturalWidth; cv.height = img.naturalHeight;
          const ctx = cv.getContext("2d", { willReadFrequently: true });
          ctx.drawImage(img, 0, 0);
          const rgba = ctx.getImageData(0, 0, cv.width, cv.height).data;
          const n = meta.sizes.train + meta.sizes.val + meta.sizes.test, per = meta.per_row, W = cv.width;
          const px = new Uint8Array(n * 784);
          for (let i = 0; i < n; i++) {
            const r0 = Math.floor(i / per) * 28, c0 = (i % per) * 28;
            for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
              px[i * 784 + y * 28 + x] = rgba[((r0 + y) * W + c0 + x) * 4];
            }
          }
          this.meta[dataset] = meta;
          this.pixels[dataset] = px;
        })();
      }
      try { await this.loading[dataset]; }
      catch (e) { delete this.loading[dataset]; throw e; }
    },

    async ensure(dataset, onStatus) {
      await this.load(dataset, onStatus);
      if (!this.sent[dataset]) {
        const meta = this.meta[dataset];
        this.worker.postMessage({ type: "data", dataset, pixels: this.pixels[dataset],
                                  labels: meta.labels, sizes: meta.sizes });
        this.sent[dataset] = true;
      }
    },

    call(msg, onProgress) {
      const id = this.nextId++;
      return new Promise((resolve, reject) => {
        this.pending.set(id, { resolve, reject, onProgress });
        this.worker.postMessage(Object.assign({ id }, msg));
      });
    },

    async train(dataset, config, epochs, trainSize, seed, onProgress, keep) {
      await this.ensure(dataset);
      return this.call({ type: "train", dataset, config, epochs, trainSize, seed, keep }, onProgress);
    },
    testAcc(keep) { return this.call({ type: "test", keep }); },
    forget() { return this.call({ type: "forget" }); },

    /* Stop whatever is training: the only way to interrupt a busy worker is to replace it. */
    cancel() {
      this.worker.terminate();
      for (const p of this.pending.values()) p.reject({ cancelled: true });
      this.pending.clear();
      this.start();
    },
  };

  /* ================================================================ search space */
  function validate(raw) {
    const spec = EXP.search_space, clean = {};
    const missing = Object.keys(spec).filter((k) => !(raw && k in raw));
    if (missing.length) throw new Error(`missing keys: ['${missing.sort().join("', '")}']`);
    for (const [name, p] of Object.entries(spec)) {
      let v = raw[name];
      if (p.type === "categorical") {
        if (!p.choices.includes(v)) throw new Error(`${name}=${JSON.stringify(v)} not in ${JSON.stringify(p.choices)}`);
        clean[name] = v;
        continue;
      }
      if (typeof v === "boolean" || v === null || v === "" || isNaN(Number(v))) throw new Error(`${name}=${JSON.stringify(v)} is not numeric`);
      v = Number(v);
      if (p.zero_prob && v === 0) { clean[name] = 0; continue; }
      if (!(v >= p.low && v <= p.high)) throw new Error(`${name}=${v} outside [${p.low}, ${p.high}]`);
      clean[name] = p.type === "int" ? Math.round(v) : v;
    }
    return clean;
  }

  function randomConfig(rand) {
    const cfg = {};
    for (const [name, p] of Object.entries(EXP.search_space)) {
      if (p.type === "categorical") { cfg[name] = p.choices[Math.floor(rand() * p.choices.length)]; continue; }
      if (rand() < (p.zero_prob || 0)) { cfg[name] = 0; continue; }
      const v = p.log ? Math.exp(Math.log(p.low) + rand() * (Math.log(p.high) - Math.log(p.low)))
        : p.low + rand() * (p.high - p.low);
      cfg[name] = p.type === "int" ? Math.round(v) : v;
    }
    return cfg;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ================================================================ the experiment's prompt */
  // Python's repr of a float after float(f"{v:.4g}"), as json.dumps writes it.
  function pyFloat(v) {
    v = Number(Number(v).toPrecision(4));
    if (v === 0) return "0.0";
    const a = Math.abs(v);
    if (a < 1e-4 || a >= 1e16) {
      const [m, e] = v.toExponential().split("e");
      const exp = Number(e);
      return `${m}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
    }
    const s = String(v);
    return Number.isInteger(v) ? s + ".0" : s;
  }
  function pyJson(cfg) {
    const parts = [];
    for (const [k, v] of Object.entries(cfg)) {
      const p = EXP.search_space[k];
      let s;
      if (typeof v === "string") s = JSON.stringify(v);
      else if (typeof v === "number" && p && p.type === "float") s = pyFloat(v);
      else if (typeof v === "number" && !Number.isInteger(v)) s = pyFloat(v);
      else s = JSON.stringify(v);
      parts.push(`${JSON.stringify(k)}: ${s}`);
    }
    return "{" + parts.join(", ") + "}";
  }
  function summarizeLoss(curve, diverged) {
    const f = (v) => v.toFixed(2);
    if (diverged) {
      const ep = curve.length + 1;
      if (!curve.length) return `loss: NaN at epoch ${ep}`;
      if (curve.length === 1) return `loss: ${f(curve[0])} -> NaN at epoch ${ep}`;
      return `loss: ${f(curve[0])} -> ${f(curve[curve.length - 1])} -> NaN at epoch ${ep}`;
    }
    if (!curve.length) return "loss: no completed epochs";
    if (curve.length === 1) return `loss: ${f(curve[0])} after 1 epoch`;
    const steps = curve.slice(1).map((v, i) => v - curve[i]);
    let shape;
    if (steps.every((s) => s <= 0)) shape = "monotone decreasing";
    else if (steps.every((s) => s >= 0)) shape = "monotone increasing";
    else if (curve[curve.length - 1] < curve[0]) shape = "decreasing overall, non-monotone";
    else shape = "increasing overall, non-monotone";
    return `loss: ${f(curve[0])} -> ${f(curve[curve.length - 1])} over ${curve.length} epochs, ${shape}`;
  }
  function historyLine(t, mode) {
    const cfg = t.config && Object.keys(t.config).length ? pyJson(t.config)
      : "(no configuration: reply could not be parsed)";
    const parts = [`#${t.trial}: ${cfg}`, `val_acc=${t.val_acc.toFixed(4)}`, `failed=${t.failed ? "yes" : "no"}`];
    if (mode === "error") {
      if (t.failed && t.error) parts.push(`error="${t.error}"`);
      parts.push(summarizeLoss(t.loss_curve || [], t.failure_type === "diverged"));
    }
    return parts.join(" | ");
  }
  const REPLY_FORMAT = 'Reply with only a JSON object, no other text, with exactly these keys: ' +
    '"learning_rate" (number), "hidden_units" (integer), "batch_size" (number), "l2_penalty" (number), ' +
    '"activation" (string), and "rationale": one or two plain sentences, for students watching this ' +
    'run live, explaining why you chose this configuration.';
  function renderPrompt(history, mode, dataset, total) {
    const lines = history.map((t) => historyLine(t, mode)).join("\n") || "(none yet)";
    const body = EXP.prompts[mode]
      .replace("{dataset}", DATASET_NAMES[dataset])
      .replace("{search_space}", EXP.describe)
      .replace("{history}", lines)
      .replace("{trials_left}", String(total - history.length))
      .replace("{total_trials}", String(total));
    return { system: EXP.prompts.system, user: body, format: REPLY_FORMAT,
             full: `${EXP.prompts.system}\n\n${body}\n\n${REPLY_FORMAT}` };
  }
  function parseReply(text) {
    const attempts = [text];
    const fence = text.match(/```(?:json)?\s*([\s\S]*?)```/);
    if (fence) attempts.push(fence[1]);
    const a = text.indexOf("{"), b = text.lastIndexOf("}");
    if (a >= 0 && b > a) attempts.push(text.slice(a, b + 1));
    for (const s of attempts) {
      try { const v = JSON.parse(s); if (v && typeof v === "object" && !Array.isArray(v)) return v; } catch (e) { /* next */ }
    }
    // Sometimes the reply holds several objects (e.g. the bare config, then the same config
    // with its rationale). Use the last complete object, preferring one with a rationale.
    const objs = [];
    for (let i = 0, depth = 0, start = -1, inStr = false, esc = false; i < text.length; i++) {
      const ch = text[i];
      if (inStr) { if (esc) esc = false; else if (ch === "\\") esc = true; else if (ch === '"') inStr = false; continue; }
      if (ch === '"') inStr = depth > 0;
      else if (ch === "{") { if (depth++ === 0) start = i; }
      else if (ch === "}" && depth > 0 && --depth === 0) {
        try { const v = JSON.parse(text.slice(start, i + 1)); if (v && typeof v === "object" && !Array.isArray(v)) objs.push(v); } catch (e) { /* skip */ }
      }
    }
    const pick = objs.filter((v) => typeof v.rationale === "string").pop() || objs.pop();
    if (pick) return pick;
    throw new Error("reply is not a JSON object");
  }

  /* ================================================================ knobs */
  const KNOBS = {
    learning_rate: { title: "Learning rate", what: "How big a step the network takes each time it corrects itself.",
      tradeoff: "Too small and it barely learns in the time it has. Too big and it overshoots: the loss jumps up or turns into NaN, and the trial fails." },
    hidden_units: { title: "Hidden units", what: "How many neurons sit in the hidden layer, i.e. how much the network can represent.",
      tradeoff: "Too few can't separate 10 classes well. More is more capable but slower to train." },
    batch_size: { title: "Batch size", what: "How many images are averaged into each update.",
      tradeoff: "20 gives five times more (noisier) updates per epoch than 100, and takes longer." },
    l2_penalty: { title: "L2 penalty", what: "A pull on every weight toward zero, to stop the network from memorizing.",
      tradeoff: "Random search turns it off half the time. In our preliminary runs it mattered far less than the learning rate." },
    activation: { title: "Activation", what: "The squashing function each hidden neuron applies.",
      tradeoff: "Sigmoid outputs 0 to 1 and tends to learn slowly; tanh is centered on 0 and usually trains faster." },
  };
  function renderKnobs() {
    const host = $("#knob-cards");
    for (const [k, info] of Object.entries(KNOBS)) {
      const p = EXP.search_space[k];
      const range = p.type === "categorical" ? p.choices.join(" or ")
        : `${num(p.low)} to ${num(p.high)}${p.log ? ", log scale" : ""}${p.zero_prob ? ", or 0" : ""}`;
      host.append(node("article", { class: "card" },
        node("h3", { text: info.title }),
        node("div", { class: "range", text: `${k} \u00b7 ${range}` }),
        node("p", { text: info.what }),
        node("div", { class: "tradeoff", text: info.tradeoff })));
    }
  }

  /* ================================================================ busy state */
  let busy = null;   // "play" | "race" | "replay" | null
  function setBusy(what) {
    busy = what;
    $("#p-run").disabled = !!what;
    $("#r-run").disabled = !!what;
    $("#rp-run").disabled = !!what;
    $("#p-stop").hidden = what !== "play";
    $("#r-stop").hidden = what !== "race";
    $("#rp-stop").hidden = what !== "replay";
  }

  /* ================================================================ playground */
  const play = { lr: $("#p-lr"), hu: $("#p-hu"), l2: $("#p-l2"), l2on: $("#p-l2-on"),
                 trials: [], previous: null, current: [], epochs: 2 };
  const logMap = (lo, hi) => ({
    to: (s) => lo * Math.pow(hi / lo, s / 1000),
    from: (v) => Math.round(1000 * Math.log(v / lo) / Math.log(hi / lo)),
  });
  const lrMap = logMap(0.001, 10), huMap = logMap(18, 1024), l2Map = logMap(3.1e-7, 3.1e-5);
  function readPlay() {
    const f = $("#play-form");
    return {
      learning_rate: +lrMap.to(+play.lr.value).toPrecision(3),
      hidden_units: Math.round(huMap.to(+play.hu.value)),
      batch_size: +f.querySelector("input[name=batch_size]:checked").value,
      l2_penalty: play.l2on.checked ? +l2Map.to(+play.l2.value).toPrecision(2) : 0,
      activation: f.querySelector("input[name=activation]:checked").value,
    };
  }
  function updatePlayOutputs() {
    const c = readPlay();
    $("#p-lr-out").textContent = fmtCfgVal("learning_rate", c.learning_rate);
    $("#p-hu-out").textContent = c.hidden_units;
    $("#p-l2-out").textContent = fmtL2(c.l2_penalty);
    play.l2.disabled = !play.l2on.checked;
  }
  function setPlay(c) {
    play.lr.value = lrMap.from(c.learning_rate);
    play.hu.value = huMap.from(c.hidden_units);
    play.l2on.checked = c.l2_penalty > 0;
    play.l2.value = l2Map.from(c.l2_penalty > 0 ? c.l2_penalty : 3e-6);
    $(`#play-form input[name=batch_size][value="${c.batch_size}"]`).checked = true;
    $(`#play-form input[name=activation][value="${c.activation}"]`).checked = true;
    updatePlayOutputs();
  }
  const PRESETS = {
    good: { learning_rate: 0.1, hidden_units: 128, batch_size: 20, l2_penalty: 0, activation: "tanh" },
    high: { learning_rate: 8, hidden_units: 128, batch_size: 20, l2_penalty: 0, activation: "tanh" },
    low: { learning_rate: 0.001, hidden_units: 128, batch_size: 100, l2_penalty: 0, activation: "sigmoid" },
    tiny: { learning_rate: 0.1, hidden_units: 18, batch_size: 20, l2_penalty: 0, activation: "tanh" },
  };
  let playChart;
  function drawPlay() {
    const s = [];
    if (play.previous && play.previous.length) s.push({ id: "prev", name: "Previous run", color: "var(--muted)", points: play.previous });
    s.push({ id: "cur", name: "This run", color: "var(--accent)", points: play.current });
    playChart.set(s, { xDomain: [0, play.epochs] });
  }
  function playStatus(msg, isError) {
    const st = $("#play-status");
    st.textContent = msg;
    st.classList.toggle("error", !!isError);
  }

  async function runPlay(evt) {
    evt.preventDefault();
    if (busy) return;
    const cfg = readPlay();
    const dataset = $("#p-dataset").value;
    play.epochs = +$("#p-epochs").value;
    const size = +$("#p-size").value;
    if (play.current.length) play.previous = play.current;
    play.current = [];
    drawPlay();
    $("#play-result").hidden = true;
    setBusy("play");
    try {
      await Engine.ensure(dataset, playStatus);
      playStatus(`Training on ${size.toLocaleString()} images for ${play.epochs} epoch${play.epochs > 1 ? "s" : ""}, then scoring on ${Engine.meta[dataset].sizes.val.toLocaleString()} held-out images...`);
      const r = await Engine.train(dataset, cfg, play.epochs, size, 0, (m) => {
        play.current.push({ x: m.x, y: m.loss });
        drawPlay();
      });
      showPlayResult({ ...r, config: cfg }, dataset);
    } catch (e) {
      if (e && e.cancelled) playStatus("Stopped.");
      else playStatus("Could not train: " + (e && e.message ? e.message : e), true);
    } finally {
      setBusy(null);
    }
  }

  function showPlayResult(r, dataset) {
    const box = $("#play-result");
    box.hidden = false;
    box.className = "result " + (r.failed ? "fail" : "ok");
    const t = r.train_time_s ? ` in ${r.train_time_s.toFixed(1)} s` : "";
    if (r.failed) {
      const obs = r.observed_val_acc !== null && r.observed_val_acc !== undefined
        ? ` It still scored ${pct(r.observed_val_acc)} on validation, but the rule counts it as 0.` : "";
      box.replaceChildren(
        node("div", { class: "verdict", text: "This trial failed" + t + "." }),
        node("p", { text: (FAILURES[r.failure_type] || "Failed") + "." + obs }),
        node("p", { class: "hint", text: r.error || "" }));
      playStatus("Try a smaller learning rate, or a preset.");
    } else {
      box.replaceChildren(
        node("div", { class: "big", text: pct(r.val_acc) }),
        node("div", { class: "verdict", text: `validation accuracy${t}` }),
        node("p", { class: "hint", text: `The share of ${Engine.meta[dataset].sizes.val.toLocaleString()} held-out images the network labeled correctly. Chance is 10%.` }));
      playStatus("Done. Change a knob and train again to compare.");
    }
    play.trials.push({ dataset, cfg: r.config, ...r });
    renderMyTrials();
  }

  function renderMyTrials() {
    $("#my-trials-panel").hidden = false;
    const head = node("tr", {}, ...["#", "Dataset", "Settings", "Val acc", "Result", "Best so far"]
      .map((h, i) => node("th", { class: i === 3 || i === 5 ? "num" : "", text: h })));
    const best = {};
    const rows = play.trials.map((t, i) => {
      best[t.dataset] = Math.max(best[t.dataset] || 0, t.failed ? 0 : t.val_acc);
      return node("tr", {},
        node("td", { text: i + 1 }),
        node("td", { text: t.dataset === "mnist" ? "MNIST" : "Fashion" }),
        node("td", {}, cfgChips(t.cfg)),
        node("td", { class: "num", text: t.failed ? "0 (failed)" : pct(t.val_acc) }),
        node("td", {}, badge(t.failed, t.failure_type)),
        node("td", { class: "num", text: pct(best[t.dataset] || null) }));
    });
    $("#my-trials").replaceChildren(node("thead", {}, head), node("tbody", {}, ...rows));
  }

  /* ================================================================ race view */
  const race = { lanes: ["random", "llm"], trials: { random: [], llm: [] }, epochs: 2, total: 6,
                 curves: { random: [], llm: [] }, llmLabel: "Claude", replay: null, timers: [],
                 ctl: null, stopped: false };
  let bestChart, mapChart;
  const laneCharts = {};
  const laneEl = (lane) => $(`.lane[data-lane="${lane}"]`);
  const laneRole = (lane, role) => laneEl(lane).querySelector(`[data-role="${role}"]`);
  const laneName = (lane) => (lane === "llm" ? race.llmLabel : NAMES[lane]);
  function raceStatus(msg, isError) {
    const st = $("#race-status");
    st.textContent = msg || "";
    st.classList.toggle("error", !!isError);
  }

  function resetRace(ev) {
    race.lanes = ev.lanes;
    race.trials = { random: [], llm: [] };
    race.curves = { random: [], llm: [] };
    race.epochs = ev.epochs;
    race.total = ev.trials;
    $("#race-out").hidden = false;
    $("#race-summary").hidden = true;
    $(".lanes").classList.toggle("single", ev.lanes.length === 1);
    for (const lane of ["random", "llm"]) {
      laneEl(lane).hidden = !ev.lanes.includes(lane);
      laneRole(lane, "current").replaceChildren(node("p", { class: "muted", text: "Waiting for the first trial..." }));
      laneRole(lane, "meta").textContent = "";
    }
    laneEl("llm").querySelector("h3").textContent = race.llmLabel;
    laneRole("llm", "prompt").textContent = "";
    laneRole("llm", "prompt-meta").textContent = "";
    laneRole("llm", "reply-box").hidden = true;
    for (const lane of ["random", "llm"]) drawLaneLoss(lane);
    drawRaceCharts();
    renderRaceTable();
  }

  function drawLaneLoss(lane) {
    laneCharts[lane].set([{ id: lane, name: NAMES[lane], color: COLORS[lane], points: race.curves[lane] }],
                         { xDomain: [0, race.epochs] });
  }

  function drawRaceCharts() {
    const maxTrial = Math.max(1, ...race.lanes.map((l) => race.trials[l].length));
    bestChart.set(race.lanes.map((lane) => ({
      id: lane, name: laneName(lane), short: lane === "llm" ? "LLM" : "Random", color: COLORS[lane],
      points: race.trials[lane].filter((t) => t.best_so_far > 0).map((t) => ({ x: t.trial, y: t.best_so_far })),
    })), { xDomain: [1, Math.max(2, race.total)], stepTo: maxTrial });
    mapChart.set(race.lanes.map((lane) => ({
      id: lane, name: laneName(lane), color: COLORS[lane],
      points: race.trials[lane].filter((t) => t.config && +t.config.learning_rate > 0 && +t.config.hidden_units > 0)
        .map((t) => ({
          x: +t.config.learning_rate, y: +t.config.hidden_units, hollow: t.failed, label: t.trial,
          title: `${laneName(lane)} \u00b7 trial ${t.trial}`,
          tip: [["validation accuracy", t.failed ? "0 (" + (SHORT_FAIL[t.failure_type] || "failed") + ")" : pct(t.val_acc)],
                ["learning rate", fmtCfgVal("learning_rate", t.config.learning_rate)],
                ["hidden units", String(t.config.hidden_units)],
                ["batch / activation", `${t.config.batch_size} / ${t.config.activation}`]],
        })),
    })));
  }

  function renderRaceTable() {
    const head = node("tr", {}, ...["Method", "Trial", "Learning rate", "Hidden", "Batch", "L2", "Activation", "Val acc", "Result"]
      .map((h, i) => node("th", { class: [1, 3, 7].includes(i) ? "num" : "", text: h })));
    const bestIdx = {};
    for (const lane of race.lanes) {
      let b = -1, bi = -1;
      race.trials[lane].forEach((t, i) => { if (!t.failed && t.val_acc > b) { b = t.val_acc; bi = i; } });
      bestIdx[lane] = bi;
    }
    const rows = [];
    const n = Math.max(0, ...race.lanes.map((l) => race.trials[l].length));
    for (let i = 0; i < n; i++) {
      for (const lane of race.lanes) {
        const t = race.trials[lane][i];
        if (!t) continue;
        const c = t.config || {};
        const has = (k) => (k in c ? fmtCfgVal(k, c[k]) : "\u2013");
        const res = node("td", {}, badge(t.failed, t.failure_type));
        if (t.fails_current_rule) res.append(" ", node("span", { class: "badge note", text: "fails today's rule" }));
        if (i === bestIdx[lane]) res.append(" ", node("span", { class: "badge best", text: "best" }));
        rows.push(node("tr", { class: i === bestIdx[lane] ? "is-best" : "" },
          node("td", {}, node("span", { class: "who" }, node("span", { class: `swatch s-${lane}` }), laneName(lane))),
          node("td", { class: "num", text: t.trial }),
          node("td", { text: has("learning_rate") }), node("td", { class: "num", text: has("hidden_units") }),
          node("td", { text: has("batch_size") }), node("td", { text: has("l2_penalty") }),
          node("td", { text: has("activation") }),
          node("td", { class: "num", text: t.failed ? "0" : pct(t.val_acc) }), res));
      }
    }
    $("#race-table").replaceChildren(node("thead", {}, head), node("tbody", {}, ...rows));
  }

  function laneMeta(lane) {
    const ts = race.trials[lane];
    const best = Math.max(0, ...ts.map((t) => t.best_so_far || 0));
    laneRole(lane, "meta").textContent =
      `${ts.length}/${race.total} trials \u00b7 best ${best > 0 ? pct(best) : "\u2013"} \u00b7 ${ts.filter((t) => t.failed).length} failed`;
  }

  let thinkTimer = null;
  function handleRace(ev) {
    const lane = ev.lane;
    switch (ev.type) {
      case "status": raceStatus(ev.message); break;
      case "start":
        resetRace(ev);
        raceStatus(race.replay ? `Replaying: ${race.replay.label}.`
          : `Racing for ${ev.trials} trials each, ${ev.epochs} epoch${ev.epochs > 1 ? "s" : ""} per trial on ${ev.train_size.toLocaleString()} images.`);
        break;
      case "trial_start":
        race.curves[lane] = [];
        drawLaneLoss(lane);
        laneRole(lane, "current").replaceChildren(
          node("div", { class: "trial-no", text: `Trial ${ev.trial} of ${race.total}` }),
          node("p", { class: "muted", "data-role": "thinking-note",
                      text: lane === "llm" ? "Claude is reading the history and choosing..." : "Drawing random settings..." }));
        break;
      case "llm_prompt": {
        laneRole("llm", "prompt").textContent = ev.prompt;
        laneRole("llm", "prompt-meta").textContent = `(trial ${ev.trial})`;
        const box = laneRole("llm", "reply-box");
        box.hidden = false;
        laneRole("llm", "rationale").textContent = "";
        laneRole("llm", "rationale").hidden = true;
        laneRole("llm", "reply").textContent = "";
        laneRole("llm", "reply-meta").textContent = race.replay ? "" : "\u00b7 thinking";
        if (!race.replay) {
          const t0 = performance.now();
          clearInterval(thinkTimer);
          thinkTimer = setInterval(() => {
            const note = laneRole("llm", "current").querySelector("[data-role=thinking-note]");
            if (note) note.textContent = `Claude is reading the history and choosing... ${Math.round((performance.now() - t0) / 1000)} s`;
          }, 1000);
        }
        break;
      }
      case "llm_stream":
        laneRole("llm", "reply").textContent = ev.text;
        break;
      case "llm_reply": {
        clearInterval(thinkTimer);
        const box = laneRole("llm", "reply-box");
        box.hidden = false;
        let pretty = ev.response || "";
        let rationale = ev.rationale;
        try {
          const o = parseReply(pretty);
          if (!rationale && typeof o.rationale === "string") rationale = o.rationale;
          delete o.rationale;
          pretty = JSON.stringify(o, null, 1);
        } catch (e) { /* show raw */ }
        laneRole("llm", "reply").textContent = pretty;
        laneRole("llm", "rationale").textContent = rationale ? "\u201c" + rationale + "\u201d" : "";
        laneRole("llm", "rationale").hidden = !rationale;
        const bits = [`trial ${ev.trial}`];
        if (ev.input_tokens) bits.push(`${ev.input_tokens.toLocaleString()} tokens in, ${ev.output_tokens.toLocaleString()} out`);
        if (ev.model) bits.push(ev.model);
        if (ev.seconds) bits.push(`${ev.seconds.toFixed(1)} s`);
        laneRole("llm", "reply-meta").textContent = "\u00b7 " + bits.join(" \u00b7 ");
        if (ev.invalid) {
          laneRole("llm", "current").replaceChildren(
            node("div", { class: "trial-no", text: `Trial ${ev.trial} of ${race.total}` }),
            node("p", { text: "Claude's reply could not be used: " + ev.invalid }));
        }
        break;
      }
      case "proposal":
        laneRole(lane, "current").replaceChildren(
          node("div", { class: "trial-no" }, `Trial ${ev.trial} of ${race.total}`,
               node("span", { class: "muted", text: `\u00b7 proposed by ${ev.source}` })),
          cfgChips(ev.config),
          node("p", { class: "outcome muted", text: "Training..." }));
        break;
      case "progress":
        race.curves[lane].push({ x: ev.x, y: ev.loss });
        drawLaneLoss(lane);
        break;
      case "trial_end": {
        race.trials[lane].push(ev);
        if (!race.curves[lane].length && ev.loss_curve && ev.loss_curve.length) {
          race.curves[lane] = ev.loss_curve.map((v, i) => ({ x: i + 1, y: v }));
          drawLaneLoss(lane);
        }
        const cur = laneRole(lane, "current");
        const out = cur.querySelector(".outcome") || cur.appendChild(node("p", { class: "outcome" }));
        out.className = "outcome";
        const prevBest = race.trials[lane].length > 1 ? race.trials[lane][race.trials[lane].length - 2].best_so_far : 0;
        out.replaceChildren(badge(ev.failed, ev.failure_type, pct(ev.val_acc)), " ",
          ev.failed ? (FAILURES[ev.failure_type] || "Failed") + "."
            : ev.val_acc > prevBest ? "New best for this method." : "Not better than its best so far.");
        if (ev.fails_current_rule) out.append(" ", node("span", { class: "badge note", text: "would fail today's loss rule" }));
        laneMeta(lane);
        drawRaceCharts();
        renderRaceTable();
        break;
      }
      case "lane_stopped":
        clearInterval(thinkTimer);
        laneRole(lane, "current").replaceChildren(node("p", { class: "status error", text: ev.message }));
        break;
      case "done": clearInterval(thinkTimer); showSummary(ev.summary); raceStatus(race.replay ? "Replay finished." : "Race finished."); break;
      case "fatal": clearInterval(thinkTimer); raceStatus(ev.message, true); break;
      case "cancelled": clearInterval(thinkTimer); raceStatus("Stopped."); break;
    }
  }

  function showSummary(summary) {
    const box = $("#race-summary");
    box.hidden = false;
    const cards = node("div", { class: "summary-grid" });
    for (const lane of race.lanes) {
      const s = summary[lane];
      if (!s) continue;
      const kv = node("dl", { class: "kv" });
      const add = (k, v) => kv.append(node("dt", { text: k }), node("dd", { text: v }));
      add("Best validation accuracy", s.best_val_acc ? pct(s.best_val_acc) : "none succeeded");
      add("Found at trial", s.best_trial ? `${s.best_trial} of ${s.n_trials}` : "\u2013");
      add("Test accuracy of that config", pct(s.test_acc));
      add("Failed trials", `${s.n_failed} of ${s.n_trials}`);
      if (s.tokens && s.tokens.input) add("Tokens used", (s.tokens.input + s.tokens.output).toLocaleString());
      cards.append(node("div", { class: "summary-card" },
        node("div", { class: "head" }, node("span", { class: `swatch s-${lane}` }), laneName(lane)), kv));
    }
    const notes = node("ul", { class: "takeaways" });
    const r = summary.random, l = summary.llm;
    if (r && l && r.best_val_acc && l.best_val_acc) {
      const diff = (l.best_val_acc - r.best_val_acc) * 100;
      notes.append(node("li", { text: Math.abs(diff) < 0.5
        ? `Both methods ended within half a point of each other (${pct(l.best_val_acc)} vs. ${pct(r.best_val_acc)}).`
        : `${diff > 0 ? race.llmLabel : "Random search"} ended ${Math.abs(diff).toFixed(1)} points ahead (${pct(Math.max(l.best_val_acc, r.best_val_acc))} vs. ${pct(Math.min(l.best_val_acc, r.best_val_acc))}).` }));
      const target = Math.min(l.best_val_acc, r.best_val_acc) - 0.005;
      const reach = (lane) => { const t = race.trials[lane].find((x) => !x.failed && x.val_acc >= target); return t ? t.trial : null; };
      const tr = reach("random"), tl = reach("llm");
      if (tr && tl && tr !== tl) {
        notes.append(node("li", { text: `To get within half a point of ${pct(target + 0.005)}, ${tl < tr ? race.llmLabel : "random search"} needed ${Math.min(tl, tr)} trial${Math.min(tl, tr) > 1 ? "s" : ""}; the other needed ${Math.max(tl, tr)}.` }));
      }
    }
    if (r && l) notes.append(node("li", { text: `Failed trials: random search ${r.n_failed}, ${race.llmLabel} ${l.n_failed}. Each failed trial is a wasted training run.` }));
    if (race.trials.random.length > 1 && race.trials.llm.length > 1) {
      const spread = (lane) => {
        const lrs = race.trials[lane].map((t) => t.config && +t.config.learning_rate).filter((v) => v > 0);
        return lrs.length > 1 ? Math.log10(Math.max(...lrs) / Math.min(...lrs)) : 0;
      };
      notes.append(node("li", { text: `Learning rates tried spanned ${spread("random").toFixed(1)} powers of ten for random search and ${spread("llm").toFixed(1)} for ${race.llmLabel}. A narrower spread means more exploiting, less exploring.` }));
    }
    notes.append(node("li", { text: "This is one short, noisy run. The study compares 30 trials per method over 5 seeds before drawing conclusions." }));
    box.replaceChildren(node("h3", { text: "Result" }), cards, notes);
  }

  /* ================================================================ live race */
  async function runRace(evt) {
    evt.preventDefault();
    if (busy) return;
    const p = {
      dataset: $("#r-dataset").value, trials: +$("#r-trials").value, epochs: +$("#r-epochs").value,
      size: +$("#r-size").value, seed: Math.max(0, Math.floor(+$("#r-seed").value || 0)),
      llm: $("#r-llm").checked && !!sample, mode: $("#r-feedback").value,
    };
    race.replay = null;
    race.llmLabel = "Claude";
    race.stopped = false;
    setBusy("race");
    const emit = handleRace;
    try {
      await Engine.ensure(p.dataset, raceStatus);
      await Engine.forget();
      const lanes = p.llm ? ["random", "llm"] : ["random"];
      emit({ type: "start", lanes, trials: p.trials, epochs: p.epochs, train_size: p.size });
      const rand = mulberry32((p.seed * 2246822519 + 3) >>> 0);
      const hist = { random: [], llm: [] };
      const tokens = { input: 0, output: 0 };
      let llmOn = p.llm;
      for (let t = 1; t <= p.trials; t++) {
        for (const lane of lanes) {
          if (lane === "llm" && !llmOn) continue;
          if (race.stopped) throw { cancelled: true };
          emit({ type: "trial_start", lane, trial: t });
          let raw, invalid = null;
          if (lane === "random") {
            raw = randomConfig(rand);
            emit({ type: "proposal", lane, trial: t, config: raw, source: "random sample" });
          } else {
            const got = await askClaude(hist.llm, p, t, tokens, emit);
            if (got.stop) { llmOn = false; continue; }
            raw = got.raw; invalid = got.invalid;
          }
          let config = raw || {}, result;
          if (!invalid) {
            try { config = validate(raw); } catch (e) { invalid = `invalid proposal: ${e.message}`; }
          }
          if (invalid) {
            result = { failed: true, failure_type: "invalid_proposal", val_acc: 0, error: invalid.startsWith("invalid proposal") ? invalid : `invalid proposal: ${invalid}`, loss_curve: [], observed_val_acc: null };
          } else {
            result = await Engine.train(p.dataset, config, p.epochs, p.size, p.seed,
              (m) => emit({ type: "progress", lane, trial: t, x: m.x, loss: m.loss }), lane);
          }
          const prev = hist[lane].length ? hist[lane][hist[lane].length - 1].best_so_far : 0;
          const rec = { lane, trial: t, config, ...result, best_so_far: result.failed ? prev : Math.max(prev, result.val_acc) };
          hist[lane].push(rec);
          emit({ type: "trial_end", ...rec });
        }
      }
      const summary = {};
      for (const lane of lanes) {
        const h = hist[lane];
        let bi = -1;
        h.forEach((x, i) => { if (!x.failed && (bi < 0 || x.val_acc > h[bi].val_acc)) bi = i; });
        let test = null;
        if (bi >= 0) {
          emit({ type: "status", message: `Scoring the best ${lane === "llm" ? "Claude" : "random-search"} configuration on the test set...` });
          test = (await Engine.testAcc(lane)).test_acc;
        }
        summary[lane] = { best_val_acc: bi >= 0 ? h[bi].val_acc : null, best_trial: bi >= 0 ? h[bi].trial : null,
                          test_acc: test, n_failed: h.filter((x) => x.failed).length, n_trials: h.length,
                          tokens: lane === "llm" ? tokens : null };
      }
      emit({ type: "done", summary });
    } catch (e) {
      if (e && e.cancelled) emit({ type: "cancelled" });
      else emit({ type: "fatal", message: "Something went wrong: " + (e && e.message ? e.message : String(e)) });
    } finally {
      race.ctl = null;
      setBusy(null);
    }
  }

  const STOP_CODES = {
    not_granted: "Claude wasn't allowed to run on this page, so the LLM stops here. Random search continues. You can allow it from the page's permissions and start again.",
    sampling_disabled: "Claude isn't available for this account, so the LLM stops here. Random search continues.",
    rate_limited: "Claude's usage limit was reached for now, so the LLM stops here. Random search continues. Try again later, or replay a recorded run.",
    session_expired: "Your Claude session expired. Sign in again, then restart the race.",
  };

  async function askClaude(hist, p, t, tokens, emit) {
    const prompt = renderPrompt(hist, p.mode, p.dataset, p.trials);
    emit({ type: "llm_prompt", lane: "llm", trial: t, prompt: `${prompt.system}\n\n${prompt.user}\n\n${prompt.format}` });
    race.ctl = new AbortController();
    const t0 = performance.now();
    try {
      const res = await sample(prompt.full, {
        model: MODEL, effort: "medium", modelTier: "complex", cache: false, signal: race.ctl.signal,
        onText: ({ text }) => emit({ type: "llm_stream", lane: "llm", trial: t, text }),
      });
      let raw = null, invalid = null;
      try { raw = parseReply(res.text); } catch (e) { invalid = e.message; }
      const rationale = raw && typeof raw.rationale === "string" ? raw.rationale : null;
      if (raw) delete raw.rationale;
      emit({ type: "llm_reply", lane: "llm", trial: t, response: res.text, rationale,
             model: res.modelApplied || (res.modelTierApplied ? `${res.modelTierApplied} tier` : null),
             seconds: (performance.now() - t0) / 1000, invalid });
      if (raw) emit({ type: "proposal", lane: "llm", trial: t, config: raw, source: "Claude" });
      return { raw, invalid };
    } catch (e) {
      if (e && e.code === "cancelled") throw { cancelled: true };
      if (e && (e.code === "refused" || e.code === "empty_completion" || e.code === "invalid_json")) {
        emit({ type: "llm_reply", lane: "llm", trial: t, response: e.text || "", invalid: `Claude gave no usable reply (${e.code})`,
               seconds: (performance.now() - t0) / 1000 });
        return { raw: null, invalid: `Claude gave no usable reply (${e.code})` };
      }
      const msg = STOP_CODES[e && e.code] || "Claude could not be reached just now, so the LLM stops here. Random search continues. Try again in a moment.";
      emit({ type: "lane_stopped", lane: "llm", message: msg });
      return { stop: true };
    } finally {
      race.ctl = null;
    }
  }

  function stopRace() {
    race.stopped = true;
    if (race.ctl) race.ctl.abort();
    Engine.cancel();
  }

  /* ================================================================ replay */
  let RECS = null;
  async function loadRecordings() {
    const sel = $("#rp-select");
    try {
      RECS = await (await fetch("data/recordings.json")).json();
      const list = RECS.list.slice().sort((a, b) => (b.llm_condition === "llm_error") - (a.llm_condition === "llm_error")
        || ["raw", "smoke", "prelim"].indexOf(a.source) - ["raw", "smoke", "prelim"].indexOf(b.source));
      sel.replaceChildren(...list.map((r) => node("option", { value: r.id, text: r.label })));
      const show = () => {
        const r = list.find((x) => x.id === sel.value);
        $("#rp-detail").textContent = r ? r.detail + (r.source === "smoke"
          ? ". Trained with PyTorch for the project's smoke test, before the ln 10 loss rule was added; a trial the rule would now fail is marked." : ". Trained with PyTorch for the project.") : "";
      };
      sel.onchange = show;
      show();
    } catch (e) {
      $("#rp-detail").textContent = "Could not load the recorded runs.";
    }
  }

  function startReplay(evt) {
    evt.preventDefault();
    if (busy || !RECS) return;
    const rec = RECS.runs[$("#rp-select").value];
    if (!rec) return;
    race.replay = rec;
    const llmNames = { llm_error: "Claude (error feedback)", llm_flag: "Claude (failed flag only)", llm_blind: "Claude (blind)" };
    race.llmLabel = llmNames[rec.llm_condition] || "Claude";
    const speed = +$("#rp-speed").value;
    const lanes = Object.keys(rec.lanes).sort((a) => (a === "random" ? -1 : 1));
    const events = [{ type: "start", lanes, trials: rec.trials, epochs: rec.epochs, train_size: rec.train_size }];
    for (let i = 0; i < rec.trials; i++) {
      for (const lane of lanes) {
        const t = rec.lanes[lane].trials[i];
        if (!t) continue;
        events.push({ type: "trial_start", lane, trial: t.trial, _wait: 250 });
        if (lane === "llm" && t.prompt) {
          events.push({ type: "llm_prompt", lane, trial: t.trial, prompt: t.prompt });
          events.push({ type: "llm_reply", lane, trial: t.trial, response: t.response, input_tokens: t.input_tokens,
                        output_tokens: t.output_tokens, model: t.served_model, _wait: 900 });
        }
        if (t.config && Object.keys(t.config).length) {
          events.push({ type: "proposal", lane, trial: t.trial, config: t.config,
                        source: lane === "llm" ? "Claude" : "random sample", _wait: 300 });
        }
        (t.loss_curve || []).forEach((v, e) => {
          if (v !== null) events.push({ type: "progress", lane, trial: t.trial, x: e + 1, loss: v, _wait: 120 });
        });
        events.push({ type: "trial_end", lane, ...t, _wait: 350 });
      }
    }
    const summary = {};
    for (const lane of lanes) {
      const f = rec.lanes[lane].final;
      summary[lane] = { best_val_acc: f.best_val_acc, best_trial: f.best_trial, test_acc: f.test_acc, n_failed: f.n_failed,
                        n_trials: rec.lanes[lane].trials.length,
                        tokens: lane === "llm" && f.input_tokens ? { input: f.input_tokens, output: f.output_tokens } : null };
    }
    events.push({ type: "done", summary });
    if (speed === 0) { events.forEach(handleRace); return; }
    setBusy("replay");
    let at = 0;
    for (const ev of events) {
      at += (ev._wait || 0) / speed;
      race.timers.push(setTimeout(() => {
        handleRace(ev);
        if (ev.type === "done") { race.timers = []; setBusy(null); }
      }, at));
    }
  }
  function stopReplay() {
    race.timers.forEach(clearTimeout);
    race.timers = [];
    setBusy(null);
    raceStatus("Stopped.");
  }

  /* ================================================================ tabs + boot */
  function selectTab(which) {
    for (const [tab, panel] of [["#tab-live", "#race-live"], ["#tab-replay", "#race-replay"]]) {
      const on = tab === "#tab-" + which;
      $(tab).setAttribute("aria-selected", String(on));
      $(panel).hidden = !on;
    }
  }

  function linearInts(lo, hi) {
    const step = hi - lo <= 10 ? 1 : hi - lo <= 20 ? 2 : 5;
    const out = [];
    for (let v = Math.ceil(lo); v <= hi; v += step) out.push(v);
    return out;
  }

  async function boot() {
    Engine.start();
    EXP = await (await fetch("data/experiment.json")).json();
    renderKnobs();
    const epochs = [1, 2, 3], sizes = [1000, 2000, 5000], label = (n) => n.toLocaleString();
    fillSelect($("#p-epochs"), epochs, null, 2);
    fillSelect($("#r-epochs"), epochs, null, 1);
    fillSelect($("#p-size"), sizes, label, 2000);
    fillSelect($("#r-size"), sizes, label, 2000);
    fillSelect($("#r-trials"), Array.from({ length: 10 }, (_, i) => i + 1), null, 5);

    const xInts = (d) => Array.from({ length: Math.round(d[1]) + 1 }, (_, i) => i);
    playChart = Charts.create($("#play-chart"), {
      kind: "line", xLabel: "Epoch", yLabel: "Training loss", yFloor: 0, yMinSpan: 0.5, yLogAuto: true,
      refs: [{ y: LN10, label: "uniform guessing (ln 10)" }],
      empty: "The loss curve appears here as the network trains.",
      tipTitle: (x) => `epoch ${x.toFixed(2)}`, xDomain: [0, 2], xTicks: xInts,
    });
    for (const lane of ["random", "llm"]) {
      laneCharts[lane] = Charts.create(laneRole(lane, "loss"), {
        kind: "line", xLabel: "Epoch", yLabel: "Loss", yFloor: 0, yMinSpan: 0.5, legend: false, yLogAuto: true,
        refs: [{ y: LN10, label: "ln 10" }], empty: "Loss curve of the current trial",
        tipTitle: (x) => `epoch ${x.toFixed(2)}`, xDomain: [0, 2], xTicks: xInts,
      });
    }
    bestChart = Charts.create($("#best-chart"), {
      kind: "step", xLabel: "Trial", yLabel: "Best val accuracy", endLabels: true, yMinSpan: 0.04,
      yFormat: (v) => (v * 100).toFixed(v >= 0.995 ? 0 : 1) + "%", empty: "Appears after the first successful trial.",
      tipTitle: (x) => `after trial ${x}`, xTicks: (d) => linearInts(d[0], d[1]),
    });
    mapChart = Charts.create($("#map-chart"), {
      kind: "scatter", xLabel: "Learning rate (log)", yLabel: "Hidden units (log)", xLog: true, yLog: true,
      xDomain: [0.001, 10], yDomain: [18, 1024], empty: "Proposals appear here.",
    });

    setPlay(PRESETS.good);
    for (const r of [play.lr, play.hu, play.l2, play.l2on]) r.addEventListener("input", updatePlayOutputs);
    document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => setPlay(PRESETS[b.dataset.preset])));
    $("#play-form").addEventListener("submit", runPlay);
    $("#p-stop").addEventListener("click", () => Engine.cancel());
    $("#tab-live").addEventListener("click", () => selectTab("live"));
    $("#tab-replay").addEventListener("click", () => selectTab("replay"));
    $("#race-live").addEventListener("submit", runRace);
    $("#race-replay").addEventListener("submit", startReplay);
    $("#r-stop").addEventListener("click", stopRace);
    $("#rp-stop").addEventListener("click", stopReplay);
    loadRecordings();

    // Claude, when this view can ask it. Until then (or if never), random search still runs.
    const note = $("#r-note");
    note.textContent = "Checking whether Claude can run on this page...";
    const s = window.claude && window.claude.use ? await window.claude.use("sample").catch(() => null) : null;
    if (s) {
      sample = s;
      $("#r-llm").disabled = false;
      $("#r-llm").checked = true;
      $("#r-feedback").disabled = false;
      note.textContent = "Claude runs on your own Claude account: the first race asks you to allow it, and each trial uses a little of your usage. Claude thinks before it answers, so a trial can take 10\u201360 seconds.";
    } else {
      $("#r-llm").checked = false;
      note.textContent = "Claude can't run in this view (open the page on claude.ai while signed in). Random search still runs live, and the recorded runs show Claude's real prompts and replies.";
    }
  }

  boot().catch((e) => {
    const p = node("p", { class: "status error", text: "The page could not start: " + (e && e.message ? e.message : e) });
    document.querySelector(".hero").append(p);
  });
})();
