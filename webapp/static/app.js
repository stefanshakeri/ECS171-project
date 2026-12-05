/* Page logic: knob cards, the single-network playground, and the random-vs-Claude race
   (live over server-sent events, or replayed from a recorded run). */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const LN10 = Math.log(10);
  const COLORS = { random: "var(--random)", llm: "var(--llm)" };
  const NAMES = { random: "Random search", llm: "Claude" };
  const FAILURES = {
    diverged: "Diverged: the loss became NaN or infinite",
    high_loss: "Loss ended above ln 10, worse than uniform guessing",
    below_chance: "Validation accuracy at or below 15% (chance is 10%)",
    exception: "Training crashed with an error",
    invalid_proposal: "The proposal was outside the allowed ranges or unreadable",
  };
  const SHORT_FAIL = { diverged: "diverged", high_loss: "loss > ln 10", below_chance: "at chance",
                       exception: "error", invalid_proposal: "invalid proposal" };
  let CFG = null;

  const pct = (v) => (v === null || v === undefined ? "–" : (v * 100).toFixed(1) + "%");
  const num = (v) => Charts.fmt(v);
  const fmtL2 = (v) => (v === 0 ? "0 (off)" : Number(v).toExponential(1));
  const fmtCfgVal = (k, v) => (k === "learning_rate" ? (+v).toPrecision(2).replace(/\.?0+$/, "")
    : k === "l2_penalty" ? fmtL2(+v) : String(v));
  const CFG_LABELS = { learning_rate: "lr", hidden_units: "hidden", batch_size: "batch",
                       l2_penalty: "L2", activation: "act" };

  function node(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const k in props || {}) {
      if (k === "class") e.className = props[k];
      else if (k === "text") e.textContent = props[k];
      else if (k === "style") e.style.cssText = props[k];
      else e.setAttribute(k, props[k]);
    }
    for (const c of kids) if (c !== null && c !== undefined) e.append(c);
    return e;
  }
  function cfgChips(cfg) {
    const wrap = node("div", { class: "cfg" });
    for (const k of Object.keys(CFG_LABELS)) {
      if (cfg && k in cfg) {
        wrap.append(node("span", {}, node("b", { text: CFG_LABELS[k] }), fmtCfgVal(k, cfg[k])));
      }
    }
    return wrap;
  }
  function badge(failed, type, extra) {
    if (failed) return node("span", { class: "badge fail", text: "✕ " + (SHORT_FAIL[type] || "failed") });
    return node("span", { class: "badge ok", text: "✓ " + (extra || "ok") });
  }

  /* ------------------------------------------------------------------ theme */
  const themeBtn = $("#theme");
  const applyTheme = (t) => { if (t) document.documentElement.dataset.theme = t; };
  try { applyTheme(localStorage.getItem("theme")); } catch (e) { /* storage blocked */ }
  themeBtn.addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = cur === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("theme", next); } catch (e) { /* ignore */ }
  });

  /* ------------------------------------------------------------------ knobs */
  const KNOBS = {
    learning_rate: {
      title: "Learning rate",
      what: "How big a step the network takes each time it corrects itself.",
      tradeoff: "Too small and it barely learns in the time it has. Too big and it overshoots: the loss jumps up or turns into NaN, and the trial fails.",
    },
    hidden_units: {
      title: "Hidden units",
      what: "How many neurons sit in the hidden layer, i.e. how much the network can represent.",
      tradeoff: "Too few can't separate 10 classes well. More is more capable but slower to train.",
    },
    batch_size: {
      title: "Batch size",
      what: "How many images are averaged into each update.",
      tradeoff: "20 gives five times more (noisier) updates per epoch than 100, and runs slower on a CPU.",
    },
    l2_penalty: {
      title: "L2 penalty",
      what: "A pull on every weight toward zero, to stop the network from memorizing.",
      tradeoff: "Random search turns it off half the time. In our preliminary runs it mattered far less than the learning rate.",
    },
    activation: {
      title: "Activation",
      what: "The squashing function each hidden neuron applies.",
      tradeoff: "Sigmoid outputs 0 to 1 and tends to learn slowly; tanh is centered on 0 and usually trains faster.",
    },
  };
  function renderKnobs() {
    const host = $("#knob-cards");
    for (const [k, info] of Object.entries(KNOBS)) {
      const p = CFG.search_space[k];
      const range = p.type === "categorical" ? p.choices.join(" or ")
        : `${num(p.low)} to ${num(p.high)}${p.log ? ", log scale" : ""}${p.zero_prob ? ", or 0" : ""}`;
      host.append(node("article", { class: "card" },
        node("h3", { text: info.title }),
        node("div", { class: "range", text: `${k} · ${range}` }),
        node("p", { text: info.what }),
        node("div", { class: "tradeoff", text: info.tradeoff })));
    }
  }

  function fillSelect(sel, values, label, chosen) {
    sel.replaceChildren(...values.map((v) => {
      const o = node("option", { value: v, text: label ? label(v) : v });
      if (v === chosen) o.selected = true;
      return o;
    }));
  }

  /* ------------------------------------------------------------------ playground */
  const play = {
    lr: $("#p-lr"), hu: $("#p-hu"), l2: $("#p-l2"), l2on: $("#p-l2-on"),
    es: null, trials: [], previous: null, current: [], epochs: 2,
  };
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
    good: { learning_rate: 0.1, hidden_units: 256, batch_size: 100, l2_penalty: 0, activation: "tanh" },
    high: { learning_rate: 8, hidden_units: 256, batch_size: 20, l2_penalty: 0, activation: "tanh" },
    low: { learning_rate: 0.001, hidden_units: 256, batch_size: 100, l2_penalty: 0, activation: "sigmoid" },
    tiny: { learning_rate: 0.1, hidden_units: 18, batch_size: 100, l2_penalty: 0, activation: "tanh" },
  };
  let playChart;

  function drawPlay() {
    const s = [];
    if (play.previous && play.previous.length) {
      s.push({ id: "prev", name: "Previous run", short: "prev", color: "var(--muted)", points: play.previous });
    }
    s.push({ id: "cur", name: "This run", short: "now", color: "var(--accent)", points: play.current });
    playChart.set(s, { xDomain: [0, play.epochs] });
  }

  function playStatus(msg, isError) {
    const st = $("#play-status");
    st.replaceChildren(msg);
    st.classList.toggle("error", !!isError);
  }

  function runPlay(evt) {
    evt.preventDefault();
    if (play.es) return;
    const cfg = readPlay();
    play.epochs = +$("#p-epochs").value;
    const q = new URLSearchParams({ ...cfg, dataset: $("#p-dataset").value, epochs: play.epochs,
                                    train_size: $("#p-size").value, seed: 0 });
    if (play.current.length) play.previous = play.current;
    play.current = [];
    drawPlay();
    $("#play-result").hidden = true;
    $("#p-run").disabled = true;
    $("#p-stop").hidden = false;
    playStatus("Starting...");
    const es = new EventSource("/api/train/stream?" + q);
    play.es = es;
    const finish = () => { es.close(); play.es = null; $("#p-run").disabled = false; $("#p-stop").hidden = true; };
    es.onmessage = (m) => {
      const ev = JSON.parse(m.data);
      if (ev.type === "status" || ev.type === "queued") playStatus(ev.message);
      else if (ev.type === "start") playStatus(`Training on ${ev.train_size.toLocaleString()} images for ${ev.epochs} epoch${ev.epochs > 1 ? "s" : ""}, then scoring on ${ev.val_size.toLocaleString()} held-out images...`);
      else if (ev.type === "progress") {
        play.current.push({ x: ev.x, y: ev.loss });
        drawPlay();
      } else if (ev.type === "done") {
        finish();
        if (!play.current.length && ev.loss_curve && ev.loss_curve.length) {
          play.current = ev.loss_curve.map((v, i) => ({ x: i + 1, y: v }));
          drawPlay();
        }
        showPlayResult(ev, $("#p-dataset").value);
      } else if (ev.type === "fatal") { finish(); playStatus(ev.message, true); }
      else if (ev.type === "cancelled") { finish(); playStatus("Stopped."); }
    };
    es.onerror = () => { if (play.es) { finish(); playStatus("The connection to the server was lost. Try again.", true); } };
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
        node("p", { class: "hint", text: "The share of 10,000 held-out images the network labeled correctly. Chance is 10%." }));
      playStatus("Done. Change a knob and train again to compare.");
    }
    play.trials.push({ dataset, cfg: r.config, ...r });
    renderMyTrials();
  }

  function renderMyTrials() {
    $("#my-trials-panel").hidden = false;
    const tbl = $("#my-trials");
    const head = node("tr", {}, ...["#", "Dataset", "Settings", "Val acc", "Result", "Best so far"]
      .map((h, i) => node("th", { class: i === 3 || i === 5 ? "num" : "", text: h })));
    const best = {};
    const rows = play.trials.map((t, i) => {
      const prev = best[t.dataset] || 0;
      best[t.dataset] = Math.max(prev, t.failed ? 0 : t.val_acc);
      return node("tr", {},
        node("td", { text: i + 1 }),
        node("td", { text: t.dataset === "mnist" ? "MNIST" : "Fashion" }),
        node("td", {}, cfgChips(t.cfg)),
        node("td", { class: "num", text: t.failed ? "0 (failed)" : pct(t.val_acc) }),
        node("td", {}, badge(t.failed, t.failure_type)),
        node("td", { class: "num", text: pct(best[t.dataset] || null) }));
    });
    tbl.replaceChildren(node("thead", {}, head), node("tbody", {}, ...rows));
  }

  /* ------------------------------------------------------------------ race */
  const race = {
    es: null, timers: [], lanes: ["random", "llm"], trials: { random: [], llm: [] },
    epochs: 2, total: 8, curves: { random: [], llm: [] }, llmLabel: "Claude",
    replay: null,
  };
  let bestChart, mapChart;
  const laneCharts = {};

  function laneEl(lane) { return $(`.lane[data-lane="${lane}"]`); }
  function laneRole(lane, role) { return laneEl(lane).querySelector(`[data-role="${role}"]`); }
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
      const on = ev.lanes.includes(lane);
      laneEl(lane).hidden = !on;
      laneRole(lane, "current").replaceChildren(node("p", { class: "muted", text: "Waiting for the first trial..." }));
      laneRole(lane, "meta").textContent = "";
    }
    laneEl("llm").querySelector("h3").textContent = race.llmLabel;
    laneRole("llm", "prompt").textContent = "";
    laneRole("llm", "prompt-meta").textContent = "";
    laneRole("llm", "reply-box").hidden = true;
    laneRole("llm", "thinking-box").hidden = true;
    for (const lane of ["random", "llm"]) drawLaneLoss(lane);
    drawRaceCharts();
    renderRaceTable();
  }

  function drawLaneLoss(lane) {
    laneCharts[lane].set([{ id: lane, name: NAMES[lane], color: COLORS[lane], points: race.curves[lane] }],
                         { xDomain: [0, race.epochs] });
  }

  function drawRaceCharts() {
    const series = race.lanes.map((lane) => {
      const pts = race.trials[lane].filter((t) => t.best_so_far > 0).map((t) => ({ x: t.trial, y: t.best_so_far }));
      return { id: lane, name: lane === "llm" ? race.llmLabel : NAMES[lane], short: lane === "llm" ? "LLM" : "Random",
               color: COLORS[lane], points: pts };
    });
    const maxTrial = Math.max(1, ...race.lanes.map((l) => race.trials[l].length));
    bestChart.set(series, { xDomain: [1, Math.max(2, race.total)], stepTo: maxTrial });
    mapChart.set(race.lanes.map((lane) => ({
      id: lane, name: lane === "llm" ? race.llmLabel : NAMES[lane], color: COLORS[lane],
      points: race.trials[lane].filter((t) => t.config && t.config.learning_rate > 0 && t.config.hidden_units > 0)
        .map((t) => ({
          x: +t.config.learning_rate, y: +t.config.hidden_units, hollow: t.failed, label: t.trial,
          title: `${lane === "llm" ? race.llmLabel : NAMES[lane]} · trial ${t.trial}`,
          tip: [["validation accuracy", t.failed ? "0 (" + (SHORT_FAIL[t.failure_type] || "failed") + ")" : pct(t.val_acc)],
                ["learning rate", fmtCfgVal("learning_rate", t.config.learning_rate)],
                ["hidden units", String(t.config.hidden_units)],
                ["batch / activation", `${t.config.batch_size} / ${t.config.activation}`]],
        })),
    })));
  }

  function renderRaceTable() {
    const tbl = $("#race-table");
    const head = node("tr", {}, ...["Method", "Trial", "Learning rate", "Hidden", "Batch", "L2", "Activation", "Val acc", "Result"]
      .map((h, i) => node("th", { class: [1, 3, 7].includes(i) ? "num" : "", text: h })));
    const rows = [];
    const bestIdx = {};
    for (const lane of race.lanes) {
      let b = -1, bi = -1;
      race.trials[lane].forEach((t, i) => { if (!t.failed && t.val_acc > b) { b = t.val_acc; bi = i; } });
      bestIdx[lane] = bi;
    }
    const n = Math.max(0, ...race.lanes.map((l) => race.trials[l].length));
    for (let i = 0; i < n; i++) {
      for (const lane of race.lanes) {
        const t = race.trials[lane][i];
        if (!t) continue;
        const c = t.config || {};
        const has = (k) => (k in c ? fmtCfgVal(k, c[k]) : "–");
        const res = node("td", {}, badge(t.failed, t.failure_type));
        if (t.fails_current_rule) res.append(" ", node("span", { class: "badge note", text: "fails today's rule" }));
        if (i === bestIdx[lane]) res.append(" ", node("span", { class: "badge best", text: "best" }));
        rows.push(node("tr", { class: i === bestIdx[lane] ? "is-best" : "" },
          node("td", {}, node("span", { class: "who" }, node("span", { class: `swatch s-${lane}` }), lane === "llm" ? race.llmLabel : NAMES[lane])),
          node("td", { class: "num", text: t.trial }),
          node("td", { text: has("learning_rate") }), node("td", { class: "num", text: has("hidden_units") }),
          node("td", { text: has("batch_size") }), node("td", { text: has("l2_penalty") }),
          node("td", { text: has("activation") }),
          node("td", { class: "num", text: t.failed ? "0" : pct(t.val_acc) }), res));
      }
    }
    tbl.replaceChildren(node("thead", {}, head), node("tbody", {}, ...rows));
  }

  function laneMeta(lane) {
    const ts = race.trials[lane];
    const best = Math.max(0, ...ts.map((t) => t.best_so_far || 0));
    const fails = ts.filter((t) => t.failed).length;
    laneRole(lane, "meta").textContent =
      `${ts.length}/${race.total} trials · best ${best > 0 ? pct(best) : "–"} · ${fails} failed`;
  }

  function handleRace(ev) {
    const lane = ev.lane;
    switch (ev.type) {
      case "status": case "queued": raceStatus(ev.message); break;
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
          node("p", { class: "muted", text: lane === "llm" ? "Claude is reading the history and choosing..." : "Drawing random settings..." }));
        break;
      case "llm_prompt":
        laneRole("llm", "prompt").textContent = (ev.system ? "SYSTEM PROMPT\n" + ev.system + "\n\nUSER MESSAGE\n" : "") + ev.prompt;
        laneRole("llm", "prompt-meta").textContent = `(trial ${ev.trial})`;
        break;
      case "llm_reply": {
        const box = laneRole("llm", "reply-box");
        box.hidden = false;
        let pretty = ev.response || "";
        try { const o = JSON.parse(pretty); delete o.rationale; pretty = JSON.stringify(o, null, 1); } catch (e) { /* show raw */ }
        laneRole("llm", "reply").textContent = pretty;
        laneRole("llm", "rationale").textContent = ev.rationale ? "“" + ev.rationale + "”" : "";
        laneRole("llm", "rationale").hidden = !ev.rationale;
        const bits = [`trial ${ev.trial}`];
        if (ev.input_tokens) bits.push(`${ev.input_tokens.toLocaleString()} tokens in, ${ev.output_tokens.toLocaleString()} out`);
        if (ev.cost) bits.push(`≈ $${ev.cost.toFixed(3)}`);
        if (ev.seconds) bits.push(`${ev.seconds.toFixed(1)} s`);
        laneRole("llm", "reply-meta").textContent = "· " + bits.join(" · ");
        laneRole("llm", "thinking-box").hidden = !ev.thinking;
        laneRole("llm", "thinking").textContent = ev.thinking || "";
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
               node("span", { class: "muted", text: `· proposed by ${ev.source}` })),
          cfgChips(ev.config),
          node("p", { class: "outcome muted", text: "Training..." }));
        break;
      case "progress":
        race.curves[lane].push({ x: ev.x, y: ev.loss });
        drawLaneLoss(lane);
        break;
      case "trial_end": {
        race.trials[lane].push(ev);
        if (!race.curves[lane].length && ev.loss_curve) {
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
        laneRole(lane, "current").replaceChildren(node("p", { class: "status error", text: ev.message }));
        break;
      case "done": endRace(); showSummary(ev.summary); raceStatus(race.replay ? "Replay finished." : "Race finished."); break;
      case "fatal": endRace(); raceStatus(ev.message, true); break;
      case "cancelled": endRace(); raceStatus("Stopped."); break;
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
      add("Found at trial", s.best_trial ? `${s.best_trial} of ${s.n_trials}` : "–");
      add("Test accuracy of that config", pct(s.test_acc));
      add("Failed trials", `${s.n_failed} of ${s.n_trials}`);
      if (s.tokens && s.tokens.input) add("Claude API usage", `${(s.tokens.input + s.tokens.output).toLocaleString()} tokens${s.tokens.cost ? `, ≈ $${s.tokens.cost.toFixed(2)}` : ""}`);
      cards.append(node("div", { class: "summary-card" },
        node("div", { class: "head" }, node("span", { class: `swatch s-${lane}` }), lane === "llm" ? race.llmLabel : NAMES[lane]),
        kv));
    }
    const notes = node("ul", { class: "takeaways" });
    const r = summary.random, l = summary.llm;
    if (r && l && r.best_val_acc && l.best_val_acc) {
      const diff = (l.best_val_acc - r.best_val_acc) * 100;
      notes.append(node("li", { text: Math.abs(diff) < 0.5
        ? `Both methods ended within half a point of each other (${pct(l.best_val_acc)} vs. ${pct(r.best_val_acc)}).`
        : `${diff > 0 ? race.llmLabel : "Random search"} ended ${Math.abs(diff).toFixed(1)} points ahead (${pct(Math.max(l.best_val_acc, r.best_val_acc))} vs. ${pct(Math.min(l.best_val_acc, r.best_val_acc))}).` }));
      const reach = (lane, target) => {
        const t = race.trials[lane].find((x) => !x.failed && x.val_acc >= target);
        return t ? t.trial : null;
      };
      const target = Math.min(l.best_val_acc, r.best_val_acc) - 0.005;
      const tr = reach("random", target), tl = reach("llm", target);
      if (tr && tl && tr !== tl) {
        notes.append(node("li", { text: `To get within half a point of ${pct(target + 0.005)}, ${tl < tr ? race.llmLabel : "random search"} needed ${Math.min(tl, tr)} trial${Math.min(tl, tr) > 1 ? "s" : ""}; the other needed ${Math.max(tl, tr)}.` }));
      }
    }
    if (r && l) {
      notes.append(node("li", { text: `Failed trials: random search ${r.n_failed}, ${race.llmLabel} ${l.n_failed}. Each failed trial is a wasted training run.` }));
    }
    if (race.trials.random.length && race.trials.llm.length) {
      const spread = (lane) => {
        const lrs = race.trials[lane].map((t) => t.config && +t.config.learning_rate).filter((v) => v > 0);
        return lrs.length > 1 ? Math.log10(Math.max(...lrs) / Math.min(...lrs)) : 0;
      };
      notes.append(node("li", { text: `Learning rates tried spanned ${spread("random").toFixed(1)} powers of ten for random search and ${spread("llm").toFixed(1)} for ${race.llmLabel}. A narrower spread means more exploiting, less exploring.` }));
    }
    notes.append(node("li", { text: "This is one short, noisy run. The study compares 30 trials per method over 5 seeds before drawing conclusions." }));
    box.replaceChildren(node("h3", { text: "Result" }), cards, notes);
  }

  function endRace() {
    if (race.es) { race.es.close(); race.es = null; }
    race.timers.forEach(clearTimeout);
    race.timers = [];
    $("#r-run").disabled = false; $("#r-stop").hidden = true;
    $("#rp-run").disabled = false; $("#rp-stop").hidden = true;
    Charts.hideTip();
  }

  function startLive(evt) {
    evt.preventDefault();
    if (race.es || race.timers.length) return;
    race.replay = null;
    race.llmLabel = "Claude";
    const useLlm = $("#r-llm").checked;
    const q = new URLSearchParams({
      dataset: $("#r-dataset").value, trials: $("#r-trials").value, epochs: $("#r-epochs").value,
      train_size: $("#r-size").value, seed: $("#r-seed").value || 0, llm: useLlm,
      feedback: $("#r-feedback").value, code: $("#r-code").value,
    });
    $("#r-run").disabled = true; $("#r-stop").hidden = false;
    raceStatus("Starting...");
    const es = new EventSource("/api/race/stream?" + q);
    race.es = es;
    es.onmessage = (m) => handleRace(JSON.parse(m.data));
    es.onerror = () => { if (race.es) { endRace(); raceStatus("The connection to the server was lost. Try again.", true); } };
  }

  /* --------------------------------------------------------------- replay */
  async function loadRecordings() {
    const sel = $("#rp-select");
    try {
      const list = await (await fetch("/api/recordings")).json();
      list.sort((a, b) => (b.llm_condition === "llm_error") - (a.llm_condition === "llm_error")
        || ["raw", "smoke", "prelim"].indexOf(a.source) - ["raw", "smoke", "prelim"].indexOf(b.source));
      sel.replaceChildren(...list.map((r) => node("option", { value: r.id, text: r.label })));
      sel._list = list;
      const show = () => {
        const r = list.find((x) => x.id === sel.value);
        $("#rp-detail").textContent = r ? r.detail + (r.source === "smoke"
          ? ". Recorded before the ln 10 loss rule was added, so a trial the rule would now fail is marked." : ".") : "";
      };
      sel.onchange = show;
      show();
      if (!list.length) $("#rp-detail").textContent = "No recorded runs are available on this server.";
    } catch (e) {
      $("#rp-detail").textContent = "Could not load the recorded runs.";
    }
  }

  async function startReplay(evt) {
    evt.preventDefault();
    if (race.es || race.timers.length) return;
    const id = $("#rp-select").value;
    if (!id) return;
    const rec = await (await fetch("/api/recordings/" + encodeURIComponent(id))).json();
    race.replay = rec;
    const llmNames = { llm_error: "Claude (error feedback)", llm_flag: "Claude (failed flag only)", llm_blind: "Claude (blind)" };
    race.llmLabel = llmNames[rec.llm_condition] || "Claude";
    const speed = +$("#rp-speed").value;
    const lanes = Object.keys(rec.lanes).sort((a, b) => (a === "random" ? -1 : 1));
    const events = [{ type: "start", lanes, trials: rec.trials, epochs: rec.epochs, train_size: rec.train_size }];
    for (let i = 0; i < rec.trials; i++) {
      for (const lane of lanes) {
        const t = rec.lanes[lane].trials[i];
        if (!t) continue;
        events.push({ type: "trial_start", lane, trial: t.trial, _wait: 250 });
        if (lane === "llm" && t.prompt) {
          events.push({ type: "llm_prompt", lane, trial: t.trial, prompt: t.prompt });
          const cost = t.input_tokens ? (t.input_tokens * 4 + t.output_tokens * 20) / 1e6 : null;
          events.push({ type: "llm_reply", lane, trial: t.trial, response: t.response, input_tokens: t.input_tokens,
                        output_tokens: t.output_tokens, cost, _wait: 900 });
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
      summary[lane] = { best_val_acc: f.best_val_acc, best_trial: f.best_trial, test_acc: f.test_acc,
                        n_failed: f.n_failed, n_trials: rec.lanes[lane].trials.length,
                        tokens: lane === "llm" && f.input_tokens ? { input: f.input_tokens, output: f.output_tokens,
                          cost: (f.input_tokens * 4 + f.output_tokens * 20) / 1e6 } : null };
    }
    events.push({ type: "done", summary });
    $("#rp-run").disabled = true; $("#rp-stop").hidden = false;
    if (speed === 0) { events.forEach(handleRace); return; }
    let at = 0;
    for (const ev of events) {
      at += (ev._wait || 0) / speed;
      race.timers.push(setTimeout(() => {
        handleRace(ev);
        if (ev.type === "done") race.timers = [];
      }, at));
    }
  }

  /* ------------------------------------------------------------------ tabs */
  function selectTab(which) {
    for (const [tab, panel] of [["#tab-live", "#race-live"], ["#tab-replay", "#race-replay"]]) {
      const on = tab === "#tab-" + which;
      $(tab).setAttribute("aria-selected", on);
      $(panel).hidden = !on;
    }
  }

  /* ------------------------------------------------------------------ boot */
  async function boot() {
    CFG = await (await fetch("/api/config")).json();
    renderKnobs();
    $("#model-name").textContent = CFG.llm_model;
    const L = CFG.limits;
    const epochs = Array.from({ length: L.max_epochs }, (_, i) => i + 1);
    const label = (n) => n.toLocaleString();
    fillSelect($("#p-epochs"), epochs, null, 2);
    fillSelect($("#r-epochs"), epochs, null, 2);
    fillSelect($("#p-size"), L.train_sizes, label, L.train_sizes.includes(5000) ? 5000 : L.train_sizes[0]);
    fillSelect($("#r-size"), L.train_sizes, label, L.train_sizes.includes(5000) ? 5000 : L.train_sizes[0]);
    fillSelect($("#r-trials"), Array.from({ length: L.max_trials }, (_, i) => i + 1), null, Math.min(8, L.max_trials));

    playChart = Charts.create($("#play-chart"), {
      kind: "line", xLabel: "Epoch", yLabel: "Training loss", yFloor: 0, yMinSpan: 0.5, yLogAuto: true,
      refs: [{ y: LN10, label: "uniform guessing (ln 10)" }], endLabels: false,
      empty: "The loss curve appears here as the network trains.",
      tipTitle: (x) => `epoch ${x.toFixed(2)}`, xDomain: [0, 2],
      xTicks: (d) => Array.from({ length: Math.round(d[1]) + 1 }, (_, i) => i),
    });
    for (const lane of ["random", "llm"]) {
      laneCharts[lane] = Charts.create(laneRole(lane, "loss"), {
        kind: "line", xLabel: "Epoch", yLabel: "Loss", yFloor: 0, yMinSpan: 0.5, legend: false, yLogAuto: true,
        refs: [{ y: LN10, label: "ln 10" }], empty: "Loss curve of the current trial",
        tipTitle: (x) => `epoch ${x.toFixed(2)}`, xDomain: [0, 2],
        xTicks: (d) => Array.from({ length: Math.round(d[1]) + 1 }, (_, i) => i),
      });
    }
    bestChart = Charts.create($("#best-chart"), {
      kind: "step", xLabel: "Trial", yLabel: "Best val accuracy", endLabels: true, yMinSpan: 0.04,
      yFormat: (v) => (v * 100).toFixed(v >= 0.995 ? 0 : 1) + "%", empty: "Appears after the first successful trial.",
      tipTitle: (x) => `after trial ${x}`,
      xTicks: (d) => linearInts(d[0], d[1]),
    });
    mapChart = Charts.create($("#map-chart"), {
      kind: "scatter", xLabel: "Learning rate (log)", yLabel: "Hidden units (log)", xLog: true, yLog: true,
      xDomain: [0.001, 10], yDomain: [18, 1024], empty: "Proposals appear here.",
    });

    setPlay(PRESETS.good);
    for (const r of [play.lr, play.hu, play.l2, play.l2on]) r.addEventListener("input", updatePlayOutputs);
    document.querySelectorAll("[data-preset]").forEach((b) =>
      b.addEventListener("click", () => setPlay(PRESETS[b.dataset.preset])));
    $("#play-form").addEventListener("submit", runPlay);
    $("#p-stop").addEventListener("click", () => {
      if (play.es) { play.es.close(); play.es = null; }
      $("#p-run").disabled = false; $("#p-stop").hidden = true;
      playStatus("Stopped.");
    });

    $("#tab-live").addEventListener("click", () => selectTab("live"));
    $("#tab-replay").addEventListener("click", () => selectTab("replay"));
    $("#race-live").addEventListener("submit", startLive);
    $("#race-replay").addEventListener("submit", startReplay);
    $("#r-stop").addEventListener("click", () => { endRace(); raceStatus("Stopped."); });
    $("#rp-stop").addEventListener("click", () => { endRace(); raceStatus("Stopped."); });

    const note = $("#r-note");
    if (!CFG.llm_available) {
      $("#r-llm").checked = false;
      $("#r-llm").disabled = true;
      $("#r-feedback").disabled = true;
      note.textContent = "This server has no Claude API key, so only random search can run live. The recorded runs show Claude's real proposals, prompts and replies.";
      selectTab("replay");
    } else {
      $("#r-code-field").hidden = !CFG.access_code_required;
      note.textContent = `Each Claude call costs about one to two cents. This server allows ${CFG.limits.llm_runs_per_hour} live Claude runs per visitor per hour; ${CFG.llm_calls_left_today} calls are left today.`;
    }
    loadRecordings();
  }

  function linearInts(lo, hi) {
    const span = hi - lo;
    const step = span <= 10 ? 1 : span <= 20 ? 2 : 5;
    const out = [];
    for (let v = Math.ceil(lo); v <= hi; v += step) out.push(v);
    return out;
  }

  boot().catch((e) => {
    document.querySelector(".hero").append(node("p", { class: "status error", text: "Could not reach the server: " + e }));
  });
})();
