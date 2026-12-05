/* Small SVG chart helper for this page: line, step and scatter charts with linear or
   log axes, a dashed reference line, direct end labels, an HTML legend and a hover
   tooltip. Colors are CSS custom properties, so light/dark themes need no redraw logic. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const tip = () => document.getElementById("tip");

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) {
      if (k === "style") Object.assign(e.style, attrs.style);
      else if (k === "text") e.textContent = attrs.text;
      else e.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(e);
    return e;
  }

  function niceStep(span, count) {
    const raw = span / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const n = raw / mag;
    return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
  }

  function linearTicks(lo, hi, count) {
    if (hi <= lo) return [lo];
    const step = niceStep(hi - lo, count);
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) {
      out.push(+v.toPrecision(12));
    }
    return out;
  }

  function logTicks(lo, hi) {
    const a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi));
    const out = [];
    const dense = b - a <= 2;
    for (let k = a; k <= b; k++) {
      for (const m of dense ? [1, 2, 5] : [1]) {
        const v = m * Math.pow(10, k);
        if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
      }
    }
    return out;
  }

  function fmt(v) {
    if (v === 0) return "0";
    const a = Math.abs(v);
    if (a >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 0 });
    if (a >= 1) return +v.toPrecision(3) + "";
    if (a >= 0.001) return +v.toPrecision(2) + "";
    return v.toExponential(0);
  }

  function makeScale(domain, range, log) {
    const [d0, d1] = domain, [r0, r1] = range;
    if (log) {
      const l0 = Math.log10(d0), l1 = Math.log10(d1);
      const f = (v) => r0 + (Math.log10(Math.max(v, 1e-12)) - l0) / (l1 - l0 || 1) * (r1 - r0);
      f.invert = (p) => Math.pow(10, l0 + (p - r0) / (r1 - r0) * (l1 - l0));
      return f;
    }
    const f = (v) => r0 + (v - d0) / ((d1 - d0) || 1) * (r1 - r0);
    f.invert = (p) => d0 + (p - r0) / (r1 - r0) * (d1 - d0);
    return f;
  }

  function extent(values, fallback) {
    const v = values.filter((x) => x !== null && x !== undefined && isFinite(x));
    if (!v.length) return fallback;
    return [Math.min(...v), Math.max(...v)];
  }

  function showTip(evt, title, rows) {
    const t = tip();
    t.replaceChildren();
    if (title) {
      const h = document.createElement("div");
      h.className = "t-title";
      h.textContent = title;
      t.appendChild(h);
    }
    for (const r of rows) {
      const row = document.createElement("div");
      row.className = "t-row";
      if (r.color) {
        const i = document.createElement("i");
        i.style.background = r.color;
        row.appendChild(i);
      }
      const b = document.createElement("b");
      b.textContent = r.value;
      row.appendChild(b);
      if (r.label) {
        const s = document.createElement("span");
        s.textContent = r.label;
        row.appendChild(s);
      }
      t.appendChild(row);
    }
    t.hidden = false;
    const pad = 14, w = t.offsetWidth, h = t.offsetHeight;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - pad;
    t.style.left = Math.max(8, x) + "px";
    t.style.top = Math.max(8, y) + "px";
  }
  function hideTip() { const t = tip(); if (t) t.hidden = true; }

  function create(container, opts) {
    opts = Object.assign({ kind: "line", height: null, refs: [], legend: true,
                           endLabels: false, empty: "No data yet." }, opts);
    let series = [];
    let legendEl = null;
    if (opts.legend) {
      legendEl = document.createElement("div");
      legendEl.className = "legend";
      container.after(legendEl);
    }

    function renderLegend() {
      if (!legendEl) return;
      legendEl.replaceChildren();
      const shown = series.filter((s) => s.name);
      if (shown.length < 2 && opts.kind !== "scatter") { legendEl.hidden = true; return; }
      legendEl.hidden = false;
      for (const s of shown) {
        const sp = document.createElement("span");
        const i = document.createElement("i");
        if (opts.kind === "scatter") i.className = "dot";
        i.style.background = s.color;
        sp.append(i, document.createTextNode(s.name));
        legendEl.appendChild(sp);
      }
      if (opts.kind === "scatter") {
        const sp = document.createElement("span");
        const i = document.createElement("i");
        i.className = "hollow";
        sp.append(i, document.createTextNode("failed trial"));
        legendEl.appendChild(sp);
      }
    }

    function render() {
      const W = container.clientWidth || 300, H = container.clientHeight || 240;
      container.replaceChildren();
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" }, container);
      const m = { l: 52, r: opts.endLabels ? 104 : 14, t: 12, b: 40 };
      if (W < 420 && opts.endLabels) m.r = 84;
      const pts = series.flatMap((s) => s.points);
      if (!pts.length) {
        el("text", { class: "empty-note", x: W / 2, y: H / 2, "text-anchor": "middle", text: opts.empty }, svg);
        el("line", { class: "crosshair", x1: 16, x2: W - 16, y1: H - 24, y2: H - 24 }, svg);
        renderLegend();
        return;
      }

      let xd = opts.xDomain ? opts.xDomain.slice() : extent(pts.map((p) => p.x), [0, 1]);
      let yd = opts.yDomain ? opts.yDomain.slice() : extent(
        pts.map((p) => p.y).concat(opts.refs.map((r) => r.y)), [0, 1]);
      // A loss that explodes (e.g. 800 next to 0.3) would flatten everything else on a
      // linear axis, so such charts switch to a log axis and say so in the axis title.
      const yLog = !!opts.yLog || (!!opts.yLogAuto && yd[0] > 0 && yd[1] / yd[0] > 40);
      if (yLog && !opts.yDomain) yd = [yd[0] / 1.4, yd[1] * 1.4];
      if (!yLog && !opts.yDomain) {
        const span = Math.max(yd[1] - yd[0], opts.yMinSpan || 0.05);
        yd = [Math.max(opts.yFloor ?? -Infinity, yd[0] - span * 0.08), yd[1] + span * 0.08];
      }
      if (xd[0] === xd[1]) xd = opts.xLog ? [xd[0] / 2, xd[1] * 2] : [xd[0] - 0.5, xd[1] + 0.5];
      const ih = Math.max(40, H - m.t - m.b);
      const yt = yLog ? logTicks(yd[0], yd[1]) : linearTicks(yd[0], yd[1], Math.max(3, Math.floor(ih / 48)));
      const widest = Math.max(...yt.map((v) => (opts.yFormat || fmt)(v).length));
      m.l = Math.max(44, 28 + widest * 7);
      const iw = Math.max(40, W - m.l - m.r);
      const x = makeScale(xd, [m.l, m.l + iw], opts.xLog);
      const y = makeScale(yd, [m.t + ih, m.t], yLog);

      const ax = el("g", { class: "ax" }, svg);
      for (const v of yt) {
        el("line", { class: "grid", x1: m.l, x2: m.l + iw, y1: y(v), y2: y(v) }, ax);
        el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end", text: (opts.yFormat || fmt)(v) }, ax);
      }
      const xt = opts.xTicks ? opts.xTicks(xd) : opts.xLog ? logTicks(xd[0], xd[1])
        : linearTicks(xd[0], xd[1], Math.max(2, Math.floor(iw / 70)));
      for (const v of xt) {
        el("text", { x: x(v), y: m.t + ih + 18, "text-anchor": "middle", text: (opts.xFormat || fmt)(v) }, ax);
      }
      el("line", { class: "base", x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih }, ax);
      if (opts.xLabel) el("text", { class: "ax-title", x: m.l + iw / 2, y: H - 4, "text-anchor": "middle", text: opts.xLabel }, svg);
      if (opts.yLabel) el("text", { class: "ax-title", x: -(m.t + ih / 2), y: 12, transform: "rotate(-90)", "text-anchor": "middle", text: opts.yLabel + (yLog && !opts.yLog ? " (log)" : "") }, svg);

      for (const r of opts.refs) {
        if (r.y < yd[0] || r.y > yd[1]) continue;
        const g = el("g", { class: "ref" }, svg);
        el("line", { x1: m.l, x2: m.l + iw, y1: y(r.y), y2: y(r.y) }, g);
        el("text", { x: m.l + iw - 4, y: y(r.y) - 5, "text-anchor": "end", text: r.label }, g);
      }

      const clipId = "c" + Math.random().toString(36).slice(2);
      const clip = el("clipPath", { id: clipId }, el("defs", {}, svg));
      el("rect", { x: m.l - 6, y: m.t - 6, width: iw + 12, height: ih + 12 }, clip);
      const plot = el("g", { "clip-path": `url(#${clipId})` }, svg);

      const ends = [];
      for (const s of series) {
        const p = s.points.filter((q) => q.y !== null && isFinite(q.y));
        if (!p.length) continue;
        if (opts.kind === "scatter") {
          for (const q of p) {
            el("circle", {
              cx: x(q.x), cy: y(q.y), r: 5.5,
              style: q.hollow
                ? { fill: "var(--surface)", stroke: s.color, strokeWidth: "2px" }
                : { fill: s.color, stroke: "var(--surface)", strokeWidth: "2px" },
            }, plot);
            if (q.label !== undefined) {
              el("text", { class: "pt-label", x: x(q.x) + 8, y: y(q.y) - 6, text: q.label }, svg);
            }
          }
          continue;
        }
        let d = "";
        p.forEach((q, i) => {
          const px = x(q.x), py = y(q.y);
          if (i === 0) d += `M${px},${py}`;
          else if (opts.kind === "step") d += `H${px}V${py}`;
          else d += `L${px},${py}`;
        });
        if (opts.kind === "step" && opts.stepTo !== undefined) d += `H${x(Math.max(opts.stepTo, p[p.length - 1].x))}`;
        el("path", { d, style: { fill: "none", stroke: s.color, strokeWidth: "2px", strokeLinejoin: "round" } }, plot);
        const last = p[p.length - 1];
        const lx = opts.kind === "step" && opts.stepTo !== undefined ? Math.max(opts.stepTo, last.x) : last.x;
        el("circle", { cx: x(lx), cy: y(last.y), r: 4, style: { fill: s.color, stroke: "var(--surface)", strokeWidth: "2px" } }, svg);
        ends.push({ s, px: x(lx), py: y(last.y), v: last.y });
      }

      if (opts.endLabels && ends.length) {
        ends.sort((a, b) => a.py - b.py);
        for (let i = 1; i < ends.length; i++) {
          if (ends[i].py - ends[i - 1].py < 15) ends[i].py = ends[i - 1].py + 15;
        }
        for (const e of ends) {
          el("text", { class: "end-label", x: e.px + 8, y: e.py + 4,
                       text: `${e.s.short || e.s.name} ${(opts.yFormat || fmt)(e.v)}` }, svg);
        }
      }

      // Hover layer.
      const hit = el("rect", { x: m.l, y: m.t, width: iw, height: ih, style: { fill: "transparent" } }, svg);
      const cross = el("line", { class: "crosshair", y1: m.t, y2: m.t + ih, visibility: "hidden" }, svg);
      hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); });
      hit.addEventListener("pointermove", (evt) => {
        const rect = svg.getBoundingClientRect();
        const sx = (evt.clientX - rect.left) * (W / rect.width);
        const sy = (evt.clientY - rect.top) * (H / rect.height);
        if (opts.kind === "scatter") {
          let best = null, bd = 22 * 22;
          for (const s of series) for (const q of s.points) {
            const dx = x(q.x) - sx, dy = y(q.y) - sy, d2 = dx * dx + dy * dy;
            if (d2 < bd) { bd = d2; best = { s, q }; }
          }
          if (!best) { hideTip(); return; }
          showTip(evt, best.q.title || best.s.name,
                  (best.q.tip || []).map(([label, value], i) => ({ label, value, color: i === 0 ? best.s.color : null })));
          return;
        }
        const xv = x.invert(sx);
        const xs = [...new Set(pts.map((q) => q.x))].sort((a, b) => a - b);
        let near = xs[0];
        for (const v of xs) if (Math.abs(x(v) - sx) < Math.abs(x(near) - sx)) near = v;
        const at = opts.kind === "step" ? Math.max(near, Math.min(xv, xd[1])) : near;
        cross.setAttribute("x1", x(opts.kind === "step" ? near : near));
        cross.setAttribute("x2", x(opts.kind === "step" ? near : near));
        cross.setAttribute("visibility", "visible");
        const rows = [];
        for (const s of series) {
          let q = null;
          for (const p of s.points) {
            if (opts.kind === "step" ? p.x <= at + 1e-9 : Math.abs(p.x - near) < 1e-9) q = p;
          }
          if (q && q.y !== null) rows.push({ value: (opts.yFormat || fmt)(q.y), label: s.name, color: s.color });
        }
        showTip(evt, opts.tipTitle ? opts.tipTitle(near) : `${opts.xLabel || "x"}: ${fmt(near)}`, rows);
      });
      renderLegend();
    }

    let raf = 0;
    const schedule = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(render); };
    new ResizeObserver(schedule).observe(container);
    render();
    return {
      set(newSeries, extra) { series = newSeries; if (extra) Object.assign(opts, extra); schedule(); },
      clear() { series = []; schedule(); },
      opts,
    };
  }

  window.Charts = { create, fmt, hideTip };
})();
