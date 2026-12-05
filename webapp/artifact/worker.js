/* Trains the project's one-hidden-layer MLP in a background thread, mirroring
   src/train.py: plain SGD (no momentum, constant learning rate), weight decay applied to
   every parameter as torch.optim.SGD(weight_decay=...) does, Glorot-uniform weights, zero
   biases, mean cross-entropy, and the same failure rule.

   Speed: images are stored sparsely (most pixels are 0) and the two hot loops are
   unrolled by four. Neither changes the math. */
"use strict";

const LN10 = Math.log(10);
const FAIL_ACC = 0.15;
const data = {};
const kept = {};   // best model per race lane, for scoring the test set once at the end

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

function toSparse(pixels, labels, start, n) {
  const off = new Int32Array(n + 1);
  let nnz = 0;
  for (let i = 0; i < n; i++) {
    const base = (start + i) * 784;
    for (let p = 0; p < 784; p++) if (pixels[base + p]) nnz++;
    off[i + 1] = nnz;
  }
  const idx = new Int32Array(nnz), val = new Float64Array(nnz);
  let k = 0;
  for (let i = 0; i < n; i++) {
    const base = (start + i) * 784;
    for (let p = 0; p < 784; p++) {
      const v = pixels[base + p];
      if (v) { idx[k] = p; val[k] = v / 255; k++; }
    }
  }
  const y = new Uint8Array(n);
  for (let i = 0; i < n; i++) y[i] = labels.charCodeAt(start + i) - 48;
  return { n, off, idx, val, y };
}

// out[o..o+h) += x * W[r..r+h)
function addRow(out, o, x, W, r, h) {
  const h4 = h & ~3;
  let j = 0;
  for (; j < h4; j += 4, r += 4) {
    out[o + j] += x * W[r];
    out[o + j + 1] += x * W[r + 1];
    out[o + j + 2] += x * W[r + 2];
    out[o + j + 3] += x * W[r + 3];
  }
  for (; j < h; j++, r++) out[o + j] += x * W[r];
}

// W[r..r+h) -= x * d[o..o+h)
function subRow(W, r, x, d, o, h) {
  const h4 = h & ~3;
  let j = 0;
  for (; j < h4; j += 4, r += 4) {
    W[r] -= x * d[o + j];
    W[r + 1] -= x * d[o + j + 1];
    W[r + 2] -= x * d[o + j + 2];
    W[r + 3] -= x * d[o + j + 3];
  }
  for (; j < h; j++, r++) W[r] -= x * d[o + j];
}

function hidden(set, i, m, out, o) {
  const h = m.h;
  for (let j = 0; j < h; j++) out[o + j] = m.b1[j];
  for (let k = set.off[i], e = set.off[i + 1]; k < e; k++) addRow(out, o, set.val[k], m.W1, set.idx[k] * h, h);
  if (m.act === "tanh") for (let j = 0; j < h; j++) out[o + j] = Math.tanh(out[o + j]);
  else for (let j = 0; j < h; j++) out[o + j] = 1 / (1 + Math.exp(-out[o + j]));
}

function logits(a, o, m, z) {
  const h = m.h;
  for (let c = 0; c < 10; c++) z[c] = m.b2[c];
  for (let j = 0; j < h; j++) {
    const aj = a[o + j], row = j * 10;
    for (let c = 0; c < 10; c++) z[c] += aj * m.W2[row + c];
  }
}

function accuracy(set, m) {
  const a = new Float64Array(m.h), z = new Float64Array(10);
  let correct = 0;
  for (let i = 0; i < set.n; i++) {
    hidden(set, i, m, a, 0);
    logits(a, 0, m, z);
    let best = 0;
    for (let c = 1; c < 10; c++) if (z[c] > z[best]) best = c;
    if (best === set.y[i]) correct++;
  }
  return correct / set.n;
}

function train(msg) {
  const { id, config, epochs, trainSize, seed, dataset, keep } = msg;
  const D = data[dataset];
  const tr = D.train;
  const n = Math.min(trainSize, tr.n);
  const h = config.hidden_units | 0, bs = config.batch_size | 0;
  const lr = +config.learning_rate, wd = +config.l2_penalty;
  const rand = mulberry32((seed * 2654435761 + 1) >>> 0);
  const shuffleRand = mulberry32((seed * 40503 + 7) >>> 0);
  const started = performance.now();

  const m = { h, act: config.activation, W1: new Float64Array(784 * h), b1: new Float64Array(h),
              W2: new Float64Array(h * 10), b2: new Float64Array(10) };
  const l1 = Math.sqrt(6 / (784 + h)), l2 = Math.sqrt(6 / (h + 10));
  for (let i = 0; i < m.W1.length; i++) m.W1[i] = (rand() * 2 - 1) * l1;
  for (let i = 0; i < m.W2.length; i++) m.W2[i] = (rand() * 2 - 1) * l2;

  const A = new Float64Array(bs * h), D1 = new Float64Array(bs * h);
  const G2 = new Float64Array(h * 10), gb2 = new Float64Array(10), gb1 = new Float64Array(h);
  const z = new Float64Array(10), d2 = new Float64Array(bs * 10);
  const perm = new Int32Array(n);
  const nb = Math.ceil(n / bs);
  const every = Math.max(1, Math.floor(nb / 20));
  const curve = [];
  const decay = 1 - lr * wd;
  const tanh = m.act === "tanh";

  const finish = (extra) => postMessage({ type: "done", id, result: Object.assign({
    loss_curve: curve, train_time_s: (performance.now() - started) / 1000 }, extra) });

  for (let epoch = 1; epoch <= epochs; epoch++) {
    for (let i = 0; i < n; i++) perm[i] = i;
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(shuffleRand() * (i + 1));
      const t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    let total = 0, win = 0, nw = 0;
    for (let b = 0; b < nb; b++) {
      const s0 = b * bs, mb = Math.min(bs, n - s0);
      let loss = 0;
      gb2.fill(0); G2.fill(0); gb1.fill(0);
      for (let r = 0; r < mb; r++) {
        const i = perm[s0 + r];
        hidden(tr, i, m, A, r * h);
        logits(A, r * h, m, z);
        let mx = -Infinity;
        for (let c = 0; c < 10; c++) if (z[c] > mx) mx = z[c];
        let se = 0;
        for (let c = 0; c < 10; c++) se += Math.exp(z[c] - mx);
        const lse = mx + Math.log(se), yi = tr.y[i];
        loss += lse - z[yi];
        for (let c = 0; c < 10; c++) {
          const g = (Math.exp(z[c] - lse) - (c === yi ? 1 : 0)) / mb;
          d2[r * 10 + c] = g;
          gb2[c] += g;
        }
      }
      loss /= mb;
      if (!isFinite(loss)) {
        return finish({ failed: true, failure_type: "diverged", val_acc: 0, observed_val_acc: null,
          error: `diverged: training loss became ${loss} at epoch ${epoch}, batch ${b + 1}` });
      }
      // Backward with the pre-update W2.
      for (let r = 0; r < mb; r++) {
        const o = r * h;
        for (let j = 0; j < h; j++) {
          const aj = A[o + j], row = j * 10;
          let s = 0;
          for (let c = 0; c < 10; c++) {
            const g = d2[r * 10 + c];
            s += g * m.W2[row + c];
            G2[row + c] += aj * g;
          }
          const d = s * (tanh ? 1 - aj * aj : aj * (1 - aj));
          D1[o + j] = d;
          gb1[j] += d;
        }
      }
      // SGD step for every parameter: p <- p * (1 - lr * wd) - lr * grad.
      if (wd) { const W1 = m.W1; for (let k = 0; k < W1.length; k++) W1[k] *= decay; }
      for (let r = 0; r < mb; r++) {
        const i = perm[s0 + r];
        for (let k = tr.off[i], e = tr.off[i + 1]; k < e; k++) subRow(m.W1, tr.idx[k] * h, lr * tr.val[k], D1, r * h, h);
      }
      for (let j = 0; j < h; j++) m.b1[j] = m.b1[j] * decay - lr * gb1[j];
      for (let k = 0; k < m.W2.length; k++) m.W2[k] = m.W2[k] * decay - lr * G2[k];
      for (let c = 0; c < 10; c++) m.b2[c] = m.b2[c] * decay - lr * gb2[c];

      total += loss; win += loss; nw++;
      if ((b + 1) % every === 0 || b === nb - 1) {
        postMessage({ type: "progress", id, epoch, batch: b + 1, n_batches: nb,
                      x: epoch - 1 + (b + 1) / nb, loss: win / nw });
        win = 0; nw = 0;
      }
    }
    curve.push(total / nb);
  }

  const acc = accuracy(D.val, m);
  const last = curve[curve.length - 1];
  if (!(acc > FAIL_ACC)) {
    return finish({ failed: true, failure_type: "below_chance", val_acc: 0, observed_val_acc: acc,
      error: `validation accuracy ${acc.toFixed(4)} <= failure threshold ${FAIL_ACC}` });
  }
  if (last > LN10) {
    return finish({ failed: true, failure_type: "high_loss", val_acc: 0, observed_val_acc: acc,
      error: `final training loss ${last.toFixed(2)} > ${LN10.toFixed(3)} (worse than uniform guessing)` });
  }
  if (keep && (!kept[keep] || acc > kept[keep].acc)) kept[keep] = { acc, m, dataset };
  finish({ failed: false, failure_type: null, val_acc: acc, observed_val_acc: acc, error: null });
}

onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "data") {
    const { dataset, pixels, labels, sizes } = msg;
    const all = labels.train + labels.val + labels.test;
    data[dataset] = {
      train: toSparse(pixels, all, 0, sizes.train),
      val: toSparse(pixels, all, sizes.train, sizes.val),
      test: toSparse(pixels, all, sizes.train + sizes.val, sizes.test),
    };
    postMessage({ type: "ready", dataset });
  } else if (msg.type === "train") {
    try { train(msg); }
    catch (err) {
      postMessage({ type: "done", id: msg.id, result: { failed: true, failure_type: "exception", val_acc: 0,
        error: `${err.name}: ${err.message}`, loss_curve: [], observed_val_acc: null } });
    }
  } else if (msg.type === "test") {
    const k = kept[msg.keep];
    postMessage({ type: "done", id: msg.id, result: { test_acc: k ? accuracy(data[k.dataset].test, k.m) : null } });
  } else if (msg.type === "forget") {
    for (const key of Object.keys(kept)) delete kept[key];
    postMessage({ type: "done", id: msg.id, result: {} });
  }
};
