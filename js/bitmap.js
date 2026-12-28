// Small pixel images on a canvas: input digits and hidden-neuron receptive fields.

import { HEIGHT, WIDTH } from './digits.js';

function colors() {
  const cs = getComputedStyle(document.documentElement);
  const v = (name) => cs.getPropertyValue(name).trim();
  return { paper: v('--plot-paper'), ink: v('--ink'), pos: v('--cobalt'), neg: v('--ochre'), rule: v('--rule') };
}

function fitCanvas(canvas) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** Draw one 5 × 7 image with values in [0, 1] (ink on paper). */
export function drawImage(canvas, values) {
  const { ctx, w, h } = fitCanvas(canvas);
  const c = colors();
  const cell = Math.min(w / WIDTH, h / HEIGHT);
  const ox = (w - cell * WIDTH) / 2;
  const oy = (h - cell * HEIGHT) / 2;
  ctx.fillStyle = c.paper;
  ctx.fillRect(ox, oy, cell * WIDTH, cell * HEIGHT);
  ctx.fillStyle = c.ink;
  for (let i = 0; i < values.length; i++) {
    if (values[i] <= 0) continue;
    ctx.globalAlpha = Math.min(1, values[i]);
    ctx.fillRect(ox + (i % WIDTH) * cell + 1, oy + Math.floor(i / WIDTH) * cell + 1, cell - 2, cell - 2);
  }
  ctx.globalAlpha = 1;
}

/**
 * Draw many weight vectors as a grid of tiny 5 × 7 images.
 * Positive weights in blue, negative in amber, each tile scaled to its own peak.
 */
export function drawWeightGrid(canvas, W, count, nIn) {
  const { ctx, w } = fitCanvas(canvas);
  const c = colors();
  if (w === 0) return undefined;
  const cols = Math.min(count, w < 420 ? 8 : 16);
  const gap = 6;
  const tileW = (w - gap * (cols - 1)) / cols;
  const cell = tileW / WIDTH;
  const tileH = cell * HEIGHT;
  const rows = Math.ceil(count / cols);
  const needed = rows * tileH + (rows - 1) * gap;
  if (Math.abs(canvas.clientHeight - needed) > 1) {
    canvas.style.height = `${Math.ceil(needed)}px`;
    return drawWeightGrid(canvas, W, count, nIn);
  }
  for (let n = 0; n < count; n++) {
    const x0 = (n % cols) * (tileW + gap);
    const y0 = Math.floor(n / cols) * (tileH + gap);
    let peak = 1e-9;
    for (let i = 0; i < nIn; i++) peak = Math.max(peak, Math.abs(W[n * nIn + i]));
    ctx.fillStyle = c.paper;
    ctx.fillRect(x0, y0, tileW, tileH);
    for (let i = 0; i < nIn; i++) {
      const v = W[n * nIn + i] / peak;
      ctx.fillStyle = v >= 0 ? c.pos : c.neg;
      ctx.globalAlpha = Math.abs(v);
      ctx.fillRect(x0 + (i % WIDTH) * cell, y0 + Math.floor(i / WIDTH) * cell, cell, cell);
    }
    ctx.globalAlpha = 1;
  }
  return undefined;
}
