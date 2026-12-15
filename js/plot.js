// Minimal canvas plotting on a graph-paper grid. Colours come from CSS custom
// properties, so the light and dark themes need no code changes.

import { niceTicks, formatTick } from './ticks.js';

const MARGIN = { l: 58, r: 16, t: 14, b: 46 };
const FONT = '"Source Sans 3", system-ui, sans-serif';

const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function palette() {
  const cs = getComputedStyle(document.documentElement);
  const v = (name) => cs.getPropertyValue(name).trim();
  return {
    plotPaper: v('--plot-paper'),
    gridMinor: v('--grid-minor'),
    gridMajor: v('--grid-major'),
    ink: v('--ink'),
    graphite: v('--graphite'),
    signal: v('--signal'),
    cobalt: v('--cobalt'),
    ochre: v('--ochre'),
  };
}

function autoTicks(a, b, target) {
  const { ticks, step } = niceTicks(a, b, target);
  const minorStep = step / 5;
  const minor = [];
  for (let i = Math.ceil(a / minorStep - 1e-9); i * minorStep <= b + 1e-12; i++) {
    minor.push(i * minorStep);
  }
  return { major: ticks.map((v) => ({ v, label: formatTick(v, step) })), minor };
}

export class Plot {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.spec = null;
    this.frame = 0;
    this.progress = 1;
    new ResizeObserver(() => this.redraw()).observe(canvas);
  }

  /**
   * spec: { x: [min, max], y: [min, max], xLabel, yLabel, xTicks?, yTicks?, layers }
   * layer types: line, bars, points, hline (see drawLayer).
   */
  render(spec, { animate = false } = {}) {
    this.spec = spec;
    cancelAnimationFrame(this.frame);
    if (!animate || reducedMotion()) {
      this.draw(1);
      return;
    }
    const start = performance.now();
    const duration = 700;
    const step = (now) => {
      const t = Math.min(1, (now - start) / duration);
      this.draw(1 - (1 - t) ** 3);
      if (t < 1) this.frame = requestAnimationFrame(step);
    };
    this.draw(0);
    this.frame = requestAnimationFrame(step);
  }

  redraw() {
    this.draw(this.progress);
  }

  draw(progress) {
    this.progress = progress;
    const { canvas, ctx, spec } = this;
    if (!spec) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    const bw = Math.round(w * dpr);
    const bh = Math.round(h * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const c = palette();
    const m = MARGIN;
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const [x0, x1] = spec.x;
    const [y0, y1] = spec.y;
    const X = (v) => m.l + ((v - x0) / (x1 - x0)) * pw;
    const Y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * ph;

    ctx.fillStyle = c.plotPaper;
    ctx.fillRect(m.l, m.t, pw, ph);

    const xt = spec.xTicks ? { major: spec.xTicks, minor: [] } : autoTicks(x0, x1, Math.max(3, Math.round(pw / 90)));
    const yt = spec.yTicks ? { major: spec.yTicks, minor: [] } : autoTicks(y0, y1, Math.max(3, Math.round(ph / 55)));
    const inX = (v) => v >= x0 - 1e-9 && v <= x1 + 1e-9;
    const inY = (v) => v >= y0 - 1e-9 && v <= y1 + 1e-9;

    // Graph paper: light minor grid, firmer major grid.
    ctx.lineWidth = 1;
    const grid = (values, color) => {
      ctx.strokeStyle = color;
      ctx.beginPath();
      for (const v of values.x.filter(inX)) {
        const px = Math.round(X(v)) + 0.5;
        ctx.moveTo(px, m.t);
        ctx.lineTo(px, m.t + ph);
      }
      for (const v of values.y.filter(inY)) {
        const py = Math.round(Y(v)) + 0.5;
        ctx.moveTo(m.l, py);
        ctx.lineTo(m.l + pw, py);
      }
      ctx.stroke();
    };
    grid({ x: xt.minor, y: yt.minor }, c.gridMinor);
    grid({ x: xt.major.map((t) => t.v), y: yt.major.map((t) => t.v) }, c.gridMajor);

    // Data, revealed left to right while animating.
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.l, m.t, pw * progress, ph);
    ctx.clip();
    for (const layer of spec.layers) drawLayer(ctx, layer, X, Y, c, pw);
    ctx.restore();

    // Axes and labels.
    ctx.strokeStyle = c.graphite;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(m.l + 0.5, m.t);
    ctx.lineTo(m.l + 0.5, m.t + ph + 0.5);
    ctx.lineTo(m.l + pw, m.t + ph + 0.5);
    ctx.stroke();

    ctx.fillStyle = c.graphite;
    ctx.font = `12px ${FONT}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of xt.major) {
      if (!inX(t.v)) continue;
      ctx.fillText(t.label, X(t.v), m.t + ph + 7);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const t of yt.major) {
      if (!inY(t.v)) continue;
      ctx.fillText(t.label, m.l - 8, Y(t.v));
    }

    ctx.fillStyle = c.ink;
    ctx.font = `13px ${FONT}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(spec.xLabel ?? '', m.l + pw / 2, h - 3);
    ctx.save();
    ctx.translate(13, m.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'middle';
    ctx.fillText(spec.yLabel ?? '', 0, 0);
    ctx.restore();
  }
}

function drawLayer(ctx, L, X, Y, c, pw) {
  const color = c[L.color] ?? L.color;
  ctx.globalAlpha = L.alpha ?? 1;
  ctx.setLineDash(L.dash ?? []);

  if (L.type === 'line') {
    const ys = L.y;
    const n = ys.length;
    const xAt = (i) => (L.x ? L.x[i] : i);
    // Thin out very long lines to about two points per pixel.
    const stride = !L.step && n > pw * 2 ? Math.floor(n / (pw * 2)) : 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = L.width ?? 1.5;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    let prevY = 0;
    for (let i = 0; i < n; i += stride) {
      const px = X(xAt(i));
      const py = Y(ys[i]);
      if (i === 0) ctx.moveTo(px, py);
      else if (L.step) {
        ctx.lineTo(px, prevY);
        ctx.lineTo(px, py);
      } else ctx.lineTo(px, py);
      prevY = py;
    }
    if (stride > 1 && (n - 1) % stride) ctx.lineTo(X(xAt(n - 1)), Y(ys[n - 1]));
    ctx.stroke();
  } else if (L.type === 'bars') {
    ctx.fillStyle = color;
    const base = Y(L.base ?? 0);
    const half = L.width / 2;
    for (let i = 0; i < L.x.length; i++) {
      const xl = X(L.x[i] - half);
      const xr = X(L.x[i] + half);
      const top = Y(L.y[i]);
      ctx.fillRect(xl, Math.min(top, base), Math.max(1, xr - xl), Math.abs(base - top));
    }
  } else if (L.type === 'points') {
    ctx.fillStyle = color;
    ctx.strokeStyle = color;
    ctx.lineWidth = L.width ?? 1.5;
    for (let i = 0; i < L.x.length; i++) {
      ctx.beginPath();
      ctx.arc(X(L.x[i]), Y(L.y[i]), L.r ?? 3, 0, 2 * Math.PI);
      if (L.ring) ctx.stroke();
      else ctx.fill();
    }
  } else if (L.type === 'ticks') {
    // Short vertical strokes centred on (x, y) with height h in data units: spike rasters.
    ctx.strokeStyle = color;
    ctx.lineWidth = L.width ?? 1.5;
    ctx.beginPath();
    const h = L.h ?? 0.8;
    for (let i = 0; i < L.x.length; i++) {
      const px = Math.round(X(L.x[i])) + 0.5;
      ctx.moveTo(px, Y(L.y[i] - h / 2));
      ctx.lineTo(px, Y(L.y[i] + h / 2));
    }
    ctx.stroke();
  } else if (L.type === 'vline') {
    ctx.strokeStyle = color;
    ctx.lineWidth = L.width ?? 1;
    ctx.beginPath();
    const px = X(L.x);
    ctx.moveTo(px, 0);
    ctx.lineTo(px, 1e5);
    ctx.stroke();
  } else if (L.type === 'hline') {
    ctx.strokeStyle = color;
    ctx.lineWidth = L.width ?? 1;
    ctx.beginPath();
    const py = Y(L.y);
    ctx.moveTo(0, py);
    ctx.lineTo(1e5, py);
    ctx.stroke();
  }

  ctx.globalAlpha = 1;
  ctx.setLineDash([]);
}
