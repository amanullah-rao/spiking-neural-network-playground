// Axis tick helpers. Pure functions, no DOM.

/** Tick positions on a 1-2-5 grid covering [min, max]. */
export function niceTicks(min, max, target = 6) {
  if (!(max > min)) {
    const d = Math.abs(min) || 1;
    min -= d / 2;
    max += d / 2;
  }
  const raw = (max - min) / Math.max(1, target);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const r = raw / mag;
  const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag;
  const first = Math.ceil(min / step - 1e-9);
  const last = Math.floor(max / step + 1e-9);
  const ticks = [];
  for (let i = first; i <= last; i++) ticks.push(i * step + 0); // + 0 turns -0 into 0
  return { ticks, step };
}

/** Label with just enough decimals for the step, and a true minus sign. */
export function formatTick(v, step) {
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const value = Math.abs(v) < step * 1e-6 ? 0 : v;
  return value.toFixed(decimals).replace('-', '−');
}
