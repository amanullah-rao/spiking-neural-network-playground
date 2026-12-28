// The page address holds the whole setup: "#lab-id?key=value&...&seed=123".
// Pure functions, no DOM, so links can be tested without a browser.

/** Nearest valid value of a control, so a hand-edited link can't break a lab. */
export function snap(control, value) {
  if (control.type === 'choice') {
    return control.options.some((o) => o.value === value) ? value : control.value;
  }
  const clamped = Math.min(control.max, Math.max(control.min, value));
  const steps = Math.round((clamped - control.min) / control.step);
  return Number((control.min + steps * control.step).toFixed(6));
}

/**
 * Read a hash. Returns null if it names no lab (for example "#workspace").
 * seed is null when missing or unusable; bare is true for a plain "#lab-id".
 */
export function parseHash(hash, labs) {
  const [id, query = ''] = hash.replace(/^#/, '').split('?');
  const lab = labs.find((l) => l.id === id);
  if (!lab) return null;
  const qs = new URLSearchParams(query);
  const params = {};
  for (const c of lab.controls) {
    const v = parseFloat(qs.get(c.key));
    params[c.key] = Number.isFinite(v) ? snap(c, v) : c.value;
  }
  const raw = qs.get('seed') ?? '';
  const seed = /^\d+$/.test(raw) && Number(raw) <= 0xffffffff ? Number(raw) : null;
  return { lab, params, seed, bare: query === '' };
}

export function formatHash({ lab, params, seed }) {
  const qs = new URLSearchParams();
  for (const c of lab.controls) qs.set(c.key, String(params[c.key]));
  qs.set('seed', String(seed));
  return `#${lab.id}?${qs}`;
}
