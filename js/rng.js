// Seeded pseudo-random numbers, so a seed in the URL always redraws the same figure.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Rng {
  constructor(seed) {
    this.seed = seed >>> 0;
    this.next = mulberry32(this.seed);
    this.spare = null;
  }

  /** Uniform on [0, 1). */
  uniform() {
    return this.next();
  }

  /** Standard normal via the Box–Muller transform. */
  normal() {
    if (this.spare !== null) {
      const s = this.spare;
      this.spare = null;
      return s;
    }
    let u = 0;
    while (u === 0) u = this.next();
    const v = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }

  /** Exponential with the given rate (mean 1 / rate). */
  exponential(rate) {
    let u = 0;
    while (u === 0) u = this.next();
    return -Math.log(u) / rate;
  }

  /** Index drawn from a discrete distribution given as probabilities. */
  choice(probs) {
    const u = this.next();
    let c = 0;
    for (let i = 0; i < probs.length; i++) {
      c += probs[i];
      if (u < c) return i;
    }
    return probs.length - 1;
  }
}

export function randomSeed() {
  return Math.floor(Math.random() * 2 ** 31);
}
