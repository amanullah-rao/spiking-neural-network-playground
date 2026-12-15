// Turning pixel intensities in [0, 1] into spike trains.
// A spike train is a flat Float64Array of T × n zeros and ones: x[t * n + i].

/**
 * Rate coding: in every time step, input i spikes with probability p·intensity[i]
 * (a Bernoulli process, which approaches a Poisson process for small p).
 */
export function rateEncode(intensity, T, p, rng) {
  const n = intensity.length;
  const x = new Float64Array(T * n);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < n; i++) {
      if (rng.uniform() < p * intensity[i]) x[t * n + i] = 1;
    }
  }
  return x;
}

/** Step at which an input of the given intensity fires under latency coding (−1 = never). */
export function latencyStep(intensity, T, cutoff = 0.1) {
  if (intensity < cutoff) return -1;
  return Math.round((1 - intensity) * (T - 1));
}

/**
 * Latency (time-to-first-spike) coding: each input fires once, and brighter
 * pixels fire earlier. Inputs dimmer than the cutoff stay silent.
 */
export function latencyEncode(intensity, T, cutoff = 0.1) {
  const n = intensity.length;
  const x = new Float64Array(T * n);
  for (let i = 0; i < n; i++) {
    const t = latencyStep(intensity[i], T, cutoff);
    if (t >= 0) x[t * n + i] = 1;
  }
  return x;
}

/** Spike count per input. */
export function spikeCounts(x, T, n) {
  const c = new Float64Array(n);
  for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) c[i] += x[t * n + i];
  return c;
}

/** Binomial probability mass function P(K = k) for K ~ Binomial(n, p). */
export function binomialPmf(k, n, p) {
  if (k < 0 || k > n) return 0;
  if (p <= 0) return k === 0 ? 1 : 0;
  if (p >= 1) return k === n ? 1 : 0;
  let logC = 0;
  for (let j = 1; j <= k; j++) logC += Math.log(n - k + j) - Math.log(j);
  return Math.exp(logC + k * Math.log(p) + (n - k) * Math.log(1 - p));
}
