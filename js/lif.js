// The leaky integrate-and-fire (LIF) neuron and its closed-form results.
//
//   τ dV/dt = −V + I(t)        (resting potential 0, input I in mV, i.e. R·I)
//   V ≥ θ  →  spike, V ← 0, hold at 0 for the refractory period t_ref.
//
// Constant input is integrated exactly, V(t+dt) = I + (V − I)·e^(−dt/τ), so the
// only error against theory is that spike times land on the dt grid. Noise is an
// Ornstein–Uhlenbeck term scaled so that, without a threshold, V would fluctuate
// around I with standard deviation σ.

/**
 * Simulate one LIF neuron.
 * Times are in ms, voltages and input in mV.
 * Returns the membrane trace v (one value per step, the value at spike steps is θ)
 * and the spike times.
 */
export function simulateLif({ I, theta, tau, tref, sigma = 0, duration, dt = 0.1, rng = null }) {
  const n = Math.round(duration / dt);
  const a = Math.exp(-dt / tau);
  const noiseScale = sigma > 0 ? sigma * Math.sqrt(1 - a * a) : 0;
  if (noiseScale > 0 && !rng) throw new Error('simulateLif: sigma > 0 needs an rng');
  const refSteps = Math.round(tref / dt);

  const v = new Float64Array(n);
  const spikes = [];
  let V = 0;
  let refLeft = 0;
  for (let i = 0; i < n; i++) {
    if (refLeft > 0) {
      refLeft--;
      V = 0;
    } else {
      V = I + (V - I) * a;
      if (noiseScale > 0) V += noiseScale * rng.normal();
      if (V >= theta) {
        spikes.push((i + 1) * dt);
        v[i] = theta;
        V = 0;
        refLeft = refSteps;
        continue;
      }
    }
    v[i] = V;
  }
  return { v, spikes, dt };
}

/** Time from reset to threshold under constant input, in ms (Infinity if I ≤ θ). */
export function lifTimeToThreshold({ I, theta, tau }) {
  if (I <= theta) return Infinity;
  return tau * Math.log(I / (I - theta));
}

/** Inter-spike interval under constant input, in ms. */
export function lifIsi({ I, theta, tau, tref }) {
  return tref + lifTimeToThreshold({ I, theta, tau });
}

/** Firing rate in Hz under constant input: 1 / (t_ref + τ·ln(I / (I − θ))). */
export function lifRate(params) {
  const isi = lifIsi(params);
  return Number.isFinite(isi) ? 1000 / isi : 0;
}

/** Smallest input that makes the neuron fire (the rheobase): I = θ. */
export function lifRheobase({ theta }) {
  return theta;
}

/** Mean and standard deviation of a list of numbers. */
export function meanStd(xs) {
  if (xs.length === 0) return { mean: NaN, std: NaN };
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  const v = xs.length > 1 ? xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1) : 0;
  return { mean: m, std: Math.sqrt(v) };
}

/** Inter-spike intervals from spike times. */
export function intervals(spikes) {
  const out = [];
  for (let i = 1; i < spikes.length; i++) out.push(spikes[i] - spikes[i - 1]);
  return out;
}
