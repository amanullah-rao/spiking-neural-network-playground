// A two-layer spiking network trained with surrogate gradients, in plain JavaScript.
//
// Each layer is made of discrete-time LIF neurons:
//
//   u[t] = β·u[t−1] + W·in[t] − θ·s[t−1]      (leak, input, reset by subtraction)
//   s[t] = H(u[t] − θ)                        (spike when the membrane crosses θ)
//
// The step function H has a zero derivative almost everywhere, so the backward
// pass replaces H′ with a smooth "surrogate", the fast sigmoid
// 1 / (1 + k·|u − θ|)², and runs ordinary backpropagation through time (BPTT).
// The output is the spike count of each of the ten output neurons, and the loss
// is softmax cross-entropy on those counts.
//
// Two switches exist for testing: spike: 'smooth' uses a real sigmoid in the
// forward pass (so finite differences can check every gradient), and
// detachReset: false also backpropagates through the reset term.

import { Rng } from './rng.js';

export class Snn {
  constructor({
    nIn,
    nHidden,
    nOut,
    beta = 0.9,
    theta = 1,
    slope = 5,
    spike = 'step',
    detachReset = true,
    initScale = 1.5,
    seed = 1,
  }) {
    Object.assign(this, { nIn, nHidden, nOut, beta, theta, slope, spike, detachReset });
    const rng = new Rng(seed);
    this.W1 = new Float64Array(nHidden * nIn);
    this.W2 = new Float64Array(nOut * nHidden);
    const s1 = initScale / Math.sqrt(nIn);
    const s2 = initScale / Math.sqrt(nHidden);
    for (let k = 0; k < this.W1.length; k++) this.W1[k] = s1 * rng.normal();
    for (let k = 0; k < this.W2.length; k++) this.W2[k] = s2 * rng.normal();
  }

  /** Forward spike and its surrogate derivative at membrane value u. */
  fire(u) {
    const d = u - this.theta;
    if (this.spike === 'smooth') {
      const s = 1 / (1 + Math.exp(-this.slope * d));
      return [s, this.slope * s * (1 - s)];
    }
    const g = 1 / (1 + this.slope * Math.abs(d)) ** 2;
    return [d >= 0 ? 1 : 0, g];
  }

  /** Run the network on an input spike train x (T × nIn) and keep what BPTT needs. */
  forward(x, T) {
    const { nIn, nHidden: nH, nOut: nO, W1, W2, beta, theta } = this;
    const uH = new Float64Array(T * nH);
    const sH = new Float64Array(T * nH);
    const gH = new Float64Array(T * nH);
    const uO = new Float64Array(T * nO);
    const sO = new Float64Array(T * nO);
    const gO = new Float64Array(T * nO);
    const counts = new Float64Array(nO);
    const memory = new Float64Array(nO);

    for (let t = 0; t < T; t++) {
      for (let h = 0; h < nH; h++) {
        let cur = 0;
        const row = h * nIn;
        for (let i = 0; i < nIn; i++) {
          const xi = x[t * nIn + i];
          if (xi !== 0) cur += W1[row + i] * xi;
        }
        const prevU = t > 0 ? uH[(t - 1) * nH + h] : 0;
        const prevS = t > 0 ? sH[(t - 1) * nH + h] : 0;
        const u = beta * prevU + cur - theta * prevS;
        const [s, g] = this.fire(u);
        uH[t * nH + h] = u;
        sH[t * nH + h] = s;
        gH[t * nH + h] = g;
      }
      for (let o = 0; o < nO; o++) {
        let cur = 0;
        const row = o * nH;
        for (let h = 0; h < nH; h++) {
          const sh = sH[t * nH + h];
          if (sh !== 0) cur += W2[row + h] * sh;
        }
        const prevU = t > 0 ? uO[(t - 1) * nO + o] : 0;
        const prevS = t > 0 ? sO[(t - 1) * nO + o] : 0;
        const u = beta * prevU + cur - theta * prevS;
        const [s, g] = this.fire(u);
        uO[t * nO + o] = u;
        sO[t * nO + o] = s;
        gO[t * nO + o] = g;
        counts[o] += s;
        memory[o] += u;
      }
    }
    return { T, x, uH, sH, gH, uO, sO, gO, counts, memory };
  }

  /** Softmax cross-entropy on the output spike counts. */
  loss(cache, label) {
    const z = cache.counts;
    let max = -Infinity;
    for (const v of z) max = Math.max(max, v);
    let sum = 0;
    const probs = new Float64Array(z.length);
    for (let k = 0; k < z.length; k++) {
      probs[k] = Math.exp(z[k] - max);
      sum += probs[k];
    }
    for (let k = 0; k < z.length; k++) probs[k] /= sum;
    return { loss: -Math.log(Math.max(probs[label], 1e-300)), probs };
  }

  /** Predicted class: most output spikes, ties broken by summed membrane potential. */
  predict(cache) {
    let best = 0;
    for (let k = 1; k < this.nOut; k++) {
      const a = cache.counts[k] + 1e-6 * cache.memory[k];
      const b = cache.counts[best] + 1e-6 * cache.memory[best];
      if (a > b) best = k;
    }
    return best;
  }

  newGrads() {
    return { W1: new Float64Array(this.W1.length), W2: new Float64Array(this.W2.length) };
  }

  /** Backpropagation through time. Adds this sample's gradients into grads and returns the loss. */
  backward(cache, label, grads) {
    const { nIn, nHidden: nH, nOut: nO, W2, beta, theta, detachReset } = this;
    const { T, x, sH, gH, gO } = cache;
    const { loss, probs } = this.loss(cache, label);

    // dL/dcount_o = p_o − y_o, and count_o = Σ_t s_o[t], so every step gets the same direct gradient.
    const dCount = new Float64Array(nO);
    for (let o = 0; o < nO; o++) dCount[o] = probs[o] - (o === label ? 1 : 0);

    const dUo = new Float64Array(T * nO);
    const dUh = new Float64Array(T * nH);
    const dShDirect = new Float64Array(nH);

    for (let t = T - 1; t >= 0; t--) {
      // Output layer: dL/du[t] = dL/ds[t]·σ′(u[t]) + β·dL/du[t+1], where s[t] also
      // reaches u[t+1] through the reset term unless the reset is detached.
      for (let o = 0; o < nO; o++) {
        const next = t + 1 < T ? dUo[(t + 1) * nO + o] : 0;
        const dS = dCount[o] - (detachReset ? 0 : theta * next);
        dUo[t * nO + o] = dS * gO[t * nO + o] + beta * next;
      }
      // Hidden spikes reach the loss through W2.
      dShDirect.fill(0);
      for (let o = 0; o < nO; o++) {
        const d = dUo[t * nO + o];
        if (d === 0) continue;
        const row = o * nH;
        for (let h = 0; h < nH; h++) {
          dShDirect[h] += W2[row + h] * d;
          grads.W2[row + h] += d * sH[t * nH + h];
        }
      }
      for (let h = 0; h < nH; h++) {
        const next = t + 1 < T ? dUh[(t + 1) * nH + h] : 0;
        const dS = dShDirect[h] - (detachReset ? 0 : theta * next);
        const d = dS * gH[t * nH + h] + beta * next;
        dUh[t * nH + h] = d;
        if (d === 0) continue;
        const row = h * nIn;
        for (let i = 0; i < nIn; i++) {
          const xi = x[t * nIn + i];
          if (xi !== 0) grads.W1[row + i] += d * xi;
        }
      }
    }
    return loss;
  }
}

/** Adam optimizer over a list of parameter arrays. */
export class Adam {
  constructor(params, { lr = 0.01, beta1 = 0.9, beta2 = 0.999, eps = 1e-8 } = {}) {
    Object.assign(this, { params, lr, beta1, beta2, eps, step: 0 });
    this.m = params.map((p) => new Float64Array(p.length));
    this.v = params.map((p) => new Float64Array(p.length));
  }

  update(grads, scale = 1) {
    this.step++;
    const { beta1, beta2, eps, lr } = this;
    const c1 = 1 - beta1 ** this.step;
    const c2 = 1 - beta2 ** this.step;
    this.params.forEach((p, j) => {
      const g = grads[j];
      const m = this.m[j];
      const v = this.v[j];
      for (let k = 0; k < p.length; k++) {
        const gk = g[k] * scale;
        m[k] = beta1 * m[k] + (1 - beta1) * gk;
        v[k] = beta2 * v[k] + (1 - beta2) * gk * gk;
        p[k] -= (lr * (m[k] / c1)) / (Math.sqrt(v[k] / c2) + eps);
      }
    });
  }
}
