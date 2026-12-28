import assert from 'node:assert/strict';
import { test } from 'node:test';
import { blur, DIGITS, nearestDigit, PIXELS, SHAPES, shiftSideways, UNTRAINED_SHAPES } from '../js/digits.js';
import { binomialPmf, latencyEncode, rateEncode, spikeCounts } from '../js/encoding.js';
import { Rng } from '../js/rng.js';
import { Snn } from '../js/snn.js';
import { Trainer } from '../js/trainer.js';

function randomSpikes(T, n, p, rng) {
  return Float64Array.from({ length: T * n }, () => (rng.uniform() < p ? 1 : 0));
}

function lossOf(net, x, T, label) {
  return net.loss(net.forward(x, T), label).loss;
}

// With a smooth spike function and the reset not detached, the hand-written
// BPTT must equal the true gradient, which finite differences can measure.
test('BPTT gradients match finite differences (smooth spikes, full reset path)', () => {
  const T = 6;
  const net = new Snn({ nIn: 7, nHidden: 5, nOut: 4, beta: 0.8, theta: 0.6, slope: 3, spike: 'smooth', detachReset: false, seed: 11 });
  const x = randomSpikes(T, 7, 0.5, new Rng(5));
  const label = 2;
  const grads = net.newGrads();
  net.backward(net.forward(x, T), label, grads);

  // Central differences have O(h²) truncation error plus round-off of about
  // 1e-16 / h, so compare absolute errors against the gradient's own scale
  // instead of dividing by gradients that may be ~1e-8.
  const h = 1e-5;
  let worst = 0;
  for (const name of ['W1', 'W2']) {
    const W = net[name];
    for (let k = 0; k < W.length; k++) {
      const keep = W[k];
      W[k] = keep + h;
      const up = lossOf(net, x, T, label);
      W[k] = keep - h;
      const down = lossOf(net, x, T, label);
      W[k] = keep;
      const numeric = (up - down) / (2 * h);
      const analytic = grads[name][k];
      const err = Math.abs(numeric - analytic) / Math.max(1, Math.abs(analytic));
      worst = Math.max(worst, err);
    }
  }
  assert.ok(worst < 1e-7, `worst scaled error ${worst}`);
});

test('step neurons spike exactly when the membrane reaches θ, then reset by subtraction', () => {
  const net = new Snn({ nIn: 1, nHidden: 1, nOut: 1, beta: 1, theta: 1, seed: 1 });
  net.W1[0] = 0.4;
  net.W2[0] = 1;
  const T = 6;
  const cache = net.forward(new Float64Array(T).fill(1), T);
  // u: 0.4, 0.8, 1.2 (spike), 0.6, 1.0 (spike), 0.4
  assert.deepEqual(Array.from(cache.sH), [0, 0, 1, 0, 1, 0]);
  assert.ok(Math.abs(cache.uH[3] - 0.6) < 1e-12);
});

test('rate coding: mean spike count is T·p·intensity', () => {
  const T = 200;
  const p = 0.3;
  const intensity = Float64Array.from([0, 0.5, 1]);
  const rng = new Rng(9);
  const totals = new Float64Array(3);
  const reps = 400;
  for (let r = 0; r < reps; r++) {
    const c = spikeCounts(rateEncode(intensity, T, p, rng), T, 3);
    for (let i = 0; i < 3; i++) totals[i] += c[i] / reps;
  }
  assert.equal(totals[0], 0);
  assert.ok(Math.abs(totals[1] - 30) < 1);
  assert.ok(Math.abs(totals[2] - 60) < 1);
});

test('binomial pmf sums to one', () => {
  let s = 0;
  for (let k = 0; k <= 40; k++) s += binomialPmf(k, 40, 0.27);
  assert.ok(Math.abs(s - 1) < 1e-12);
});

test('latency coding: one spike per lit input, brighter inputs fire earlier', () => {
  const img = blur(DIGITS[8]);
  const T = 30;
  const x = latencyEncode(img, T);
  const counts = spikeCounts(x, T, PIXELS);
  const first = (i) => {
    for (let t = 0; t < T; t++) if (x[t * PIXELS + i]) return t;
    return -1;
  };
  for (let i = 0; i < PIXELS; i++) assert.ok(counts[i] <= 1);
  const bright = img.indexOf(1);
  const dimmer = img.findIndex((v) => v > 0.2 && v < 0.6);
  assert.equal(first(bright), 0);
  assert.ok(first(dimmer) > first(bright));
});

test('the network learns noisy digits with surrogate gradients', () => {
  const trainer = new Trainer({ hidden: 32, steps: 20, beta: 0.9, theta: 1, slope: 5, lr: 0.01, flip: 0.05, rate: 0.6, seed: 1 });
  const before = trainer.checkpoint().testAcc;
  for (let i = 0; i < 300; i++) trainer.trainBatch();
  const after = trainer.checkpoint();
  assert.ok(before < 0.4, `untrained accuracy ${before}`);
  assert.ok(after.testAcc > 0.9, `trained accuracy ${after.testAcc}`);
});

test('training is reproducible from the seed', () => {
  const opts = { hidden: 16, steps: 15, beta: 0.9, theta: 1, slope: 5, lr: 0.01, flip: 0.05, rate: 0.6, seed: 4 };
  const run = () => {
    const t = new Trainer(opts);
    for (let i = 0; i < 20; i++) t.trainBatch();
    return t.checkpoint();
  };
  assert.deepEqual(run(), run());
});

test('step neurons use the documented surrogate 1 / (1 + k·|u − θ|)²', () => {
  const net = new Snn({ nIn: 1, nHidden: 1, nOut: 1, theta: 1, slope: 5 });
  for (const [u, spike, slope] of [[1, 1, 1], [1.2, 1, 0.25], [0.8, 0, 0.25], [0.2, 0, 0.04]]) {
    const [s, g] = net.fire(u);
    assert.equal(s, spike);
    assert.ok(Math.abs(g - slope) < 1e-12, `u=${u}: ${g}`);
  }
});

test('the random stream is fixed, so shared links keep working', () => {
  const rng = new Rng(1);
  assert.deepEqual([rng.uniform(), rng.uniform(), rng.uniform()], [0.6270739405881613, 0.002735721180215478, 0.5274470399599522]);
});

test('changing the learning rate changes the next update and keeps the weights', () => {
  const opts = { hidden: 8, steps: 10, beta: 0.9, theta: 1, slope: 5, lr: 0.01, flip: 0.05, rate: 0.6, seed: 2 };
  const step = (lr) => {
    const t = new Trainer(opts);
    t.trainBatch();
    const before = t.net.W2.slice();
    t.setLearningRate(lr);
    assert.deepEqual(t.net.W2, before);
    t.trainBatch();
    return t.net.W2.reduce((sum, w, i) => sum + Math.abs(w - before[i]), 0);
  };
  assert.ok(Math.abs(step(0.05) / step(0.01) - 5) < 1e-6);
});

test('the template baseline solves known shapes and gets worse with noise', () => {
  SHAPES.forEach((list, label) => list.forEach((img) => assert.equal(nearestDigit(img), label)));
  const opts = { hidden: 8, steps: 10, beta: 0.9, theta: 1, slope: 5, lr: 0.01, rate: 0.6, seed: 3 };
  const clean = new Trainer({ ...opts, flip: 0 }).baselineAcc;
  const noisy = new Trainer({ ...opts, flip: 0.2 }).baselineAcc;
  assert.ok(clean > 0.85 && noisy < clean && noisy > 0.5, `${clean} vs ${noisy}`);
});

test('untrained shapes never appear in training, not even moved sideways', () => {
  const key = (img) => img.join('');
  const known = new Set(SHAPES.flat().flatMap((s) => [-1, 0, 1].map((dx) => key(shiftSideways(s, dx)))));
  assert.equal(UNTRAINED_SHAPES.flat().length, 20);
  for (const s of [...SHAPES.flat(), ...UNTRAINED_SHAPES.flat()]) assert.equal(s.length, PIXELS);
  for (const s of UNTRAINED_SHAPES.flat()) assert.ok(!known.has(key(s)));
});

test('moving a shape sideways never cuts it off', () => {
  const lit = (img) => img.reduce((a, b) => a + b, 0);
  for (const s of SHAPES.flat()) for (const dx of [-1, 1]) assert.equal(lit(shiftSideways(s, dx)), lit(s));
});
