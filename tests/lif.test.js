import assert from 'node:assert/strict';
import { test } from 'node:test';
import { intervals, lifIsi, lifRate, meanStd, simulateLif } from '../js/lif.js';
import { Rng } from '../js/rng.js';

const base = { theta: 15, tau: 10, tref: 2 };

test('no spikes below the rheobase, and V approaches I', () => {
  const { v, spikes } = simulateLif({ ...base, I: 14, duration: 200 });
  assert.equal(spikes.length, 0);
  assert.ok(Math.abs(v[v.length - 1] - 14) < 1e-6);
  assert.equal(lifRate({ ...base, I: 14 }), 0);
});

test('exact integration: the membrane follows I·(1 − e^(−t/τ)) before the first spike', () => {
  const I = 12;
  const { v, dt } = simulateLif({ ...base, I, duration: 50 });
  for (const step of [0, 9, 49, 199]) {
    const t = (step + 1) * dt;
    assert.ok(Math.abs(v[step] - I * (1 - Math.exp(-t / base.tau))) < 1e-9, `step ${step}`);
  }
});

test('simulated inter-spike interval matches t_ref + τ·ln(I/(I − θ)) to within one step', () => {
  for (const I of [16, 20, 30, 60]) {
    const { spikes, dt } = simulateLif({ ...base, I, duration: 1000 });
    const isi = meanStd(intervals(spikes)).mean;
    const theory = lifIsi({ ...base, I });
    assert.ok(Math.abs(isi - theory) <= dt + 1e-9, `I=${I}: ${isi} vs ${theory}`);
  }
});

test('firing rate saturates at 1 / t_ref for very strong input', () => {
  const rate = lifRate({ ...base, I: 1e6 });
  assert.ok(Math.abs(rate - 500) < 1);
});

test('membrane noise makes a sub-threshold neuron fire, and is reproducible from the seed', () => {
  const run = () => simulateLif({ ...base, I: 12, sigma: 4, duration: 1000, rng: new Rng(42) });
  const a = run();
  const b = run();
  assert.ok(a.spikes.length > 0);
  assert.deepEqual(a.spikes, b.spikes);
});

test('without a threshold in reach, noisy V has standard deviation ≈ σ', () => {
  const { v } = simulateLif({ theta: 1e9, tau: 10, tref: 0, I: 5, sigma: 3, duration: 20000, rng: new Rng(3) });
  const { mean, std } = meanStd(Array.from(v.slice(1000)));
  assert.ok(Math.abs(mean - 5) < 0.3, `mean ${mean}`);
  assert.ok(Math.abs(std - 3) < 0.2, `std ${std}`);
});
