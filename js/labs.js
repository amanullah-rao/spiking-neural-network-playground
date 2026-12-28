// One entry per lab: its controls, how to draw it, and the notes under the plots.

import { drawImage, drawWeightGrid } from './bitmap.js';
import { blur, DIGITS, HEIGHT, PIXELS, WIDTH } from './digits.js';
import { binomialPmf, latencyEncode, latencyStep, rateEncode, spikeCounts } from './encoding.js';
import { intervals, lifIsi, lifRate, lifTimeToThreshold, meanStd, simulateLif } from './lif.js';
import { Rng } from './rng.js';
import { Trainer } from './trainer.js';

// ---- helpers ---------------------------------------------------------------

const fixed = (d) => (v) => Number(v).toFixed(d).replace('-', '−');
const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
const fmt = (v, d = 1) => (Number.isFinite(v) ? fixed(d)(v) : '—');

/** Table of values; cellClass colours each column (e.g. 'theory' blue, 'sim' dark) to match the plots. */
function compareTable(caption, head, rows, cellClass = []) {
  const body = rows
    .map(
      ([label, ...cells]) =>
        `<tr><th scope="row">${label}</th>${cells.map((c, j) => `<td class="${cellClass[j] ?? ''}">${c}</td>`).join('')}</tr>`,
    )
    .join('');
  return `<table class="compare"><caption>${caption}</caption>
    <thead><tr><th scope="col"></th>${head.map((h) => `<th scope="col">${h}</th>`).join('')}</tr></thead>
    <tbody>${body}</tbody></table>`;
}

/** Spike raster layer data from a flat T × n spike array, with a row mapping. */
function rasterPoints(s, T, n, row, timeOf = (t) => t) {
  const x = [];
  const y = [];
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < n; i++) {
      if (s[t * n + i] >= 0.5) {
        x.push(timeOf(t));
        y.push(row(i));
      }
    }
  }
  return { x, y };
}

// ---- 1. One neuron ---------------------------------------------------------

const FI_POINTS = 41;
const FI_MAX = 40;
const LONG_RUN = 3000; // ms, for rates and ISI statistics

const neuron = {
  id: 'neuron',
  name: 'One neuron',
  summary: 'How a single neuron charges up and fires',
  blurb:
    'A neuron collects input until its voltage reaches a threshold. Then it fires a spike, drops back to zero and starts charging again. Between inputs the voltage slowly leaks away, which is why this model is called leaky integrate-and-fire.',
  tryThis: [
    'Lower the <b>input strength</b> below the <b>firing threshold</b>. The neuron goes silent.',
    'Raise the input. Spikes come faster, but never faster than the <b>rest after a spike</b> allows.',
    'Set <b>random noise</b> to 3 and input to 13. The input alone is too weak, but noise pushes the neuron over the threshold from time to time.',
  ],
  resampleLabel: 'Re-run with new noise',
  controls: [
    { key: 'I', label: 'Input strength (mV)', min: 0, max: 40, step: 0.5, value: 20, format: fixed(1) },
    { key: 'theta', label: 'Firing threshold (mV)', min: 5, max: 30, step: 0.5, value: 15, format: fixed(1) },
    { key: 'tau', label: 'Time constant τ (ms), larger = slower leak', min: 2, max: 50, step: 1, value: 10, format: fixed(0) },
    { key: 'tref', label: 'Rest after a spike (ms)', min: 0, max: 10, step: 0.5, value: 2, format: fixed(1) },
    { key: 'sigma', label: 'Random noise (mV)', min: 0, max: 8, step: 0.5, value: 0, format: fixed(1) },
    { key: 'window', label: 'Time shown (ms)', min: 50, max: 500, step: 10, value: 200, format: fixed(0) },
  ],
  legend: [
    { color: 'ink', kind: 'line', label: 'Voltage of the neuron' },
    { color: 'signal', kind: 'bar', label: 'Spike' },
    { color: 'signal', kind: 'dash', label: 'Firing threshold' },
    { color: 'ochre', kind: 'dash', label: 'Input level, where the voltage would settle with no threshold' },
  ],
  captions: {
    a: '<strong>Input strength vs. firing rate</strong>Dots: the simulation. Blue line: the formula. Red ring: your current setting.',
    b: '<strong>Time between spikes</strong>How long the neuron waits between spikes over 3 seconds. Blue line: the formula, without noise.',
  },

  mount(ctx) {
    this.ctx = ctx;
  },

  update(p, seed, plots, { animate }) {
    const base = { theta: p.theta, tau: p.tau, tref: p.tref, sigma: p.sigma };
    const trace = simulateLif({ ...base, I: p.I, duration: p.window, rng: new Rng(seed) });
    const t = Array.from(trace.v, (_, i) => (i + 1) * trace.dt);

    const top = Math.max(p.theta, p.I) * 1.12 + 2 * p.sigma + 1;
    const bottom = Math.min(0, ...trace.v) - 1;
    const spikeMid = (p.theta + top) / 2;
    plots.main.render(
      {
        x: [0, p.window],
        y: [bottom, top],
        xLabel: 'Time (ms)',
        yLabel: 'Voltage (mV)',
        layers: [
          { type: 'hline', y: p.I, color: 'ochre', dash: [6, 4], width: 1.5 },
          { type: 'hline', y: p.theta, color: 'signal', dash: [6, 4], width: 1.5, alpha: 0.8 },
          { type: 'line', x: t, y: trace.v, color: 'ink', width: 1.8 },
          { type: 'ticks', x: trace.spikes, y: trace.spikes.map(() => spikeMid), h: top - p.theta, color: 'signal', width: 2 },
        ],
      },
      { animate },
    );

    // F–I curve: theory for constant input, simulation with the current noise.
    const Is = linspace(0, FI_MAX, FI_POINTS);
    const fine = linspace(0, FI_MAX, 401);
    const simRates = Is.map((I, k) => {
      const run = simulateLif({ ...base, I, duration: LONG_RUN, rng: new Rng(seed + 101 + k) });
      return (1000 * run.spikes.length) / LONG_RUN;
    });
    const theory = fine.map((I) => lifRate({ ...base, I }));
    const long = simulateLif({ ...base, I: p.I, duration: LONG_RUN, rng: new Rng(seed + 7) });
    const simRate = (1000 * long.spikes.length) / LONG_RUN;
    const theoryRate = lifRate({ ...base, I: p.I });
    const rateTop = Math.max(10, ...simRates, ...theory) * 1.08;
    plots.a.render({
      x: [0, FI_MAX],
      y: [0, rateTop],
      xLabel: 'Input strength (mV)',
      yLabel: 'Spikes per second',
      layers: [
        { type: 'vline', x: p.theta, color: 'signal', dash: [3, 4] },
        { type: 'line', x: fine, y: theory, color: 'cobalt', width: 2.2 },
        { type: 'points', x: Is, y: simRates, color: 'ink', r: 2.6 },
        { type: 'points', x: [p.I], y: [simRate], color: 'signal', r: 6.5, ring: true, width: 2 },
      ],
    });

    // ISI histogram from the long run.
    const isis = intervals(long.spikes);
    const isiTheory = lifIsi({ ...base, I: p.I });
    const stats = meanStd(isis);
    if (isis.length >= 2) {
      const hi = Math.max(...isis, Number.isFinite(isiTheory) ? isiTheory : 0) * 1.1;
      const bins = 30;
      const width = hi / bins;
      const counts = new Array(bins).fill(0);
      for (const d of isis) counts[Math.min(bins - 1, Math.floor(d / width))]++;
      const share = counts.map((c) => c / isis.length);
      const layers = [{ type: 'bars', x: share.map((_, i) => (i + 0.5) * width), y: share, width: width * 0.86, color: 'ink', alpha: 0.8 }];
      if (Number.isFinite(isiTheory)) layers.push({ type: 'vline', x: isiTheory, color: 'cobalt', width: 2 });
      plots.b.render({ x: [0, hi], y: [0, Math.max(...share) * 1.12], xLabel: 'Time between spikes (ms)', yLabel: 'Share of all gaps', layers });
    } else {
      plots.b.render({ x: [0, 100], y: [0, 1], xLabel: 'Time between spikes (ms)', yLabel: 'Share of all gaps', layers: [] });
    }

    this.ctx.setSummary(
      `Voltage over ${p.window} ms with ${trace.spikes.length} spikes. Firing rate ${fmt(simRate, 0)} spikes per second in simulation, ${fmt(theoryRate, 0)} from the formula.`,
    );

    const cv = stats.mean > 0 ? stats.std / stats.mean : NaN;
    const ttt = lifTimeToThreshold({ ...base, I: p.I });
    const subthreshold = p.I <= p.theta;
    return `
      <p><strong>Charging.</strong> With a steady input <span class="math">I</span>, the voltage climbs towards <span class="math">I</span>
      (the amber line), fast at first and then slower, because it leaks away at the same time. The leak speed is set by the time constant
      <span class="math">τ</span>: after <span class="math">τ</span> milliseconds the voltage has covered about 63% of the way.</p>
      <p><strong>Firing.</strong> If the input is above the threshold <span class="math">θ</span>, the voltage reaches it, the neuron fires,
      drops to 0 and rests for <span class="math">t<sub>ref</sub></span>. Then the cycle repeats. Working out how long one cycle takes gives
      a formula for the firing rate:</p>
      <p class="display-math">rate = 1 / ( t<sub>ref</sub> + τ · ln( I / (I − θ) ) )&ensp;when I &gt; θ,&ensp;otherwise 0</p>
      <p>This is the blue line in the left plot. Two things follow from it. Below the threshold the neuron never fires, however long you wait.
      And however strong the input, it can't fire faster than once per rest period${p.tref > 0 ? `, here ${fmt(1000 / p.tref, 0)} spikes per second` : ''}.</p>
      ${compareTable(
        `Your settings, ${LONG_RUN / 1000} seconds of simulation`,
        ['Formula (no noise)', 'Simulation'],
        [
          ['Spikes per second', subthreshold ? '0' : fmt(theoryRate), fmt(simRate)],
          ['Average time between spikes (ms)', subthreshold ? 'never fires' : fmt(isiTheory, 2), isis.length ? fmt(stats.mean, 2) : '—'],
          ['Time to reach threshold (ms)', subthreshold ? 'never' : fmt(ttt, 2), '—'],
          ['How irregular the gaps are (CV)', subthreshold ? '—' : '0', isis.length > 1 ? fmt(cv, 2) : '—'],
        ],
        ['theory', 'sim'],
      )}
      <p>The simulation moves in steps of 0.1 ms, so at extreme rates (thousands of spikes per second) it reads lower than the formula.</p>
      <p><strong>Noise.</strong> ${
        p.sigma > 0
          ? `With ${fmt(p.sigma)} mV of noise the voltage jitters around the input level, so now and then it touches the threshold even when the
             input alone is too weak. The sharp corner of the rate curve becomes a smooth bend, and the gaps between spikes become irregular
             (a CV above 0). Real neurons are noisy too, and this lets them respond to weak signals they would otherwise miss.`
          : 'Real neurons are noisy. Turn up the random noise to see the neuron fire even when the input is below the threshold, and the sharp corner of the rate curve turn into a smooth bend.'
      }</p>`;
  },
};

// ---- 2. Spike coding -------------------------------------------------------

const CODING = { RATE: 0, LATENCY: 1 };
const rowOfPixel = (i) => PIXELS - 1 - i; // top-left pixel on the top row of the raster
const pixelTicks = Array.from({ length: 7 }, (_, r) => ({ v: rowOfPixel(r * 5), label: `row ${r + 1}` }));

const coding = {
  id: 'coding',
  name: 'Spike coding',
  summary: 'How an image is turned into spikes',
  blurb:
    'A spiking network only understands spikes, so each pixel of an image has to become a pattern of spikes in time. There are two common ways to do it. Rate coding makes bright pixels fire often. Latency coding makes each pixel fire once at most, and bright pixels fire first.',
  tryThis: [
    'Switch the <b>coding method</b> between Rate and Latency and compare the spike patterns.',
    'Raise the <b>peak firing rate</b>. Rate coding sends more spikes, and the counts get closer to the expected values relative to their size.',
    'Shorten the <b>time window</b>. Rate coding becomes unreliable, while latency coding still sends every pixel that is bright enough.',
  ],
  resampleLabel: 'New random spikes',
  controls: [
    { key: 'digit', label: 'Digit shown', min: 0, max: 9, step: 1, value: 3, format: fixed(0) },
    {
      key: 'coding',
      label: 'Coding method',
      type: 'choice',
      value: CODING.RATE,
      options: [
        { value: CODING.RATE, label: 'Rate' },
        { value: CODING.LATENCY, label: 'Latency' },
      ],
    },
    { key: 'rate', label: 'Peak firing rate (spikes per second)', min: 10, max: 500, step: 10, value: 100, format: fixed(0) },
    { key: 'T', label: 'Time window (ms)', min: 20, max: 300, step: 10, value: 100, format: fixed(0) },
  ],
  legend: [{ color: 'signal', kind: 'bar', label: 'A spike from one pixel. Each row is one of the 35 pixels.' }],
  captions: {
    a: '',
    b: '<strong>Total spikes sent</strong>Plain line: rate coding. Amber line: latency coding. On event-driven chips, fewer spikes roughly means less energy.',
  },
  extra: `<div class="input-preview">
      <canvas id="input-image" width="60" height="84" role="img" aria-label="The input digit"></canvas>
      <p>This is the input image: a 5 × 7 pixel digit, slightly blurred so that pixels have different brightness. Each of its 35 pixels
      becomes one input neuron, and one row in the plot above, reading from the top-left pixel to the bottom-right.</p>
    </div>`,

  mount(ctx) {
    this.ctx = ctx;
  },

  update(p, seed, plots, { animate }) {
    const img = blur(DIGITS[p.digit]);
    drawImage(this.ctx.$('#input-image'), img);
    const T = p.T;
    const prob = Math.min(1, p.rate / 1000);
    const isRate = p.coding === CODING.RATE;
    const rateX = rateEncode(img, T, prob, new Rng(seed));
    const latX = latencyEncode(img, T);
    const x = isRate ? rateX : latX;
    const r = rasterPoints(x, T, PIXELS, rowOfPixel, (t) => t + 0.5);

    plots.main.render(
      {
        x: [0, T],
        y: [-0.8, PIXELS - 0.2],
        yTicks: pixelTicks,
        xLabel: 'Time (ms)',
        yLabel: 'Pixel (image row)',
        layers: [{ type: 'ticks', x: r.x, y: r.y, h: 0.78, color: 'signal', width: T > 150 ? 1.4 : 2 }],
      },
      { animate },
    );

    this.ctx.setCaption(
      'a',
      isRate
        ? '<strong>Spikes per pixel</strong>Bars: spikes in this run. Blue dots: the number expected on average.'
        : '<strong>Brightness vs. spike time</strong>Each dot is one pixel. Blue line: the coding rule. Brighter pixels fire earlier.',
    );

    if (isRate) {
      const counts = spikeCounts(x, T, PIXELS);
      const expected = Array.from(img, (v) => T * prob * v);
      const idx = Array.from({ length: PIXELS }, (_, i) => i + 1);
      plots.a.render({
        x: [0.3, PIXELS + 0.7],
        y: [0, Math.max(1, ...counts, ...expected) * 1.12],
        xLabel: 'Pixel number (1 = top-left)',
        yLabel: 'Spikes',
        layers: [
          { type: 'bars', x: idx, y: Array.from(counts), width: 0.72, color: 'ink', alpha: 0.75 },
          { type: 'points', x: idx, y: expected, color: 'cobalt', r: 3.2 },
        ],
      });
    } else {
      const xs = [];
      const ys = [];
      for (let i = 0; i < PIXELS; i++) {
        const s = latencyStep(img[i], T);
        if (s >= 0) {
          xs.push(img[i]);
          ys.push(s + 0.5);
        }
      }
      const line = linspace(0.1, 1, 50);
      plots.a.render({
        x: [0, 1.02],
        y: [0, T],
        xLabel: 'Pixel brightness',
        yLabel: 'Spike time (ms)',
        layers: [
          { type: 'vline', x: 0.1, color: 'graphite', dash: [2, 4], alpha: 0.7 },
          { type: 'line', x: line, y: line.map((v) => (1 - v) * (T - 1) + 0.5), color: 'cobalt', width: 2.2 },
          { type: 'points', x: xs, y: ys, color: 'ink', r: 3.4 },
        ],
      });
    }

    const cumulative = (spk) => {
      const out = [];
      let c = 0;
      for (let t = 0; t < T; t++) {
        for (let i = 0; i < PIXELS; i++) c += spk[t * PIXELS + i];
        out.push(c);
      }
      return out;
    };
    const cr = cumulative(rateX);
    const cl = cumulative(latX);
    this.ctx.setSummary(
      `Spikes from 35 pixels over ${T} ms for the digit ${p.digit}, ${isRate ? 'rate' : 'latency'} coding: ${(isRate ? cr : cl)[T - 1]} spikes.`,
    );
    const steps = Array.from({ length: T }, (_, t) => t + 1);
    plots.b.render({
      x: [0, T],
      y: [0, Math.max(5, cr[T - 1], cl[T - 1]) * 1.1],
      xLabel: 'Time (ms)',
      yLabel: 'Spikes sent so far',
      layers: [
        { type: 'line', x: steps, y: cr, color: 'ink', width: 2.2, step: true },
        { type: 'line', x: steps, y: cl, color: 'ochre', width: 2.2, step: true },
      ],
    });

    // Count statistics of a fully bright pixel over many draws.
    const reps = 400;
    const rng = new Rng(seed + 11);
    const one = Float64Array.of(1);
    const sample = [];
    for (let k = 0; k < reps; k++) sample.push(spikeCounts(rateEncode(one, T, prob, rng), T, 1)[0]);
    const st = meanStd(sample);
    const modeK = Math.round(T * prob);
    return `
      <p><strong>Rate coding is a coin flip every millisecond.</strong> A fully bright pixel fires with probability
      <span class="math">p</span> = ${fmt(prob, 2)} in each 1 ms step (that is the peak rate divided by 1000). A pixel at half brightness fires
      half as often. To read the image, the network counts spikes, so it has to wait, and the count is noisy: the same pixel gives a different
      count every run.</p>
      <p>Because each step is an independent coin flip, the count follows the binomial distribution, with an average of
      <span class="math">T·p</span> and a spread (variance) of <span class="math">T·p·(1 − p)</span>:</p>
      ${compareTable(
        `A fully bright pixel, ${reps} runs of ${T} ms`,
        ['Formula', 'Simulation'],
        [
          ['Average spike count', fmt(T * prob, 2), fmt(st.mean, 2)],
          ['Spread (variance)', fmt(T * prob * (1 - prob), 2), fmt(st.std ** 2, 2)],
          [`Chance of exactly ${modeK} spikes`, fmt(binomialPmf(modeK, T, prob), 3), fmt(sample.filter((c) => c === modeK).length / reps, 3)],
        ],
        ['theory', 'sim'],
      )}
      <p><strong>Latency coding fires each pixel once at most.</strong> The brighter the pixel, the earlier its single spike. Pixels dimmer than 0.1
      stay silent. Here the whole image takes ${cl[T - 1]} spikes, against ${cr[T - 1]} for rate coding. On chips that only
      spend energy when a spike arrives (neuromorphic hardware), fewer spikes roughly means less energy, which makes codes like this attractive. The catch: if one spike is lost or arrives late, the message
      changes.</p>`;
  },
};

// ---- 3. Train a network ----------------------------------------------------

const MAX_SAMPLES = 16000;
const BATCHES_PER_FRAME = 2;

const network = {
  id: 'train',
  name: 'Train a network',
  summary: 'Teach a spiking network to read digits',
  blurb:
    'A small network of spiking neurons learns to recognise small 5 × 7 pixel digits: 35 input neurons (one per pixel), a hidden layer, and 10 output neurons, one per digit. Whichever output neuron fires most is the network’s answer.',
  tryThis: [
    'Press <b>Train</b> and watch the accuracy climb from 10% (random guessing) to about 95% in roughly ten seconds.',
    'Draw your own digit on the pad: click or drag. The amber line shows how often it reads shapes it was never trained on.',
    'Set <b>noise in the digits</b> to 0.20 and train again. The task gets much harder: expect roughly 60% instead of 95%.',
    'Set <b>surrogate steepness</b> to 20 and train again. Learning is much slower and often ends lower. The previous run stays as a faint line, so you can compare.',
  ],
  resampleLabel: 'New starting weights',
  controls: [
    { key: 'hidden', label: 'Hidden neurons', min: 8, max: 64, step: 8, value: 32, format: fixed(0) },
    { key: 'steps', label: 'Time steps per digit', min: 10, max: 40, step: 5, value: 20, format: fixed(0) },
    { key: 'beta', label: 'Memory β (share of voltage kept each step)', min: 0.5, max: 0.99, step: 0.01, value: 0.9, format: fixed(2) },
    { key: 'slope', label: 'Surrogate steepness k', min: 1, max: 20, step: 1, value: 5, format: fixed(0) },
    { key: 'lr', label: 'Learning rate (step size)', min: 0.001, max: 0.05, step: 0.001, value: 0.01, format: fixed(3) },
    { key: 'flip', label: 'Noise in the digits (share of pixels flipped)', min: 0, max: 0.2, step: 0.01, value: 0.05, format: fixed(2) },
  ],
  legend: [
    { color: 'ink', kind: 'line', label: 'Test digits, written like the training ones' },
    { color: 'ochre', kind: 'line', label: 'New shapes, never trained on' },
    { color: 'graphite', kind: 'line', label: 'Training digits' },
    { color: 'graphite', kind: 'dash', label: 'Random guessing (10%)' },
  ],
  captions: {
    a: '<strong>Spikes inside the network</strong>For the digit on your pad, over each time step. Bottom: hidden neurons. Top: the 10 output neurons, 0 to 9.',
    b: '<strong>Votes for each digit</strong>Spikes from each output neuron. The tallest bar, in red, is the answer.',
  },
  extra: `<div class="trainer">
      <div class="trainer-bar">
        <button type="button" id="train-toggle">Train</button>
        <button type="button" id="train-reset" class="secondary-button">Start over</button>
        <p class="status" id="train-status"></p>
      </div>
      <div class="trainer-grid">
        <div class="pad-block">
          <h3>Draw a digit</h3>
          <div class="pad" id="pad" role="group" aria-label="Drawing pad, 7 rows of 5 pixels. Arrow keys move, space draws."></div>
          <div class="pad-tools" id="pad-digits" role="group" aria-label="Load a digit"></div>
          <div class="pad-tools">
            <button type="button" class="small" id="pad-noise">Add noise</button>
            <button type="button" class="small" id="pad-clear">Clear</button>
          </div>
          <p class="verdict" id="verdict"></p>
        </div>
        <div class="fields-block">
          <h3>What each hidden neuron looks for</h3>
          <canvas id="fields" role="img" aria-label="Input weights of the hidden neurons"></canvas>
          <p class="hint">Each tile is one hidden neuron, drawn as a 5 × 7 image of its connections. <span class="pos">Blue</span> pixels make
          it more likely to fire, <span class="neg">amber</span> pixels hold it back. They start random and change as the network learns
          which pixels tell the digits apart.</p>
        </div>
      </div>
    </div>`,

  mount(ctx) {
    this.ctx = ctx;
    this.pad = Float64Array.from(DIGITS[3]);
    this.running = false;
    const $ = ctx.$;

    const pad = $('#pad');
    pad.innerHTML = Array.from(
      { length: PIXELS },
      (_, i) => `<button type="button" class="cell" data-i="${i}" tabindex="${i === 0 ? 0 : -1}"
        aria-label="Row ${Math.floor(i / WIDTH) + 1}, column ${(i % WIDTH) + 1}"></button>`,
    ).join('');
    // Click or drag to draw. The first pixel decides whether the stroke draws or erases.
    let stroke = null;
    let last = null;
    const paint = (el) => {
      const cell = el?.closest?.('#pad .cell');
      if (!cell || this.pad[cell.dataset.i] === stroke) return;
      this.pad[cell.dataset.i] = stroke;
      this.drawInspection();
    };
    pad.addEventListener('pointerdown', (e) => {
      const cell = e.target.closest('.cell');
      if (!cell || e.button !== 0) return;
      stroke = this.pad[cell.dataset.i] > 0.5 ? 0 : 1;
      last = [e.clientX, e.clientY];
      paint(cell);
    });
    pad.addEventListener('pointermove', (e) => {
      if (stroke === null || !e.buttons) return;
      // Fill in the cells a fast stroke jumps over.
      const [x0, y0] = last;
      last = [e.clientX, e.clientY];
      const n = Math.max(1, Math.ceil(Math.hypot(last[0] - x0, last[1] - y0) / 8));
      for (let k = 1; k <= n; k++) {
        paint(document.elementFromPoint(x0 + ((last[0] - x0) * k) / n, y0 + ((last[1] - y0) * k) / n));
      }
    });
    pad.addEventListener('click', (e) => {
      const cell = e.target.closest('.cell');
      // A click without a pointer stroke comes from the keyboard or a screen reader.
      if (cell && stroke === null) {
        stroke = this.pad[cell.dataset.i] > 0.5 ? 0 : 1;
        paint(cell);
      }
      stroke = null;
      this.announceVerdict();
    });
    pad.addEventListener('keydown', (e) => {
      const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      const cell = e.target.closest('.cell');
      if (!move || !cell) return;
      e.preventDefault();
      const i = Number(cell.dataset.i);
      const c = Math.min(WIDTH - 1, Math.max(0, (i % WIDTH) + move[0]));
      const r = Math.min(HEIGHT - 1, Math.max(0, Math.floor(i / WIDTH) + move[1]));
      const next = pad.children[r * WIDTH + c];
      cell.tabIndex = -1;
      next.tabIndex = 0;
      next.focus();
    });
    $('#pad-digits').innerHTML = DIGITS.map((_, d) => `<button type="button" class="small digit" data-d="${d}">${d}</button>`).join('');
    $('#pad-digits').addEventListener('click', (e) => {
      const b = e.target.closest('[data-d]');
      if (!b) return;
      this.pad = Float64Array.from(DIGITS[Number(b.dataset.d)]);
      this.drawInspection();
      this.announceVerdict();
    });
    $('#pad-noise').addEventListener('click', () => {
      for (let i = 0; i < PIXELS; i++) if (Math.random() < 0.08) this.pad[i] = 1 - this.pad[i];
      this.drawInspection();
      this.announceVerdict();
    });
    $('#pad-clear').addEventListener('click', () => {
      this.pad.fill(0);
      this.drawInspection();
    });
    $('#train-toggle').addEventListener('click', () => (this.running ? this.pause() : this.start()));
    $('#train-reset').addEventListener('click', () => {
      this.reset(this.params, this.seed);
      this.drawAll();
    });
  },

  announceVerdict() {
    this.ctx.announce(this.ctx.$('#verdict').textContent);
  },

  unmount() {
    this.pause();
    this.trainer = null;
    this.previous = null;
  },

  reset(p, seed) {
    this.pause();
    // Keep the last real run as a faint line, so two settings can be compared.
    if (this.trainer?.history.length > 5) this.previous = this.trainer.history;
    this.params = { ...p };
    this.seed = seed;
    this.trainer = new Trainer({
      hidden: p.hidden,
      steps: p.steps,
      beta: p.beta,
      theta: 1,
      slope: p.slope,
      lr: p.lr,
      flip: p.flip,
      rate: 0.6,
      seed,
    });
    this.trainer.checkpoint();
  },

  start() {
    if (this.trainer.samplesSeen >= MAX_SAMPLES) this.reset(this.params, this.seed);
    this.running = true;
    this.ctx.announce('Training started.');
    let batches = 0;
    const frame = () => {
      if (!this.running) return;
      // A fixed, small amount of work per frame, so learning takes a few seconds to watch
      // instead of finishing in under one (the network trains at several thousand samples/s).
      for (let k = 0; k < BATCHES_PER_FRAME; k++) {
        this.trainer.trainBatch();
        if (++batches % 8 === 0) this.trainer.checkpoint();
      }
      if (this.trainer.samplesSeen >= MAX_SAMPLES) {
        this.trainer.checkpoint();
        this.pause();
        this.ctx.announce(this.ctx.$('#train-status').textContent);
      }
      this.drawAll();
      if (this.running) this.raf = requestAnimationFrame(frame);
    };
    this.raf = requestAnimationFrame(frame);
    this.drawStatus();
  },

  pause() {
    this.running = false;
    cancelAnimationFrame(this.raf);
    if (this.ctx && this.trainer) this.drawStatus();
  },

  update(p, seed, plots, { changedKey }) {
    this.plots = plots;
    if (this.trainer && changedKey === 'lr') {
      this.params.lr = p.lr;
      this.trainer.setLearningRate(p.lr);
    } else if (!this.trainer || changedKey !== undefined || seed !== this.seed) {
      this.reset(p, seed);
    }
    this.drawAll();
    return this.notes();
  },

  drawStatus() {
    const tr = this.trainer;
    const last = tr.history[tr.history.length - 1];
    const $ = this.ctx.$;
    $('#train-toggle').textContent = this.running
      ? 'Pause'
      : tr.samplesSeen >= MAX_SAMPLES
        ? 'Train again'
        : tr.samplesSeen > 0
          ? 'Resume training'
          : 'Train';
    const done = tr.samplesSeen >= MAX_SAMPLES ? ' Training finished.' : '';
    $('#train-status').innerHTML = tr.samplesSeen === 0
      ? `Not trained yet. Test accuracy: <strong>${(100 * last.testAcc).toFixed(0)}%</strong>, about what random guessing gives.`
      : `Seen <strong>${tr.samplesSeen.toLocaleString('en')}</strong> training digits. Test accuracy:
        <strong>${(100 * last.testAcc).toFixed(1)}%</strong>. New shapes: <strong>${(100 * last.newAcc).toFixed(0)}%</strong>.${done}`;
    this.ctx.setSummary(
      `Accuracy against training digits seen. Now at ${tr.samplesSeen} digits: ${(100 * last.testAcc).toFixed(0)}% on test digits, ${(100 * last.newAcc).toFixed(0)}% on new shapes.`,
    );
  },

  drawAll() {
    const tr = this.trainer;
    const h = tr.history;
    const xs = h.map((pt) => pt.samples);
    const prev = this.previous ?? [];
    const xMax = Math.max(2000, xs[xs.length - 1] * 1.05, prev.at(-1)?.samples ?? 0);
    const trainPts = h.filter((pt) => Number.isFinite(pt.trainAcc));
    const layers = [
      { type: 'hline', y: 10, color: 'graphite', dash: [5, 4] },
      { type: 'line', x: prev.map((pt) => pt.samples), y: prev.map((pt) => 100 * pt.testAcc), color: 'graphite', width: 4, alpha: 0.45 },
      { type: 'line', x: trainPts.map((pt) => pt.samples), y: trainPts.map((pt) => 100 * pt.trainAcc), color: 'graphite', width: 1 },
      { type: 'line', x: xs, y: h.map((pt) => 100 * pt.newAcc), color: 'ochre', width: 2 },
      { type: 'line', x: xs, y: h.map((pt) => 100 * pt.testAcc), color: 'ink', width: 2.4 },
      { type: 'points', x: [xs[xs.length - 1]], y: [100 * h[h.length - 1].testAcc], color: 'ink', r: 4 },
    ];
    this.plots.main.render({ x: [0, xMax], y: [0, 100], xLabel: 'Training digits seen', yLabel: 'Accuracy (%)', layers });
    drawWeightGrid(this.ctx.$('#fields'), tr.net.W1, Math.min(tr.net.nHidden, 32), PIXELS);
    this.drawInspection();
    this.drawStatus();
    this.ctx.setNotes(this.notes());
  },

  drawInspection() {
    const tr = this.trainer;
    const net = tr.net;
    const T = tr.opts.steps;
    const H = net.nHidden;
    const { cache, prediction } = tr.inspect(this.pad, this.seed + 99);

    const outRow = (o) => H + 2 + o * 3;
    const hid = rasterPoints(cache.sH, T, H, (i) => i, (t) => t + 0.5);
    const out = rasterPoints(cache.sO, T, 10, outRow, (t) => t + 0.5);
    this.plots.a.render({
      x: [0, T],
      y: [-1, outRow(9) + 2],
      yTicks: [
        { v: (H - 1) / 2, label: 'hidden' },
        { v: outRow(0), label: '0' },
        { v: outRow(9), label: '9' },
      ],
      xLabel: 'Time step',
      yLabel: '',
      layers: [
        { type: 'hline', y: H + 0.5, color: 'gridMajor', width: 2 },
        { type: 'ticks', x: hid.x, y: hid.y, h: 0.8, color: 'signal', width: 1.4 },
        { type: 'ticks', x: out.x, y: out.y, h: 2.4, color: 'signal', width: 2.2 },
      ],
    });

    const digits = Array.from({ length: 10 }, (_, d) => d);
    const counts = Array.from(cache.counts);
    this.plots.b.render({
      x: [-0.6, 9.6],
      y: [0, T],
      xTicks: digits.map((d) => ({ v: d, label: String(d) })),
      xLabel: 'Output neuron (digit)',
      yLabel: 'Spikes',
      layers: [
        { type: 'bars', x: digits, y: counts.map((c, d) => (d === prediction ? 0 : c)), width: 0.7, color: 'graphite' },
        { type: 'bars', x: [prediction], y: [counts[prediction]], width: 0.7, color: 'signal' },
      ],
    });

    for (const cell of this.ctx.$('#pad').children) {
      const on = this.pad[Number(cell.dataset.i)] > 0.5;
      cell.classList.toggle('on', on);
      cell.setAttribute('aria-pressed', String(on));
    }
    const empty = this.pad.every((v) => v === 0);
    const silent = counts.every((c) => c === 0);
    this.ctx.$('#verdict').innerHTML = empty
      ? 'Draw something on the pad.'
      : silent
        ? 'No output neuron fired, so the network has no answer. Draw more of a digit, or train it first.'
        : `The network reads <strong class="answer">${prediction}</strong>: ${counts[prediction]} of ${counts.reduce((a, b) => a + b, 0)} output spikes voted for it.`;
  },

  notes() {
    const tr = this.trainer;
    const last = tr.history[tr.history.length - 1];
    const first = tr.history[0];
    const p = this.params;
    const nW = tr.net.W1.length + tr.net.W2.length;
    return `
      <p><strong>How the network sees a digit.</strong> Each lit pixel sends random spikes (rate coding from lab 2) for ${p.steps} time steps.
      Every neuron is a simplified version of the one in lab 1, moving in steps: it keeps a share <span class="math">β</span> of its voltage from
      the last step, adds the input it receives, and fires when the voltage reaches 1. Two things differ from lab 1: after a spike it loses 1
      instead of dropping to zero, and it has no rest period.</p>
      <p class="display-math">voltage now = β · voltage before + weighted input spikes − 1 if it fired last step</p>
      <p><strong>How it learns.</strong> Training means adjusting the ${nW.toLocaleString('en')} connection weights so the right output neuron
      fires most. Normal neural networks do this with gradients: for each weight, which direction makes the answer better? A spike is an
      all-or-nothing jump, so it has no smooth slope to follow, and the usual method gets stuck.</p>
      <p>The fix is called a <strong>surrogate gradient</strong>. The network still fires real spikes. Only when working out
      how to change the weights, the missing slope of a spike is replaced by a made-up one,
      <span class="math">1 / (1 + k·|voltage − 1|)²</span>. It is largest when the voltage is close to the threshold and fades away from it. The
      steepness <span class="math">k</span> sets how fast it fades. With a very steep one, few neurons get a useful signal at any moment, so
      learning is slower and less steady.</p>
      ${compareTable(
        'Training so far',
        ['Value'],
        [
          ['Training digits seen', tr.samplesSeen.toLocaleString('en')],
          ['Test accuracy, start → now', `${(100 * first.testAcc).toFixed(1)}% → ${(100 * last.testAcc).toFixed(1)}%`],
          ['Baseline: pick the most similar known shape', `${(100 * tr.baselineAcc).toFixed(1)}%`],
          ['New shapes, never trained on', `${(100 * last.newAcc).toFixed(0)}%`],
          ['Baseline on new shapes', `${(100 * tr.baselineNewAcc).toFixed(0)}%`],
          ['Error during training (loss)', Number.isFinite(last.loss) ? last.loss.toFixed(3) : '—'],
          ['Network size', `35 → ${p.hidden} → 10 neurons, ${nW.toLocaleString('en')} weights`],
        ],
        ['sim'],
      )}
      <p><strong>How to read the accuracy.</strong> The training digits come in four or five shapes each, moved sideways and with noisy pixels. Test
      digits are drawn the same way, so some of them also turn up in training. The harder question is how the network copes with handwriting
      it has never met. For that there are 20 extra shapes that are never used in training: the amber line. The gap between the two lines is
      the price of learning from only a few examples, and it is why the network may misread your own drawing.</p>
      <p>Everything here, including the learning step, is written from scratch in plain JavaScript. The project’s tests check the hand-written
      learning maths against a direct numerical measurement.</p>`;
  },
};

export const labs = [neuron, coding, network];
