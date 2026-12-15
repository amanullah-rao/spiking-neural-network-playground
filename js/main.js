import { labs } from './labs.js';
import { Plot } from './plot.js';
import { randomSeed } from './rng.js';

const $ = (selector) => document.querySelector(selector);

const plots = {
  main: new Plot($('#plot-main')),
  a: new Plot($('#plot-a')),
  b: new Plot($('#plot-b')),
};

const state = { lab: null, params: {}, seed: 0 };

function snap(control, value) {
  if (control.type === 'choice') {
    return control.options.some((o) => o.value === value) ? value : control.value;
  }
  const clamped = Math.min(control.max, Math.max(control.min, value));
  const steps = Math.round((clamped - control.min) / control.step);
  return Number((control.min + steps * control.step).toFixed(6));
}

/** Read "#lab-id?key=value&seed=123" into the current state. */
function loadFromHash() {
  const [id, query = ''] = location.hash.slice(1).split('?');
  const lab = labs.find((l) => l.id === id) ?? labs[0];
  const qs = new URLSearchParams(query);
  const params = {};
  for (const c of lab.controls) {
    const v = parseFloat(qs.get(c.key));
    params[c.key] = Number.isFinite(v) ? snap(c, v) : c.value;
  }
  const seed = parseInt(qs.get('seed'), 10);
  state.lab = lab;
  state.params = params;
  state.seed = Number.isFinite(seed) && seed >= 0 ? seed : randomSeed();
}

function writeHash() {
  const qs = new URLSearchParams();
  for (const c of state.lab.controls) qs.set(c.key, String(state.params[c.key]));
  qs.set('seed', String(state.seed));
  history.replaceState(null, '', `#${state.lab.id}?${qs}`);
}

function buildNav() {
  $('#lab-list').innerHTML = labs
    .map(
      (l, i) => `<a href="#${l.id}" data-id="${l.id}">
        <span class="num" aria-hidden="true">${i + 1}</span>
        <span class="name">${l.name}</span>
        <span class="summary">${l.summary}</span>
      </a>`,
    )
    .join('');
}

function markNav() {
  for (const a of document.querySelectorAll('#lab-list a')) {
    if (a.dataset.id === state.lab.id) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
}

function controlHtml(c) {
  if (c.type === 'choice') {
    return `<fieldset class="control choice">
      <legend>${c.label}</legend>
      <div class="segmented">${c.options
        .map(
          (o) => `<label><input type="radio" name="${c.key}" value="${o.value}" ${state.params[c.key] === o.value ? 'checked' : ''}>
          <span>${o.label}</span></label>`,
        )
        .join('')}</div>
    </fieldset>`;
  }
  return `<div class="control">
    <label for="c-${c.key}">${c.label}</label>
    <output id="o-${c.key}" for="c-${c.key}">${c.format(state.params[c.key])}</output>
    <input type="range" id="c-${c.key}" name="${c.key}"
      min="${c.min}" max="${c.max}" step="${c.step}" value="${state.params[c.key]}">
  </div>`;
}

function buildControls() {
  $('#control-grid').innerHTML = state.lab.controls.map(controlHtml).join('');
  for (const c of state.lab.controls) {
    if (c.type === 'choice') {
      for (const input of document.querySelectorAll(`input[name="${c.key}"]`)) {
        input.addEventListener('change', () => {
          state.params[c.key] = Number(input.value);
          scheduleUpdate(c.key);
        });
      }
      continue;
    }
    const input = $(`#c-${c.key}`);
    input.addEventListener('input', () => {
      state.params[c.key] = Number(input.value);
      $(`#o-${c.key}`).textContent = c.format(state.params[c.key]);
      scheduleUpdate(c.key);
    });
  }
}

function buildLegend() {
  $('#legend').innerHTML = state.lab.legend
    .map(
      (item) => `<li style="color: var(--${item.color})">
        <span class="swatch ${item.kind}" aria-hidden="true"></span>
        <span style="color: var(--graphite)">${item.label}</span>
      </li>`,
    )
    .join('');
}

const labContext = {
  $: (selector) => $('#lab-extra').querySelector(selector),
  setNotes: (html) => {
    $('#notes').innerHTML = html;
  },
  setCaption: (which, html) => {
    $(`#caption-${which}`).innerHTML = html;
  },
};

let mounted = null;

function showLab() {
  const lab = state.lab;
  if (mounted && mounted !== lab) mounted.unmount?.();
  document.title = `${lab.name} · Spiking Neural Network Playground`;
  $('#lab-title').textContent = lab.name;
  $('#lab-blurb').textContent = lab.blurb;
  $('#lab-try').innerHTML = lab.tryThis.map((step) => `<li>${step}</li>`).join('');
  $('#caption-a').innerHTML = lab.captions.a;
  $('#caption-b').innerHTML = lab.captions.b;
  $('#resample').textContent = lab.resampleLabel;
  const extra = $('#lab-extra');
  extra.innerHTML = lab.extra ?? '';
  extra.hidden = !lab.extra;
  markNav();
  buildControls();
  buildLegend();
  lab.mount?.(labContext);
  mounted = lab;
  update({ animate: true });
}

function update({ animate = false, changedKey } = {}) {
  const notes = state.lab.update(state.params, state.seed, plots, { animate, changedKey });
  $('#notes').innerHTML = notes;
  $('#seed').textContent = state.seed;
  writeHash();
}

let pendingKey = null;
let pending = false;
function scheduleUpdate(key) {
  pendingKey = pending && pendingKey !== key ? '*' : key;
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    update({ changedKey: pendingKey });
    pendingKey = null;
  });
}

$('#resample').addEventListener('click', () => {
  state.seed = randomSeed();
  update({ animate: true });
});

window.addEventListener('hashchange', () => {
  const previous = state.lab;
  loadFromHash();
  if (state.lab !== previous) showLab();
});

const redrawAll = () => Object.values(plots).forEach((p) => p.redraw());
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  redrawAll();
  update();
});
document.fonts?.ready.then(redrawAll);

buildNav();
loadFromHash();
showLab();
