import { labs } from './labs.js';
import { Plot } from './plot.js';
import { randomSeed } from './rng.js';
import { formatHash, parseHash } from './route.js';

const $ = (selector) => document.querySelector(selector);

const plots = {
  main: new Plot($('#plot-main')),
  a: new Plot($('#plot-a')),
  b: new Plot($('#plot-b')),
};

const state = { lab: null, params: {}, seed: 0 };

function setState({ lab, params, seed }) {
  Object.assign(state, { lab, params, seed: seed ?? randomSeed() });
}

function writeHash() {
  history.replaceState(null, '', formatHash(state));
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
  /** One-sentence description of the main plot, for people who can't see it. */
  setSummary: (text) => $('#plot-main').setAttribute('aria-label', text),
  /** Say something to screen readers. Use sparingly. */
  announce: (text) => {
    $('#live').textContent = text;
  },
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
  // On first load keep the descriptive title from index.html, which search engines index.
  if (mounted) {
    mounted.unmount?.();
    document.title = `${lab.name} · Spiking Neural Network Playground`;
  }
  $('#workspace').dataset.lab = lab.id;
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
  const next = parseHash(location.hash, labs);
  // Not a lab, or a click on the lab that is already open: keep the current work.
  if (!next || (next.bare && next.lab === state.lab)) {
    writeHash();
    return;
  }
  setState(next);
  showLab();
});

// The skip link must move focus without going through the lab router.
$('.skip').addEventListener('click', (e) => {
  e.preventDefault();
  $('#workspace').focus();
  $('#workspace').scrollIntoView();
});

const redrawAll = () => Object.values(plots).forEach((p) => p.redraw());
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  redrawAll();
  update();
});
document.fonts?.ready.then(redrawAll);

buildNav();
setState(parseHash(location.hash, labs) ?? parseHash(`#${labs[0].id}`, labs));
showLab();
