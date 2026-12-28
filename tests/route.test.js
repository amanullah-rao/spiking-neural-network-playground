import assert from 'node:assert/strict';
import { test } from 'node:test';
import { labs } from '../js/labs.js';
import { formatHash, parseHash } from '../js/route.js';

test('a link restores the lab, every setting and the seed', () => {
  for (const lab of labs) {
    const params = Object.fromEntries(lab.controls.map((c) => [c.key, c.type === 'choice' ? c.options.at(-1).value : c.max]));
    const back = parseHash(formatHash({ lab, params, seed: 4294967295 }), labs);
    assert.equal(back.lab, lab);
    assert.deepEqual(back.params, params);
    assert.equal(back.seed, 4294967295);
    assert.equal(back.bare, false);
  }
});

test('addresses that name no lab are not treated as one', () => {
  assert.equal(parseHash('#workspace', labs), null);
  assert.equal(parseHash('', labs), null);
});

test('a plain lab link gives the defaults and is marked bare', () => {
  const r = parseHash('#train', labs);
  assert.equal(r.bare, true);
  assert.equal(r.seed, null);
  for (const c of r.lab.controls) assert.equal(r.params[c.key], c.value);
});

test('broken values are clamped, snapped or ignored', () => {
  const r = parseHash('#train?hidden=1000&steps=17&beta=abc&seed=99999999999999999999999', labs);
  assert.equal(r.params.hidden, 64);
  assert.equal(r.params.steps, 15);
  assert.equal(r.params.beta, 0.9);
  assert.equal(r.seed, null);
  assert.equal(parseHash('#coding?coding=7', labs).params.coding, 0);
  assert.equal(parseHash('#train?seed=-3', labs).seed, null);
});
