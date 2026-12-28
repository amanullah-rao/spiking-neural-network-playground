// Digits on a 5 × 7 grid: several ways of writing each one, plus noisy copies for training.

import { NEW_SHAPES, TRAIN_SHAPES } from './shapes.js';

export const WIDTH = 5;
export const HEIGHT = 7;
export const PIXELS = WIDTH * HEIGHT;

const toPixels = (shape) => Float64Array.from(shape.replaceAll('/', ''), (ch) => (ch === '#' ? 1 : 0));

/** Clean images, one Float64Array of 35 zeros and ones per shape, grouped by digit. */
export const SHAPES = TRAIN_SHAPES.map((list) => list.map(toPixels));
export const UNTRAINED_SHAPES = NEW_SHAPES.map((list) => list.map(toPixels));

/** The standard shape of each digit. */
export const DIGITS = SHAPES.map((list) => list[0]);

/** A copy of an image with each pixel flipped with probability flip. */
export function addNoise(img, flip, rng) {
  return img.map((v) => (rng.uniform() < flip ? 1 - v : v));
}

/** Move an image sideways by dx pixels, or return it unchanged if that would cut part of it off. */
export function shiftSideways(img, dx) {
  const out = new Float64Array(PIXELS);
  for (let i = 0; i < PIXELS; i++) {
    if (img[i] === 0) continue;
    const c = (i % WIDTH) + dx;
    if (c < 0 || c >= WIDTH) return img;
    out[i + dx] = img[i];
  }
  return out;
}

/** A random training image of a digit: one of its shapes, moved by up to one pixel, with noise. */
export function drawDigit(label, flip, rng) {
  const list = SHAPES[label];
  const shape = list[Math.floor(rng.uniform() * list.length)];
  return addNoise(shiftSideways(shape, Math.floor(rng.uniform() * 3) - 1), flip, rng);
}

/** Label of the known shape that differs from img in the fewest pixels: a simple baseline to compare with. */
export function nearestDigit(img) {
  let best = 0;
  let bestDiff = Infinity;
  SHAPES.forEach((list, label) => {
    for (const shape of list) {
      let diff = 0;
      for (let i = 0; i < PIXELS; i++) diff += Math.abs(shape[i] - img[i]);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = label;
      }
    }
  });
  return best;
}

/** n labelled images drawn the same way as the training images, cycling through the ten digits. */
export function makeDataset(n, flip, rng) {
  const xs = [];
  const ys = [];
  for (let i = 0; i < n; i++) {
    xs.push(drawDigit(i % 10, flip, rng));
    ys.push(i % 10);
  }
  return { xs, ys };
}

/** Labelled images of shapes that are never used in training: one clean and four noisy copies of each. */
export function makeUntrainedSet(flip, rng) {
  const xs = [];
  const ys = [];
  UNTRAINED_SHAPES.forEach((list, label) => {
    for (const shape of list) {
      for (let k = 0; k < 5; k++) {
        xs.push(k === 0 ? shape : addNoise(shape, flip, rng));
        ys.push(label);
      }
    }
  });
  return { xs, ys };
}

/**
 * Soft, graded version of a bitmap (3 × 3 blur, renormalised to a peak of 1),
 * so that pixels have different intensities for latency coding.
 */
export function blur(img) {
  const out = new Float64Array(PIXELS);
  let peak = 0;
  for (let r = 0; r < HEIGHT; r++) {
    for (let c = 0; c < WIDTH; c++) {
      let s = 0;
      let w = 0;
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const rr = r + dr;
          const cc = c + dc;
          if (rr < 0 || rr >= HEIGHT || cc < 0 || cc >= WIDTH) continue;
          const k = dr === 0 && dc === 0 ? 4 : dr === 0 || dc === 0 ? 2 : 1;
          s += k * img[rr * WIDTH + cc];
          w += k;
        }
      }
      out[r * WIDTH + c] = s / w;
      peak = Math.max(peak, s / w);
    }
  }
  if (peak > 0) for (let i = 0; i < PIXELS; i++) out[i] /= peak;
  return out;
}
