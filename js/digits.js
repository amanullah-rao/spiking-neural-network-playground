// A 5 × 7 pixel font for the digits 0–9, plus noisy copies for training.

export const WIDTH = 5;
export const HEIGHT = 7;
export const PIXELS = WIDTH * HEIGHT;

const FONT = [
  ['.###.', '#...#', '#..##', '#.#.#', '##..#', '#...#', '.###.'],
  ['..#..', '.##..', '..#..', '..#..', '..#..', '..#..', '.###.'],
  ['.###.', '#...#', '....#', '...#.', '..#..', '.#...', '#####'],
  ['#####', '...#.', '..#..', '...#.', '....#', '#...#', '.###.'],
  ['...#.', '..##.', '.#.#.', '#..#.', '#####', '...#.', '...#.'],
  ['#####', '#....', '####.', '....#', '....#', '#...#', '.###.'],
  ['..##.', '.#...', '#....', '####.', '#...#', '#...#', '.###.'],
  ['#####', '....#', '...#.', '..#..', '.#...', '.#...', '.#...'],
  ['.###.', '#...#', '#...#', '.###.', '#...#', '#...#', '.###.'],
  ['.###.', '#...#', '#...#', '.####', '....#', '...#.', '.##..'],
];

/** Clean bitmaps, one Float64Array of 35 zeros and ones per digit. */
export const DIGITS = FONT.map((rows) => Float64Array.from(rows.join(''), (ch) => (ch === '#' ? 1 : 0)));

/** A copy of a digit with each pixel flipped with probability flip. */
export function noisyDigit(label, flip, rng) {
  const src = DIGITS[label];
  const out = new Float64Array(PIXELS);
  for (let i = 0; i < PIXELS; i++) out[i] = rng.uniform() < flip ? 1 - src[i] : src[i];
  return out;
}

/** Label of the clean digit that differs from img in the fewest pixels: a simple baseline to compare with. */
export function nearestDigit(img) {
  let best = 0;
  let bestDiff = Infinity;
  DIGITS.forEach((clean, label) => {
    let diff = 0;
    for (let i = 0; i < PIXELS; i++) diff += Math.abs(clean[i] - img[i]);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = label;
    }
  });
  return best;
}

/** n labelled noisy samples, cycling through the ten digits. */
export function makeDataset(n, flip, rng) {
  const xs = [];
  const ys = [];
  for (let i = 0; i < n; i++) {
    const label = i % 10;
    xs.push(noisyDigit(label, flip, rng));
    ys.push(label);
  }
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
