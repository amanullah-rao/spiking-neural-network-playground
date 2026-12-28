// Training loop for the digit classifier: noisy 5 × 7 digits, rate-coded into
// spikes, fed to a 35 → hidden → 10 spiking network.

import { drawDigit, makeDataset, makeUntrainedSet, nearestDigit, PIXELS } from './digits.js';
import { rateEncode } from './encoding.js';
import { Rng } from './rng.js';
import { Adam, Snn } from './snn.js';

export class Trainer {
  /**
   * opts: hidden, steps (T), beta, theta, slope, lr, flip (pixel noise),
   *       rate (spike probability per step for a lit pixel), batch, seed
   */
  constructor(opts) {
    this.opts = { batch: 16, testSize: 200, ...opts };
    const o = this.opts;
    this.net = new Snn({
      nIn: PIXELS,
      nHidden: o.hidden,
      nOut: 10,
      beta: o.beta,
      theta: o.theta,
      slope: o.slope,
      seed: o.seed,
    });
    this.optim = new Adam([this.net.W1, this.net.W2], { lr: o.lr });
    this.rng = new Rng(o.seed + 1);
    this.testSet = makeDataset(o.testSize, o.flip, new Rng(o.seed + 2));
    /** Shapes that never appear in training. */
    this.untrainedSet = makeUntrainedSet(o.flip, new Rng(o.seed + 3));
    /** Accuracy of simply picking the most similar known shape, on both sets. */
    const baseline = ({ xs, ys }) => xs.filter((x, k) => nearestDigit(x) === ys[k]).length / xs.length;
    this.baselineAcc = baseline(this.testSet);
    this.baselineNewAcc = baseline(this.untrainedSet);
    this.samplesSeen = 0;
    this.history = []; // { samples, loss, trainAcc, testAcc, newAcc }
    this.window = { loss: 0, correct: 0, n: 0 };
  }

  setLearningRate(lr) {
    this.opts.lr = lr;
    this.optim.lr = lr;
  }

  encode(img, rng) {
    return rateEncode(img, this.opts.steps, this.opts.rate, rng);
  }

  /** One minibatch of fresh noisy samples and one Adam step. */
  trainBatch() {
    const { batch, steps, flip } = this.opts;
    const grads = this.net.newGrads();
    for (let b = 0; b < batch; b++) {
      const label = Math.floor(this.rng.uniform() * 10);
      const x = this.encode(drawDigit(label, flip, this.rng), this.rng);
      const cache = this.net.forward(x, steps);
      this.window.loss += this.net.backward(cache, label, grads);
      this.window.correct += this.net.predict(cache) === label ? 1 : 0;
      this.window.n++;
    }
    this.optim.update([grads.W1, grads.W2], 1 / batch);
    this.samplesSeen += batch;
  }

  /**
   * Accuracy on a fixed set. The default set is drawn like the training images, so at low
   * noise some of it also appears in training; untrainedSet holds shapes that never do.
   * The spike draws are the same on every call, so the curve moves only when the weights do.
   */
  testAccuracy({ xs, ys } = this.testSet) {
    const rng = new Rng(this.opts.seed + 4);
    let correct = 0;
    for (let k = 0; k < xs.length; k++) {
      const cache = this.net.forward(this.encode(xs[k], rng), this.opts.steps);
      if (this.net.predict(cache) === ys[k]) correct++;
    }
    return correct / xs.length;
  }

  /** Record the running training loss/accuracy and the test accuracy. */
  checkpoint() {
    const w = this.window;
    const point = {
      samples: this.samplesSeen,
      loss: w.n ? w.loss / w.n : NaN,
      trainAcc: w.n ? w.correct / w.n : NaN,
      testAcc: this.testAccuracy(),
      newAcc: this.testAccuracy(this.untrainedSet),
    };
    this.history.push(point);
    this.window = { loss: 0, correct: 0, n: 0 };
    return point;
  }

  /** Run one image through the network with a reproducible spike draw. */
  inspect(img, seed = 7) {
    const x = this.encode(img, new Rng(seed));
    const cache = this.net.forward(x, this.opts.steps);
    const { probs } = this.net.loss(cache, 0);
    return { x, cache, probs, prediction: this.net.predict(cache) };
  }
}
