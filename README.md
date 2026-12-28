# Spiking Neural Network Playground

**[Open the live playground](https://amanullah-rao.github.io/spiking-neural-network-playground/)**

[![Spiking Neural Network Playground: a neuron's voltage charging and firing spikes](assets/og-image.png)](https://amanullah-rao.github.io/spiking-neural-network-playground/)

An interactive playground for spiking neural networks (SNNs). Watch one neuron charge and fire, turn an image into spikes, then press **Train** and watch a small spiking network learn to read digits, right in your browser.

It is plain JavaScript and the canvas API: no framework, no build step, no machine-learning library. The neuron model, the network, its backward pass through time and the Adam optimizer are all written out in a few hundred readable lines, and the tests check them against theory and finite differences.

## Three labs

| Lab | What you do | What it shows |
| --- | --- | --- |
| **1. One neuron** | Move the input, threshold, leak, refractory period and noise | A leaky integrate-and-fire (LIF) neuron. The simulated firing rate is plotted against the closed-form F–I curve `f(I) = 1 / (t_ref + τ·ln(I / (I − θ)))`, with a histogram of inter-spike intervals. Noise lets the neuron fire below threshold and smooths the curve's corner. |
| **2. Spike coding** | Pick a digit, a code, a rate and a window | How pixels become spikes. **Rate coding** (Bernoulli spikes, with counts checked against the binomial distribution) against **latency coding** (at most one spike per pixel, brighter first), and how many spikes each one spends. |
| **3. Train a network** | Press Train, change the architecture, draw your own digit | A 35 → hidden → 10 network of LIF neurons learns noisy 5 × 7 digits with **surrogate gradients** and backpropagation through time. Watch accuracy climb to about 95%, compare it with shapes the network never trained on, see the spike raster for the digit you drew, and the hidden neurons' receptive fields take shape. |

### The training method

Each neuron is a discrete-time LIF unit with reset by subtraction:

```
u[t] = β·u[t−1] + W·s_in[t] − θ·s[t−1]
s[t] = H(u[t] − θ)
```

The step function `H` has no useful derivative, so the backward pass replaces its derivative with the fast-sigmoid surrogate `1 / (1 + k·|u − θ|)²` (Zenke & Ganguli, 2018; Neftci, Mostafa & Zenke, 2019) and runs BPTT, without passing gradients through the reset term. The output is the spike count of each output neuron, trained with softmax cross-entropy and Adam. 

The digits are synthetic. Each one has four or five hand-made shapes for training, moved sideways by up to a pixel, with noisy pixels. With the defaults (32 hidden neurons, 20 time steps) five seeds gave, after 16,000 training digits:

| | Network | Picking the most similar known shape |
| --- | --- | --- |
| Test digits, drawn like the training ones | 92–97% | 88–93% |
| 20 shapes never used in training | 70–77% | 69–73% |

The second row is the honest one for your own drawings: about one in four is still misread. Some test digits in the first row also appear in training. This is a teaching task, not a benchmark.

### Reproducible figures

Every lab uses a seeded generator, and the lab, all slider values and the seed live in the page address, for example:

```
#train?hidden=32&steps=20&beta=0.9&slope=5&lr=0.01&flip=0.05&seed=1
```

Share the link and the other person gets the same starting weights and the same training run. Two things are not in the link: a digit you drew, and learning-rate changes made in the middle of a run.

## Run it locally

You need Node.js 22 or newer. Nothing has to be installed.

```bash
npm start      # serves the site at http://localhost:5174
npm test       # runs the unit tests with node:test
```

Any static file server works too, for example `python -m http.server`.

## Tests

`tests/` checks the numerical core:

- **LIF neuron:** the membrane follows `I·(1 − e^(−t/τ))` exactly; the simulated inter-spike interval matches `t_ref + τ·ln(I/(I − θ))` to within one time step; the rate saturates at `1/t_ref`; noisy membrane potential has the intended standard deviation.
- **Backpropagation through time:** with a smooth spike function and the full reset path, the hand-written gradients match central finite differences for every weight.
- **Encoding:** rate-coded counts have mean `T·p·b`; latency coding sends one spike per lit pixel, brighter pixels first; the binomial pmf sums to one.
- **Surrogate:** the spike derivative used in training is exactly `1 / (1 + k·|u − θ|)²`.
- **Links:** a page address restores the same lab, settings and seed, and unknown or broken addresses are handled.
- **Learning:** surrogate-gradient training takes the network from chance to over 90% test accuracy, and is reproducible from the seed.

The tests run on every push and pull request.

## Deploy to GitHub Pages

`.github/workflows/ci.yml` runs the tests, then publishes `index.html`, `sitemap.xml`, `css/`, `js/` and `assets/` to GitHub Pages on every push to `main`. To turn it on:

1. Push the repository to GitHub.
2. Open **Settings → Pages** and set **Source** to **GitHub Actions**.
3. Push to `main`. The site address appears in the workflow run.

## Project layout

```
index.html          page structure, SEO and social-preview metadata
assets/og-image.png social preview image (1200 × 630)
sitemap.xml         sitemap for search engines
css/style.css       graph-paper theme, blueprint theme in dark mode
js/lif.js           LIF simulation and closed-form rate, interval and time-to-threshold
js/encoding.js      rate and latency spike coding, binomial pmf
js/shapes.js        5 × 7 digit shapes, for training and held back
js/digits.js        noisy samples, untrained shapes, baseline, blur
js/snn.js           two-layer spiking network, surrogate-gradient BPTT, Adam
js/trainer.js       training loop, held-out evaluation, inspection of one input
js/labs.js          controls, plots and notes for each lab
js/plot.js          small canvas plotting library (lines, bars, points, spike rasters)
js/bitmap.js        pixel images and receptive-field tiles
js/rng.js           seeded random numbers (Mulberry32 + Box–Muller)
js/route.js         reading and writing the page address
js/main.js          navigation and controls
tests/              node:test suites
```

## Related

- [Random processes, drawn live](https://github.com/amanullah-rao/random-process-visualizer), the companion visualizer for random walks, AR(1), Markov chains and Poisson processes.
- S. Ullah, A. Amanullah, et al., *A hybrid spiking-convolutional neural network approach for advancing high-quality image inpainting*, ICCV 2023 Workshops. [Paper](https://pub.uni-bielefeld.de/record/2985712)

## References

- F. Zenke and S. Ganguli, "SuperSpike: Supervised learning in multilayer spiking neural networks," *Neural Computation*, 2018.
- E. O. Neftci, H. Mostafa and F. Zenke, "Surrogate gradient learning in spiking neural networks: Bringing the power of gradient-based optimization to spiking neural networks," *IEEE Signal Processing Magazine*, 2019.
- W. Gerstner, W. M. Kistler, R. Naud and L. Paninski, *Neuronal Dynamics*, Cambridge University Press, 2014.

## License

MIT
