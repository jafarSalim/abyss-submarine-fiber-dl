<p align="center">
  <img src="assets/hero.gif" alt="A cross-section of the ocean: light leaves the shore, runs along a cable on the sea floor through its repeaters, and arrives as a smeared 16QAM constellation that learned digital backpropagation pulls back into sixteen clean clusters" width="100%">
</p>

<h1 align="center">Abyss</h1>

<p align="center">
  <b>Deep learning that pushes a 10,000 km submarine cable further.<br>
  An open split-step simulator of a trans-oceanic link, a 255 MB multi-condition dataset, and learned digital backpropagation benchmarked against DBP, perturbation NLC and a CNN-BiLSTM, all the way to LDPC waterfall curves.</b>
</p>

<p align="center">
  <img alt="tests" src="https://img.shields.io/badge/tests-12%20passing-00a888">
  <img alt="dataset" src="https://img.shields.io/badge/dataset-555%20waveforms%20%C2%B7%2017.7M%20symbols-338ced">
  <img alt="link" src="https://img.shields.io/badge/link-10%2C020%20km%20%C2%B7%20167%20spans-e76624">
  <img alt="CPU only" src="https://img.shields.io/badge/runs%20on-2%20CPU%20cores-d28e05">
  <img alt="licence" src="https://img.shields.io/badge/licence-MIT-9c9c9c">
</p>

---

More than 99% of the data that crosses an ocean travels as light in a submarine cable. On a
trans-Pacific route that light crosses about 10,000 km of glass and 160-odd optical amplifiers, and
two things wreck it on the way: chromatic dispersion, which a receiver undoes easily, and the Kerr
effect, where the light's own power bends its phase. The Kerr distortion grows with launch power, so
every cable runs at a compromise power where amplifier noise and nonlinearity are balanced. Undo
some of the nonlinearity and that compromise moves: more signal-to-noise ratio, more reach, more
bits per wavelength.

The textbook tool is digital backpropagation (DBP): run the fibre equation backwards in the
receiver. It works, and it costs a fortune, because doing it properly needs at least one step per
span. Abyss asks whether deep learning can do better on a trans-oceanic link, and measures the
answer all the way to the error-correcting decoder.

<p align="center">
  <img src="assets/layers.gif" alt="Learned DBP undoing the cable one layer at a time: the constellation sharpens from a blur into sixteen clusters while the effective SNR climbs from 8.3 dB to 12.9 dB and a bar shows how many of the 10,020 km have been undone" width="100%">
  <br><sub>The trained 42-layer model applied one layer at a time to a real test waveform (+2 dBm, realistic transceiver). After k layers the rest of the dispersion is removed linearly, so each frame shows what undoing only the last k × 240 km of nonlinearity buys. Rendered by <a href="demo/anim_layers.py"><code>demo/anim_layers.py</code></a> from the actual model.</sub>
</p>

## Contents

- [Results in one screen](#results-in-one-screen)
- [The waterfall curves](#the-waterfall-curves)
- [The cable](#the-cable)
- [The receivers being compared](#the-receivers-being-compared)
- [Learned DBP, and what it learned](#learned-dbp-and-what-it-learned)
- [SNR against launch power](#snr-against-launch-power)
- [What each dB costs](#what-each-db-costs)
- [Reach](#reach)
- [Why the black-box network gains nothing here](#why-the-black-box-network-gains-nothing-here)
- [Against previous work](#against-previous-work)
- [Can the simulator be trusted?](#can-the-simulator-be-trusted)
- [The dataset](#the-dataset)
- [Reproduce everything](#reproduce-everything)
- [Repository layout](#repository-layout)
- [Sources](#sources)

## Results in one screen

Learned digital backpropagation with **42 trainable steps** (one per 240 km), against the classic
receivers, on the test seed of a 10,020 km, 167-span link carrying DP-16QAM at 32 GBd:

| | Ideal transceiver | Realistic transceiver | 5-channel WDM |
|---|---:|---:|---:|
| Peak SNR, linear receiver (CDC) | 13.83 dB | 12.46 dB | 12.09 dB |
| Peak SNR, DBP with one step per span (167 steps, 36,239 mult./symbol) | 15.79 dB | 13.55 dB | 12.26 dB |
| **Peak SNR, learned DBP, 42 steps (11,214 mult./symbol)** | **15.97 dB** | **13.62 dB** | **12.59 dB** |
| **Gain of learned DBP over CDC** | **+2.14 dB** | **+1.16 dB** | **+0.50 dB** |
| Gain of a CNN-BiLSTM over CDC | −0.01 dB | +0.06 dB | −0.04 dB |

- **Better than one-step-per-span DBP with 3.2× fewer multiplications.** In all three scenarios the
  42-layer model beats 167-step DBP at its best launch power, at 31% of its cost.
- **+3.7 dB over plain DBP with the same 42 steps** at +2 dBm (14.52 dB against 10.81 dB, ideal
  transceiver), and +2.9 dB with the realistic transceiver; with 21 steps (realistic) the margin is +3.2 dB.
- **The waterfall moves.** After the LDPC decoder, learned DBP is error-free from **0.44 dB lower
  OSNR** than 167-step DBP with the ideal transceiver and **0.87 dB lower** with the realistic one.
  The linear receiver and the CNN-BiLSTM never decode at +2 dBm, even with no noise added.
- **A black-box network gains nothing at this length.** The CNN-BiLSTM that leads the
  shorter-link literature stays within ±0.06 dB of CDC in every scenario; [why](#why-the-black-box-network-gains-nothing-here).
- **The physics still sets the ceiling.** DBP with 4 to 8 steps per span (145,000 to 290,000
  multiplications per symbol) reaches 20 to 21 dB with an ideal transceiver. Learned DBP does not
  close that gap at 42 steps; it buys most of what one step per span buys, for a third of the price.
  With neighbouring WDM channels, whose interference a single-channel receiver cannot undo, every
  method's gain shrinks.

All numbers are measured on a held-out test seed that no model, step size or ξ was tuned on. They come
from a physics simulation of the link, not from a lab or a live cable (see
[Can the simulator be trusted?](#can-the-simulator-be-trusted)); every figure and table is
regenerated from `results/` by the scripts in this repository.

## The waterfall curves

A coherent receiver does not hand bits to the customer: it hands soft information to a forward
error correction decoder. What the customer sees is the BER *after* decoding, and near the code's
threshold that curve falls off a cliff. The decoder here is a quasi-cyclic LDPC code with 25%
overhead (column weight 3, row weight 15, n = 24,000, girth ≥ 6, layered normalised min-sum,
50 iterations), written in C. Each receiver's equalised symbols become bit LLRs, extra white noise is
loaded at the receiver to sweep the OSNR, and 57 codewords (1.37 million bits) are decoded at every
point. The models never see the loaded noise during training, as in a deployed receiver.

<p align="center">
  <img src="assets/waterfall.gif" alt="Animated waterfall: post-FEC BER curves for each receiver are drawn as the received OSNR sweeps upward; each curve plunges to zero errors at its own OSNR, and CDC never decodes" width="100%">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/waterfall-dark.png">
  <img src="figures/waterfall-light.png" alt="Post-FEC BER against received OSNR for every receiver after 10,020 km at +2 dBm, ideal transceiver" width="100%">
</picture>

| Receiver | Lowest OSNR with no post-FEC error (dB) | Highest OSNR with errors (dB) | Pre-FEC BER there | Codewords per point |
|---|---:|---:|---:|---:|
| CDC (linear) | never (error floor) | 23.84 | - | 57 |
| DBP, 167 steps | 18.64 | 18.56 | 3.94e-02 | 57 |
| DBP, 668 steps | 16.55 | 16.46 | 4.05e-02 | 57 |
| CNN-BiLSTM | never (error floor) | 23.84 | - | 57 |
| **Learned DBP, 42 steps** | 18.20 | 18.12 | 3.94e-02 | 57 |
| **Learned DBP + CNN-BiLSTM** | 18.20 | 18.12 | 3.95e-02 | 57 |

The sweep runs at +2 dBm, deliberately in the nonlinear regime where the receivers differ most
(five dB above the linear receiver's best power). There CDC sits at a pre-FEC BER of 9% and never
decodes; the CNN-BiLSTM after it is no better. DBP with one step per span decodes from 18.64 dB.
Learned DBP with a quarter of the steps decodes from 18.20 dB, and putting the CNN-BiLSTM after it
does not move the cliff. Every receiver that decodes does so at a pre-FEC BER of 3.9–4.1 × 10⁻²,
the same threshold the code shows on a pure AWGN channel (below): the equalised noise is close
enough to Gaussian that the decoder does not notice where it came from.

The same experiment with the realistic transceiver (PMD, 100 kHz lasers, a 2×2 MIMO equaliser
and blind phase search):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/waterfall-real-dark.png">
  <img src="figures/waterfall-real-light.png" alt="Post-FEC BER against OSNR with the realistic transceiver; learned DBP decodes error-free from 20.1 dB, DBP with 167 steps from 21.0 dB, DBP with 668 steps from 17.8 dB, CDC never" width="100%">
</picture>

| Receiver | Lowest OSNR with no post-FEC error (dB) | Highest OSNR with errors (dB) | Pre-FEC BER there | Codewords per point |
|---|---:|---:|---:|---:|
| CDC (linear) | never (error floor) | 23.84 | - | 57 |
| DBP, 167 steps | 20.96 | 20.88 | 3.90e-02 | 57 |
| DBP, 668 steps | 17.82 | 17.74 | 3.88e-02 | 57 |
| CNN-BiLSTM | never (error floor) | 23.84 | - | 57 |
| **Learned DBP, 42 steps** | 20.09 | 20.03 | 3.92e-02 | 57 |
| **Learned DBP + CNN-BiLSTM** | 20.09 | 20.03 | 3.98e-02 | 57 |

The realistic transceiver costs every receiver 1.3 to 2.3 dB of OSNR, and the gap between learned and
plain DBP widens to 0.87 dB. The thresholds are again at a pre-FEC BER of 3.9 × 10⁻², because the
phase search uses corner-point pilots and a 128-symbol window: an earlier version with a 48-symbol
window and pilots on arbitrary symbols slipped by 90° in up to 13% of 64-symbol blocks, and the
slips made the cliff ragged (neighbouring OSNR points failed 14 and 47 of 57 codewords).

Before the decoder, the same sweep shows why a linear receiver cannot be rescued at this power by a
better amplifier chain: even with no noise added at all (the right-hand end, where the only noise is
the cable's own amplifiers) its pre-FEC BER is 8.6%, more than twice what the code can correct. The
rest of its error comes from nonlinear distortion, which more OSNR does not touch.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/prefec-osnr-dark.png">
  <img src="figures/prefec-osnr-light.png" alt="Pre-FEC BER against OSNR: CDC and the CNN-BiLSTM stay near 9 percent, inside the band the LDPC code cannot correct, while DBP and learned DBP cross into the correctable region" width="100%">
</picture>

The code on its own, on an AWGN channel with 16QAM, is the reference for all of this: it goes from
a post-FEC BER of 2.8% to zero errors in 4.8 million bits within 0.55 dB, and it decodes
everything from 11.2 dB SNR, a pre-FEC BER of 3.9 × 10⁻².

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/awgn-waterfall-dark.png">
  <img src="figures/awgn-waterfall-light.png" alt="The LDPC code on an AWGN channel: pre-FEC and post-FEC BER against SNR, with the post-FEC curve falling to zero errors at 11.2 dB" width="100%">
</picture>

## The cable

<p align="center">
  <img src="assets/propagation.gif" alt="One simulated 16QAM signal span by span across 10,020 km at +3 dBm: on the left what a linear receiver sees at each distance, on the right the same signal after digital backpropagation; below, the cable and its repeaters" width="100%">
  <br><sub>One simulated signal crossing the ocean at +3 dBm, span by span. Left: a linear receiver at that distance. Right: the same signal after DBP over the same distance.</sub>
</p>

| | |
|---|---|
| Length | 167 spans × 60 km = **10,020 km** (the single-channel sets continue to 12,000 km) |
| Fibre | standard single-mode: α = 0.155 dB/km, D = 20.5 ps/nm/km, γ = 0.8 /W/km, PMD 0.05 ps/√km |
| Amplifiers | an EDFA after every span, gain = span loss (9.3 dB), noise figure 4.5 dB |
| Signal | dual-polarisation 16QAM, 32 GBd, root-raised-cosine roll-off 0.1 (256 Gb/s raw per wavelength) |
| WDM set | 5 channels at 37.5 GHz spacing; the receiver sees only the centre one |
| Solver | Manakov split-step Fourier, symmetric, 24 log-spaced steps per span (equal nonlinear phase per step), 4 samples per symbol, complex64 |
| Realistic transceiver | PMD (one Haar-random rotation and DGD section per span), Tx in-band SNR 25 dB, Rx electrical SNR 25 dB, 100 kHz transmit and local-oscillator linewidths |

The accumulated dispersion is the first thing a receiver deals with: 205,000 ps/nm, about 58,000 ps
of delay across the 35 GHz the signal occupies, so each 31 ps symbol ends up smeared over roughly
1,800 of its neighbours. A frequency-domain filter undoes it exactly (that is CDC); the nonlinearity is what is
left.

<p align="center">
  <img src="assets/dispersion.gif" alt="Twelve 16QAM symbols spreading out over the first 40 km of fibre until they overlap completely, then folded back by the dispersion compensating filter" width="100%">
  <br><sub>Twelve symbols over just the first 40 km of fibre, computed exactly in the frequency domain. The real cable is 250 times longer.</sub>
</p>

## The receivers being compared

Every receiver ends in the same linear back end: a matched filter, then (realistic transceiver) a
15-tap data-aided 2×2 MIMO equaliser trained on the first 4,096 symbols, and blind phase search
(32 test phases, 128-symbol window) with one pilot per 64 symbols (a corner point of the
constellation, 1.6% overhead) to resolve the 90° ambiguity. The first 4,096 symbols never count in
any metric.

| Receiver | What it is | Trained or tuned on |
|---|---|---|
| **CDC** | frequency-domain dispersion compensation only | nothing |
| **DBP, *N* steps** | the fibre equation run backwards with *N* steps: 42 (one per 4 spans), 167 (one per span), 334, 668, 1,336 (8 per span). Nonlinear coefficient scaled by ξ | ξ on a grid, on the validation seed |
| **Perturbation NLC** | first-order perturbation model: triplet products within ±6 symbols fitted by ridge least squares, after CDC | two training seeds |
| **CNN-BiLSTM** | the strongest black-box equaliser in Freire et al. (2021): 1-D convolution (32 filters, width 9) and a bidirectional LSTM (48 units), residual output, after CDC | two training seeds, best epoch on the validation seed |
| **Learned DBP, 42 steps** | DBP with every step trainable (below) | two training seeds, 500 Adam steps |
| **Learned DBP + CNN-BiLSTM** | the two in series | two training seeds |

Complexity is counted in real multiplications per received symbol, the convention of Freire et al.:
frequency-domain filters as overlap-save FFTs of 4,096 points with 50% overlap at 2 samples per
symbol.

## Learned DBP, and what it learned

DBP alternates a linear step (dispersion) with a nonlinear step (a phase rotation proportional to
power). That is the shape of a deep network, which is the observation behind learned DBP
(Häger and Pfister). Here each of the 42 layers covers four spans (the last one three) and has:

- **A dispersion filter** exp(j(b₂ω² + b₃ω³ + b₄ω⁴)): all-pass by construction, so a layer can
  never amplify noise, and initialised to the exact inverse dispersion of its spans;
- **A learnable low-pass on the power** before the nonlinear rotation, the "filtered DBP" idea of Du
  and Lowery with a trainable width per layer;
- **A learnable nonlinear coefficient**, γ·L_eff·ξ with ξ starting at 0.5.

With the power filter wide open and nothing trained it reduces to 42-step DBP (a unit test checks
this to 10⁻⁶, including a cable whose span count is not a multiple of four). Training is 500 Adam steps on
random 16,384-sample crops of two training seeds, with the loss measured after the same matched
filter and a per-block 2×2 least-squares alignment, so phase noise and PMD do not pollute the
gradient. That is about two CPU minutes per model.

<p align="center">
  <img src="assets/training.gif" alt="Learned DBP training on the realistic 10,020 km data: the constellation of a held-out stretch sharpens as the loss falls and the per-layer nonlinear scaling takes shape" width="100%">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ldbp-training-dark.png">
  <img src="figures/ldbp-training-light.png" alt="Training loss of learned DBP against Adam iteration for four launch powers" width="100%">
</picture>

What comes out is readable, which a black-box network never is:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ldbp-learned-dark.png">
  <img src="figures/ldbp-learned-light.png" alt="Learned parameters per layer: the nonlinear scaling settles around 0.6, above the 0.3 to 0.5 that is best for plain 42-step DBP, and the power filter narrows to about 5% of the band" width="100%">
</picture>

- **It corrects harder than DBP dares to.** Plain 42-step DBP does best with ξ between 0.3 and 0.4
  (tuned on the validation seed); push it higher and it over-corrects. Learned DBP settles at 0.6 to
  0.7 per layer at every launch power, highest in the first layers, which undo the spans next to
  the receiver (backpropagation runs the cable from its far end).
- **Because it smooths first.** Every layer's power filter narrows to about 5% of the band
  (≈ 1.6 GHz). A lumped step over 240 km applies one rotation for four spans of walk-off between
  frequencies; smoothing the power first is the right answer to that, and it is what lets the
  larger correction work. The four launch powers, trained separately, arrive at nearly the same
  profile.
- **The last layer is different.** It undoes the first three spans of the cable, next to the
  transmitter, where the signal has not yet spread out, and it learns about half the correction
  with a filter five times wider.

## SNR against launch power

Effective SNR after equalisation, test seed. The curves bend over because past the optimum the Kerr
distortion grows faster than the signal.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/q-power-ideal-dark.png">
  <img src="figures/q-power-ideal-light.png" alt="Effective SNR against launch power, single channel, ideal transceiver, for every receiver" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/q-power-real-dark.png">
  <img src="figures/q-power-real-light.png" alt="Effective SNR against launch power, single channel, realistic transceiver" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/q-power-wdm-dark.png">
  <img src="figures/q-power-wdm-light.png" alt="Effective SNR against launch power, five WDM channels, realistic transceiver" width="100%">
</picture>

Best launch power per receiver (the full per-power tables are folded below):

**Single channel, ideal transceiver**

| Receiver | Best SNR (dB) | at (dBm) | Gain over CDC (dB) | Q at that power (dB) | BER | GMI (bit/sym/pol) | Real mult. per symbol |
|---|---:|---:|---:|---:|---:|---:|---:|
| CDC (linear) | 13.83 | -3 | +0.00 | 7.02 | 1.25e-02 | 3.808 | 200 |
| Perturbation NLC | 13.99 | -2 | +0.17 | 7.07 | 1.20e-02 | 3.809 | 2,740 |
| CNN-BiLSTM | 13.82 | -3 | -0.01 | 7.01 | 1.25e-02 | 3.807 | 16,328 |
| DBP, 42 steps | 14.46 | -2 | +0.63 | 7.60 | 8.23e-03 | 3.871 | 9,114 |
| DBP, 167 steps | 15.79 | -1 | +1.96 | 8.89 | 2.69e-03 | 3.956 | 36,239 |
| DBP, 334 steps | 18.00 | +2 | +4.17 | 11.10 | 1.66e-04 | 3.997 | 72,478 |
| DBP, 668 steps | 20.24 | +4 | +6.41 | > 13.0 | 0 errors | 4.000 | 144,956 |
| DBP, 1,336 steps | 21.13 | +5 | +7.31 | > 13.0 | 0 errors | 4.000 | 289,912 |
| **Learned DBP, 42 steps** | 15.97 | -1 | +2.14 | 9.07 | 2.24e-03 | 3.964 | 11,214 |
| **Learned DBP + CNN-BiLSTM** | 15.96 | -1 | +2.13 | 9.07 | 2.25e-03 | 3.964 | 27,342 |

**Single channel, realistic transceiver**

| Receiver | Best SNR (dB) | at (dBm) | Gain over CDC (dB) | Q at that power (dB) | BER | GMI (bit/sym/pol) | Real mult. per symbol |
|---|---:|---:|---:|---:|---:|---:|---:|
| CDC (linear) | 12.46 | -2 | +0.00 | 5.65 | 2.77e-02 | 3.573 | 200 |
| Perturbation NLC | 12.65 | -2 | +0.19 | 5.74 | 2.64e-02 | 3.590 | 2,740 |
| CNN-BiLSTM | 12.52 | -3 | +0.06 | 5.66 | 2.75e-02 | 3.582 | 16,328 |
| DBP, 42 steps | 12.82 | -2 | +0.36 | 5.99 | 2.31e-02 | 3.641 | 9,114 |
| DBP, 167 steps | 13.55 | -1 | +1.09 | 6.64 | 1.59e-02 | 3.746 | 36,239 |
| DBP, 334 steps | 14.76 | +2 | +2.31 | 7.75 | 7.34e-03 | 3.876 | 72,478 |
| DBP, 668 steps | 15.43 | +3 | +2.98 | 8.27 | 4.77e-03 | 3.913 | 144,956 |
| DBP, 1,336 steps | 15.54 | +3 | +3.09 | 8.34 | 4.49e-03 | 3.917 | 289,912 |
| **Learned DBP, 42 steps** | 13.62 | -1 | +1.16 | 6.70 | 1.53e-02 | 3.756 | 11,214 |
| **Learned DBP + CNN-BiLSTM** | 13.64 | -1 | +1.18 | 6.72 | 1.50e-02 | 3.759 | 27,342 |

**Five WDM channels, realistic transceiver**

| Receiver | Best SNR (dB) | at (dBm) | Gain over CDC (dB) | Q at that power (dB) | BER | GMI (bit/sym/pol) | Real mult. per symbol |
|---|---:|---:|---:|---:|---:|---:|---:|
| CDC (linear) | 12.09 | -3 | +0.00 | 5.28 | 3.31e-02 | 3.501 | 200 |
| Perturbation NLC | 12.24 | -3 | +0.15 | 5.35 | 3.21e-02 | 3.513 | 2,740 |
| CNN-BiLSTM | 12.05 | -3 | -0.04 | 5.26 | 3.35e-02 | 3.493 | 16,328 |
| DBP, 42 steps | 12.11 | -3 | +0.02 | 5.31 | 3.27e-02 | 3.506 | 9,114 |
| DBP, 167 steps | 12.26 | -3 | +0.17 | 5.46 | 3.04e-02 | 3.539 | 36,239 |
| DBP, 334 steps | 12.61 | -2 | +0.52 | 5.79 | 2.58e-02 | 3.610 | 72,478 |
| DBP, 668 steps | 12.85 | -2 | +0.76 | 6.04 | 2.26e-02 | 3.646 | 144,956 |
| DBP, 1,336 steps | 12.97 | -1 | +0.88 | 6.17 | 2.09e-02 | 3.674 | 289,912 |
| **Learned DBP, 42 steps** | 12.59 | -2 | +0.50 | 5.92 | 2.40e-02 | 3.595 | 11,214 |
| **Learned DBP + CNN-BiLSTM** | 12.57 | -2 | +0.48 | 5.92 | 2.41e-02 | 3.592 | 27,342 |

Q is computed from the measured BER; "> 13.0" means no bit error among the 229,376 test bits.
GMI is per polarisation (4 is the maximum for 16QAM).

<details>
<summary><b>Every receiver at every launch power (effective SNR, dB)</b></summary>

Single channel, ideal transceiver

| dBm | CDC (linear) | Perturbation NLC | CNN-BiLSTM | DBP, 42 steps | DBP, 167 steps | DBP, 334 steps | DBP, 668 steps | DBP, 1,336 steps | Learned DBP, 42 steps | Learned DBP + CNN-BiLSTM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -4 | 13.48 | 13.62 | 13.47 | 13.70 | 13.98 | 14.14 | 14.17 | 14.17 | 14.00 | 14.00 |
| -3 | 13.83 | 13.99 | 13.82 | 14.22 | 14.73 | 15.03 | 15.08 | 15.09 | 14.80 | 14.80 |
| -2 | 13.77 | 13.99 | 13.76 | 14.46 | 15.39 | 15.94 | 16.04 | 16.06 | 15.50 | 15.49 |
| -1 | 13.43 | 13.68 | 13.43 | 14.34 | 15.79 | 16.73 | 16.97 | 16.99 | 15.97 | 15.96 |
| +0 | 12.26 | 12.59 | 12.26 | 13.52 | 15.76 | 17.50 | 17.90 | 17.93 | 15.94 | 15.95 |
| +1 | 10.78 | 11.15 | 10.77 | 12.28 | 15.15 | 17.88 | 18.66 | 18.73 | 15.47 | 15.46 |
| +2 | 9.24 | 9.62 | 9.23 | 10.81 | 14.12 | 18.00 | 19.39 | 19.55 | 14.52 | 14.51 |
| +3 | 7.63 | 8.02 | 7.61 | 9.17 | 12.63 | 17.51 | 19.88 | 20.16 | 13.35 | 13.32 |
| +4 | 6.08 | 6.46 | 6.08 | 7.53 | 10.79 | 16.42 | 20.24 | 20.82 | 11.76 | 11.75 |
| +5 | 4.48 | 4.80 | 4.49 | 5.74 | 8.67 | 14.48 | 20.00 | 21.13 | 10.32 | 10.32 |
| +6 | 2.73 | 2.97 | 2.74 | 3.83 | 6.30 | 11.70 | 18.77 | 21.04 | 7.85 | 7.83 |

Single channel, realistic transceiver

| dBm | CDC (linear) | Perturbation NLC | CNN-BiLSTM | DBP, 42 steps | DBP, 167 steps | DBP, 334 steps | DBP, 668 steps | DBP, 1,336 steps | Learned DBP, 42 steps | Learned DBP + CNN-BiLSTM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -4 | 12.00 | 12.14 | 12.16 | 12.16 | 12.36 | 12.46 | 12.49 | 12.49 | 12.37 | 12.54 |
| -3 | 12.38 | 12.54 | 12.52 | 12.59 | 12.89 | 13.06 | 13.09 | 13.09 | 12.90 | 13.05 |
| -2 | 12.46 | 12.65 | 12.47 | 12.82 | 13.32 | 13.62 | 13.69 | 13.70 | 13.40 | 13.40 |
| -1 | 12.02 | 12.27 | 12.03 | 12.63 | 13.55 | 14.11 | 14.22 | 14.21 | 13.62 | 13.64 |
| +0 | 11.41 | 11.71 | 11.39 | 12.18 | 13.50 | 14.34 | 14.54 | 14.55 | 13.57 | 13.55 |
| +1 | 10.11 | 10.46 | 10.18 | 11.22 | 13.21 | 14.65 | 14.99 | 15.03 | 13.39 | 13.57 |
| +2 | 8.37 | 8.70 | 8.34 | 10.01 | 12.53 | 14.76 | 15.34 | 15.40 | 12.92 | 12.87 |
| +3 | 6.21 | 6.46 | 6.28 | 8.04 | 11.35 | 14.42 | 15.43 | 15.54 | 11.68 | 11.88 |
| +4 | 3.85 | 4.02 | 3.85 | 5.51 | 9.48 | 13.56 | 15.15 | 15.32 | 10.52 | 10.60 |
| +5 | 2.58 | 2.71 | 2.58 | 3.59 | 7.04 | 12.48 | 15.04 | 15.34 | 8.46 | 8.44 |
| +6 | 1.33 | 1.41 | 1.33 | 1.96 | 4.19 | 10.46 | 14.46 | 15.01 | 6.51 | 6.49 |

Five WDM channels, realistic transceiver

| dBm | CDC (linear) | Perturbation NLC | CNN-BiLSTM | DBP, 42 steps | DBP, 167 steps | DBP, 334 steps | DBP, 668 steps | DBP, 1,336 steps | Learned DBP, 42 steps | Learned DBP + CNN-BiLSTM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -4 | 12.03 | 12.15 | 11.97 | 12.04 | 12.11 | 12.25 | 12.33 | 12.37 | 12.26 | 12.18 |
| -3 | 12.09 | 12.24 | 12.05 | 12.11 | 12.26 | 12.49 | 12.67 | 12.73 | 12.56 | 12.51 |
| -2 | 12.02 | 12.18 | 12.00 | 12.03 | 12.25 | 12.61 | 12.85 | 12.92 | 12.59 | 12.57 |
| -1 | 11.41 | 11.60 | 11.31 | 11.48 | 11.78 | 12.39 | 12.77 | 12.97 | 12.51 | 12.39 |
| +0 | 10.51 | 10.74 | 10.46 | 10.56 | 11.01 | 11.84 | 12.38 | 12.65 | 11.94 | 11.91 |
| +1 | 9.18 | 9.42 | 9.09 | 9.28 | 9.98 | 11.12 | 11.85 | 12.30 | 11.47 | 11.38 |
| +2 | 6.42 | 6.60 | 6.40 | 6.45 | 7.41 | 9.26 | 10.39 | 10.93 | 9.60 | 9.55 |
| +3 | 4.21 | 4.33 | 4.19 | 4.45 | 4.94 | 6.41 | 7.41 | 8.00 | 7.21 | 7.13 |
| +4 | 2.67 | 2.73 | 2.66 | 2.76 | 3.28 | 4.32 | 5.65 | 6.70 | 5.26 | 5.24 |

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/gain-scenarios-dark.png">
  <img src="figures/gain-scenarios-light.png" alt="Gain of learned DBP over CDC against launch power in the three scenarios" width="100%">
</picture>

The gain of learned DBP over the linear receiver grows with launch power, because there is more
nonlinearity to undo: from +0.5 dB at −4 dBm to almost +6 dB at +3 dBm and above with the ideal
transceiver. Near the powers a real system would run at, the realistic transceiver's own noise
(25 dB Tx and Rx SNR) caps what any nonlinearity compensation can return, and in the WDM case the
cross-phase modulation from the four neighbours, which a receiver that only sees its own channel
cannot undo, takes another share.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/constellations-dark.png">
  <img src="figures/constellations-light.png" alt="Received constellations at +2 dBm after 10,020 km for CDC, DBP with 167 steps, learned DBP and learned DBP plus CNN-BiLSTM, as density images" width="100%">
</picture>

## What each dB costs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/complexity-pareto-dark.png">
  <img src="figures/complexity-pareto-light.png" alt="Effective SNR against real multiplications per symbol: the learned DBP curve lies above and to the left of the DBP curve" width="100%">
</picture>

The same receiver built with more or fewer steps (realistic transceiver, +2 dBm, test seed):

| Steps | DBP: SNR (dB) | Learned DBP: SNR (dB) | Learned − DBP (dB) | Multiplications per symbol (DBP / learned) |
|---:|---:|---:|---:|---:|
| 21 | 9.25 | 12.41 | **+3.16** | 4,557 / 5,607 |
| 42 | 10.01 | 12.92 | **+2.91** | 9,114 / 11,214 |
| 84 | 11.17 | 13.54 | **+2.37** | 18,228 / 22,428 |
| 167 | 12.53 | 14.68 | **+2.15** | 36,239 / 44,589 |

Learned DBP with 21 steps (5,607 multiplications per symbol) comes within 0.12 dB of DBP with 167
steps (36,239): 6.5 times cheaper for the same SNR. The power filter adds 23% to each step's cost
and pays for itself many times over. Training took 1 minute for 21 layers, 2 for 42, 4 for 84 and
8 for 167, on one CPU core.

## Reach

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reach-dark.png">
  <img src="figures/reach-light.png" alt="Best effective SNR against cable length from 2,000 to 12,000 km for CDC, DBP and learned DBP, with the LDPC threshold as a shaded band" width="100%">
</picture>

The same waveforms are stored at six points along the cable, so the receivers can be run at every
distance (realistic transceiver, each receiver at its own best launch power, learned DBP retrained
for each length):

| Cable length (km) | 2,000 | 4,000 | 6,000 | 8,000 | 10,020 | 12,000 |
|---|---:|---:|---:|---:|---:|---:|
| CDC (dB) | 18.21 | 16.07 | 14.58 | 13.46 | 12.46 | 11.60 |
| DBP, one step per span (dB) | 18.88 | 16.98 | 15.62 | 14.48 | 13.55 | 12.74 |
| **Learned DBP, one step per 4 spans (dB)** | **18.85** | **17.00** | **15.67** | **14.56** | **13.61** | **12.84** |
| Margin above the LDPC threshold, learned DBP (dB) | 7.65 | 5.80 | 4.47 | 3.36 | 2.41 | 1.64 |

At 12,000 km the linear receiver is 0.4 dB from the code's 11.2 dB threshold; learned DBP keeps
1.64 dB. Learned DBP at 12,000 km is better than the linear receiver at 10,020 km, and matches it
at about 9,250 km (interpolating between the measured 8,000 and 10,020 km points): roughly 2,700 km
of extra cable for the same signal quality, at a quarter of DBP's step count.

## Why the black-box network gains nothing here

The CNN-BiLSTM is not a straw man: it is the architecture that won the performance-versus-complexity
study of Freire et al., where it reached several dB over CDC. Here, after 10,020 km, it gains
nothing: −0.01 dB with the ideal transceiver, +0.06 dB with the realistic one and −0.04 dB in WDM, at each scenario's best power. The reason is memory. At 10,020 km the nonlinear interaction couples each
symbol to the ~1,800 symbols that dispersion smeared over it. The convolution sees 9 symbols at a
time, and the recurrent layer would have to learn interactions spanning thousands of symbols from
two training waveforms; it does not. The large published gains for this architecture were measured
on links several times shorter, where that memory is correspondingly shorter. The same network after learned DBP, which has already removed most of the
long-memory distortion, adds at most a few tenths of a dB, and it costs OSNR at the decoder in the
realistic case (above).

Learned DBP succeeds where the black box does not because its structure *is* the physics: every
layer is dispersion followed by a Kerr rotation, so the 10,000 km memory is handled by the
architecture and training only has to fix the small things (step size, smoothing, how much to
rotate).

## Against previous work

Gains are not directly comparable across papers (different links, formats, baselines and
complexity budgets), so the table says what each one measured and how.

| Work | Link | Method | Reported gain | Baseline |
|---|---|---|---|---|
| Zhang et al., Nat. Commun. 2019 | 2,800 km SSMF (lab), 32 GBd; 11,017 km FASTER cable (field) | single-step NN | ~0.6 dB Q at 2,800 km; +0.08 b/s/Hz GMI on the cable | CDC |
| Huang et al., OFC 2020 | 10,080 km trans-Pacific link | photonic neural network | 0.51 dB Q | linear DSP |
| Fan et al., Nat. Commun. 2020 | single channel and WDM, 28 GBd 16QAM, experiment | DNN-based DBP | 0.9 dB over optimal DBP (single channel); low-complexity version 0.6 dB, 0.25 dB in WDM | optimised DBP |
| Freire et al., JLT 2021 | single-channel DP-16QAM, experiment and simulation | CNN+biLSTM | 2.9 dB experimental, 4.38 dB numerical | CDC |
| Häger & Pfister, JSAC 2021 | simulation and experiment | learned DBP, pruned to 3 taps per step | matches DBP with far fewer multiplications | DBP |
| **Abyss (this repository)** | **10,020 km, 167 spans, simulation, 3 scenarios, test seed** | **learned DBP, 42 steps** | +2.14 dB SNR over CDC (ideal), +1.16 dB (realistic), +0.50 dB (WDM); beats 167-step DBP with 3.2× fewer multiplications; 0.44 to 0.87 dB lower OSNR at the LDPC cliff | **CDC and DBP at 42 to 1,336 steps** |

What Abyss adds is not a bigger number than everyone else's: it is the whole chain in one open place,
at trans-oceanic length, with the baselines that make a gain mean something (DBP at five step
counts, a perturbation model and the strongest published black-box network, all tuned on a
validation seed), carried through to post-FEC waterfall curves, with complexity counted the same
way for every receiver.

## Can the simulator be trusted?

Three independent checks, all in [`experiments/run_validation.py`](experiments/run_validation.py).

**Step-size convergence.** The field after 10,020 km at +6 dBm (the most nonlinear case) against a
96-steps-per-span reference:

| steps per span | 4 | 8 | 12 | 16 | **24 (used)** | 32 |
|---|---:|---:|---:|---:|---:|---:|
| field error (dB) | −9.3 | −20.5 | −28.1 | −34.4 | **−43.2** | −42.9 |

At 24 steps the error is 43 dB below the signal and has hit the float32 floor; 32 steps buys
nothing.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ssfm-convergence-dark.png">
  <img src="figures/ssfm-convergence-light.png" alt="Field error against split-step steps per span, falling from minus 9 dB at 4 steps to minus 43 dB at 24 steps" width="100%">
</picture>

**The linear limit.** At −6 dBm, where the Kerr effect is negligible, the simulated SNR after
10,020 km is 12.07 dB against 12.03 dB from the closed-form amplifier-noise formula.

**The GN model.** The Gaussian-noise model of Poggiolini predicts nonlinear interference in closed
form. With incoherent accumulation it is known to be optimistic for single-channel links; with
coherent accumulation (ε = 0.261 for this link) it is pessimistic. The simulated SNR lies between
the two at every distance and power:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/gn-validation-dark.png">
  <img src="figures/gn-validation-light.png" alt="Simulated SNR after CDC against launch power at 2,000, 6,000 and 10,020 km, each lying inside the band between the incoherent and coherent GN-model predictions" width="100%">
</picture>

## The dataset

| | `sc-ideal` | `sc-real` | `wdm-real` |
|---|---|---|---|
| Channels | 1 | 1 | 5 × 32 GBd at 37.5 GHz |
| Transceiver | ideal | PMD, Tx SNR 25 dB, 100 kHz lasers | same |
| Launch powers | −4 to +6 dBm | −4 to +6 dBm | −4 to +4 dBm |
| Seeds | 4 | 4 | 3 |
| Distances | 2,000 to 12,000 km (6 points) | same | 10,020 km |
| Files / size | 44 / 124 MB | 44 / 124 MB | 27 / 6.8 MB |

555 received waveforms, 17.7 million dual-polarisation symbols, 142 million bits, float16 with one
scale per file, every parameter stored as JSON next to the samples. The file format, the seed split
and a loading snippet are in [`data/README.md`](data/README.md).

```python
from abyss import dataset
y, tx_idx, meta = dataset.load("sc-real", 2.0, seed=4, km=10020)   # (2, 65536) complex, 2 samples/symbol
```

## Reproduce everything

```bash
pip install -r requirements.txt          # numpy, scipy, torch (CPU), matplotlib, cairocffi
python3 -m pytest -q                     # 12 tests, a few seconds
bash scripts/run_all.sh                  # the whole study; resumable
```

`run_all.sh` regenerates the dataset if it is missing, runs the validation, every receiver at every
launch power in all three scenarios, both waterfall sweeps, the complexity and reach studies, and
then every figure, table and GIF in this README. On two CPU cores it takes about six hours; no GPU
is used anywhere. Single pieces:

```bash
python3 experiments/run_equalizers.py sc-real 2      # all receivers, one power -> results/eq/sc-real_P+2.0.json
python3 experiments/run_waterfall.py sc-ideal 2      # one waterfall sweep
python3 experiments/make_figures.py                  # every chart, light and dark
python3 scripts/make_tables.py                       # every table in this README
```

## Repository layout

```
abyss/
  link.py          the cable: fibre, amplifiers, PMD, transmitter, Manakov split-step solver
  dsp.py           CDC, DBP, matched filter, 2x2 MIMO, blind phase search, BER/Q/SNR/GMI, LLRs
  learned.py       learned DBP, CNN-BiLSTM, perturbation NLC, block alignment for training
  dataset.py       reading and writing the dataset
fec/
  ldpc.c, ldpc.py  QC-LDPC (3,15) code construction and a C layered min-sum decoder
data/
  generate.py      builds the dataset;  README.md: the dataset card
  sc-ideal/ sc-real/ wdm-real/
experiments/
  run_validation.py     step-size convergence, linear limit, GN model
  run_equalizers.py     every receiver at one launch power
  run_waterfall.py      noise-loading sweep through the LDPC decoder
  run_complexity.py     DBP and learned DBP at 21 to 167 steps
  run_reach.py          2,000 to 12,000 km
  export_constellations.py, make_figures.py, retrain_ldbp.py
demo/                   the GIFs (cairo, rendered from results/)
results/                every number in this README, as JSON
figures/                every chart, light and dark
scripts/                run_all.sh, make_tables.py
tests/                  12 tests: back-to-back, ASE theory, DBP inversion, LDPC, LDBP = DBP, ...
```

## Sources

- TeleGeography, [Do submarine cables account for over 99% of intercontinental data traffic?](https://resources.telegeography.com/2023-mythbusting-part-3) (2023) and [How many submarine cables are there, anyway?](https://resources.telegeography.com/how-many-submarine-cables-are-there-anyway) (2026).
- S. Zhang et al., [Field and lab experimental demonstration of nonlinear impairment compensation using neural networks](https://doi.org/10.1038/s41467-019-10911-9), *Nature Communications* 10, 3033 (2019).
- C. Huang et al., [Demonstration of photonic neural network for fiber nonlinearity compensation in long-haul transmission systems](https://queensu.ca/physics/shastrilab/sites/shastwww/files/uploaded_files/publications/conferences/79_Huang_OFC-2020-Th4C_6.pdf), OFC 2020, Th4C.6.
- Q. Fan, G. Zhou, T. Gui, C. Lu, A. P. T. Lau, [Advancing theoretical understanding and practical performance of signal processing for nonlinear optical communications through machine learning](https://doi.org/10.1038/s41467-020-17516-7), *Nature Communications* 11, 3694 (2020).
- P. J. Freire et al., [Performance versus complexity study of neural network equalizers in coherent optical systems](https://doi.org/10.1109/JLT.2021.3096286), *J. Lightwave Technol.* 39(19), 6085–6096 (2021); [arXiv:2103.08212](https://arxiv.org/abs/2103.08212).
- C. Häger, H. D. Pfister, [Physics-based deep learning for fiber-optic communication systems](https://doi.org/10.1109/JSAC.2020.3036950), *IEEE J. Sel. Areas Commun.* 39(1), 280–294 (2021); [arXiv:2010.14258](https://arxiv.org/abs/2010.14258).
- L. B. Du, A. J. Lowery, Improved single channel backpropagation for intra-channel fiber nonlinearity compensation in long-haul optical communication systems, *Optics Express* 18(16), 17075–17088 (2010).
- P. Poggiolini, The GN model of fiber non-linear propagation and its applications, *J. Lightwave Technol.* 32(4), 694–721 (2014).

## Licence

MIT. The dataset is released under the same terms.
