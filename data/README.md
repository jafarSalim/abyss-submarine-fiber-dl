# The Abyss dataset

Received waveforms of a trans-oceanic coherent link, simulated with the split-step Manakov solver in
[`abyss/link.py`](../abyss/link.py) and checked against closed-form theory (see the main README).
Everything here is regenerated bit for bit by `python3 data/generate.py sc-ideal sc-real wdm-real`
(about an hour of single-core time); the files are committed so nobody has to.

| | `sc-ideal` | `sc-real` | `wdm-real` |
|---|---|---|---|
| Channels | 1 | 1 | 5 at 37.5 GHz spacing (centre one kept) |
| Transceiver | ideal | Tx SNR 25 dB, 100 kHz lasers | Tx SNR 25 dB, 100 kHz lasers |
| PMD | off | 0.05 ps/√km, a random section per span | same |
| Launch powers (dBm per channel) | −4 to +6, 1 dB steps | −4 to +6 | −4 to +4 |
| Seeds | 4 | 4 | 3 |
| Distances stored (km) | 2,000 · 4,000 · 6,000 · 8,000 · 10,020 · 12,000 | same | 10,020 |
| Symbols per waveform | 32,768 per polarisation | 32,768 | 16,384 |
| Files | 44 | 44 | 27 |
| Size | 124 MB | 124 MB | 6.8 MB |

That is 555 received waveforms: 17.7 million dual-polarisation symbols, 142 million bits.

**The link.** 60 km spans of standard single-mode fibre (α = 0.155 dB/km, D = 20.5 ps/nm/km,
γ = 0.8 /W/km), an EDFA after every span (NF 4.5 dB, gain = span loss), 167 spans for the
10,020 km reference cable and up to 200 spans (12,000 km) in the single-channel sets. DP-16QAM at
32 GBd, root-raised-cosine pulses with roll-off 0.1, 4 samples per symbol and 24 split-step steps
per span (32 for WDM) during propagation, stored at 2 samples per symbol after an ideal coherent
front end.

**Seeds.** Each seed is an independent draw of the symbols, the amplifier noise, the PMD sections
and the laser phase noise. All experiments use the same split: in the single-channel sets seeds
1 and 2 train, seed 3 validates (step sizes, ξ, early stopping) and seed 4 is the test set every
number in the README comes from. In `wdm-real`: 1 trains, 2 validates, 3 tests.

## File format

One compressed NumPy archive per (scenario, launch power, seed):
`data/<scenario>/P<+x.x>dBm_s<seed>.npz`

| key | shape | dtype | meaning |
|---|---|---|---|
| `rx_<km>` | (2, 2N, 2) | float16 | received field at that distance: [polarisation, sample, re/im], divided by `scale` |
| `scale` | () | float64 | one scale per file (the largest field component); multiply back to get volts-like units |
| `tx_idx` | (2, N) | uint8 | transmitted 16QAM symbol indices (Gray mapping in `abyss.link.constellation`) |
| `meta` | (bytes,) | uint8 (UTF-8 JSON) | every link, signal and impairment parameter, the seed and the receiver sample rate |

Load a waveform as complex samples with the helper:

```python
from abyss import dataset
y, tx_idx, meta = dataset.load("sc-real", 2.0, seed=4, km=10020)   # y: (2, 65536) complex128
```

float16 keeps 11 bits of mantissa: on Gaussian-like samples that is 74 dB of quantisation SNR,
about 50 dB cleaner than the best received signal in the set, so it changes no result.

## What you can do with it

- Benchmark any nonlinearity compensation or equaliser against the numbers in the main README,
  on exactly the same waveforms and the same test seed.
- Study how impairments accumulate with distance: every single-channel file holds the same
  symbols at six points along the cable.
- Train on `sc-ideal`, test on `sc-real` (or the other way round) to measure how a model
  transfers when PMD and transceiver noise appear.
