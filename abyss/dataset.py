"""Reading and writing the Abyss dataset.

One file per transmission: data/<scenario>/P<+x.x>dBm_s<seed>.npz holding
  rx_<km>     received centre-channel waveform at 2 samples/symbol, both polarisations, after the
              coherent front end and before any DSP (no receiver noise yet), float16 pairs
              (re, im) scaled by `scale`
  tx_idx      transmitted symbol indices of the centre channel (2, n_sym), uint8
  meta        JSON with the full configuration (link, signal, impairments, seed)
Receiver-side impairments (LO phase noise, ADC noise, OSNR loading) are added at load time by
abyss.dsp.rx_impairments, so one file serves every receiver setting."""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1] / "data"


def path(scenario, launch_dbm, seed):
    return ROOT / scenario / f"P{launch_dbm:+.1f}dBm_s{seed}.npz"


def save(fn, snaps, tx_idx, meta):
    fn.parent.mkdir(parents=True, exist_ok=True)
    scale = max(float(np.max(np.abs(np.concatenate([v.real.ravel(), v.imag.ravel()])))) for v in snaps.values())
    arrs = {}
    for km, y in snaps.items():
        q = np.stack([y.real, y.imag], axis=-1) / scale
        arrs[f"rx_{int(km)}"] = q.astype(np.float16)
    np.savez_compressed(fn, tx_idx=tx_idx.astype(np.uint8), scale=np.float64(scale),
                        meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrs)


def load(scenario, launch_dbm, seed, km):
    z = np.load(path(scenario, launch_dbm, seed))
    q = z[f"rx_{int(km)}"].astype(np.float32) * float(z["scale"])
    y = (q[..., 0] + 1j * q[..., 1]).astype(np.complex64)
    meta = json.loads(bytes(z["meta"]).decode())
    return y.astype(np.complex128), z["tx_idx"].astype(np.int64), meta


def available(scenario):
    out = []
    for f in sorted((ROOT / scenario).glob("P*dBm_s*.npz")):
        p = float(f.name[1:].split("dBm")[0])
        s = int(f.stem.split("_s")[1])
        out.append((p, s))
    return out
