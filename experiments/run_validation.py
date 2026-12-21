"""Checks that the simulator is right before anything is learned from it.

1. Split-step convergence: field error against a 96-step/span reference at the highest power.
2. Linear regime: simulated SNR at -4 dBm against the closed-form ASE SNR, at every distance.
3. Nonlinear regime: simulated SNR (CDC) against the closed-form GN model of nonlinear
   interference (Poggiolini 2012), over launch power and distance.
Writes results/validation.json."""
import sys, json, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from abyss import dsp, dataset
from abyss.link import Signal, Link, Impairments, Fibre, transmit, propagate, theory_ase_snr_db, constellation

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


def convergence():
    sig = Signal(n_sym=2 ** 12, launch_dbm=6)
    outs = {}
    for K in (4, 8, 12, 16, 24, 32, 96):
        link = Link(n_spans=167, steps_per_span=K)
        rng = np.random.default_rng(3)
        x, fs, S, I = transmit(sig, Impairments.ideal(), rng)
        X, _ = propagate(x, fs, link, Impairments.ideal(), rng, ase=False)
        outs[K] = X
    ref = outs[96]
    return {str(K): float(10 * np.log10(np.sum(np.abs(outs[K] - ref) ** 2) / np.sum(np.abs(ref) ** 2))) for K in outs if K != 96}


def gn_snr_db(P_dbm, link: Link, sig: Signal, eps=0.0):
    fb = link.fibre
    a = fb.alpha
    L = link.span_km * 1e3
    leff = (1 - np.exp(-a * L)) / a
    B = sig.baud
    P = 1e-3 * 10 ** (P_dbm / 10)
    G = P / B
    g_nli = 8 / 27 * fb.gamma ** 2 * G ** 3 * leff ** 2 * np.arcsinh(np.pi ** 2 / 2 * abs(fb.beta2) / a * B ** 2) / (np.pi * abs(fb.beta2) / a)
    p_nli = g_nli * B * link.n_spans ** (1 + eps)
    p_ase = P / 10 ** (theory_ase_snr_db(link, Signal(launch_dbm=P_dbm, baud=B)) / 10)
    return float(10 * np.log10(P / (p_ase + p_nli)))


def coherence_eps(link: Link, sig: Signal):
    """Coherent-accumulation exponent of the GN model (Poggiolini 2012, eq. for epsilon)."""
    fb = link.fibre
    a = fb.alpha
    return float(0.3 * np.log(1 + 6 / (link.span_km * 1e3) / a / np.arcsinh(np.pi ** 2 / 2 * abs(fb.beta2) / a * sig.baud ** 2)))


def sim_snr(scenario="sc-ideal", seeds=(4,)):
    out = {}
    pts, _ = constellation("16QAM")
    for P, sd in dataset.available(scenario):
        if sd not in seeds:
            continue
        for km in (2000, 4000, 6000, 8000, 10020, 12000):
            y, idx, meta = dataset.load(scenario, P, sd, km)
            sig = Signal(**meta["signal"])
            link = Link(n_spans=int(round(km / 60)))
            r = dsp.normalise(dsp.matched_filter(dsp.cdc(y, 2 * sig.baud, link), 2 * sig.baud, sig), pts[idx])
            out.setdefault(str(km), {})[f"{P:+.1f}"] = {"sim": dsp.snr_db(r, pts[idx]), "gn": gn_snr_db(P, link, sig), "gn_coherent": gn_snr_db(P, link, sig, coherence_eps(link, sig)),
                                                        "ase": theory_ase_snr_db(link, Signal(launch_dbm=P))}
    return out


if __name__ == "__main__":
    old = json.loads((RES / "validation.json").read_text()) if (RES / "validation.json").exists() else {}
    res = {"convergence_db": old.get("convergence_db") or convergence(), "snr": sim_snr(),
           "eps": coherence_eps(Link(), Signal())}
    (RES / "validation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["convergence_db"]))
