"""Generate the Abyss dataset. Resumable: existing files are skipped.

  python3 data/generate.py sc-ideal      single channel, ideal transceiver, no PMD
  python3 data/generate.py sc-real       single channel, PMD + Tx noise + laser phase noise
  python3 data/generate.py wdm-real      5 x 32 GBd WDM at 37.5 GHz, realistic, centre channel kept
"""
import sys, time, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from abyss.link import Signal, Link, Impairments, transmit, propagate, receiver_frontend, describe
from abyss import dataset

SCENARIOS = {
    "sc-ideal": dict(sig=dict(n_sym=2 ** 15), link=dict(n_spans=200), imp=Impairments.ideal,
                     powers=np.arange(-4, 7, 1.0), seeds=(1, 2, 3, 4), km=(2000, 4000, 6000, 8000, 10020, 12000)),
    "sc-real": dict(sig=dict(n_sym=2 ** 15), link=dict(n_spans=200), imp=Impairments.realistic,
                    powers=np.arange(-4, 7, 1.0), seeds=(1, 2, 3, 4), km=(2000, 4000, 6000, 8000, 10020, 12000)),
    "wdm-real": dict(sig=dict(n_sym=2 ** 14, n_ch=5, spacing=37.5e9), link=dict(n_spans=167, steps_per_span=32),
                     imp=Impairments.realistic, powers=np.arange(-4, 5, 1.0), seeds=(1, 2, 3), km=(10020,)),
}


def run(name):
    cfg = SCENARIOS[name]
    for seed in cfg["seeds"]:
        for P in cfg["powers"]:
            fn = dataset.path(name, P, seed)
            if fn.exists():
                continue
            t = time.time()
            sig = Signal(launch_dbm=float(P), **cfg["sig"])
            link = Link(**cfg["link"])
            imp = cfg["imp"]()
            rng = np.random.default_rng(1000 * seed + int(round(10 * P)) + 7 * len(name))
            x, fs, S, I = transmit(sig, imp, rng)
            _, snaps = propagate(x, fs, link, imp, rng, snapshots_km=cfg["km"])
            rx = {km: receiver_frontend(X, fs, sig) for km, X in snaps.items()}
            centre = (sig.n_ch - 1) // 2
            meta = {**describe(link, sig, imp), "seed": seed, "scenario": name, "fs_rx": 2 * sig.baud}
            dataset.save(fn, rx, I[centre], meta)
            print(f"{name} P={P:+.1f} seed={seed} {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
