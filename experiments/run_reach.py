"""Reach: Q-factor against distance (2,000 to 12,000 km) in the realistic single-channel scenario,
each method at its best launch power (chosen on the validation seed, reported on the test seed).
CDC and DBP sweep every launch power; LDBP is retrained at every distance at the two launch powers
that are best for DBP. Writes results/reach.json."""
import sys, json, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_equalizers as R
from abyss import dsp, dataset
from abyss.link import Link, Fibre

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


def main(scenario="sc-real"):
    out = {}
    fn = RES / f"reach_{scenario}.json"
    if fn.exists():
        out = json.loads(fn.read_text())
    powers = sorted({p for p, s in dataset.available(scenario)})
    for km in (2000, 4000, 6000, 8000, 10020, 12000):
        if str(km) in out:
            continue
        R.KM = km
        row = {"CDC": {}, "DBP-1/span": {}, "LDBP": {}}
        for P in powers:
            sets = {sd: R.setup(scenario, P, sd) for sd in (1, 2, 3, 4)}
            y, idx, s, sig, link, real = sets[4]
            fs = 2 * sig.baud
            row["CDC"][P] = R.metrics(R.linear_back_end(dsp.cdc(y, fs, link), s, sig, real), idx, sig)["snr_db"]
            best = max((R.metrics(R.linear_back_end(dsp.dbp(sets[3][0], fs, link, 1, xi), sets[3][2], sig, real), sets[3][1], sig)["snr_db"], xi)
                       for xi in (0.6, 0.7, 0.8, 0.9, 1.0))
            row["DBP-1/span"][P] = R.metrics(R.linear_back_end(dsp.dbp(y, fs, link, 1, best[1]), s, sig, real), idx, sig)["snr_db"]
        top = sorted(powers, key=lambda p: -row["DBP-1/span"][p])[:1]     # learned DBP at DBP's best power
        for P in top:
            sets = {sd: R.setup(scenario, P, sd) for sd in (1, 2, 3, 4)}
            y, idx, s, sig, link, real = sets[4]
            m, _ = R.train_ldbp([(sets[sd][0], sets[sd][2]) for sd in (1, 2)], sig, link, real, 4, iters=400)
            row["LDBP"][P] = R.metrics(R.linear_back_end(R.apply_ldbp(m, y), s, sig, real), idx, sig)["snr_db"]
        out[str(km)] = row
        fn.write_text(json.dumps(out, indent=1))
        print(km, {k: round(max(v.values()), 2) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["sc-real"]))
