"""Q-factor against computational complexity at 10,020 km (realistic, single channel): DBP and
learned DBP at matched numbers of steps (21, 42, 84, 167), plus DBP with several steps per span.
Writes results/complexity_<scenario>_P<p>.json."""
import sys, json, pathlib, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_equalizers as R
from abyss import dsp

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


def main(scenario="sc-real", P=2.0):
    fn = RES / f"complexity_{scenario}_P{P:+.1f}.json"
    out = json.loads(fn.read_text()) if fn.exists() else {"DBP": {}, "LDBP": {}}
    sets = {sd: R.setup(scenario, P, sd) for sd in (1, 2, 3, 4)}
    y, idx, s, sig, link, real = sets[4]
    fs = 2 * sig.baud
    for sps_ in (8, 4, 2):
        steps = int(np.ceil(link.n_spans / sps_))
        if str(steps) in out["DBP"]:
            continue
        best = max((R.metrics(R.linear_back_end(dsp.dbp(sets[3][0], fs, link, 1, xi, spans_per_step=sps_), sets[3][2], sig, real), sets[3][1], sig)["snr_db"], xi)
                   for xi in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7))
        q = R.metrics(R.linear_back_end(dsp.dbp(y, fs, link, 1, best[1], spans_per_step=sps_), s, sig, real), idx, sig)
        out["DBP"][str(steps)] = {**q, "xi": best[1], "rm_per_sym": R.dbp_rm(sig, steps)}
        fn.write_text(json.dumps(out, indent=1)); print("DBP", steps, round(q["snr_db"], 2), flush=True)
    for sps_ in (8, 4, 2, 1):
        m0 = R.LearnedDBP(link, sig, sps_)
        steps = m0.n_steps
        if str(steps) in out["LDBP"]:
            continue
        t0 = time.time()
        m, hist = R.train_ldbp([(sets[sd][0], sets[sd][2]) for sd in (1, 2)], sig, link, real, sps_, iters=500)
        train_s = time.time() - t0
        q = R.metrics(R.linear_back_end(R.apply_ldbp(m, y), s, sig, real), idx, sig)
        out["LDBP"][str(steps)] = {**q, "rm_per_sym": m.real_mults_per_symbol(), "hist": hist[::5], "train_seconds": train_s}
        fn.write_text(json.dumps(out, indent=1)); print("LDBP", steps, round(q["snr_db"], 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sc-real", float(sys.argv[2]) if len(sys.argv) > 2 else 2.0)
