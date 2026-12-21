"""Re-runs only the learned-DBP rows (LDBP-42 and LDBP-42+NN) of results/eq/<scenario>_P<p>.json,
leaving every other receiver's numbers untouched. Used after the fix that gives the last layer
the remainder spans (167 = 41 x 4 + 3), so the untrained model is exactly 42-step DBP."""
import sys, json, time
import numpy as np, torch
import run_equalizers as R


def retrain(scenario, P):
    fn = R.OUT / f"{scenario}_P{P:+.1f}.json"
    res = json.loads(fn.read_text())
    if res.get("ldbp_version") == 2:
        return
    t0 = time.time()
    seeds = (1, 2, 3, 4) if scenario.startswith("sc") else (1, 2, 3)
    tr, va, te = seeds[:-2], seeds[-2], seeds[-1]
    sets = {sd: R.setup(scenario, P, sd) for sd in seeds}
    y, idx, s, sig, link, real = sets[te]
    m, hist = R.train_ldbp([(sets[sd][0], sets[sd][2]) for sd in tr], sig, link, real, 4, iters=500)
    res["methods"]["LDBP-42"] = {**R.metrics(R.linear_back_end(R.apply_ldbp(m, y), s, sig, real), idx, sig),
                                 "rm_per_sym": m.real_mults_per_symbol(), "steps": m.n_steps, "spans_per_step": 4,
                                 "loss_first": hist[0], "loss_last": float(np.mean(hist[-50:]))}
    lz = {sd: R.linear_back_end(R.apply_ldbp(m, sets[sd][0]), sets[sd][2], sig, real) for sd in seeds}
    nn2 = R.train_nn([(lz[sd], sets[sd][2]) for sd in tr], (lz[va], sets[va][2]))
    res["methods"]["LDBP-42+NN"] = {**R.metrics(R.dsp.normalise(R.apply_nn(nn2, lz[te]), s), idx, sig),
                                    "rm_per_sym": m.real_mults_per_symbol() + nn2.real_mults_per_symbol()}
    torch.save(m.state_dict(), R.OUT / f"{scenario}_P{P:+.1f}_ldbp.pt")
    torch.save(nn2.state_dict(), R.OUT / f"{scenario}_P{P:+.1f}_ldbp_nn.pt")
    np.savez(R.OUT / f"{scenario}_P{P:+.1f}_ldbp_hist.npz", hist=np.array(hist))
    res["ldbp_version"] = 2
    fn.write_text(json.dumps(res, indent=1))
    print(scenario, P, {k: round(res["methods"][k]["snr_db"], 2) for k in ("CDC", "DBP-42", "DBP-167", "LDBP-42", "LDBP-42+NN")},
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for p in sys.argv[2:]:
        retrain(sys.argv[1], float(p))
