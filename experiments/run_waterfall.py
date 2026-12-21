"""Waterfall curves: post-FEC BER against received OSNR after 10,020 km.

The stored waveforms are noise-loaded at the receiver (extra in-band ASE) to sweep the received
OSNR, every equaliser is run on the loaded signal, bit LLRs are computed from its output, and a
25%-overhead quasi-cyclic LDPC code (fec/ldpc.py, min-sum, 50 iterations) decodes them. Decoding
uses the all-zero codeword on the symmetrised channel; bits are interleaved across codewords.
The trained models come from run_equalizers.py (same launch power) and are not retrained for
each OSNR: they see noise levels they were not trained on, as a deployed equaliser would."""
import sys, json, pathlib
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_equalizers import setup, linear_back_end, apply_ldbp, apply_nn, OUT, LS_TRAIN, KM
from abyss import dsp
from abyss.link import constellation, theory_ase_snr_db, osnr_db, Signal
from abyss.learned import LearnedDBP, CnnBiLstm
from fec.ldpc import QCLDPC

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


def run(scenario="sc-real", P=2.0, loads=(32, 26, 22, 19, 17, 15, 13, 12, 11), reps=3, only=None):
    eqj = json.loads((OUT / f"{scenario}_P{P:+.1f}.json").read_text())["methods"]
    code = QCLDPC()
    rng = np.random.default_rng(5)
    out = {"scenario": scenario, "launch_dbm": P, "km": KM, "code": {"n": code.n, "rate": code.rate, "Z": code.Z},
           "loads_db": list(loads), "methods": {}}
    base = {sd: setup(scenario, P, sd) for sd in (3, 4)}
    y0, idx0, s0, sig, link, real = base[4]
    snr_link = theory_ase_snr_db(link, Signal(launch_dbm=P))
    out["osnr_link_db"] = osnr_db(snr_link, sig.baud)
    out["osnr_db"] = [osnr_db(-10 * np.log10(10 ** (-snr_link / 10) + 10 ** (-l / 10)), sig.baud) for l in loads]
    fs = 2 * sig.baud
    ldbp = LearnedDBP(link, sig, 4); ldbp.load_state_dict(torch.load(OUT / f"{scenario}_P{P:+.1f}_ldbp.pt"))
    nn1 = CnnBiLstm(); nn1.load_state_dict(torch.load(OUT / f"{scenario}_P{P:+.1f}_nn.pt"))
    nn2 = CnnBiLstm(); nn2.load_state_dict(torch.load(OUT / f"{scenario}_P{P:+.1f}_ldbp_nn.pt"))
    xi = {k: v.get("xi", 1.0) for k, v in eqj.items()}
    methods = {
        "CDC": lambda y, s: linear_back_end(dsp.cdc(y, fs, link), s, sig, real),
        "DBP-167": lambda y, s: linear_back_end(dsp.dbp(y, fs, link, 1, xi["DBP-167"]), s, sig, real),
        "DBP-668": lambda y, s: linear_back_end(dsp.dbp(y, fs, link, 4, xi["DBP-668"]), s, sig, real),
        "CNN-BiLSTM": lambda y, s: dsp.normalise(apply_nn(nn1, linear_back_end(dsp.cdc(y, fs, link), s, sig, real)), s),
        "LDBP-42": lambda y, s: linear_back_end(apply_ldbp(ldbp, y), s, sig, real),
        "LDBP-42+NN": lambda y, s: dsp.normalise(apply_nn(nn2, linear_back_end(apply_ldbp(ldbp, y), s, sig, real)), s),
    }
    pts, bps = constellation(sig.mod)

    def point(f, load):
        L_all = []
        li = int(round(load * 100))
        for sd in (3, 4):
            yb, idx, s, *_ = base[sd]
            for r_ in range(reps):
                yl = dsp.rx_impairments(yb, fs, sig, np.random.default_rng(li * 31 + 10 * sd + r_), extra_noise_snr_db=load)
                r = f(yl, s)[:, LS_TRAIN:]
                ii = idx[:, LS_TRAIN:]
                nv = np.mean(np.abs(r - pts[ii]) ** 2)
                Lb = dsp.llrs(r, sig.mod, nv).reshape(-1)
                b = dsp.bits_of(ii, bps).reshape(-1).astype(np.int64)
                L_all.append(Lb * (1 - 2 * b))
        L = np.concatenate(L_all)
        L = L[np.random.default_rng(li).permutation(len(L))]
        ncw = len(L) // code.n
        L = L[: ncw * code.n].reshape(ncw, code.n)
        err, its = code.decode(L)
        osnr = osnr_db(-10 * np.log10(10 ** (-snr_link / 10) + 10 ** (-load / 10)), sig.baud)
        return {"load_db": load, "osnr_db": float(osnr), "pre_ber": float(np.mean(L < 0)), "post_ber": float(err.sum() / L.size),
                "bits": int(L.size), "failed_cw": int(np.sum(err > 0)), "codewords": ncw, "mean_iter": float(its.mean())}

    for name, f in methods.items():
        if only and name not in only:
            continue
        # coarse sweep from the clean end; stop after two points where every codeword fails
        rows, dead = {}, 0
        for l in sorted(loads, reverse=True):
            rows[l] = point(f, l)
            dead = dead + 1 if rows[l]["failed_cw"] == rows[l]["codewords"] else 0
            if dead == 2:
                break
        # then zoom twice into the cliff: between the noisiest error-free load and the next noisier one
        for n_in in (4, 3):
            ls_ = sorted(rows)
            for lo, hi in zip(ls_, ls_[1:]):
                if rows[lo]["post_ber"] > 0 and rows[hi]["post_ber"] == 0:
                    for l in np.linspace(lo, hi, n_in + 2)[1:-1]:
                        l = round(float(l), 3)
                        if l not in rows:
                            rows[l] = point(f, l)
                    break
        out["methods"][name] = [rows[l] for l in sorted(rows, reverse=True)]
        for r in out["methods"][name]:
            print(name, f"OSNR {r['osnr_db']:.2f} pre {r['pre_ber']:.2e} post {r['post_ber']:.2e} fail {r['failed_cw']}/{r['codewords']}", flush=True)
        (RES / f"waterfall_{scenario}_P{P:+.1f}.json").write_text(json.dumps(out, indent=1))      # after every receiver


def awgn_reference(snrs=np.round(np.concatenate([np.arange(9.6, 10.6, 0.2), np.arange(10.6, 11.31, 0.05)]), 3), ncw=200):
    """The same code on an ideal AWGN channel with 16QAM, as the reference waterfall."""
    code = QCLDPC()
    pts, bps = constellation("16QAM")
    rng = np.random.default_rng(1)
    rows = []
    for snr in snrs:
        nsym = ncw * code.n // bps
        idx = rng.integers(0, 16, nsym)
        nv = 10 ** (-snr / 10)
        r = pts[idx] + np.sqrt(nv / 2) * (rng.standard_normal(nsym) + 1j * rng.standard_normal(nsym))
        L = dsp.llrs(r, "16QAM", nv).reshape(-1) * (1 - 2 * dsp.bits_of(idx, bps).reshape(-1).astype(np.int64))
        L = L.reshape(ncw, code.n)
        err, its = code.decode(L)
        rows.append({"snr_db": float(snr), "pre_ber": float(np.mean(L < 0)), "post_ber": float(err.sum() / L.size),
                     "failed_cw": int(np.sum(err > 0)), "codewords": ncw})
        print("AWGN", round(float(snr), 2), rows[-1])
    (RES / "waterfall_awgn.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "awgn":
        awgn_reference()
    else:
        run(sys.argv[1], float(sys.argv[2]), only=sys.argv[3].split(",") if len(sys.argv) > 3 else None)
