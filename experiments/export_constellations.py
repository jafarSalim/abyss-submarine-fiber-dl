"""Equalised test-seed symbols of every method at one launch power, for the constellation figure
and the hero animation. Writes results/constellations_<scenario>_P<p>.npz."""
import sys, json, pathlib
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_equalizers as R
from abyss import dsp
from abyss.learned import LearnedDBP, CnnBiLstm

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


def main(scenario="sc-real", P=2.0):
    eq = json.loads((R.OUT / f"{scenario}_P{P:+.1f}.json").read_text())["methods"]
    y, idx, s, sig, link, real = R.setup(scenario, P, 4)
    fs = 2 * sig.baud
    ld = LearnedDBP(link, sig, 4); ld.load_state_dict(torch.load(R.OUT / f"{scenario}_P{P:+.1f}_ldbp.pt"))
    n1 = CnnBiLstm(); n1.load_state_dict(torch.load(R.OUT / f"{scenario}_P{P:+.1f}_nn.pt"))
    n2 = CnnBiLstm(); n2.load_state_dict(torch.load(R.OUT / f"{scenario}_P{P:+.1f}_ldbp_nn.pt"))
    lin = R.linear_back_end(dsp.cdc(y, fs, link), s, sig, real)
    lz = R.linear_back_end(R.apply_ldbp(ld, y), s, sig, real)
    out = {"CDC": lin, "DBP-167": R.linear_back_end(dsp.dbp(y, fs, link, 1, eq["DBP-167"]["xi"]), s, sig, real),
           "CNN-BiLSTM": dsp.normalise(R.apply_nn(n1, lin), s), "LDBP-42": lz,
           "LDBP-42+NN": dsp.normalise(R.apply_nn(n2, lz), s)}
    out = {k: v[:, R.LS_TRAIN:].astype(np.complex64) for k, v in out.items()}
    np.savez_compressed(RES / f"constellations_{scenario}_P{P:+.1f}.npz", **out)
    print({k: round(dsp.snr_db(v, s[:, R.LS_TRAIN:]), 2) for k, v in out.items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sc-real", float(sys.argv[2]) if len(sys.argv) > 2 else 2.0)
