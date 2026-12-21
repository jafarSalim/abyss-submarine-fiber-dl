"""Markdown tables for the README, straight from results/. Prints them; nothing is typed by hand."""
import json, glob, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ORDER = ["CDC", "PB-NLC", "CNN-BiLSTM", "DBP-42", "DBP-167", "DBP-334", "DBP-668", "DBP-1336", "LDBP-42", "LDBP-42+NN"]
NAME = {"CDC": "CDC (linear)", "PB-NLC": "Perturbation NLC", "CNN-BiLSTM": "CNN-BiLSTM", "DBP-42": "DBP, 42 steps",
        "DBP-167": "DBP, 167 steps", "DBP-334": "DBP, 334 steps", "DBP-668": "DBP, 668 steps", "DBP-1336": "DBP, 1,336 steps",
        "LDBP-42": "**Learned DBP, 42 steps**", "LDBP-42+NN": "**Learned DBP + CNN-BiLSTM**"}


from scipy.special import erfcinv
# bits per test evaluation: (n_sym - 4096 LS-training symbols) x 2 polarisations x 4 bits
QMAX = {sc: float(20 * np.log10(np.sqrt(2) * erfcinv(2 / ((n - 4096) * 8)))) for sc, n in (("sc-ideal", 2 ** 15), ("sc-real", 2 ** 15), ("wdm-real", 2 ** 14))}


def eq(sc):
    out = {}
    for f in glob.glob(str(RES / "eq" / f"{sc}_P*.json")):
        d = json.loads(pathlib.Path(f).read_text())
        out[d["launch_dbm"]] = d["methods"]
    return dict(sorted(out.items()))


def peak_table(sc):
    rows = eq(sc)
    if not rows:
        return ""
    cdc = max(rows[p]["CDC"]["snr_db"] for p in rows)
    s = "| Receiver | Best SNR (dB) | at (dBm) | Gain over CDC (dB) | Q at that power (dB) | BER | GMI (bit/sym/pol) | Real mult. per symbol |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for m in ORDER:
        if m not in next(iter(rows.values())):
            continue
        p = max(rows, key=lambda p: rows[p][m]["snr_db"])
        r = rows[p][m]
        qs = f"{r['q_db']:.2f}" if r["ber"] > 0 else f"> {QMAX[sc]:.1f}"
        bs = f"{r['ber']:.2e}" if r["ber"] > 0 else "0 errors"
        s += f"| {NAME[m]} | {r['snr_db']:.2f} | {p:+.0f} | {r['snr_db'] - cdc:+.2f} | {qs} | {bs} | {r['gmi']:.3f} | {r.get('rm_per_sym', float('nan')):,.0f} |\n"
    return s


def power_table(sc, metric="snr_db"):
    rows = eq(sc)
    if not rows:
        return ""
    ms = [m for m in ORDER if m in next(iter(rows.values()))]
    s = "| dBm | " + " | ".join(NAME[m].replace("**", "") for m in ms) + " |\n|---:|" + "---:|" * len(ms) + "\n"
    for p, r in rows.items():
        s += f"| {p:+.0f} | " + " | ".join(f"{r[m][metric]:.2f}" for m in ms) + " |\n"
    return s


def waterfall_table(fn):
    p = RES / fn
    if not p.exists():
        return ""
    d = json.loads(p.read_text())
    s = "| Receiver | Lowest OSNR with no post-FEC error (dB) | Highest OSNR with errors (dB) | Pre-FEC BER there | Codewords per point |\n|---|---:|---:|---:|---:|\n"
    for m, rows in d["methods"].items():
        bad = [r for r in rows if r["post_ber"] > 0]
        hi = max((r["osnr_db"] for r in bad), default=None)                  # noisiest... cleanest point with errors
        ok = [r for r in rows if r["post_ber"] == 0 and (hi is None or r["osnr_db"] > hi)]
        lo = min((r["osnr_db"] for r in ok), default=None)                   # error-free from here up
        pre = next((r["pre_ber"] for r in ok if r["osnr_db"] == lo), None)
        s += f"| {NAME.get(m, m)} | {f'{lo:.2f}' if lo else 'never (error floor)'} | {f'{hi:.2f}' if hi else '-'} | {f'{pre:.2e}' if pre else '-'} | {rows[0]['codewords']} |\n"
    return s


if __name__ == "__main__":
    for sc in ("sc-ideal", "sc-real", "wdm-real"):
        print(f"\n### {sc} peak\n" + peak_table(sc))
        print(f"\n### {sc} by power\n" + power_table(sc))
    for fn in sorted(glob.glob(str(RES / "waterfall_sc-*.json"))):
        print(f"\n### {pathlib.Path(fn).name}\n" + waterfall_table(pathlib.Path(fn).name))
