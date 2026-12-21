"""Every chart in the README, from the JSON files in results/. Two versions of each (light and
dark) so GitHub shows the one that matches the reader's theme. Curves are drawn through the
measured points with monotone cubic interpolation (or a periodic/log-domain spline where noted);
the markers are the measurements."""
import json, pathlib, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.interpolate import PchipInterpolator
from scipy.special import erfcinv

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

THEMES = {
    "dark": {"bg": "#071521", "ink": "#e8f1f5", "soft": "#8fa6b4", "axis": "#1d3444", "grid": "#0f2533",
             "s": ["#00a888", "#e76624", "#338ced", "#d28e05", "#e24d8b", "#9887ef"]},
    "light": {"bg": "#f7fbfc", "ink": "#10222e", "soft": "#5d7380", "axis": "#c9d8df", "grid": "#e6eff3",
              "s": ["#00b894", "#f47230", "#257de0", "#f2a600", "#ee7fac", "#6a4ce2"]},
}
# fixed colour per method (slot order validated for colour-vision deficiency)
SLOT = {"LDBP-42": 0, "CDC": 1, "LDBP-42+NN": 2, "DBP-167": 3, "DBP-668": 3, "DBP-42": 3, "CNN-BiLSTM": 4, "PB-NLC": 5}
DASH = {"DBP-668": (0, (5, 2.5)), "DBP-42": (0, (1.5, 2)), "LDBP-42+NN": (0, (6, 2, 1.5, 2))}
LABEL = {"CDC": "CDC (linear receiver)", "DBP-42": "DBP, 42 steps", "DBP-167": "DBP, 167 steps (1/span)",
         "DBP-668": "DBP, 668 steps (4/span)", "PB-NLC": "Perturbation NLC (LS)", "CNN-BiLSTM": "CNN-BiLSTM",
         "LDBP-42": "Learned DBP, 42 steps", "LDBP-42+NN": "Learned DBP + CNN-BiLSTM"}


def fig(T, w=8.8, h=4.8):
    f, ax = plt.subplots(figsize=(w, h), dpi=150)
    f.patch.set_facecolor(T["bg"])
    return f, ax


def style(ax, T, xl, yl, grid=True):
    ax.set_facecolor(T["bg"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(T["axis"])
    ax.tick_params(colors=T["soft"], labelsize=9.5, length=0, pad=6)
    ax.set_xlabel(xl, color=T["soft"], fontsize=10.5, labelpad=8)
    ax.set_ylabel(yl, color=T["soft"], fontsize=10.5, labelpad=8)
    if grid:
        ax.grid(True, color=T["grid"], lw=0.8)
        ax.set_axisbelow(True)


def title(f, T, t, sub, y=0.975):
    f.text(0.012, y, t, color=T["ink"], fontsize=13.5, weight="bold", va="top")
    f.text(0.012, y - 0.06, sub, color=T["soft"], fontsize=10, va="top")


def legend(ax, T, loc="best", ncol=1, fs=9):
    lg = ax.legend(frameon=False, fontsize=fs, loc=loc, ncol=ncol, handlelength=2.6)
    for t in lg.get_texts():
        t.set_color(T["ink"])
    return lg


def save(f, name, theme):
    f.savefig(FIG / f"{name}-{theme}.png", facecolor=f.get_facecolor(), bbox_inches="tight", pad_inches=0.25)
    plt.close(f)


def curve(ax, x, y, color, label=None, ls="-", lw=2.3, marker="o", log=False, n=300, T=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    xs = np.linspace(x.min(), x.max(), n)
    if log:
        ys = 10 ** PchipInterpolator(x, np.log10(y))(xs)
    else:
        ys = PchipInterpolator(x, y)(xs)
    ax.plot(xs, ys, color=color, ls=ls, lw=lw, label=label, solid_capstyle="round")
    if marker:
        ax.scatter(x, y, s=30, color=color, edgecolor=T["bg"] if T else "white", linewidth=1.6, zorder=4)


def load_eq(scenario):
    rows = {}
    for f in glob.glob(str(RES / "eq" / f"{scenario}_P*.json")):
        d = json.loads(pathlib.Path(f).read_text())
        rows[d["launch_dbm"]] = d["methods"]
    return dict(sorted(rows.items()))


def q_of_ber(b):
    return 20 * np.log10(np.sqrt(2) * erfcinv(2 * b))


# ------------------------------------------------------------------ Q vs launch power
def f_q_power(theme, scenario, methods, name, ttl, sub, yl=None):
    T = THEMES[theme]
    rows = load_eq(scenario)
    if len(rows) < 3:
        return
    f, ax = fig(T)
    P = np.array(list(rows))
    for m in methods:
        if m not in next(iter(rows.values())):
            continue
        q = [rows[p][m]["snr_db"] for p in P]
        curve(ax, P, q, T["s"][SLOT[m]], LABEL[m], DASH.get(m, "-"), T=T)
    style(ax, T, "launch power per channel (dBm)", "effective SNR after equalisation (dB)")
    if yl:
        ax.set_ylim(*yl)
    legend(ax, T, "lower center", 2)
    title(f, T, ttl, sub)
    f.subplots_adjust(top=0.83)
    save(f, name, theme)


# ------------------------------------------------------------------ waterfall
def pav_knots(x, y):
    """Pool-adjacent-violators: the closest non-increasing fit to y(x); returns one knot per pooled
    block (mean x, fitted y), so a monotone spline through the knots is smooth and never rises."""
    blocks = [[float(v), 1.0, 1, float(xx)] for xx, v in zip(x, y)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            tw = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / tw, tw, a[2] + b[2], (a[3] * a[1] + b[3] * b[1]) / tw]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return [b[3] for b in blocks], [b[0] for b in blocks]


def f_waterfall(theme, fn, name, sub=None):
    T = THEMES[theme]
    p = RES / fn
    if not p.exists():
        return
    d = json.loads(p.read_text())
    f, ax = fig(T, 8.8, 5.2)
    floor = 3e-8
    for m, rows in d["methods"].items():
        rows = sorted(rows, key=lambda r: r["osnr_db"])
        x = np.array([r["osnr_db"] for r in rows])
        y = np.array([r["post_ber"] for r in rows])
        c = T["s"][SLOT[m]]
        nz = y > 0
        if nz.sum() >= 1:
            # steep fall: draw in log-BER, then continue to the floor at the first error-free point.
            # The line is the closest non-increasing fit to the measured points (they can jump
            # around near the cliff); the dots are the measurements themselves.
            kx, ky = pav_knots(x[nz], np.log10(y[nz]))
            xs, ys = list(kx), list(10 ** np.array(ky))
            first0 = x[~nz][x[~nz] > x[nz].max()]
            if len(first0):
                xs.append(first0[0]); ys.append(floor)
            if len(xs) >= 2:
                curve(ax, xs, ys, c, LABEL[m], DASH.get(m, "-"), log=True, marker=None, T=T)
            else:
                ax.plot([], [], color=c, label=LABEL[m] + " (never decodes)")
            ax.scatter(x[nz], y[nz], s=26, color=c, edgecolor=T["bg"], linewidth=1.4, zorder=4)
            if len(first0):
                ax.scatter([first0[0]], [floor], marker="v", s=46, color=c, edgecolor=T["bg"], linewidth=1.2, zorder=5)
        else:
            ax.plot([], [], color=c, label=LABEL[m])
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.6, 0.2)
    style(ax, T, "received OSNR (dB / 0.1 nm)", "BER after LDPC decoding")
    legend(ax, T, "lower left", 1, 8.8)
    bits = max(r["bits"] for rows in d["methods"].values() for r in rows)
    title(f, T, "The waterfall: where each receiver starts decoding error-free",
          sub or f"10,020 km, +{d['launch_dbm']:.0f} dBm, 25% OH LDPC (n = {d['code']['n']:,}). Triangles: first point with no bit error in {bits / 1e6:.1f} M bits.", 0.975)
    f.subplots_adjust(top=0.84)
    save(f, name, theme)


def f_prefec(theme, fn, name):
    T = THEMES[theme]
    p = RES / fn
    if not p.exists():
        return
    d = json.loads(p.read_text())
    f, ax = fig(T)
    for m, rows in d["methods"].items():
        rows = sorted(rows, key=lambda r: r["osnr_db"])
        curve(ax, [r["osnr_db"] for r in rows], [r["pre_ber"] for r in rows], T["s"][SLOT[m]], LABEL[m], DASH.get(m, "-"), log=True, T=T)
    thr = fec_threshold()
    if thr:
        xl = ax.get_xlim()
        ax.fill_between(np.linspace(*xl, 50), thr, 0.5, color=T["s"][1], alpha=0.07, lw=0)
        ax.text(xl[1], thr * 1.08, f"above {thr:.1e}: the code cannot correct", color=T["soft"], fontsize=8.5, ha="right", va="bottom")
        ax.set_xlim(*xl)
    ax.set_yscale("log")
    style(ax, T, "received OSNR (dB / 0.1 nm)", "BER before decoding")
    legend(ax, T, "lower left", 1, 8.8)
    title(f, T, "Before the decoder: what nonlinearity leaves behind",
          "CDC and the CNN-BiLSTM stay above the code's threshold even at the link's own OSNR; the shaded band cannot be corrected.")
    f.subplots_adjust(top=0.83)
    save(f, name, theme)


def fec_threshold():
    p = RES / "waterfall_awgn.json"
    if not p.exists():
        return None
    rows = json.loads(p.read_text())
    ok = [r["pre_ber"] for r in rows if r["post_ber"] == 0]
    return max(ok) if ok else None


def f_awgn(theme):
    T = THEMES[theme]
    p = RES / "waterfall_awgn.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text())
    f, ax = fig(T)
    x = np.array([r["snr_db"] for r in rows]); pre = np.array([r["pre_ber"] for r in rows]); post = np.array([r["post_ber"] for r in rows])
    curve(ax, x, pre, T["s"][1], "before decoding", T=T, log=True)
    nz = post > 0
    xs, ys = list(x[nz]), list(post[nz])
    z0 = x[~nz][x[~nz] > xs[-1]][0]
    xs.append(z0); ys.append(3e-8)
    curve(ax, xs, ys, T["s"][0], "after LDPC decoding", log=True, marker=None, T=T)
    ax.scatter(x[nz], post[nz], s=28, color=T["s"][0], edgecolor=T["bg"], lw=1.4, zorder=4)
    ax.scatter([z0], [3e-8], marker="v", s=50, color=T["s"][0], zorder=5)
    ax.set_yscale("log"); ax.set_ylim(2e-8, 0.2)
    style(ax, T, "SNR (dB), 16QAM on an AWGN channel", "bit error rate")
    legend(ax, T, "lower left")
    n = rows[0]["codewords"] * 24000
    title(f, T, "The code on its own: a 0.4 dB cliff",
          f"QC-LDPC (3,15), n = 24,000, rate 0.8, min-sum, 50 iterations; {n / 1e6:.1f} M bits per point.")
    f.subplots_adjust(top=0.83)
    save(f, "awgn-waterfall", theme)


# ------------------------------------------------------------------ validation
def f_gn(theme):
    T = THEMES[theme]
    p = RES / "validation.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["snr"]
    f, ax = fig(T, 8.8, 5.0)
    for i, km in enumerate(("2000", "6000", "10020")):
        rows = d[km]
        P = np.array(sorted(float(k) for k in rows))
        sim = np.array([rows[f"{x:+.1f}"]["sim"] for x in P])
        g0 = np.array([rows[f"{x:+.1f}"]["gn"] for x in P])
        g1 = np.array([rows[f"{x:+.1f}"]["gn_coherent"] for x in P])
        c = T["s"][[0, 2, 4][i]]
        xs = np.linspace(P.min(), P.max(), 200)
        ax.fill_between(xs, PchipInterpolator(P, g1)(xs), PchipInterpolator(P, g0)(xs), color=c, alpha=0.13, lw=0)
        curve(ax, P, sim, c, f"{int(km):,} km: split-step simulation", T=T)
    ax.plot([], [], color=T["soft"], alpha=0.35, lw=8, label="GN model, incoherent to coherent accumulation")
    style(ax, T, "launch power per channel (dBm)", "SNR after CDC (dB)")
    legend(ax, T, "lower left", 1, 8.8)
    title(f, T, "The simulator agrees with closed-form theory",
          "Simulated SNR (dots) sits inside the GN-model band at every distance; at low power it meets the ASE limit.")
    f.subplots_adjust(top=0.84)
    save(f, "gn-validation", theme)


def f_convergence(theme):
    T = THEMES[theme]
    p = RES / "validation.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["convergence_db"]
    K = np.array(sorted(int(k) for k in d)); e = np.array([d[str(k)] for k in K])
    f, ax = fig(T, 8.8, 4.4)
    xs = np.linspace(np.log2(K.min()), np.log2(K.max()), 200)
    ax.plot(2 ** xs, PchipInterpolator(np.log2(K), e)(xs), color=T["s"][0], lw=2.4)
    ax.scatter(K, e, s=34, color=T["s"][0], edgecolor=T["bg"], lw=1.5, zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(K); ax.set_xticklabels([str(k) for k in K])
    for k, v in zip(K, e):
        ax.annotate(f"{v:.0f} dB", (k, v), xytext=(0, 9), textcoords="offset points", ha="center", color=T["ink"], fontsize=9)
    style(ax, T, "split-step steps per 60 km span", "field error vs 96 steps/span (dB)")
    title(f, T, "How many steps the simulation needs",
          "+6 dBm, 10,020 km, no noise. 24 steps/span (used for the dataset) is 43 dB below the signal; beyond that, float32 rounding.")
    f.subplots_adjust(top=0.82)
    save(f, "ssfm-convergence", theme)


# ------------------------------------------------------------------ complexity
def f_pareto(theme, scenario="sc-real", P=2.0):
    T = THEMES[theme]
    pe = RES / "eq" / f"{scenario}_P{P:+.1f}.json"
    pc = RES / f"complexity_{scenario}_P{P:+.1f}.json"
    if not pe.exists():
        return
    e = json.loads(pe.read_text())["methods"]
    c = json.loads(pc.read_text()) if pc.exists() else {"DBP": {}, "LDBP": {}}
    f, ax = fig(T, 8.8, 5.0)
    dbp = {int(k): (v["rm_per_sym"], v["snr_db"]) for k, v in c["DBP"].items()}
    dbp.update({int(k[4:]): (v["rm_per_sym"], v["snr_db"]) for k, v in e.items() if k.startswith("DBP-")})   # main run wins
    ld = {42: (e["LDBP-42"]["rm_per_sym"], e["LDBP-42"]["snr_db"])}
    ld.update({int(k): (v["rm_per_sym"], v["snr_db"]) for k, v in c["LDBP"].items()})
    for fam, d, slot, lab in ((dbp, dbp, 3, "DBP (steps: "), (ld, ld, 0, "Learned DBP (steps: ")):
        k = sorted(d)
        x = np.log10([d[i][0] for i in k]); y = [d[i][1] for i in k]
        xs = np.linspace(min(x), max(x), 300)
        if len(k) > 1:
            ax.plot(10 ** xs, PchipInterpolator(x, y)(xs), color=T["s"][slot], lw=2.4, label=lab + ", ".join(f"{i:,}" for i in k) + ")")
        ax.scatter(10 ** x, y, s=34, color=T["s"][slot], edgecolor=T["bg"], lw=1.5, zorder=4)
    for m in ("CDC", "PB-NLC", "CNN-BiLSTM", "LDBP-42+NN"):
        ax.scatter([e[m]["rm_per_sym"]], [e[m]["snr_db"]], s=70 if m != "LDBP-42+NN" else 190, marker="D" if m != "LDBP-42+NN" else "*",
                   color=T["s"][SLOT[m]], edgecolor=T["bg"], lw=1.4, zorder=5, label=LABEL[m])
    ax.set_xscale("log")
    style(ax, T, "real multiplications per received symbol (log)", "effective SNR (dB)")
    legend(ax, T, "upper left", 1, 8.6)
    title(f, T, "What each dB costs", f"10,020 km, realistic transceiver, {P:+.0f} dBm. Higher and further left is better.")
    f.subplots_adjust(top=0.84)
    save(f, "complexity-pareto", theme)


# ------------------------------------------------------------------ reach
def f_reach(theme, scenario="sc-real"):
    T = THEMES[theme]
    p = RES / f"reach_{scenario}.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    km = np.array(sorted(int(k) for k in d))
    f, ax = fig(T, 8.8, 5.0)
    thr = snr_threshold()
    if thr:
        ax.axhspan(0, thr, color=T["s"][1], alpha=0.07, lw=0)
    for m, slot, lab in (("CDC", 1, "CDC"), ("DBP-1/span", 3, "DBP, 1 step per span"), ("LDBP", 0, "Learned DBP, 1 step per 4 spans")):
        y = [max(d[str(k)][m].values()) for k in km]
        curve(ax, km, y, T["s"][slot], lab, T=T)
    lo = min(max(d[str(k)]["CDC"].values()) for k in km)
    ax.set_ylim(max(lo - 1.5, 0.5) if not thr else min(lo - 1.0, thr - 1.5), None)
    if thr:
        ax.text(km.max(), thr - 0.25, f"below {thr:.1f} dB the LDPC code fails", color=T["soft"], fontsize=8.5, ha="right", va="top")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    style(ax, T, "cable length (km)", "best effective SNR over launch power (dB)")
    legend(ax, T, "upper right", 1, 8.8)
    title(f, T, "Reach: how far each receiver keeps the link above the code's threshold",
          "Each point is the best launch power for that receiver at that distance; test seed.")
    f.subplots_adjust(top=0.84)
    save(f, "reach", theme)


def snr_threshold():
    p = RES / "waterfall_awgn.json"
    if not p.exists():
        return None
    rows = json.loads(p.read_text())
    ok = [r["snr_db"] for r in rows if r["post_ber"] == 0]
    return min(ok) if ok else None


# ------------------------------------------------------------------ what LDBP learned
def f_learned(theme, scenario="sc-ideal", powers=(-2.0, 0.0, 2.0, 4.0)):
    import torch
    T = THEMES[theme]
    got = []
    for P in powers:
        p = RES / "eq" / f"{scenario}_P{P:+.1f}_ldbp.pt"
        if p.exists():
            st = torch.load(p)
            got.append((P, np.exp(st["lg"].numpy()) * 0.5, np.exp(st["lbw"].numpy())))
    if not got:
        return
    f, (a1, a2) = plt.subplots(2, 1, figsize=(8.8, 6.4), dpi=150, sharex=True)
    f.patch.set_facecolor(T["bg"])
    for i, (P, xi, bw) in enumerate(got):
        c = T["s"][[2, 0, 3, 4][i]]
        k = np.arange(1, len(xi) + 1)
        sm = np.convolve(np.r_[xi[:1].repeat(2), xi, xi[-1:].repeat(2)], np.ones(5) / 5, mode="valid")
        curve(a1, k, sm, c, f"{P:+.0f} dBm", marker=None, T=T)
        curve(a2, k, bw, c, f"{P:+.0f} dBm", marker=None, log=True, T=T)
    a1.axhspan(0.3, 0.5, color=T["soft"], alpha=0.12, lw=0)
    a1.text(1, 0.31, "best ξ for plain 42-step DBP (0.3 to 0.5)", color=T["soft"], fontsize=8.5, va="bottom")
    a2.set_yscale("log")
    style(a1, T, "", "nonlinear scaling ξ\n(5-layer average)")
    style(a2, T, "layer: 1 undoes the spans next to the receiver, 42 the ones next to the transmitter (4 spans each)", "power-filter width (log)")
    lg = a1.legend(frameon=False, fontsize=8.6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    [t.set_color(T["ink"]) for t in lg.get_texts()]
    title(f, T, "What learned DBP learned", "Ideal transceiver, 10,020 km. Top: how hard each part of the cable is corrected. Bottom: how much each layer smooths the power first.", 0.985)
    f.subplots_adjust(top=0.84, hspace=0.12)
    save(f, "ldbp-learned", theme)


def f_training(theme, scenario="sc-real"):
    T = THEMES[theme]
    f, ax = fig(T, 8.8, 4.6)
    n = 0
    for i, P in enumerate((-2.0, 0.0, 2.0, 4.0)):
        p = RES / "eq" / f"{scenario}_P{P:+.1f}_ldbp_hist.npz"
        if not p.exists():
            continue
        h = np.load(p)["hist"]
        k = np.arange(1, len(h) + 1)
        sm = np.convolve(h, np.ones(9) / 9, mode="valid")
        ax.plot(k[4:-4], sm, color=T["s"][[2, 0, 3, 4][i]], lw=2.2, label=f"{P:+.0f} dBm")
        n += 1
    if not n:
        plt.close(f); return
    ax.set_yscale("log")
    style(ax, T, "Adam iteration", "training loss (MSE to sent symbols)")
    legend(ax, T, "upper right", 4)
    title(f, T, "Training learned DBP", "Realistic transceiver, 10,020 km; 500 iterations on two seeds, about 2 CPU minutes each. 9-point moving average.")
    f.subplots_adjust(top=0.82)
    save(f, "ldbp-training", theme)


# ------------------------------------------------------------------ gain across scenarios
def f_gain(theme, method="LDBP-42"):
    T = THEMES[theme]
    f, ax = fig(T, 8.8, 4.8)
    for sc, slot, lab in (("sc-ideal", 0, "single channel, ideal transceiver"), ("sc-real", 2, "single channel, realistic transceiver"),
                          ("wdm-real", 4, "5-channel WDM, realistic transceiver")):
        rows = load_eq(sc)
        if len(rows) < 3:
            continue
        P = np.array(list(rows))
        g = [rows[p][method]["snr_db"] - rows[p]["CDC"]["snr_db"] for p in P]
        curve(ax, P, g, T["s"][slot], lab, T=T)
    style(ax, T, "launch power per channel (dBm)", "SNR gain of learned DBP over CDC (dB)")
    legend(ax, T, "upper left", 1, 8.8)
    title(f, T, "Where the gain comes from, and where it goes",
          "Same receiver, three scenarios. The gain grows with power; near the optimum, transceiver noise and neighbouring channels eat into it.")
    f.subplots_adjust(top=0.83)
    save(f, "gain-scenarios", theme)


# ------------------------------------------------------------------ constellations
def f_constellations(theme, fn="constellations_sc-real_P+2.0.npz"):
    T = THEMES[theme]
    p = RES / fn
    if not p.exists():
        return
    d = np.load(p, allow_pickle=True)
    names = [n for n in ("CDC", "DBP-167", "LDBP-42", "LDBP-42+NN") if n in d.files]
    pe = RES / "eq" / "sc-real_P+2.0.json"
    snr = {k: v["snr_db"] for k, v in json.loads(pe.read_text())["methods"].items()} if pe.exists() else {}
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("c", [T["bg"], T["s"][2], T["s"][0], "#ffffff" if theme == "dark" else T["ink"]])
    f, axs = plt.subplots(1, len(names), figsize=(3.0 * len(names), 3.55), dpi=150)
    f.patch.set_facecolor(T["bg"])
    for ax, n in zip(axs, names):
        z = d[n][0]
        H, _, _ = np.histogram2d(z.real, z.imag, bins=180, range=[[-1.6, 1.6], [-1.6, 1.6]])
        ax.imshow(np.log1p(H.T), origin="lower", cmap=cm, extent=[-1.6, 1.6, -1.6, 1.6], interpolation="bilinear")
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color(T["axis"])
        lab = LABEL.get(n, n).replace(" (1/span)", "")
        ax.set_title(lab + (f"\n{snr[n]:.1f} dB" if n in snr else ""), color=T["ink"], fontsize=9.5, pad=6)
    f.text(0.012, 1.02, "The same symbols, four receivers", color=T["ink"], fontsize=13.5, weight="bold", va="bottom")
    f.text(0.012, 0.975, "10,020 km, +2 dBm, realistic transceiver, X polarisation, test seed. Colour: log point density.",
           color=T["soft"], fontsize=10, va="bottom")
    f.subplots_adjust(wspace=0.06, top=0.82, left=0.01, right=0.99)
    save(f, "constellations", theme)


if __name__ == "__main__":
    for th in THEMES:
        f_awgn(th)
        f_gn(th)
        f_convergence(th)
        common = ["CDC", "PB-NLC", "CNN-BiLSTM", "DBP-167", "DBP-668", "LDBP-42", "LDBP-42+NN"]
        f_q_power(th, "sc-ideal", common, "q-power-ideal", "Single channel, ideal transceiver",
                  "10,020 km, DP-16QAM 32 GBd. Test seed; every learned model trained on two other seeds.")
        f_q_power(th, "sc-real", common, "q-power-real", "Single channel, realistic transceiver",
                  "Adds PMD, 100 kHz lasers, 25 dB Tx and Rx SNR, 2x2 MIMO and blind phase search.")
        f_q_power(th, "wdm-real", common, "q-power-wdm", "Five WDM channels, realistic transceiver",
                  "Centre channel of 5 x 32 GBd at 37.5 GHz; the receiver only sees its own channel.")
        f_waterfall(th, "waterfall_sc-ideal_P+2.0.json", "waterfall",
                    "10,020 km, +2 dBm, ideal transceiver, 25% OH LDPC (n = 24,000). Triangles: first OSNR with no bit error in 1.4 M bits.")
        f_prefec(th, "waterfall_sc-ideal_P+2.0.json", "prefec-osnr")
        f_waterfall(th, "waterfall_sc-real_P+2.0.json", "waterfall-real",
                    "Realistic transceiver (PMD, 100 kHz lasers, 2x2 MIMO, phase search). Dots: measurements; lines: monotone fit.")
        f_pareto(th)
        f_reach(th)
        f_learned(th)
        f_training(th)
        f_gain(th)
        f_constellations(th)
    print(sorted(p.name for p in FIG.glob("*.png")))
