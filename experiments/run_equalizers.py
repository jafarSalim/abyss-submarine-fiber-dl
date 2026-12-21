"""Train and evaluate every equaliser on the Abyss dataset.

  python3 experiments/run_equalizers.py <scenario> [powers...]

Seeds: 1-2 train, 3 validation, 4 test (WDM: 1 train, 2 validation, 3 test). Results go to
results/eq/<scenario>_P<p>.json. Every number in the README comes from these files."""
import sys, json, time, pathlib
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from abyss import dsp, dataset
from abyss.link import Link, Signal, Fibre, constellation, rrc_spectrum
from abyss.learned import LearnedDBP, CnnBiLstm, PerturbLS, block_align
dsp.W = 1                 # one FFT thread per process: two experiment processes share the two cores

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "eq"
OUT.mkdir(parents=True, exist_ok=True)
KM = 10020
LS_TRAIN = 4096           # symbols used to solve the 2x2 LS MIMO (excluded from every metric)


def setup(scenario, P, seed):
    y, idx, meta = dataset.load(scenario, P, seed, KM)
    sig = Signal(**{k: v for k, v in meta["signal"].items()})
    lk = dict(meta["link"]); lk.pop("length_km"); lk["fibre"] = Fibre(**lk["fibre"]); lk["n_spans"] = int(round(KM / lk["span_km"]))
    link = Link(**lk)
    real = scenario != "sc-ideal"
    if real:
        y = dsp.rx_impairments(y, 2 * sig.baud, sig, np.random.default_rng(77 + seed), lo_linewidth=100e3, rx_snr_db=25.0)
    pts, _ = constellation(sig.mod)
    return y, idx, pts[idx], sig, link, real


def linear_back_end(z, s, sig, real):
    """Matched filter, then (realistic) LS 2x2 MIMO + BPS carrier recovery, or (ideal) complex gain."""
    r = dsp.matched_filter(z, 2 * sig.baud, sig)
    if real:
        r = dsp.ls_mimo(r, s, 15, slice(0, LS_TRAIN))
        r = dsp.bps_cpr(r, sig.mod, s)
    return dsp.normalise(r, s)


def metrics(r, idx, sig):
    return dsp.evaluate(r, idx, sig.mod, slice(LS_TRAIN, None))


# ------------------------------------------------------------------ learned DBP
def train_ldbp(data, sig, link, real, spans_per_step=4, iters=400, crop=16384, seed=0, xi0=0.5):
    torch.manual_seed(seed)
    m = LearnedDBP(link, sig, spans_per_step, xi0=xi0)
    opt = torch.optim.Adam([{"params": [m.lg, m.lbw], "lr": 2e-2}, {"params": [m.b], "lr": 1e-2}])
    fs = 2 * sig.baud
    Hm = torch.tensor(rrc_spectrum(np.fft.fftfreq(crop, 1 / fs), sig.baud, sig.rolloff))
    rng = np.random.default_rng(seed)
    edge = 2048                                  # symbols discarded at each crop edge (circular wrap)
    hist = []
    for it in range(iters):
        y, s = data[rng.integers(len(data))]
        a = 2 * rng.integers(0, (y.shape[1] - crop) // 2)
        out = m(torch.tensor(y[:, a:a + crop][None]))
        sym = torch.fft.ifft(torch.fft.fft(out, dim=-1) * Hm, dim=-1)[..., ::2]
        tgt = torch.tensor(s[:, a // 2:a // 2 + crop // 2][None])
        sym, tgt = sym[..., edge:-edge], tgt[..., edge:-edge]
        al, tg = block_align(sym, tgt, 128 if real else sym.shape[-1])
        loss = torch.mean(torch.abs(al - tg) ** 2)
        opt.zero_grad(); loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
    return m, hist


def apply_ldbp(m, y):
    with torch.no_grad():
        return m(torch.tensor(y[None]))[0].numpy()


# ------------------------------------------------------------------ CNN-BiLSTM
def train_nn(train, val, epochs=40, chunk=1024, seed=0):
    torch.manual_seed(seed)
    m = CnnBiLstm()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def chunks(r, s):
        n = r.shape[1] // chunk
        return (torch.tensor(r[:, :n * chunk].reshape(2, n, chunk).transpose(1, 0, 2), dtype=torch.complex64),
                torch.tensor(s[:, :n * chunk].reshape(2, n, chunk).transpose(1, 0, 2), dtype=torch.complex64))
    Xs, Ys = zip(*[chunks(r[:, LS_TRAIN:], s[:, LS_TRAIN:]) for r, s in train])
    X, Y = torch.cat(Xs), torch.cat(Ys)
    vr, vs = val
    best, best_state = 1e9, None
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 16):
            b = perm[i:i + 16]
            loss = torch.mean(torch.abs(m(X[b]) - Y[b]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        with torch.no_grad():
            v = float(torch.mean(torch.abs(m(torch.tensor(vr[None, :, LS_TRAIN:], dtype=torch.complex64))[0].numpy() - vs[:, LS_TRAIN:]) ** 2)) if False else \
                float(torch.mean(torch.abs(m(torch.tensor(vr[None, :, LS_TRAIN:], dtype=torch.complex64))[0] - torch.tensor(vs[:, LS_TRAIN:], dtype=torch.complex64)) ** 2))
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(best_state)
    return m


def apply_nn(m, r):
    with torch.no_grad():
        return m(torch.tensor(r[None], dtype=torch.complex64))[0].numpy().astype(complex)


# ------------------------------------------------------------------ main
def run(scenario, P):
    t0 = time.time()
    seeds = (1, 2, 3, 4) if scenario.startswith("sc") else (1, 2, 3)
    tr, va, te = seeds[:-2], seeds[-2], seeds[-1]
    sets = {sd: setup(scenario, P, sd) for sd in seeds}
    y, idx, s, sig, link, real = sets[te]
    res = {"scenario": scenario, "launch_dbm": P, "km": KM, "real": real, "methods": {}}
    fs = 2 * sig.baud

    def record(name, r, extra=None):
        res["methods"][name] = {**metrics(r, idx, sig), **(extra or {})}

    # linear reference
    lin = {sd: linear_back_end(dsp.cdc(sets[sd][0], fs, link), sets[sd][2], sig, real) for sd in seeds}
    record("CDC", lin[te], {"rm_per_sym": cdc_rm(sig, link)})
    # DBP, xi tuned on the validation seed
    for st, sps_ in ((1, 4), (1, 1), (2, 1), (4, 1), (8, 1)):
        best = None
        grid = (1.0,) if (not real and st >= 4) else ((0.2, 0.3, 0.4, 0.5, 0.6, 0.7) if sps_ > 1 else (0.6, 0.7, 0.8, 0.9, 1.0))
        for xi in grid:
            q = metrics(linear_back_end(dsp.dbp(sets[va][0], fs, link, st, xi, spans_per_step=sps_), sets[va][2], sig, real), sets[va][1], sig)["q_db"]
            if best is None or q > best[0]:
                best = (q, xi)
        r = linear_back_end(dsp.dbp(y, fs, link, st, best[1], spans_per_step=sps_), s, sig, real)
        steps = link.n_spans * st if sps_ == 1 else int(np.ceil(link.n_spans / sps_))
        record(f"DBP-{steps}", r, {"xi": best[1], "steps": steps, "rm_per_sym": dbp_rm(sig, steps)})
    # perturbation-based NLC (least squares) on top of the linear receiver
    pb = PerturbLS(6).fit(np.concatenate([lin[sd][:, LS_TRAIN:] for sd in tr], 1),
                          np.concatenate([sets[sd][2][:, LS_TRAIN:] for sd in tr], 1))
    record("PB-NLC", dsp.normalise(pb.apply(lin[te]), s), {"rm_per_sym": cdc_rm(sig, link) + pb.real_mults_per_symbol()})
    # CNN-BiLSTM on top of the linear receiver
    nn_m = train_nn([(lin[sd], sets[sd][2]) for sd in tr], (lin[va], sets[va][2]))
    record("CNN-BiLSTM", dsp.normalise(apply_nn(nn_m, lin[te]), s), {"rm_per_sym": cdc_rm(sig, link) + nn_m.real_mults_per_symbol()})
    torch.save(nn_m.state_dict(), OUT / f"{scenario}_P{P:+.1f}_nn.pt")
    # learned DBP (two depths)
    for sps_step in (4,):
        m, hist = train_ldbp([(sets[sd][0], sets[sd][2]) for sd in tr], sig, link, real, sps_step, iters=500)
        z = apply_ldbp(m, y)
        name = f"LDBP-{m.n_steps}"
        record(name, linear_back_end(z, s, sig, real), {"rm_per_sym": m.real_mults_per_symbol(), "steps": m.n_steps,
                                                        "spans_per_step": sps_step, "loss_first": hist[0], "loss_last": float(np.mean(hist[-50:]))})
        if sps_step == 4:
            # LDBP followed by the CNN-BiLSTM
            lz = {sd: linear_back_end(apply_ldbp(m, sets[sd][0]), sets[sd][2], sig, real) for sd in seeds}
            nn2 = train_nn([(lz[sd], sets[sd][2]) for sd in tr], (lz[va], sets[va][2]))
            record(f"{name}+NN", dsp.normalise(apply_nn(nn2, lz[te]), s),
                   {"rm_per_sym": m.real_mults_per_symbol() + nn2.real_mults_per_symbol()})
            torch.save(m.state_dict(), OUT / f"{scenario}_P{P:+.1f}_ldbp.pt")
            torch.save(nn2.state_dict(), OUT / f"{scenario}_P{P:+.1f}_ldbp_nn.pt")
            np.savez(OUT / f"{scenario}_P{P:+.1f}_ldbp_hist.npz", hist=np.array(hist))
    res["seconds"] = time.time() - t0
    (OUT / f"{scenario}_P{P:+.1f}.json").write_text(json.dumps(res, indent=1))
    print(scenario, P, {k: round(v["q_db"], 2) for k, v in res["methods"].items()}, f"{res['seconds']:.0f}s", flush=True)


def cdc_rm(sig, link):
    """Frequency-domain CDC per polarisation and symbol: overlap-save FFT/IFFT of size N with 50%
    overlap at 2 sps (4 N log2 N real mults per block of N/2 new samples) plus the filter (4 per sample)."""
    N = 4096
    return 2 * (2 * (N / 2 * np.log2(N)) * 4 / (N / 2) + 4)


def dbp_rm(sig, steps):
    """Per step: one frequency-domain linear section (as CDC) and the nonlinear rotation."""
    return steps * (cdc_rm(sig, None) + 2 * (4 + 1 + 4 + 8) / 2)


if __name__ == "__main__":
    sc = sys.argv[1]
    powers = [float(p) for p in sys.argv[2:]] or [p for p, s in dataset.available(sc) if s == 1]
    for P in powers:
        if (OUT / f"{sc}_P{P:+.1f}.json").exists():
            continue
        seeds = (1, 2, 3, 4) if sc.startswith("sc") else (1, 2, 3)
        while not all(dataset.path(sc, P, sd).exists() for sd in seeds):
            time.sleep(30)                 # the dataset is still being generated
        run(sc, P)
