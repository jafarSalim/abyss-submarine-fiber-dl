"""assets/training.gif: learned DBP being trained on the realistic 10,020 km data at +2 dBm.
Every 10 iterations the current model is run on a held-out stretch of the validation seed; the
frame shows its constellation, the loss so far, and the per-layer nonlinear scaling it has learned."""
import sys, pathlib, subprocess, math, json
import numpy as np
import torch
import cairocffi as cairo
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import run_equalizers as R
from abyss.learned import LearnedDBP, block_align
from abyss.link import rrc_spectrum
from abyss import dsp

ROOT = pathlib.Path(__file__).resolve().parents[1]
W, H = 1000, 470
BG, INK, SOFT = (0.016, 0.055, 0.094), (0.92, 0.95, 0.97), (0.55, 0.63, 0.70)
CYAN, GOLD, CORAL = (0.13, 0.83, 0.93), (0.98, 0.75, 0.25), (0.98, 0.45, 0.40)


def txt(cr, x, y, s, size, color, bold=False, align="left"):
    cr.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)
    xb, yb, w, h, *_ = cr.text_extents(s)
    cr.set_source_rgb(*color)
    cr.move_to(x - (w / 2 + xb if align == "center" else (w + xb if align == "right" else 0)), y)
    cr.show_text(s)


def record(P=2.0, iters=500, every=10):
    sets = {sd: R.setup("sc-real", P, sd) for sd in (1, 2, 3)}
    y, idx, s, sig, link, real = sets[3]
    m = LearnedDBP(link, sig, 4, xi0=0.5)
    opt = torch.optim.Adam([{"params": [m.lg, m.lbw], "lr": 2e-2}, {"params": [m.b], "lr": 1e-2}])
    crop = 16384
    Hm = torch.tensor(rrc_spectrum(np.fft.fftfreq(crop, 1 / (2 * sig.baud)), sig.baud, sig.rolloff))
    rng = np.random.default_rng(0)
    data = [(sets[sd][0], sets[sd][2]) for sd in (1, 2)]
    snaps, losses = [], []
    for it in range(iters + 1):
        if it % every == 0:
            with torch.no_grad():
                z = m(torch.tensor(y[None]))[0].numpy()
            r = R.linear_back_end(z, s, sig, real)
            snaps.append((it, r[0, R.LS_TRAIN:R.LS_TRAIN + 5000].copy(), dsp.snr_db(r[:, R.LS_TRAIN:], s[:, R.LS_TRAIN:]),
                          torch.exp(m.lg).detach().numpy().copy(), list(losses)))
            print(it, round(snaps[-1][2], 2), flush=True)
        if it == iters:
            break
        yy, ss = data[rng.integers(2)]
        a = 2 * rng.integers(0, (yy.shape[1] - crop) // 2)
        out = m(torch.tensor(yy[:, a:a + crop][None]))
        sym = torch.fft.ifft(torch.fft.fft(out, dim=-1) * Hm, dim=-1)[..., ::2]
        tgt = torch.tensor(ss[:, a // 2:a // 2 + crop // 2][None])
        al, tg = block_align(sym[..., 2048:-2048], tgt[..., 2048:-2048], 128)
        loss = torch.mean(torch.abs(al - tg) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
    return snaps


def render(snaps):
    tmp = pathlib.Path("/tmp/train_frames"); tmp.mkdir(exist_ok=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    seq = snaps + [snaps[-1]] * 25
    lmax = max(max(s[4]) if s[4] else 0 for s in snaps)
    for i, (it, sym, snr, xi, losses) in enumerate(seq):
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        cr = cairo.Context(surf)
        cr.set_source_rgb(*BG); cr.paint()
        txt(cr, 32, 44, "Training a 42-layer learned backpropagation network", 22, INK, True)
        txt(cr, 32, 68, "realistic 10,020 km link, +2 dBm · constellation on the validation seed, after MIMO and phase recovery", 13, SOFT)
        txt(cr, W - 32, 50, f"iteration {it}", 20, GOLD, True, "right")
        # constellation
        cx, cy, sz = 200, 265, 300
        cr.set_source_rgba(1, 1, 1, 0.04); cr.rectangle(cx - sz / 2, cy - sz / 2, sz, sz); cr.fill()
        sc = sz / 2 / 1.5
        col = tuple(CORAL[k] + (CYAN[k] - CORAL[k]) * min(1, it / 300) for k in range(3))
        cr.set_source_rgba(*col, 0.4)
        for z in sym:
            if abs(z.real) < 1.48 and abs(z.imag) < 1.48:
                cr.rectangle(cx + z.real * sc - 0.9, cy - z.imag * sc - 0.9, 1.8, 1.8)
        cr.fill()
        txt(cr, cx, cy + sz / 2 + 28, f"effective SNR {snr:.2f} dB", 16, INK, True, "center")
        # loss curve
        x0, x1, y0, y1 = 420, W - 40, 240, 110
        cr.set_source_rgba(1, 1, 1, 0.08); cr.set_line_width(1)
        cr.move_to(x0, y0); cr.line_to(x1, y0); cr.stroke()
        txt(cr, x0, y1 - 12, "training loss (mean squared error)", 13, SOFT)
        if len(losses) > 2:
            L = np.convolve(losses, np.ones(15) / 15, mode="valid") if len(losses) > 20 else np.array(losses)
            n = len(snaps[-1][4])
            cr.set_source_rgb(*GOLD); cr.set_line_width(2.2)
            for k, v in enumerate(L):
                X = x0 + k / n * (x1 - x0); Y = y0 - min(v, lmax) / lmax * (y0 - y1)
                (cr.move_to if k == 0 else cr.line_to)(X, Y)
            cr.stroke()
        # learned xi per layer
        y2, y3 = 420, 300
        txt(cr, x0, y3 - 12, "learned nonlinear scaling per layer (receiver end → transmitter end)", 13, SOFT)
        xm = max(2.5, float(np.max(xi)))
        cr.set_source_rgb(*CYAN); cr.set_line_width(2.2)
        for k, v in enumerate(xi):
            X = x0 + k / (len(xi) - 1) * (x1 - x0); Y = y2 - v / xm * (y2 - y3)
            (cr.move_to if k == 0 else cr.line_to)(X, Y)
        cr.stroke()
        surf.write_to_png(str(tmp / f"{i:04d}.png"))
    pal = tmp / "pal.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(tmp / "%04d.png"), "-vf", "palettegen=max_colors=128", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(tmp / "%04d.png"), "-i", str(pal), "-lavfi", "paletteuse=dither=bayer:bayer_scale=3", str(ROOT / "assets" / "training.gif")], check=True)


if __name__ == "__main__":
    import pickle
    cache = pathlib.Path("/tmp/train_snaps.pkl")
    snaps = pickle.loads(cache.read_bytes()) if cache.exists() else record()
    cache.write_bytes(pickle.dumps(snaps))
    render(snaps)
    print((ROOT / "assets" / "training.gif").stat().st_size / 1e6, "MB")
