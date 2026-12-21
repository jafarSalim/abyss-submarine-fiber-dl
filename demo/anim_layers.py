"""assets/layers.gif: the trained learned-DBP model undoing the cable one layer at a time.
After k of its 42 layers, the rest of the cable's dispersion is removed linearly (no nonlinear
step) and the standard receiver runs, so frame k shows what you get if only the last k x 240 km
of nonlinearity had been compensated. Frame 0 is plain CDC; frame 42 is the full model.
Realistic transceiver, +2 dBm, 10,020 km, test seed; every point is a received symbol."""
import sys, pathlib, subprocess, tempfile, math, pickle
import numpy as np
import torch
import cairocffi as cairo
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import run_equalizers as R
from abyss import dsp

ROOT = pathlib.Path(__file__).resolve().parents[1]
W, H = 1000, 560
BG, INK, SOFT, GRID = (0.027, 0.082, 0.129), (0.91, 0.95, 0.96), (0.56, 0.65, 0.71), (0.06, 0.145, 0.2)
QUAD = [(0.0, 0.66, 0.53), (0.91, 0.40, 0.14), (0.20, 0.55, 0.93), (0.89, 0.30, 0.55)]
NPTS = 2600


def txt(cr, x, y, s, size, color, bold=False, align="left"):
    cr.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)
    xb, yb, w, h, *_ = cr.text_extents(s)
    cr.set_source_rgb(*color)
    cr.move_to(x - (w / 2 + xb if align == "center" else (w + xb if align == "right" else 0)), y)
    cr.show_text(s)


def states(P=2.0, cache=pathlib.Path("/tmp/layers_states.pkl")):
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    y, idx, s, sig, link, real = R.setup("sc-real", P, 4)
    m = R.LearnedDBP(link, sig, 4)
    m.load_state_dict(torch.load(R.OUT / f"sc-real_P{P:+.1f}_ldbp.pt"))
    x = torch.tensor(y[None])
    N = x.shape[-1]
    w = torch.fft.fftfreq(N, d=1.0, dtype=torch.float64) * 2
    out = []
    with torch.no_grad():
        b = m.b.detach()
        for k in range(m.n_steps + 1):
            rest = b[k:].sum(0)                                   # remaining dispersion, applied linearly
            z = torch.fft.ifft(torch.fft.fft(x, dim=-1) * torch.exp(1j * (rest[0] * w ** 2 + rest[1] * w ** 3 + rest[2] * w ** 4)), dim=-1)[0].numpy()
            r = R.linear_back_end(z, s, sig, real)
            out.append((r[0, R.LS_TRAIN:R.LS_TRAIN + NPTS].astype(np.complex64), dsp.snr_db(r[:, R.LS_TRAIN:], s[:, R.LS_TRAIN:])))
            print(k, round(out[-1][1], 2), flush=True)
            if k < m.n_steps:                                     # apply layer k in full
                ph = b[k, 0] * w ** 2 + b[k, 1] * w ** 3 + b[k, 2] * w ** 4
                x = torch.fft.ifft(torch.fft.fft(x, dim=-1) * torch.exp(1j * ph), dim=-1)
                p = (x.real ** 2 + x.imag ** 2).sum(1, keepdim=True)
                bw = torch.exp(m.lbw[k])
                p = torch.fft.ifft(torch.fft.fft(p, dim=-1) * torch.exp(-(w / bw) ** 2), dim=-1).real
                x = x * torch.exp(1j * m.gam0[k] * torch.exp(m.lg[k]) * p)
    q = np.sign(s[0, R.LS_TRAIN:R.LS_TRAIN + NPTS].real) + 2 * np.sign(s[0, R.LS_TRAIN:R.LS_TRAIN + NPTS].imag)
    res = {"states": out, "quad": q, "n": m.n_steps}
    cache.write_bytes(pickle.dumps(res))
    return res


def main():
    d = states()
    st, n = d["states"], d["n"]
    quad = {-3: 0, -1: 1, 1: 2, 3: 3}
    col = [QUAD[quad[int(v)]] for v in d["quad"]]
    per = 4                                                       # frames per layer
    frames = [(0, 0.0)] * 30 + [(k, t / per) for k in range(n) for t in range(per)] + [(n, 0.0)] * 60
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    tmp = pathlib.Path(tempfile.mkdtemp())
    cx, cy, R_ = 300, 320, 205
    for fi, (k, t) in enumerate(frames):
        e = 0.5 - 0.5 * math.cos(math.pi * t)
        a, sa = st[k]
        b, sb = st[min(k + 1, n)]
        z = a + (b - a) * e
        snr = sa + (sb - sa) * e
        done = k + e
        cr = cairo.Context(surf)
        cr.set_source_rgb(*BG); cr.paint()
        txt(cr, 40, 46, "Learned DBP, one layer at a time", 24, INK, True)
        txt(cr, 40, 74, "10,020 km, +2 dBm, realistic transceiver. Each layer undoes 240 km of dispersion and Kerr effect.", 13.5, SOFT)
        # constellation
        cr.set_source_rgb(*GRID); cr.set_line_width(1)
        cr.rectangle(cx - R_, cy - R_, 2 * R_, 2 * R_); cr.stroke()
        for v in (-2, 0, 2):
            cr.move_to(cx + v / 1.5 * R_ / 2, cy - R_); cr.line_to(cx + v / 1.5 * R_ / 2, cy + R_); cr.stroke()
            cr.move_to(cx - R_, cy + v / 1.5 * R_ / 2); cr.line_to(cx + R_, cy + v / 1.5 * R_ / 2); cr.stroke()
        sc = R_ / 1.55
        for p, c in zip(z, col):
            x_, y_ = cx + p.real * sc, cy - p.imag * sc
            if abs(p.real) < 1.55 and abs(p.imag) < 1.55:
                cr.set_source_rgba(*c, 0.55)
                cr.arc(x_, y_, 1.5, 0, 2 * math.pi); cr.fill()
        txt(cr, cx, cy + R_ + 26, "received symbols, X polarisation (colour: quadrant that was sent)", 12, SOFT, align="center")
        # right panel: SNR and cable
        px0 = 560
        txt(cr, px0, 150, "effective SNR", 14, SOFT)
        txt(cr, px0, 205, f"{snr:5.2f} dB", 46, INK, True)
        gain = snr - st[0][1]
        txt(cr, px0, 240, f"{gain:+.2f} dB over CDC", 16, QUAD[0] if gain > 0.05 else SOFT)
        # SNR trace so far
        gx0, gx1, gy0, gy1 = px0, 950, 280, 380
        lo, hi = min(v for _, v in st) - 0.5, max(v for _, v in st) + 0.5
        cr.set_source_rgb(*GRID); cr.rectangle(gx0, gy0, gx1 - gx0, gy1 - gy0); cr.stroke()
        pts = [(gx0 + j / n * (gx1 - gx0), gy1 - (st[j][1] - lo) / (hi - lo) * (gy1 - gy0)) for j in range(k + 1)]
        pts.append((gx0 + done / n * (gx1 - gx0), gy1 - (snr - lo) / (hi - lo) * (gy1 - gy0)))
        cr.set_source_rgb(*QUAD[2]); cr.set_line_width(2.5)
        cr.move_to(*pts[0])
        for j in range(1, len(pts)):                               # smooth through the points
            x0_, y0_ = pts[j - 1]; x1_, y1_ = pts[j]
            mx = (x0_ + x1_) / 2
            cr.curve_to(mx, y0_, mx, y1_, x1_, y1_)
        cr.stroke()
        txt(cr, gx0, gy1 + 18, "layers applied", 11, SOFT)
        txt(cr, gx1, gy1 + 18, f"{min(int(done + 1e-9), n)} / {n}", 11, SOFT, align="right")
        # cable: undone from the receiver end backwards
        y0 = 450
        txt(cr, px0, y0 - 16, "cable", 12, SOFT)
        cr.set_line_width(8); cr.set_line_cap(cairo.LINE_CAP_ROUND)
        cr.set_source_rgb(*GRID); cr.move_to(px0, y0); cr.line_to(gx1, y0); cr.stroke()
        f = done / n
        cr.set_source_rgb(*QUAD[0]); cr.move_to(gx1, y0); cr.line_to(gx1 - f * (gx1 - px0) + 0.01, y0); cr.stroke()
        txt(cr, px0, y0 + 26, "transmitter", 11, SOFT)
        txt(cr, gx1, y0 + 26, "receiver", 11, SOFT, align="right")
        txt(cr, (px0 + gx1) / 2, y0 + 50, f"{f * 10020:,.0f} km of 10,020 undone", 13, INK, align="center")
        surf.write_to_png(str(tmp / f"{fi:04d}.png"))
    pal = tmp / "pal.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(tmp / "%04d.png"), "-vf", "palettegen=max_colors=64", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(tmp / "%04d.png"), "-i", str(pal), "-lavfi",
                    "paletteuse=dither=none", str(ROOT / "assets" / "layers.gif")], check=True)
    print((ROOT / "assets" / "layers.gif").stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
