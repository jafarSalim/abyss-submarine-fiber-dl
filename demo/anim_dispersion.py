"""assets/dispersion.gif: why a receiver needs to undo 10,000 km of dispersion. Twelve 16QAM
symbols (power of the x-polarisation) as they spread over the first 40 km of the fibre, computed
exactly in the frequency domain (no noise, no nonlinearity); then CDC folds them back."""
import sys, pathlib, subprocess, math
import numpy as np
import cairocffi as cairo
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from abyss.link import Signal, Impairments, transmit, Fibre

ROOT = pathlib.Path(__file__).resolve().parents[1]
W, H = 1000, 420
BG, INK, SOFT = (0.016, 0.055, 0.094), (0.92, 0.95, 0.97), (0.55, 0.63, 0.70)
CYAN, GOLD, CORAL = (0.13, 0.83, 0.93), (0.98, 0.75, 0.25), (0.98, 0.45, 0.40)


def txt(cr, x, y, s, size, color, bold=False, align="left"):
    cr.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)
    xb, yb, w, h, *_ = cr.text_extents(s)
    cr.set_source_rgb(*color)
    cr.move_to(x - (w / 2 + xb if align == "center" else (w + xb if align == "right" else 0)), y)
    cr.show_text(s)


def main():
    sig = Signal(n_sym=256, sps_sim=16, launch_dbm=0)
    x, fs, S, I = transmit(sig, Impairments.ideal(), np.random.default_rng(8))
    fb = Fibre()
    N = x.shape[1]
    w = 2 * np.pi * np.fft.fftfreq(N, 1 / fs)
    X = np.fft.fft(x[0])
    sps = 16
    sl = slice(120 * sps, 132 * sps)
    t = np.arange(N)[sl] / sps
    p0 = np.abs(x[0][sl]) ** 2
    pmax = max(np.max(np.abs(np.fft.ifft(X * np.exp(0.5j * fb.beta2 * w ** 2 * z * 1e3))[sl]) ** 2) for z in np.linspace(0, 40, 41)) * 1.08
    kms = list(np.linspace(0, 40, 70)) + [40] * 10 + list(np.linspace(40, 0, 25)) + [0] * 20
    tmp = pathlib.Path("/tmp/disp_frames"); tmp.mkdir(exist_ok=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    for i, km in enumerate(kms):
        back = i >= 80
        y = np.fft.ifft(X * np.exp(0.5j * fb.beta2 * w ** 2 * km * 1e3))
        p = np.abs(y[sl]) ** 2
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        cr = cairo.Context(surf)
        cr.set_source_rgb(*BG); cr.paint()
        txt(cr, 32, 44, "Chromatic dispersion, the linear part of the problem", 22, INK, True)
        txt(cr, 32, 68, "twelve DP-16QAM symbols at 32 GBd, x-polarisation power · exact frequency-domain propagation", 13, SOFT)
        lab = f"{km:,.1f} km of fibre" if not back else f"CDC applied: {40 - km:,.1f} of 40 km undone"
        txt(cr, W - 32, 50, lab, 20, GOLD if not back else CYAN, True, "right")
        x0, x1, y0, y1 = 60, W - 40, 360, 100
        X_ = lambda tt: x0 + (tt - t[0]) / (t[-1] - t[0]) * (x1 - x0)
        Y_ = lambda pp: y0 - pp / pmax * (y0 - y1)
        # symbol slots
        for k in range(13):
            cr.set_source_rgba(1, 1, 1, 0.05); cr.set_line_width(1)
            xx = X_(t[0] + k)
            cr.move_to(xx, y1); cr.line_to(xx, y0); cr.stroke()
        # original (faint) and current
        for arr, col, a, lw in ((p0, (0.6, 0.7, 0.8), 0.35, 1.5), (p, CYAN if back or km < 1 else CORAL, 1.0, 2.6)):
            cr.set_source_rgba(*col, a); cr.set_line_width(lw)
            cr.move_to(X_(t[0]), Y_(arr[0]))
            for tt, pp in zip(t[1:], arr[1:]):
                cr.line_to(X_(tt), Y_(min(pp, pmax)))
            cr.stroke()
        spread = abs(fb.beta2) * km * 1e3 * 2 * np.pi * sig.baud * 1.1 * sig.baud
        txt(cr, 60, 392, f"pulse spread ≈ {spread:.1f} symbol periods" if not back else "the receiver's dispersion compensator reverses it exactly", 14, SOFT)
        txt(cr, W - 40, 392, "after 10,020 km the spread would be ~1,800 symbols", 14, SOFT, align="right")
        surf.write_to_png(str(tmp / f"{i:04d}.png"))
    pal = tmp / "pal.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", str(tmp / "%04d.png"), "-vf", "palettegen=max_colors=96", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", str(tmp / "%04d.png"), "-i", str(pal), "-lavfi", "paletteuse=dither=bayer:bayer_scale=3", str(ROOT / "assets" / "dispersion.gif")], check=True)
    print((ROOT / "assets" / "dispersion.gif").stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
