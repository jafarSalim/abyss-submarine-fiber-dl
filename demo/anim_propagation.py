"""assets/propagation.gif: the 16QAM constellation of one real simulated signal, span by span,
across 10,020 km at +3 dBm. Left: what a linear receiver (CDC) sees at that distance. Right: the
same signal after digital backpropagation over the same distance. Bottom: the cable, its
repeaters, and where the signal is."""
import sys, pathlib, subprocess, math
import numpy as np
import cairocffi as cairo
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from abyss.link import Signal, Link, Impairments, transmit, propagate, receiver_frontend, constellation
from abyss import dsp

ROOT = pathlib.Path(__file__).resolve().parents[1]
W, H = 1000, 560
BG = (0.016, 0.055, 0.094)
INK = (0.92, 0.95, 0.97)
SOFT = (0.55, 0.63, 0.70)
CYAN = (0.13, 0.83, 0.93)
GOLD = (0.98, 0.75, 0.25)
CORAL = (0.98, 0.45, 0.40)


def simulate(P=3.0, every=3):
    sig = Signal(n_sym=2 ** 13, launch_dbm=P)
    link = Link(n_spans=167)
    imp = Impairments.ideal()
    rng = np.random.default_rng(21)
    x, fs, S, I = transmit(sig, imp, rng)
    pts, _ = constellation(sig.mod)
    frames = []

    def cb(s, X):
        if s % every == 0 or s == 1 or s == link.n_spans:
            y = receiver_frontend(X, fs, sig)
            km = s * link.span_km
            lk = Link(n_spans=s)
            a = dsp.normalise(dsp.matched_filter(dsp.cdc(y, 2 * sig.baud, lk), 2 * sig.baud, sig), S[0])
            b = dsp.normalise(dsp.matched_filter(dsp.dbp(y, 2 * sig.baud, lk, 2), 2 * sig.baud, sig), S[0])
            frames.append((km, a[0], b[0], dsp.evaluate(a, I[0], sig.mod), dsp.evaluate(b, I[0], sig.mod)))
            print(km, round(frames[-1][3]["snr_db"], 2), round(frames[-1][4]["snr_db"], 2), flush=True)
    propagate(x, fs, link, imp, rng, callback=cb)
    return frames, pts


def text(cr, x, y, s, size, color, bold=False, align="left"):
    cr.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)
    xb, yb, w, h, xa, ya = cr.text_extents(s)
    if align == "center":
        x -= w / 2 + xb
    elif align == "right":
        x -= w + xb
    cr.set_source_rgb(*color)
    cr.move_to(x, y)
    cr.show_text(s)


def panel(cr, cx, cy, size, sym, pts, color, title, m):
    cr.set_source_rgba(1, 1, 1, 0.04)
    cr.rectangle(cx - size / 2, cy - size / 2, size, size)
    cr.fill()
    sc = size / 2 / 1.55
    cr.set_source_rgba(1, 1, 1, 0.10)
    cr.set_line_width(1)
    for v in (-1, -1 / 3, 1 / 3, 1):
        pass
    for p in pts:                                   # ideal points as faint rings
        cr.arc(cx + p.real * sc, cy - p.imag * sc, 5, 0, 2 * math.pi)
        cr.stroke()
    cr.set_source_rgba(*color, 0.35)
    for z in sym[:6000]:
        x, y = cx + z.real * sc, cy - z.imag * sc
        if abs(z.real) < 1.55 and abs(z.imag) < 1.55:
            cr.rectangle(x - 0.9, y - 0.9, 1.8, 1.8)
    cr.fill()
    text(cr, cx, cy - size / 2 - 16, title, 17, INK, True, "center")
    text(cr, cx, cy + size / 2 + 26, f"SNR {m['snr_db']:.1f} dB   ·   Q {m['q_db']:.1f} dB   ·   BER {m['ber']:.1e}", 14, SOFT, False, "center")


def render(frames, pts, out):
    tmp = pathlib.Path("/tmp/prop_frames"); tmp.mkdir(exist_ok=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    seq = frames + [frames[-1]] * 30
    for i, (km, a, b, ma, mb) in enumerate(seq):
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        cr = cairo.Context(surf)
        cr.set_source_rgb(*BG); cr.paint()
        text(cr, 32, 44, "One signal, 10,020 km under the ocean", 24, INK, True)
        text(cr, 32, 70, "real split-step simulation · DP-16QAM 32 GBd · +3 dBm · x-polarisation shown", 14, SOFT)
        text(cr, W - 32, 52, f"{km:,.0f} km", 30, GOLD, True, "right")
        panel(cr, 270, 265, 300, a, pts, CORAL, "linear receiver (CDC only)", ma)
        panel(cr, 730, 265, 300, b, pts, CYAN, "digital backpropagation", mb)
        # cable
        y0 = 500
        cr.set_source_rgba(1, 1, 1, 0.15); cr.set_line_width(3)
        cr.move_to(60, y0); cr.line_to(W - 60, y0); cr.stroke()
        frac = km / 10020
        cr.set_source_rgb(*CYAN); cr.set_line_width(3)
        cr.move_to(60, y0); cr.line_to(60 + frac * (W - 120), y0); cr.stroke()
        for k in range(0, 168, 6):
            x = 60 + k / 167 * (W - 120)
            lit = k / 167 <= frac
            cr.set_source_rgba(*(GOLD if lit else (0.5, 0.55, 0.6)), 0.9 if lit else 0.4)
            cr.arc(x, y0, 3.2, 0, 2 * math.pi); cr.fill()
        gx = 60 + frac * (W - 120)
        for r, al in ((14, 0.12), (9, 0.25), (5, 1.0)):
            cr.set_source_rgba(*CYAN, al); cr.arc(gx, y0, r, 0, 2 * math.pi); cr.fill()
        text(cr, 60, y0 + 30, "transmitter", 12, SOFT)
        text(cr, W - 60, y0 + 30, "receiver", 12, SOFT, align="right")
        text(cr, W / 2, y0 + 30, "one EDFA repeater every 60 km (every 6th drawn)", 12, SOFT, align="center")
        surf.write_to_png(str(tmp / f"{i:04d}.png"))
    pal = tmp / "pal.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", str(tmp / "%04d.png"), "-vf", "palettegen=max_colors=128", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", str(tmp / "%04d.png"), "-i", str(pal), "-lavfi", "paletteuse=dither=bayer:bayer_scale=3", str(out)], check=True)


if __name__ == "__main__":
    import pickle
    cache = pathlib.Path("/tmp/prop_frames.pkl")
    if cache.exists():
        frames, pts = pickle.loads(cache.read_bytes())
    else:
        frames, pts = simulate()
        cache.write_bytes(pickle.dumps((frames, pts)))
    render(frames, pts, ROOT / "assets" / "propagation.gif")
    print("ok", (ROOT / "assets" / "propagation.gif").stat().st_size / 1e6, "MB")
