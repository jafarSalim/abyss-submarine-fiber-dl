"""assets/waterfall.gif: the measured waterfall curves drawn as the received OSNR is swept upward.
Every curve is the post-FEC BER from results/waterfall_<scenario>_P<p>.json (the same points as the
static figure); a marker drops to the floor where each receiver first decodes with no bit error."""
import sys, json, pathlib, subprocess, tempfile, math
import numpy as np
import cairocffi as cairo
from scipy.interpolate import PchipInterpolator

ROOT = pathlib.Path(__file__).resolve().parents[1]
W, H = 1000, 560
BG = (0.027, 0.082, 0.129)
INK, SOFT, GRID = (0.91, 0.95, 0.96), (0.56, 0.65, 0.71), (0.06, 0.145, 0.2)
HEX = {"LDBP-42": "#00a888", "CDC": "#e76624", "LDBP-42+NN": "#338ced", "DBP-167": "#d28e05", "DBP-668": "#d28e05",
       "CNN-BiLSTM": "#e24d8b"}
DASH = {"DBP-668": [9, 5], "LDBP-42+NN": [10, 4, 2, 4]}
LABEL = {"CDC": "CDC", "DBP-167": "DBP, 167 steps", "DBP-668": "DBP, 668 steps", "CNN-BiLSTM": "CNN-BiLSTM",
         "LDBP-42": "Learned DBP, 42 steps", "LDBP-42+NN": "Learned DBP + NN"}
FLOOR, TOP = 3e-8, 0.3
X0, X1, Y0, Y1 = 90, 720, 110, 500            # plot box


def rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


def txt(cr, x, y, s, size, color, bold=False, align="left"):
    cr.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)
    xb, yb, w, h, *_ = cr.text_extents(s)
    cr.set_source_rgb(*color)
    cr.move_to(x - (w / 2 + xb if align == "center" else (w + xb if align == "right" else 0)), y)
    cr.show_text(s)


def ease(t):
    return 0.5 - 0.5 * math.cos(math.pi * min(max(t, 0), 1))


def main(fn="waterfall_sc-ideal_P+2.0.json", out="waterfall.gif"):
    d = json.loads((ROOT / "results" / fn).read_text())
    curves = {}
    allx = [r["osnr_db"] for rows in d["methods"].values() for r in rows]
    xa, xb = math.floor(min(allx)), math.ceil(max(allx))
    for m, rows in d["methods"].items():
        rows = sorted(rows, key=lambda r: r["osnr_db"])
        x = np.array([r["osnr_db"] for r in rows]); y = np.array([r["post_ber"] for r in rows])
        nz = y > 0
        xs, ys = list(x[nz]), list(y[nz])
        zero = x[~nz][x[~nz] > (xs[-1] if xs else -1)]
        z0 = float(zero[0]) if len(zero) else None
        if z0 is not None:
            xs.append(z0); ys.append(FLOOR)
        if len(xs) >= 2:
            g = np.linspace(xs[0], xs[-1], 400)
            gy = 10 ** PchipInterpolator(xs, np.log10(ys))(g)
            if z0 is None:                       # never decodes: extend flat to the right edge of the data
                g = np.r_[g, x.max()]; gy = np.r_[gy, gy[-1]]
            curves[m] = (g, gy, x[nz], y[nz], z0)

    def px(o):
        return X0 + (o - xa) / (xb - xa) * (X1 - X0)

    def py(b):
        return Y0 + (math.log10(TOP) - math.log10(max(b, FLOOR * 0.7))) / (math.log10(TOP) - math.log10(FLOOR * 0.7)) * (Y1 - Y0)

    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    frames, hold = 150, 50
    tmp = pathlib.Path(tempfile.mkdtemp())
    for f in range(frames + hold):
        t = ease(f / frames)
        cur = xa + t * (xb - xa)
        cr = cairo.Context(surf)
        cr.set_source_rgb(*BG); cr.paint()
        txt(cr, 40, 46, "Waterfall: post-FEC BER after 10,020 km", 24, INK, True)
        kind = "ideal" if d["scenario"] == "sc-ideal" else "realistic"
        txt(cr, 40, 74, f"{d['launch_dbm']:+.0f} dBm, {kind} transceiver, 25% OH LDPC. Measured points; noise loaded at the receiver.", 13.5, SOFT)
        # grid
        cr.set_line_width(1)
        for e in range(-7, 0):
            yy = py(10.0 ** e)
            cr.set_source_rgb(*GRID); cr.move_to(X0, yy); cr.line_to(X1, yy); cr.stroke()
            txt(cr, X0 - 10, yy + 4, f"1e{e}", 11.5, SOFT, align="right")
        for o in range(int(xa), int(xb) + 1, 2):
            cr.set_source_rgb(*GRID); cr.move_to(px(o), Y0); cr.line_to(px(o), Y1); cr.stroke()
            txt(cr, px(o), Y1 + 20, f"{o}", 11.5, SOFT, align="center")
        txt(cr, (X0 + X1) / 2, Y1 + 44, "received OSNR (dB / 0.1 nm)", 12.5, SOFT, align="center")
        txt(cr, X0, py(FLOOR * 0.7) + 2, "no errors", 11, SOFT, align="right")
        # sweep shading
        cr.set_source_rgba(0.13, 0.83, 0.93, 0.05)
        cr.rectangle(X0, Y0, px(cur) - X0, Y1 - Y0); cr.fill()
        cr.set_source_rgba(0.13, 0.83, 0.93, 0.5); cr.set_line_width(1.5)
        cr.move_to(px(cur), Y0); cr.line_to(px(cur), Y1); cr.stroke()
        # curves up to the cursor
        ly = Y0 + 6
        for m, (g, gy, mx, my, z0) in curves.items():
            c = rgb(HEX[m])
            k = g <= cur
            if k.sum() >= 2:
                cr.set_source_rgb(*c); cr.set_line_width(3)
                cr.set_dash(DASH.get(m, []))
                cr.move_to(px(g[k][0]), py(gy[k][0]))
                for a, b in zip(g[k][1:], gy[k][1:]):
                    cr.line_to(px(a), py(b))
                cr.stroke(); cr.set_dash([])
            for a, b in zip(mx, my):
                if a <= cur:
                    cr.set_source_rgb(*BG); cr.arc(px(a), py(b), 5.5, 0, 2 * math.pi); cr.fill()
                    cr.set_source_rgb(*c); cr.arc(px(a), py(b), 3.8, 0, 2 * math.pi); cr.fill()
            # legend with status
            cr.set_source_rgb(*c); cr.set_line_width(3); cr.set_dash(DASH.get(m, []))
            cr.move_to(750, ly + 18); cr.line_to(778, ly + 18); cr.stroke(); cr.set_dash([])
            txt(cr, 788, ly + 22, LABEL[m], 13.5, INK, True)
            if z0 is not None and cur >= z0:
                pop = min((cur - z0) / 0.6, 1)
                cr.set_source_rgb(*c)
                xx, yy = px(z0), py(FLOOR)
                s = 7 + 4 * (1 - pop)
                cr.move_to(xx - s, yy - s * 1.2); cr.line_to(xx + s, yy - s * 1.2); cr.line_to(xx, yy + s * 0.4); cr.close_path(); cr.fill()
                txt(cr, 788, ly + 42, f"error-free from {z0:.1f} dB", 12.5, INK)
            elif z0 is None and cur >= g[-1]:
                txt(cr, 788, ly + 42, "never decodes: nonlinear floor", 12.5, SOFT)
            else:
                b = gy[np.searchsorted(g, min(cur, g[-1])) - 1] if cur > g[0] else None
                txt(cr, 788, ly + 42, f"BER {b:.1e}" if b else "...", 12.5, SOFT)
            ly += 62
        surf.write_to_png(str(tmp / f"{f:04d}.png"))
    pal = tmp / "pal.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(tmp / "%04d.png"), "-vf", "palettegen=max_colors=160", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(tmp / "%04d.png"), "-i", str(pal), "-lavfi",
                    "paletteuse=dither=none", str(ROOT / "assets" / out)], check=True)
    print((ROOT / "assets" / out).stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
