"""assets/hero.gif: a cross-section of the ocean. Light leaves the shore, travels along a cable on
the sea floor through its repeaters, and arrives as a smeared constellation that the learned
equaliser pulls back into sixteen clean points. The two constellations are real outputs of the
pipeline (results/constellations_*.npz): the linear receiver (CDC) and learned DBP (42 steps) at +2 dBm after 10,020 km."""
import sys, pathlib, subprocess, math
import numpy as np
import cairocffi as cairo

ROOT = pathlib.Path(__file__).resolve().parents[1]
W, H = 1200, 480
rng = np.random.default_rng(4)


def lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(len(a)))


def ease(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def seabed(x):
    return 395 + 22 * math.sin(x / 170) + 10 * math.sin(x / 61 + 1.3) - 40 * math.exp(-((x - 120) / 120) ** 2) - 45 * math.exp(-((x - 1080) / 110) ** 2)


def cable_y(x):
    return seabed(x) - 6


def draw(cr, f, N, cdc, good):
    t = f / N
    # water
    g = cairo.LinearGradient(0, 0, 0, H)
    g.add_color_stop_rgb(0, 0.05, 0.27, 0.38)
    g.add_color_stop_rgb(0.25, 0.03, 0.14, 0.24)
    g.add_color_stop_rgb(1, 0.01, 0.03, 0.07)
    cr.set_source(g); cr.paint()
    # light rays from the surface
    for i in range(6):
        x0 = 120 + i * 190 + 30 * math.sin(f / 30 + i)
        rg = cairo.LinearGradient(0, 0, 0, 320)
        rg.add_color_stop_rgba(0, 0.6, 0.9, 1, 0.07)
        rg.add_color_stop_rgba(1, 0.6, 0.9, 1, 0.0)
        cr.set_source(rg)
        cr.move_to(x0 - 20, 0); cr.line_to(x0 + 20, 0); cr.line_to(x0 + 90, 320); cr.line_to(x0 + 30, 320); cr.close_path(); cr.fill()
    # marine snow
    for p in SNOW:
        y = (p[1] + f * p[2]) % H
        cr.set_source_rgba(0.8, 0.9, 1, p[3])
        cr.arc(p[0] + 4 * math.sin(f / 20 + p[0]), y, p[4], 0, 2 * math.pi); cr.fill()
    # sea floor
    cr.move_to(0, H)
    for x in range(0, W + 1, 6):
        cr.line_to(x, seabed(x))
    cr.line_to(W, H); cr.close_path()
    sg = cairo.LinearGradient(0, 330, 0, H)
    sg.add_color_stop_rgb(0, 0.09, 0.13, 0.16); sg.add_color_stop_rgb(1, 0.03, 0.05, 0.07)
    cr.set_source(sg); cr.fill()
    # cable
    xs = np.arange(60, 860, 4)
    cr.set_line_width(3); cr.set_source_rgba(0.35, 0.45, 0.5, 0.9)
    cr.move_to(xs[0], cable_y(xs[0]))
    for x in xs[1:]:
        cr.line_to(x, cable_y(x))
    cr.stroke()
    # pulse travelling (loops through the first 70% of the clip)
    tp = ease(min(1, t / 0.62))
    xp = 60 + tp * 800
    cr.set_line_width(3); cr.set_source_rgba(0.13, 0.83, 0.93, 0.85)
    cr.move_to(xs[0], cable_y(xs[0]))
    for x in xs[xs <= xp][1:]:
        cr.line_to(x, cable_y(x))
    cr.stroke()
    for k in range(1, 14):
        xr = 60 + k * 800 / 14
        lit = xr <= xp
        for r, a in ((10, 0.15), (5, 0.9)):
            cr.set_source_rgba(*(lerp((0.4, 0.45, 0.5), (0.98, 0.75, 0.25), 1.0 if lit else 0.0)), a if lit else a * 0.4)
            cr.arc(xr, cable_y(xr) - 2, r, 0, 2 * math.pi); cr.fill()
    if tp < 1:
        for r, a in ((28, 0.08), (16, 0.2), (8, 0.6), (4, 1)):
            cr.set_source_rgba(0.6, 0.97, 1, a)
            cr.arc(xp, cable_y(xp) - 2, r, 0, 2 * math.pi); cr.fill()
    # receiver panel
    px, py, ps = 1000, 210, 230
    cr.set_source_rgba(0.02, 0.06, 0.1, 0.75)
    cr.rectangle(px - ps / 2, py - ps / 2, ps, ps); cr.fill()
    cr.set_source_rgba(0.13, 0.83, 0.93, 0.5); cr.set_line_width(1.5)
    cr.rectangle(px - ps / 2, py - ps / 2, ps, ps); cr.stroke()
    arrive = ease((t - 0.6) / 0.08)
    clean = ease((t - 0.74) / 0.16)
    if arrive > 0:
        n = int(2500 * arrive)
        pts = cdc[:n] * (1 - clean) + good[:n] * clean
        col = lerp((0.98, 0.45, 0.40), (0.13, 0.83, 0.93), clean)
        cr.set_source_rgba(*col, 0.45)
        sc = ps / 2 / 1.5
        for z in pts:
            if abs(z.real) < 1.45 and abs(z.imag) < 1.45:
                cr.rectangle(px + z.real * sc - 1, py - z.imag * sc - 1, 2, 2)
        cr.fill()
    label = "after 10,020 km" if clean < 0.5 else "after learned DBP"
    txt(cr, px, py + ps / 2 + 24, label, 15, (0.85, 0.92, 0.96), center=True)
    # title
    txt(cr, 48, 78, "ABYSS", 64, (0.95, 0.98, 1.0), bold=True)
    txt(cr, 50, 112, "deep learning for 10,000 km of submarine fibre", 20, (0.62, 0.84, 0.9))
    txt(cr, 50, 138, "learned backpropagation · neural equalisers · LDPC waterfall curves", 14, (0.5, 0.65, 0.72))


def txt(cr, x, y, s, size, color, bold=False, center=False):
    cr.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)
    xb, yb, w, h, *_ = cr.text_extents(s)
    cr.set_source_rgb(*color)
    cr.move_to(x - (w / 2 + xb if center else 0), y)
    cr.show_text(s)


SNOW = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.2, 0.7), rng.uniform(0.05, 0.25), rng.uniform(0.6, 1.6)) for _ in range(140)]

if __name__ == "__main__":
    z = np.load(ROOT / "results" / sys.argv[1])
    cdc, good = z["CDC"][0], z["LDBP-42"][0]
    N = 150
    tmp = pathlib.Path("/tmp/hero_frames"); tmp.mkdir(exist_ok=True)
    for p in tmp.glob("*.png"):
        p.unlink()
    for f in range(N + 40):
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        draw(cairo.Context(surf), min(f, N), N, cdc, good)
        surf.write_to_png(str(tmp / f"{f:04d}.png"))
    pal = tmp / "pal.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(tmp / "%04d.png"), "-vf", "palettegen=max_colors=200", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", str(tmp / "%04d.png"), "-i", str(pal), "-lavfi", "paletteuse=dither=sierra2_4a", str(ROOT / "assets" / "hero.gif")], check=True)
    print((ROOT / "assets" / "hero.gif").stat().st_size / 1e6, "MB")
