"""carmel's seal-style logo: a Monterey cypress above Carmel Beach, ringed by the package's name.
Everything is drawn here (no source images); lettering is Cinzel Bold (SIL OFL) turned into outlines. Cinzel-Bold.ttf here is
https://github.com/google/fonts/raw/main/ofl/cinzel/Cinzel%5Bwght%5D.ttf cut to wght=700:
fonttools varLib.instancer 'Cinzel[wght].ttf' wght=700 -o Cinzel-Bold.ttf
Run: python make_logo.py [font.ttf]   (writes logo.svg; pip install resvg-py to also write logo.png)"""

import math
import random
import sys
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

FONT = (
    sys.argv[1]
    if len(sys.argv) > 1
    else str(Path(__file__).with_name("Cinzel-Bold.ttf"))
)
TOP = "C-ACCELERATED RNA MATRIX ENGINE AND LIBRARY"
BOTTOM = "EST. 2026"
S, C = 960, 480  # canvas, centre
R_OUT, R_IN = 468, 360  # rope rings: the lettering band between them
R_ART = 300  # the scene is drawn for this radius ...
R_SCENE = 348  # ... and scaled up to this one
INK, CREAM, GOLD = "#161616", "#f7f0dc", "#c9a13b"
rnd = random.Random(7)
out = []


def add(s):
    out.append(s)


# ---------------------------------------------------------------- lettering
font = TTFont(FONT)
gs, cmap, upm = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm
cap = getattr(font["OS/2"], "sCapHeight", 0) or 0.73 * upm


def glyph(ch, a, b, c, d, e, f):
    pen = SVGPathPen(gs)
    gs[cmap[ord(ch)]].draw(TransformPen(pen, (a, b, c, d, e, f)))
    return pen.getCommands()


def arc_text(text, r_base, cap_px, span_deg, centre_deg, outward):
    """Glyphs upright along a circle; outward=True reads clockwise over the top, False reads left to right along the bottom."""
    adv = [gs[cmap[ord(ch)]].width for ch in text]
    track = 0.08 * upm
    total = sum(adv) + track * (len(text) - 1)
    k_fit = (
        math.radians(span_deg) * r_base / total
    )  # scale at which the text fills the span
    k = min(cap_px / cap, k_fit)  # cap_px: the tallest the band allows
    sx = min(1.0, k_fit / k)  # wide faces get squeezed, narrow ones grow taller
    width = total * k * sx
    theta = math.radians(centre_deg) - (
        width / r_base / 2 if outward else -width / r_base / 2
    )
    d = []
    for ch, w in zip(text, adv):
        half = w * k * sx / 2
        step = half / r_base
        theta += step if outward else -step
        x, y = C + r_base * math.cos(theta), C + r_base * math.sin(theta)
        rot = theta + math.pi / 2 if outward else theta - math.pi / 2
        ca, sa = math.cos(rot), math.sin(rot)
        # glyph space: centred on x, baseline y=0, y up; outward: up points away from centre
        gx, gy = k * sx, -k
        ox = -w / 2
        if ch != " ":
            d.append(
                glyph(
                    ch,
                    gx * ca,
                    gx * sa,
                    -gy * sa,
                    gy * ca,
                    x + ox * gx * ca,
                    y + ox * gx * sa,
                )
            )
        theta += (
            (step + track * k * sx / r_base)
            if outward
            else -(step + track * k * sx / r_base)
        )
    return f'<path d="{"".join(d)}" fill="{INK}"/>'


# ---------------------------------------------------------------- helpers
def rope(r, w, n=None):
    n = n or int(2 * math.pi * r / (w * 0.75))
    g = [
        f'<circle cx="{C}" cy="{C}" r="{r}" fill="none" stroke="{INK}" stroke-width="{w + 3}"/>'
    ]
    for i in range(n):
        t = 2 * math.pi * i / n
        x, y = C + r * math.cos(t), C + r * math.sin(t)
        g.append(
            f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{w * 0.62:.1f}" ry="{w * 0.36:.1f}" '
            f'transform="rotate({math.degrees(t) + 45:.1f} {x:.1f} {y:.1f})" fill="{GOLD}" stroke="#5c4310" stroke-width="1.3"/>'
        )
    return "".join(g)


def blob(cx, cy, rx, ry, n, bump=0.28, jit=0.15):
    """Scalloped cloud/foliage outline."""
    pts = []
    for i in range(n):
        t = 2 * math.pi * (i + rnd.uniform(-jit, jit)) / n
        s = 1 + rnd.uniform(-jit, jit)
        pts.append((cx + rx * s * math.cos(t), cy + ry * s * math.sin(t)))
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        vx, vy = mx - cx, my - cy
        L = math.hypot(vx, vy) or 1
        seg = math.hypot(x1 - x0, y1 - y0)
        qx, qy = mx + vx / L * seg * bump * 1.6, my + vy / L * seg * bump * 1.6
        d += f" Q{qx:.1f},{qy:.1f} {x1:.1f},{y1:.1f}"
    return d + "Z"


def hatch(x0, y0, x1, y1, n, dx, dy, w=1.4, col=INK, op=0.55):
    lines = []
    for _ in range(n):
        x, y = rnd.uniform(x0, x1), rnd.uniform(y0, y1)
        lines.append(
            f"M{x:.1f},{y:.1f}l{dx * rnd.uniform(0.6, 1.2):.1f},{dy * rnd.uniform(0.6, 1.2):.1f}"
        )
    return f'<path d="{"".join(lines)}" stroke="{col}" stroke-width="{w}" stroke-linecap="round" opacity="{op}" fill="none"/>'


O = f'stroke="{INK}" stroke-width="3" stroke-linejoin="round"'

# ---------------------------------------------------------------- scene
HZ = 498  # horizon
scene = []
A = scene.append
A(f'<rect x="0" y="0" width="{S}" height="{S}" fill="#93d2f2"/>')
A(f'<rect x="0" y="{HZ - 90}" width="{S}" height="90" fill="#bfe4f5"/>')
for cx, cy, rx, ry in [(620, 250, 62, 20), (690, 236, 40, 16), (400, 300, 44, 13)]:
    A(
        f'<path d="{blob(cx, cy, rx, ry, 9, 0.22)}" fill="#ffffff" {O.replace("3", "2")}/>'
    )
# Point Lobos headland, far right, and a low far ridge left
A(
    f'<path d="M520,{HZ} C560,{HZ - 18} 600,{HZ - 40} 650,{HZ - 46} C700,{HZ - 52} 740,{HZ - 40} 800,{HZ - 44} L800,{HZ} Z" fill="#6f9474" {O}/>'
)
A(hatch(630, HZ - 30, 780, HZ - 6, 30, -8, 6, 1.2, "#20402a", 0.6))
for x, y, s in [
    (618, HZ - 44, 1.0),
    (660, HZ - 50, 1.2),
    (705, HZ - 50, 0.9),
    (752, HZ - 46, 1.1),
]:
    A(
        f'<path d="{blob(x, y - 6 * s, 14 * s, 7 * s, 7, 0.3)}" fill="#3f6e45" stroke="{INK}" stroke-width="1.6"/>'
    )
# sea
A(f'<rect x="0" y="{HZ}" width="{S}" height="{S}" fill="#2f7fc1"/>')
A(f'<rect x="0" y="{HZ}" width="{S}" height="26" fill="#3f93cf"/>')
A(f'<line x1="0" y1="{HZ}" x2="{S}" y2="{HZ}" stroke="{INK}" stroke-width="2.5"/>')
for _ in range(60):
    x, y = rnd.uniform(380, 800), rnd.uniform(HZ + 8, 610)
    w = 8 + (y - HZ) * 0.22
    A(
        f'<path d="M{x:.0f},{y:.0f} q{w / 2:.1f},{-w / 4:.1f} {w:.1f},0" stroke="#ffffff" stroke-width="{1.2 + (y - HZ) / 80:.1f}" fill="none" stroke-linecap="round" opacity="0.85"/>'
    )
# sea stacks with foam
for x, y, s in [(700, 585, 1.0), (742, 575, 0.6)]:
    A(
        f'<path d="M{x - 28 * s},{y} L{x - 18 * s},{y - 30 * s} L{x + 2 * s},{y - 38 * s} L{x + 22 * s},{y - 22 * s} L{x + 30 * s},{y} Z" fill="#7d6a58" {O}/>'
    )
    A(hatch(x - 20 * s, y - 30 * s, x + 20 * s, y - 4, 10, 5 * s, 9 * s, 1.2))
    A(
        f'<path d="{blob(x, y + 2, 38 * s, 6 * s, 10, 0.35)}" fill="#ffffff" stroke="{INK}" stroke-width="1.5"/>'
    )
# breaking wave + foam line
A(
    f'<path d="M330,640 C420,622 520,612 620,616 C700,619 760,628 800,634 L800,668 L330,690 Z" fill="#e9f6fb" {O}/>'
)
foam = "M330,652"
for i in range(16):
    foam += f" q{15},{-14 if i % 2 else -8} 30,0"
A(f'<path d="{foam}" fill="none" stroke="#5aa6d6" stroke-width="2"/>')
# beach
A(
    f'<path d="M250,690 C400,668 560,650 800,662 L800,800 L160,800 Z" fill="#f3e2ab" {O}/>'
)
for _ in range(260):
    x, y = rnd.uniform(300, 790), rnd.uniform(672, 790)
    A(
        f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{rnd.uniform(0.8, 1.7):.1f}" fill="#a88a4a" opacity="0.7"/>'
    )
# left bluff
A(
    f'<path d="M150,520 C210,520 260,540 300,560 C350,585 390,630 410,690 C420,730 430,770 440,800 L150,800 Z" fill="#a78a6b" {O}/>'
)
A(hatch(170, 560, 400, 790, 140, 9, 13, 1.5, INK, 0.5))
for x0, y0 in [(240, 640), (310, 700), (360, 660), (200, 720)]:
    A(
        f'<path d="M{x0},{y0} l18,-6 l14,10" fill="none" stroke="{INK}" stroke-width="2"/>'
    )
# ice plant / shrubs on the bluff top
for x, y, rx, ry in [
    (175, 530, 50, 20),
    (235, 540, 46, 22),
    (300, 566, 40, 18),
    (350, 600, 34, 16),
    (385, 640, 26, 14),
]:
    A(
        f'<path d="{blob(x, y, rx, ry, 10, 0.32)}" fill="#3f9a4a" stroke="{INK}" stroke-width="2.2"/>'
    )
    A(
        hatch(
            x - rx * 0.7,
            y - ry * 0.5,
            x + rx * 0.7,
            y + ry * 0.4,
            8,
            4,
            -6,
            1.3,
            "#1d4d24",
            0.7,
        )
    )
for x, y in [(180, 522), (250, 532), (312, 558)]:
    for j in range(3):
        A(
            f'<circle cx="{x + j * 9}" cy="{y + rnd.uniform(-5, 5):.0f}" r="3" fill="#e05a9a" stroke="{INK}" stroke-width="1"/>'
        )
# Monterey cypress: twisted trunk, windswept flat canopy streaming right
trunk = "M262,548 C270,500 250,470 272,430 C288,400 300,380 296,340 L318,338 C322,380 312,410 298,440 C286,470 300,505 292,550 Z"
A(f'<path d="{trunk}" fill="#6b4a33" {O}/>')
for b in [
    "M296,360 C330,340 380,330 430,320",
    "M300,392 C340,380 390,378 450,372",
    "M290,430 C250,410 220,395 190,392",
    "M305,345 C320,310 360,290 400,278",
    "M276,440 C300,420 350,420 390,410",
]:
    A(
        f'<path d="{b}" fill="none" stroke="{INK}" stroke-width="9" stroke-linecap="round"/>'
    )
    A(
        f'<path d="{b}" fill="none" stroke="#6b4a33" stroke-width="5" stroke-linecap="round"/>'
    )
A(hatch(278, 450, 292, 530, 10, 1, 12, 1.2, INK, 0.6))
for x, y, rx, ry in [
    (210, 380, 50, 22),
    (300, 300, 70, 26),
    (390, 270, 72, 24),
    (470, 300, 64, 20),
    (440, 355, 70, 20),
    (350, 350, 58, 20),
    (540, 330, 48, 16),
    (255, 335, 50, 20),
    (410, 398, 48, 15),
    (180, 350, 34, 16),
]:
    A(
        f'<path d="{blob(x, y, rx, ry, 11, 0.3)}" fill="#2e7a3c" stroke="{INK}" stroke-width="2.6"/>'
    )
    A(
        f'<path d="{blob(x - rx * 0.15, y - ry * 0.3, rx * 0.55, ry * 0.4, 8, 0.3)}" fill="#4fa35a" opacity="0.9"/>'
    )
    A(hatch(x - rx * 0.6, y, x + rx * 0.6, y + ry * 0.6, 7, 6, 3, 1.3, "#143d1c", 0.75))
# beach grass, foreground
for x in range(300, 420, 9):
    h = rnd.uniform(18, 34)
    A(
        f'<path d="M{x},{790} q{rnd.uniform(-4, 8):.0f},{-h / 2:.0f} {rnd.uniform(4, 14):.0f},{-h:.0f}" stroke="#4d7a33" stroke-width="2.2" fill="none" stroke-linecap="round"/>'
    )

# ---------------------------------------------------------------- assemble
add(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}">'
)
add(
    f'<defs><clipPath id="scene"><circle cx="{C}" cy="{C}" r="{R_ART}"/></clipPath></defs>'
)
add(
    f'<circle cx="{C}" cy="{C}" r="{R_OUT + 10}" fill="{CREAM}" stroke="{INK}" stroke-width="3"/>'
)
k = R_SCENE / R_ART
add(f'<g transform="translate({C} {C}) scale({k:.4f}) translate({-C} {-C})"><g clip-path="url(#scene)">{"".join(scene)}</g></g>')
add(
    f'<circle cx="{C}" cy="{C}" r="{R_SCENE}" fill="none" stroke="{INK}" stroke-width="3"/>'
)
add(rope(R_OUT, 14))
add(rope(R_IN, 14))
add(arc_text(TOP, 388, 56, 290, -90, True))
add(arc_text(BOTTOM, 437, 20, 40, 90, False))
add("</svg>")

here = Path(__file__).parent
svg = "\n".join(out)
(here / "logo.svg").write_text(svg)
try:
    import resvg_py

    (here / "logo.png").write_bytes(
        bytes(resvg_py.svg_to_bytes(svg_string=svg, width=480, height=480))
    )
except ImportError:
    pass
