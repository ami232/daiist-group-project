"""SVG maps: airport positions, curved routes, planes. Coordinates come from data_prep/make_map_data.py."""

import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GOLD, SKY, GREEN, RED, AMBER, WHITE = "#f2a900", "#6cace4", "#3ddc97", "#ff5a6e", "#ffb020", "#ffffff"
# A plane pointing along +x, centred on 0,0, about 20 units long.
PLANE = ("M10,0 C10,-1 9,-1.6 7,-1.6 L2,-1.6 L-3,-8 L-5.5,-8 L-2.2,-1.6 L-6.5,-1.6 L-8.5,-4.2 L-10,-4.2 "
         "L-9,0 L-10,4.2 L-8.5,4.2 L-6.5,1.6 L-2.2,1.6 L-5.5,8 L-3,8 L2,1.6 L7,1.6 C9,1.6 10,1 10,0 Z")


@lru_cache
def airports() -> pd.DataFrame:
    return pd.read_csv(ROOT / "app_data" / "airports.csv").set_index("code")


@lru_cache
def us_path() -> str:
    return (ROOT / "app_data" / "us_states_path.txt").read_text()


def xy(code: str) -> tuple[float, float] | None:
    a = airports()
    return (float(a.at[code, "x"]), float(a.at[code, "y"])) if code in a.index else None


def is_inset(code: str) -> bool:
    a = airports()
    if code not in a.index:
        return False
    lat, lon = float(a.at[code, "lat"]), float(a.at[code, "lon"])
    return lat > 50 or lon < -150 or (lat < 24.5 and lon > -70)


def city(code: str) -> str:
    a = airports()
    return str(a.at[code, "city"]).split(",")[0] if code in a.index else code


def control(p, q, bend=0.2, away=None):
    """Control point of a quadratic curve from p to q, bowed by `bend`: north, or away from the point `away`."""
    mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
    nx, ny = -(q[1] - p[1]), q[0] - p[0]
    if away is None:
        if ny > 0:
            nx, ny = -nx, -ny
    elif (mx + nx * 0.1 - away[0]) ** 2 + (my + ny * 0.1 - away[1]) ** 2 < (mx - nx * 0.1 - away[0]) ** 2 + (my - ny * 0.1 - away[1]) ** 2:
        nx, ny = -nx, -ny
    return mx + nx * bend, my + ny * bend


def arc(p, q, bend=0.2, away=None) -> str:
    c = control(p, q, bend, away)
    return f"M{p[0]:.1f},{p[1]:.1f} Q{c[0]:.1f},{c[1]:.1f} {q[0]:.1f},{q[1]:.1f}"


def point_on(p, q, t, bend=0.2, away=None):
    """Position and heading (degrees) at fraction t along arc(p, q, bend, away)."""
    c = control(p, q, bend, away)
    x = (1 - t) ** 2 * p[0] + 2 * (1 - t) * t * c[0] + t ** 2 * q[0]
    y = (1 - t) ** 2 * p[1] + 2 * (1 - t) * t * c[1] + t ** 2 * q[1]
    dx = 2 * (1 - t) * (c[0] - p[0]) + 2 * t * (q[0] - c[0])
    dy = 2 * (1 - t) * (c[1] - p[1]) + 2 * t * (q[1] - c[1])
    return x, y, math.degrees(math.atan2(dy, dx))


def viewbox(points, pad=0.18, min_w=230.0, aspect=0.56) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    w = max(w * (1 + 2 * pad), min_w, h * (1 + 2 * pad) / aspect)
    h = w * aspect
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2 - h * 0.04
    return cx - w / 2, cy - h / 2, w, h


def svg_open(vb, extra_defs="") -> str:
    x, y, w, h = vb
    s = w / 700
    return (f'<svg viewBox="{x:.1f} {y:.1f} {w:.1f} {h:.1f}" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="Open Sans, Helvetica, Arial, sans-serif">'
            f'<defs><radialGradient id="sea" cx="50%" cy="40%" r="75%"><stop offset="0" stop-color="#16169a"/>'
            f'<stop offset="1" stop-color="#07074a"/></radialGradient>'
            f'<filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="{2.2 * s:.2f}" result="b"/>'
            f'<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>{extra_defs}</defs>'
            f'<rect x="{x - w}" y="{y - h}" width="{w * 3}" height="{h * 3}" fill="url(#sea)"/>'
            f'<path d="{us_path()}" fill="#1f1fa8" fill-opacity=".55" stroke="#ffffff" stroke-opacity=".13" stroke-width="{0.7 * s:.2f}"/>')


def plane(x, y, angle, s, color=WHITE, size=1.0) -> str:
    return (f'<g transform="translate({x:.1f},{y:.1f}) rotate({angle:.0f}) scale({0.75 * s * size:.3f})">'
            f'<path d="{PLANE}" fill="{color}" stroke="#07074a" stroke-width="1"/></g>')


def moving_plane(path: str, s, begin=0.0, dur=3.0, color=WHITE) -> str:
    return (f'<g opacity="0"><set attributeName="opacity" to="1" begin="{begin}s" fill="freeze"/>'
            f'<path d="{PLANE}" transform="scale({0.8 * s:.3f})" fill="{color}" stroke="#07074a" stroke-width="1"/>'
            f'<animateMotion dur="{dur}s" begin="{begin}s" fill="freeze" rotate="auto" path="{path}" '
            f'keyPoints="0;1" keyTimes="0;1" calcMode="spline" keySplines=".45 0 .55 1"/></g>')


def airport_marker(code, s, hub=False, label=True, sub=None, anchor="start", color=WHITE) -> str:
    p = xy(code)
    if p is None:
        return ""
    x, y = p
    out = []
    if hub:
        out.append(f'<circle cx="{x}" cy="{y}" r="{5 * s:.1f}" fill="none" stroke="{GOLD}" stroke-width="{1.5 * s:.2f}">'
                   f'<animate attributeName="r" values="{5 * s:.1f};{16 * s:.1f}" dur="2.2s" repeatCount="indefinite"/>'
                   f'<animate attributeName="opacity" values="1;0" dur="2.2s" repeatCount="indefinite"/></circle>')
    out.append(f'<circle cx="{x}" cy="{y}" r="{(5.5 if hub else 4) * s:.1f}" fill="{GOLD if hub else color}" '
               f'stroke="#07074a" stroke-width="{1.4 * s:.2f}"/>')
    if label:
        dx = (9 if anchor == "start" else -9) * s
        out.append(f'<text x="{x + dx:.1f}" y="{y - 3 * s:.1f}" fill="#fff" font-size="{14 * s:.1f}" font-weight="800" '
                   f'text-anchor="{anchor}" paint-order="stroke" stroke="#07074a" stroke-width="{3 * s:.1f}">{code}</text>')
        if sub:
            out.append(f'<text x="{x + dx:.1f}" y="{y + 11 * s:.1f}" fill="#fff" fill-opacity=".75" font-size="{10.5 * s:.1f}" '
                       f'text-anchor="{anchor}" paint-order="stroke" stroke="#07074a" stroke-width="{3 * s:.1f}">{sub}</text>')
    return "".join(out)


def tag(x, y, text, s, color, anchor="middle") -> str:
    w = (len(text) * 6.6 + 14) * s
    left = x - w / 2 if anchor == "middle" else x
    return (f'<g><rect x="{left:.1f}" y="{y - 10 * s:.1f}" width="{w:.1f}" height="{18 * s:.1f}" rx="{9 * s:.1f}" fill="{color}"/>'
            f'<text x="{left + w / 2:.1f}" y="{y + 3.2 * s:.1f}" fill="#07074a" font-size="{11 * s:.1f}" font-weight="800" '
            f'text-anchor="middle">{text}</text></g>')


# --- The network: hub-and-spoke routes of the demo set -----------------------------

def network_map(connections: pd.DataFrame, hubs=("ORD", "DEN")) -> str:
    """Every route in the demo set as gold spokes from the hubs (the empty state of the desk)."""
    vb = (60, -10, 860, 530)
    s = vb[2] / 700
    parts = [svg_open(vb)]
    seen = set()
    for hub in hubs:
        h = xy(hub)
        sub = connections[connections["hub"] == hub]
        for code in sorted(set(sub["in_origin"]) | set(sub["out_dest"])):
            p = xy(code)
            if p is None or is_inset(code):  # Alaska, Hawaii and the Caribbean sit in insets: left out here
                continue
            seen.add(code)
            parts.append(f'<path d="{arc(h, p, 0.16)}" fill="none" stroke="{GOLD}" stroke-opacity=".55" '
                         f'stroke-width="{1.1 * s:.2f}"/>')
    for code in seen - set(hubs):
        p = xy(code)
        parts.append(f'<circle cx="{p[0]}" cy="{p[1]}" r="{2.4 * s:.1f}" fill="#fff" fill-opacity=".85"/>')
    for hub in hubs:
        parts.append(airport_marker(hub, s * 1.25, hub=True, sub=city(hub)))
    parts.append("</svg>")
    return ('<div class="cr-map">' + "".join(parts) +
            '<div class="caption">United domestic connections · Chicago O\'Hare &amp; Denver'
            f'<span>{len(seen)} airports in the demo set · pick a late inbound flight above to see its plan</span></div></div>')
