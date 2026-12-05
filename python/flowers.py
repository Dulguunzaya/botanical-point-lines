"""Flowers from pure math: every flower is a cloud of points sampled from curves and surfaces.

Each flower comes back as the same number of points (N_POINTS), sorted by height, so any
flower can morph into any other point for point. Every point also knows its head centre
and axis, which lets the studio fold it into a closed bud and open it again.
"""

import numpy as np

N_POINTS = 160_000
rng = np.random.default_rng(7)
GREEN = np.array([0.16, 0.55, 0.2])
UP = np.array([0.0, 0.0, 1.0])


# ---------- helpers ----------

def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def jitter(colors, amount=0.06):
    return np.clip(colors + rng.normal(0, amount, colors.shape), 0, 1)


def solid(color, n, amount=0.06):
    return jitter(np.tile(np.asarray(color, float), (n, 1)), amount)


def blend(a, b, m):
    m = np.asarray(m)[:, None]
    return np.asarray(a) * (1 - m) + np.asarray(b) * m


def rotate(p, yaw=0.0, tilt=0.0):
    """Tilt around X, then turn around Z."""
    ct, st = np.cos(tilt), np.sin(tilt)
    p = p @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]]).T
    cy, sy = np.cos(yaw), np.sin(yaw)
    return p @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]).T


def orient(p, direction):
    """Turn points built along +Z so that +Z points along `direction`."""
    d = unit(direction)
    return rotate(p, yaw=np.arctan2(d[1], d[0]) - np.pi / 2, tilt=-np.arccos(np.clip(d[2], -1, 1)))


def phyllotaxis(n, radius):
    """Sunflower seed spiral: each seed turns by the golden angle."""
    k = np.arange(n)
    r = radius * np.sqrt(k / n)
    a = k * np.pi * (3 - np.sqrt(5))
    return r * np.cos(a), r * np.sin(a)


def curve_points(curve, n, width):
    """Sample a parametric curve t -> (n, 3) with some thickness."""
    t = rng.random(n)
    return curve(t) + rng.normal(0, width, (n, 3))


# ---------- builder ----------

class Flower:
    def __init__(self):
        self.parts = []

    def body(self, pts, cols):
        """Stems and leaves: they grow from the ground but do not open."""
        n = len(pts)
        self.parts.append((pts, cols, pts, np.tile(UP, (n, 1)), np.zeros(n), np.zeros(n, bool)))

    def head(self, local, cols, at, facing=UP, scale=1.0, delay=0.0):
        """A blossom built at the origin facing +Z, placed at `at` facing `facing`."""
        n = len(local)
        world = orient(local * scale, facing) + at
        r = np.linalg.norm(local[:, :2], axis=1)
        r = r / (r.max() + 1e-9)
        opens = delay + (1 - r) * 0.3 + rng.random(n) * 0.08  # outer petals open first
        anchor = np.tile(np.asarray(at, float), (n, 1))
        self.parts.append((world, cols, anchor, np.tile(unit(facing), (n, 1)), opens, np.ones(n, bool)))

    def stem(self, base, top, n=3200, width=0.022, bend=0.15):
        base, top = np.asarray(base, float), np.asarray(top, float)
        side = np.cross(top - base, UP)
        side = side / (np.linalg.norm(side) + 1e-9) * bend
        pts = curve_points(lambda t: base + np.outer(t, top - base) + np.outer(np.sin(np.pi * t), side), n, width)
        self.body(pts, solid(GREEN, n, 0.07))

    def leaf(self, base, direction, length=0.9, width=0.12, n=2600):
        u, v = rng.random(n), rng.uniform(-1, 1, n)
        w = np.sin(np.pi * u) ** 0.8 * width
        local = np.column_stack([v * w, 0.08 * np.sin(np.pi * u) * length + 0.04 * v**2, u * length])
        vein = np.abs(v) < 0.08
        cols = solid(GREEN * 0.9, n, 0.05)
        cols[vein] = jitter(np.tile(GREEN * 1.35, (vein.sum(), 1)), 0.04)
        self.body(orient(local, direction) + base, np.clip(cols, 0, 1))

    def build(self, n=N_POINTS):
        cat = [np.concatenate([p[i] for p in self.parts]) for i in range(6)]
        pts, cols, anchor, axis, opens, head = cat
        raw = len(pts)
        idx = rng.choice(raw, n, replace=False) if raw >= n else np.concatenate([np.arange(raw), rng.choice(raw, n - raw)])
        pts, cols, anchor, axis, opens, head = (a[idx] for a in (pts, cols, anchor, axis, opens, head))
        if raw < n:
            pts[raw:] += rng.normal(0, 0.004, (n - raw, 3))
        order = np.argsort(pts[:, 2] + rng.normal(0, 0.03, n))
        pts, cols, anchor, axis, opens, head = (a[order] for a in (pts, cols, anchor, axis, opens, head))

        off = pts - anchor
        h = (off * axis).sum(1, keepdims=True)
        radial = off - h * axis
        length = np.linalg.norm(radial, axis=1, keepdims=True)
        bud = radial * 0.14 + axis * (h * 0.35 + length * 0.55)  # petals fold up into a closed bud

        f4 = np.float32
        return {
            "anchor": anchor.astype(f4),
            "off": off.astype(f4),
            "bud": bud.astype(f4),
            "col": np.clip(cols, 0, 1).astype(f4),
            "opens": opens.astype(f4),
            "head": head,
            "open": pts.astype(f4),
        }


# ---------- blossoms (local, facing +Z) ----------

def rose_head(n_petals=36, per=1300, inner=(0.82, 0.04, 0.1), outer=(0.96, 0.42, 0.52)):
    pts, cols = [], []
    for k in range(n_petals):
        f = k / n_petals
        ang = k * 2.39996  # golden angle spiral
        r0 = 0.06 + 0.42 * f
        u, v = rng.random(per), rng.uniform(-1, 1, per)
        a = ang + v * (0.35 + 0.95 * f)
        rr = r0 + u * (0.12 + 0.2 * f) + 0.07 * f * u**3  # outer petals curl back
        z = 0.45 * (1 - f) + u * (0.35 - 0.2 * f) - 0.28 * f * u**2 + 0.025 * np.cos(v * np.pi)
        pts.append(np.column_stack([rr * np.cos(a), rr * np.sin(a), z]))
        mix = np.clip(f * 0.55 + rng.random(per) * 0.25 + u * 0.25, 0, 1)
        cols.append(jitter(blend(inner, outer, mix), 0.05))
    return np.vstack(pts), np.vstack(cols)


def sunflower_head(seeds=7500, rays=34, per=460):
    x, y = phyllotaxis(seeds, 0.42)
    rd = np.sqrt(x**2 + y**2) / 0.42
    pts = [np.column_stack([x, y, 0.06 * (1 - rd**2) + rng.normal(0, 0.006, seeds)])]
    cols = [jitter(blend((0.18, 0.08, 0.03), (0.6, 0.32, 0.06), rd**2), 0.03)]
    for layer in range(2):
        for k in range(rays):
            a = (k + 0.5 * layer) / rays * 2 * np.pi + rng.normal(0, 0.03)
            u, v = rng.random(per), rng.uniform(-1, 1, per)
            r = 0.42 + u * 0.55
            off = v * 0.1 * np.sin(np.pi * u**0.8) / r
            z = -0.04 - 0.14 * u**2 - 0.05 * layer + 0.02 * np.sin(u * 7 + k)
            pts.append(np.column_stack([r * np.cos(a + off), r * np.sin(a + off), z]))
            cols.append(jitter(blend((1.0, 0.62, 0.05), (1.0, 0.82, 0.2), u * (1 - 0.3 * layer)), 0.05))
    return np.vstack(pts), np.vstack(cols)


def spider_lily_head(florets=7):
    pts, cols = [], []
    for _ in range(florets):
        d = rotate(UP[None], yaw=rng.uniform(0, 2 * np.pi), tilt=rng.uniform(0.3, 1.15))[0]
        base = d * 0.14
        part, pc = [curve_points(lambda t: np.outer(t, base), 120, 0.006)], [solid(GREEN, 120)]
        for j in range(6):
            a = j / 6 * 2 * np.pi + rng.normal(0, 0.1)
            t, w = rng.random(420), rng.uniform(-1, 1, 420) * 0.028
            w = w * np.sin(np.pi * t)
            petal = np.column_stack(
                [
                    0.34 * t * np.cos(a) - w * np.sin(a),
                    0.34 * t * np.sin(a) + w * np.cos(a),
                    0.22 * t - 0.4 * t**2 + 0.02 * np.sin(t * 24) * t,  # recurved, wavy edge
                ]
            )
            sa = a + 0.5
            stamen = curve_points(
                lambda t: np.column_stack([0.58 * t * np.cos(sa), 0.58 * t * np.sin(sa), 0.62 * t - 0.3 * t**2]), 260, 0.003
            )
            tip = np.array([0.58 * np.cos(sa), 0.58 * np.sin(sa), 0.32]) + rng.normal(0, 0.012, (50, 3))
            part += [petal, stamen, tip]
            pc += [solid((0.92, 0.04, 0.05), 420, 0.05), solid((1.0, 0.1, 0.07), 260, 0.05), solid((1.0, 0.82, 0.2), 50)]
        pts.append(orient(np.vstack(part), d) + base)
        cols.append(np.vstack(pc))
    return np.vstack(pts), np.vstack(cols)


def lily_head(color=(1.0, 0.95, 0.96), throat=(0.95, 0.42, 0.58)):
    pts, cols = [], []
    for j in range(6):
        a = j / 6 * 2 * np.pi + (0.5 / 6 * 2 * np.pi if j % 2 else 0)
        per = 3200
        u, v = rng.random(per), rng.uniform(-1, 1, per)
        w = (0.24 if j % 2 else 0.18) * np.sin(np.pi * u**0.7)
        r = 0.05 + 0.75 * u
        z = 0.7 * u - 0.58 * u**2.5
        off = v * w / (r + 0.1)
        pts.append(np.column_stack([r * np.cos(a + off), r * np.sin(a + off), z + 0.035 * v**2]))
        c = blend(color, throat, np.clip(1 - u * 1.5, 0, 1))
        spots = (rng.random(per) < 0.05) & (u < 0.55)
        c[spots] = (0.55, 0.08, 0.2)
        cols.append(jitter(c, 0.035))
        sa = a + np.pi / 6
        stamen = curve_points(
            lambda t: np.column_stack([0.42 * t * np.cos(sa), 0.42 * t * np.sin(sa), 0.55 * t - 0.15 * t**2]), 200, 0.003
        )
        anther = stamen[np.argmax(np.linalg.norm(stamen, axis=1))] + rng.normal(0, 0.016, (60, 3))
        pts += [stamen, anther]
        cols += [solid((0.6, 0.8, 0.4), 200), solid((0.6, 0.22, 0.08), 60)]
    return np.vstack(pts), np.vstack(cols)


def hydrangea_head(florets=280, a=(0.4, 0.45, 0.98), b=(0.78, 0.48, 0.95)):
    k = np.arange(florets) + 0.5
    phi = np.arccos(1 - k / florets * 1.35)
    th = np.pi * (1 + 5**0.5) * k
    centers = 0.55 * np.column_stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)])
    pts, cols = [], []
    for c in centers:
        petals = []
        for j in range(4):
            ang = j / 4 * 2 * np.pi
            u, v = rng.random(55) ** 0.7, rng.uniform(-1, 1, 55)
            petals.append(np.column_stack([0.075 * u * np.cos(ang + v * 0.6), 0.075 * u * np.sin(ang + v * 0.6), 0.012 * u]))
        eye = rng.normal(0, 0.008, (12, 3))
        p = np.vstack(petals + [eye])
        pts.append(orient(p, c) + c)
        m = rng.random()
        cols.append(np.vstack([solid(blend([a], [b], [m])[0], 220, 0.05), solid((1, 1, 0.9), 12)]))
    return np.vstack(pts), np.vstack(cols)


def lavender_spike(height=0.75, whorls=13):
    pts, cols = [], []
    for w in range(whorls):
        f = w / whorls
        n = 320
        ang = rng.uniform(0, 2 * np.pi, n)
        r = (0.075 - 0.035 * f) * rng.random(n) ** 0.5
        z = (f - 0.5) * height + rng.normal(0, 0.018, n)
        pts.append(np.column_stack([r * np.cos(ang), r * np.sin(ang), z]))
        cols.append(jitter(blend((0.5, 0.36, 0.9), (0.72, 0.55, 1.0), rng.random(n)), 0.05))
    return np.vstack(pts), np.vstack(cols)


# ---------- whole flowers ----------

def rose():
    fl = Flower()
    for i, (top, face) in enumerate([((0, 0, 2.4), (0, -0.35, 1)), ((0.55, 0.2, 2.0), (0.7, -0.4, 1)), ((-0.5, 0.3, 1.85), (-0.6, -0.3, 1))]):
        pal = ((0.82, 0.04, 0.1), (0.96, 0.42, 0.52)) if i != 1 else ((0.9, 0.32, 0.45), (1.0, 0.75, 0.8))
        fl.head(*rose_head(inner=pal[0], outer=pal[1]), at=top, facing=face, scale=0.78, delay=i * 0.08)
        fl.stem((0, 0, 0), top)
    fl.leaf((0.05, 0, 0.9), (1, 0.2, 0.8), 0.5, 0.16)
    fl.leaf((-0.05, 0, 1.2), (-1, 0.3, 0.9), 0.45, 0.15)
    return fl


def sunflower():
    fl = Flower()
    for i, (top, face) in enumerate([((0, 0, 2.6), (0.15, -1, 0.5)), ((0.75, 0.2, 2.05), (0.6, -1, 0.4)), ((-0.65, 0.1, 1.95), (-0.5, -1, 0.3))]):
        fl.head(*sunflower_head(), at=top, facing=face, scale=0.85, delay=i * 0.08)
        fl.stem((0, 0, 0), top, width=0.032)
    fl.leaf((0.1, 0, 1.0), (1, -0.3, 0.6), 0.75, 0.24)
    fl.leaf((-0.1, 0, 1.3), (-1, -0.2, 0.5), 0.65, 0.22)
    return fl


def spider_lily():
    fl = Flower()
    for i, top in enumerate([(0, 0, 2.4), (0.5, 0.25, 2.2), (-0.45, 0.3, 2.1)]):
        fl.head(*spider_lily_head(), at=top, facing=(top[0], top[1] - 0.3, 1), delay=i * 0.08)
        fl.stem((0, 0, 0), top, bend=0.05)
    return fl


def lily():
    fl = Flower()
    for i, (top, face) in enumerate([((0, 0, 2.3), (0.1, -1, 0.6)), ((0.65, 0.2, 1.9), (1, -0.6, 0.4)), ((-0.6, 0.2, 1.8), (-1, -0.5, 0.5))]):
        fl.head(*lily_head(), at=top, facing=face, scale=0.85, delay=i * 0.08)
        fl.stem((0, 0, 0), top)
    for s in range(6):
        a = s / 6 * 2 * np.pi
        fl.leaf((0.03 * np.cos(a), 0.03 * np.sin(a), 0.6 + 0.2 * s), (np.cos(a), np.sin(a), 0.8), 0.55, 0.06)
    return fl


def lavender():
    fl = Flower()
    for i in range(13):
        a = i / 13 * 2 * np.pi + rng.normal(0, 0.2)
        spread = 0.5 * rng.uniform(0.3, 1)
        top = np.array([spread * np.cos(a), spread * np.sin(a), rng.uniform(2.3, 2.9)])
        fl.stem((0, 0, 0), top - [0, 0, 0.4], n=1800, width=0.012, bend=0.04)
        fl.head(*lavender_spike(), at=top, facing=(top[0] * 0.3, top[1] * 0.3, 1), delay=rng.random() * 0.15)
    for s in range(9):
        a = s / 9 * 2 * np.pi
        fl.leaf((0, 0, 0.05), (np.cos(a), np.sin(a), 0.7), 0.65, 0.04)
    return fl


def hydrangea():
    fl = Flower()
    for i, (top, a, b) in enumerate([((0, 0, 2.2), (0.38, 0.45, 0.98), (0.7, 0.5, 0.98)), ((0.8, 0.3, 1.8), (0.88, 0.48, 0.85), (0.98, 0.72, 0.9))]):
        fl.head(*hydrangea_head(a=a, b=b), at=top, delay=i * 0.08)
        fl.stem((0, 0, 0), np.array(top) - [0, 0, 0.35], width=0.03)
    fl.leaf((0.05, 0, 1.2), (1, -0.4, 0.4), 0.75, 0.27)
    fl.leaf((-0.05, 0, 1.0), (-1, 0.2, 0.4), 0.75, 0.27)
    return fl


def mixed_bouquet():
    fl = Flower()
    fl.head(*rose_head(per=900), at=(0, 0, 2.5), facing=(0, -0.4, 1), scale=0.7)
    fl.head(*sunflower_head(seeds=5000, per=300), at=(0.75, 0, 2.3), facing=(0.5, -1, 0.6), scale=0.6, delay=0.05)
    fl.head(*lily_head(), at=(-0.75, 0.1, 2.2), facing=(-0.6, -1, 0.6), scale=0.6, delay=0.1)
    fl.head(*hydrangea_head(florets=180), at=(0.15, 0.65, 2.25), scale=0.6, delay=0.05)
    fl.head(*spider_lily_head(florets=5), at=(-0.35, -0.5, 2.65), facing=(-0.2, -0.5, 1), scale=0.7, delay=0.12)
    for i in range(4):
        fl.head(*lavender_spike(height=0.6), at=(0.5 - 0.3 * i, 0.9 - 0.1 * i, 2.7 + 0.1 * (i % 2)), scale=0.8, delay=0.15)
    for top in [(0, 0, 2.5), (0.75, 0, 2.3), (-0.75, 0.1, 2.2), (0.15, 0.65, 1.95), (-0.35, -0.5, 2.5), (0.2, 0.75, 2.35)]:
        fl.stem((0, 0, 0), top, n=1600)
    return fl


FLOWERS = {
    "Lily": lily,
    "Rose": rose,
    "Spider Lily": spider_lily,
    "Sunflower": sunflower,
    "Lavender": lavender,
    "Hydrangea": hydrangea,
    "Mixed Bouquet": mixed_bouquet,
}


def make(name):
    return FLOWERS[name]().build()
