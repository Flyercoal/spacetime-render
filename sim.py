"""Story + physics state for CURVATURE v2 (pure numpy, Blender coords: x,y ground, z up)."""
import math
import numpy as np

FPS = 30
DUR = 61.0
rng = np.random.default_rng(11)


def clamp(x, a=0.0, b=1.0): return np.minimum(np.maximum(x, a), b)
def ss(a, b, t):
    x = clamp((np.asarray(t, dtype=np.float64) - a) / (b - a)); return x * x * (3 - 2 * x)
def s1(a, b, t): return float(ss(a, b, t))
def lerp(a, b, k): return a + (b - a) * k
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


class Cam:
    """look-at camera; same maths is used for Blender and for 2D overlays."""
    def __init__(s, target, dist, az, el, fov=50.0, W=1080, H=1920):
        s.T = np.array(target, float)
        e, a = math.radians(el), math.radians(az)
        s.P = s.T + dist * np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])
        F = s.T - s.P; s.F = F / np.linalg.norm(F)
        R = np.cross(s.F, [0, 0, 1.0]); s.R = R / np.linalg.norm(R)
        s.U = np.cross(s.R, s.F)
        s.fov, s.W, s.H, s.dist = fov, W, H, dist
        s.f = (H / 2) / math.tan(math.radians(fov) / 2)

    def proj(s, X):
        d = np.asarray(X, float) - s.P
        z = d @ s.F
        zz = np.maximum(z, 1e-3)
        return s.W / 2 + s.f * (d @ s.R) / zz, s.H / 2 - s.f * (d @ s.U) / zz, z


# ----------------------------------------------------------------- timeline
# act weights (crossfades are done in post by blending two renders)
def acts(t):
    wB = s1(31.0, 33.0, t); wC = s1(46.0, 48.0, t)
    out = []
    if wB < 1: out.append(("A", 1 - wB))
    if wB > 0 and wC < 1: out.append(("B", wB * (1 - wC)))
    if wC > 0: out.append(("C", wC))
    return [(n, w) for n, w in out if w > 1e-3]


CAPS = [  # t0, t1, title, sub
    (0.3, 4.3, "MASS BENDS SPACE", "THE HEAVIER IT IS, THE DEEPER THE DIP"),
    (5.7, 9.0, "A STAR IGNITES", ""),
    (9.4, 13.4, "LEFTOVER GAS SPIRALS INTO A DISK", ""),
    (13.8, 21.6, "PLANETS CARVE LANES IN THE DUST", "EACH ONE DIGS ITS OWN SMALL WELL"),
    (22.4, 28.6, "EVERY ORBIT IS A FALL", "FALLING AROUND THE SUN, FOREVER"),
    (29.2, 31.8, "NOW ZOOM OUT", ""),
    (33.2, 37.2, "THE MILKY WAY", "OUR SUN IS ONE OF 100+ BILLION"),
    (37.6, 40.8, "OUTER STARS ORBIT TOO FAST", "WHITE: MEASURED · ORANGE: VISIBLE MASS ONLY"),
    (41.1, 45.4, "DARK MATTER", "UNSEEN MASS HOLDS THE GALAXY TOGETHER"),
    (48.0, 53.0, "SAGITTARIUS A*", "A BLACK HOLE · 4 MILLION SUNS"),
    (53.4, 56.8, "TOO CLOSE: A STAR IS TORN APART", ""),
    (57.2, 61.0, "GRAVITY ISN'T A PULL", "IT'S THE SHAPE OF SPACE"),
]

# ================================================================= ACT A : solar system
PL = [  # name, radius, well depth, size, colour, phase, t_form
    ("MERCURY", 7.5, 0.5, 0.36, (0.62, 0.58, 0.55), 0.3, 18.4),
    ("VENUS", 10.5, 0.9, 0.58, (0.92, 0.80, 0.58), 2.2, 19.4),
    ("EARTH", 14.0, 1.0, 0.62, (0.30, 0.52, 0.95), 4.1, 20.4),
    ("MARS", 18.0, 0.6, 0.45, (0.86, 0.42, 0.26), 5.3, 21.4),
    ("JUPITER", 26.0, 4.5, 1.7, (0.86, 0.72, 0.55), 1.0, 14.0),
    ("SATURN", 35.0, 3.2, 1.45, (0.90, 0.82, 0.62), 3.6, 15.0),
    ("URANUS", 45.0, 2.0, 1.0, (0.62, 0.85, 0.90), 5.6, 16.0),
    ("NEPTUNE", 55.0, 2.0, 0.95, (0.35, 0.50, 0.95), 2.7, 17.0),
]
NA = 90000
A = {}
A["r0"] = np.abs(rng.normal(30, 13, NA)) + 3
A["th0"] = rng.uniform(0, 2 * np.pi, NA)
A["in"] = rng.random(NA) < 0.22                      # falls into the young sun
inner = (~A["in"]) & (rng.random(NA) < 0.42)        # warm tight rings near the sun
rd = np.where(inner, rng.uniform(4.5, 16, NA), rng.uniform(17, 66, NA) ** 1.0)
ring_step = 2.7
rd = np.where(inner, np.round(rd / ring_step) * ring_step + rng.normal(0, 0.42, NA), rd + rng.normal(0, 1.0, NA))
A["rd"] = np.where(A["in"], 0.0, rd)
A["inner"] = inner
A["arm"] = rng.integers(0, 2, NA) * np.pi
A["dth"] = rng.normal(0, 0.10, NA) * np.where(inner, 1.0, 3.0)
A["z0"] = np.abs(rng.normal(0, 0.6, NA))
A["b"] = rng.uniform(0.1, 1.0, NA) ** 2.6
A["rad"] = np.clip(rng.lognormal(math.log(0.04), 0.55, NA), 0.012, 0.18)
A["gas"] = rng.random(NA) < 0.4
A["tint"] = rng.normal(0, 1, NA)
A["early"] = rng.random(NA) < 0.3
A["dth"] = np.where(A["gas"], A["dth"] * 2.2, A["dth"])
A["band"] = np.full(NA, -1)
for i, p in enumerate(PL):
    w = 1.3 + 0.12 * p[2] * 4
    A["band"][(~A["in"]) & (np.abs(A["rd"] - p[1]) < w)] = i

_TT = np.linspace(0, DUR, 6000)
_TAU = np.cumsum(0.25 + 0.75 * ss(4.0, 12.0, _TT)) * (_TT[1] - _TT[0])
def tau(t): return float(np.interp(t, _TT, _TAU))
def omega(r): return 0.9 * (14.0 / np.maximum(r, 4.0)) ** 1.5


def A_mass(t): return lerp(0.42, 1.0, s1(4.0, 5.6, t))
def A_ign(t): return s1(5.3, 5.8, t)
def planet_grow(i, t): return s1(PL[i][6], PL[i][6] + 3.0, t)
def planet_xy(i, t):
    a = PL[i][5] + omega(PL[i][1]) * tau(t)
    return PL[i][1] * math.cos(a), PL[i][1] * math.sin(a)


def A_height(t):
    m = A_mass(t)
    pls = []; prip = []
    for i in range(len(PL)):
        g = planet_grow(i, t)
        if g > 0:
            x, y = planet_xy(i, t); pls.append((x, y, PL[i][2] * g)); prip.append(PL[i][6] + 1.2)
    rip = []
    for t0, amp, sp in ((-2.0, 0.55, 9.0), (0.6, 0.45, 9.0), (2.8, 0.45, 9.0), (5.5, 1.6, 22.0)):
        if t > t0: rip.append((t0, amp, sp))

    def h(X, Y):
        r2 = X * X + Y * Y
        z = -15.0 * m / np.sqrt(1 + r2 / 30.0) + 15.0 * m / math.sqrt(1 + 260 ** 2 / 30.0)
        for px, py, d in pls:
            z = z - d / np.sqrt(1 + ((X - px) ** 2 + (Y - py) ** 2) / 2.2)
        r = np.sqrt(r2)
        for t0, amp, sp in rip:
            d = r - sp * (t - t0) - 3
            z = z + amp * math.exp(-(t - t0) / 2.2) * np.exp(-(d / 4.5) ** 2) * np.cos(d * 0.9) * clamp(r / 6)
        for (px, py, dp), tr in zip(pls, prip):
            if t > tr:
                k = t - tr; rr = np.sqrt((X - px) ** 2 + (Y - py) ** 2); d = rr - 7.0 * k - 1.5
                z = z + 0.22 * (1 + 0.15 * dp) * math.exp(-k / 1.6) * np.exp(-(d / 2.5) ** 2) * np.cos(d * 1.4)
        return z
    return h


def A_particles(t):
    h = A_height(t)
    col_k = ss(4.0, 6.0, t)
    r = np.where(A["in"], A["r0"] * (1 - col_k) ** 2 + 0.5, lerp(A["r0"], A["rd"], ss(3.8, 9.5, t)))
    sp = ss(5.0, 11.0, t)
    th_sp = A["arm"] + 2.7 * np.log(np.maximum(A["rd"], 4) / 5) + A["dth"]
    th = A["th0"] + np.where(A["in"], 0, wrap(th_sp - A["th0"]) * sp)
    th = th + np.where(A["in"], 1.8, omega(np.maximum(A["rd"], 4))) * tau(t)
    b = A["b"] * np.where(A["in"], (1 - ss(5.0, 5.7, t)) * clamp(r / 6, 0.2, 1), 1.0)
    for i in range(len(PL)):
        g = planet_grow(i, t)
        if g <= 0: continue
        sel = A["band"] == i
        a = PL[i][5] + omega(PL[i][1]) * tau(t)
        d = wrap(th[sel] - a)
        dd = d * (1 - g) ** 1.5
        th[sel] = a + dd
        # dust stretches into curved tails as it is swallowed (inner part leads, outer part trails)
        r[sel] = PL[i][1] + (r[sel] - PL[i][1]) * (1 - g) + 3.2 * g * (1 - g) * np.tanh(dd * 2.5) * (1 + 0.1 * PL[i][2])
        b[sel] *= (1 - g) ** 1.2 * (1 + 2.5 * g * (1 - g) * np.exp(-np.abs(dd) * 2))
        # neighbours are pushed away, opening a clean gap
        near = (~sel) & (np.abs(r - PL[i][1]) < 3.5 + 0.4 * PL[i][2])
        r[near] = r[near] + np.sign(r[near] - PL[i][1]) * 1.4 * g
    b = b * (1 - 0.55 * ss(22.0, 27.0, t))                   # dust clears
    X, Y = r * np.cos(th), r * np.sin(th)
    Z = h(X, Y) + lerp(A["z0"] + 0.4, 0.12 + 0.15 * A["z0"], ss(5, 10, t))
    ign = A_ign(t)
    warm = np.clip(np.where(A["inner"], 0.9, 0.05) * ign + np.where(A["in"], 0.6, 0), 0, 1)
    col = np.stack([lerp(0.80, 1.00, warm), lerp(0.86, 0.80, warm), lerp(1.00, 0.55, warm)], -1)
    Z = Z + np.where(A["gas"], A["z0"] * 0.8 * (1 - 0.6 * ss(5, 10, t)), 0)
    tj = (A["tint"] * 0.07)[:, None] * np.array([1.0, 0.2, -1.0])
    col = np.clip(col + tj, 0, 1.2)
    b = b * np.where(A["gas"], 0.32, 1.0) * lerp(0.3, 1.0, ss(4, 9, t)) * np.where(A["early"], 1.0, ss(3.6, 6.5, t))
    return np.stack([X, Y, Z], -1), A["rad"] * np.where(A["gas"], 0.6, 1.0), col, b


def A_cam(t):
    pull = s1(29.0, 33.0, t)
    d = lerp(46, 105, s1(3.5, 10, t)); d = lerp(d, 165, s1(12, 20, t)); d = lerp(d, 120, s1(22, 28, t))
    d = d * math.exp(math.log(9.0) * pull)
    az = 15 + 1.2 * t
    el = lerp(28, 36, s1(3, 12, t)); el = lerp(el, 52, s1(22, 28, t)); el = lerp(el, 72, pull)
    tz = -6 * s1(3, 8, t) * (1 - pull)
    return Cam((0, 0, tz), d, az, el)


def A_bodies(t):
    h = A_height(t); out = []
    m = A_mass(t); ign = A_ign(t)
    rs = lerp(1.35, 2.5, s1(4.2, 5.8, t))
    out.append(dict(kind="sun", pos=(0, 0, float(h(np.array(0.), np.array(0.))) + rs * 0.85), r=rs, ign=ign, name="SUN"))
    for i, p in enumerate(PL):
        g = planet_grow(i, t)
        if g <= 0: continue
        x, y = planet_xy(i, t); r = p[3] * g
        out.append(dict(kind="planet", idx=i, pos=(x, y, float(h(np.array(x), np.array(y))) + r * 0.9), r=r, name=p[0]))
    return out


def A_labels(t):
    L = []
    a = s1(0.8, 1.4, t) * (1 - s1(12.5, 13.2, t))
    L.append(("SUN", a))
    for i, p in enumerate(PL):
        t0 = p[6] + 1.5
        L.append((p[0], s1(t0, t0 + 0.6, t) * (1 - s1(t0 + 4.2, t0 + 4.9, t))))
    return dict(L)


# ================================================================= ACT B : Milky Way
NB = 60000
B = {}
pitch = math.radians(16)
br = 5 + rng.gamma(2.0, 20, NB); br = np.minimum(br, 140)
arm = rng.integers(0, 2, NB)
th = arm * np.pi + np.log(br / 5) / math.tan(pitch) + rng.normal(0, 0.16, NB) * (1 + 12 / br)
bulge = rng.random(NB) < 0.18
haze = rng.random(NB) < 0.22
br = np.where(bulge, np.abs(rng.normal(0, 10, NB)) + 0.5, br)
th = np.where(bulge | haze, rng.uniform(0, 2 * np.pi, NB), th)
B["r"], B["th0"], B["bulge"] = br, th, bulge
B["z"] = rng.normal(0, 0.5, NB) + np.where(bulge, rng.normal(0, 2.2, NB), 0)
B["b"] = rng.uniform(0.2, 1, NB) ** 2 * np.where(haze, 0.35, 1.0) * np.where(bulge, 1.4, 1.0)
B["rad"] = rng.uniform(0.12, 0.3, NB)
B_YAH_R = 70.0


def B_h(X, Y): return -60 * (1 / np.sqrt(1 + (X * X + Y * Y) / 900.0)) + 60 / math.sqrt(1 + 450 ** 2 / 900)


def B_omega(r): return 3.0 / np.maximum(r, 6)
def B_yah(t):
    a = math.log(B_YAH_R / 5) / math.tan(pitch) + 0.08 + B_omega(B_YAH_R) * (t - 31)
    x, y = B_YAH_R * math.cos(a), B_YAH_R * math.sin(a)
    return np.array([x, y, float(B_h(np.array(x), np.array(y))) + 0.5])


def B_particles(t):
    th = B["th0"] + B_omega(B["r"]) * (t - 31)
    X, Y = B["r"] * np.cos(th), B["r"] * np.sin(th)
    Z = B_h(X, Y) + B["z"] + 0.6
    warm = np.where(B["bulge"], 0.95, clamp(1 - B["r"] / 40, 0, 0.5))
    col = np.stack([lerp(0.78, 1.0, warm), lerp(0.85, 0.78, warm), lerp(1.0, 0.5, warm)], -1)
    return np.stack([X, Y, Z], -1), B["rad"], col, B["b"] * (1 + 0.6 * s1(44, 47, t) * B["bulge"])


def B_cam(t):
    k = s1(31.0, 36.0, t); dive = s1(44.2, 47.5, t)
    d = 30 * math.exp(math.log(640 / 30) * k)
    d = lerp(d, 520, s1(37, 39, t)); d = lerp(d, 60, dive ** 0.8)
    tg = lerp(B_yah(t), np.array([0, 0, -20.0]), s1(33.5, 37.5, t))
    tg = lerp(tg, np.array([0, 0, -45.0]), s1(37.0, 39.0, t) * (1 - dive))
    az = 200 + 1.6 * (t - 31)
    el = lerp(60, 48, k); el = lerp(el, 44, dive)
    return Cam(tg, d, az, el)


RC = [45.0, 70.0, 95.0, 120.0]                # rotation-curve stars
def B_trails(t):
    """returns list of (pts3d_observed, pts3d_predicted, alpha_obs, alpha_pred)."""
    a0 = s1(37.6, 38.3, t) * (1 - s1(45.0, 45.8, t))
    if a0 <= 0: return []
    grow = s1(37.8, 40.2, t)
    pred_a = s1(38.2, 38.8, t) * (1 - s1(42.0, 43.0, t))
    out = []
    phi = 4.1
    for r in RC:
        v_obs = 3.0; v_kep = 3.0 * math.sqrt(45.0 / r)
        n = 30
        for v, kind in ((v_obs, "obs"), (v_kep, "pred")):
            span = (v / r) * 16.0 * grow
            ang = phi + 0.6 * (t - 37.6) * (3.0 / r) - np.linspace(span, 0, n)
            X, Y = r * np.cos(ang), r * np.sin(ang)
            Z = B_h(X, Y) + 1.2
            out.append((kind, np.stack([X, Y, Z], -1), a0 if kind == "obs" else a0 * pred_a))
    return out


# ================================================================= ACT C : Sagittarius A*
NC = 9000
C = {}
C["r"] = 3.5 + rng.gamma(1.1, 0.8, NC); C["r"] = np.minimum(C["r"], 14)
C["th0"] = rng.uniform(0, 2 * np.pi, NC)
C["z"] = rng.normal(0, 1, NC) * 0.025 * C["r"]
C["b"] = rng.uniform(0.3, 1, NC) ** 1.5
C["rad"] = rng.uniform(0.015, 0.035, NC)
NT = 9000
T = {"s": rng.uniform(-1, 1, NT), "j": rng.normal(0, 1, (NT, 3)) * 0.08}
T_D = 54.6


def C_h(X, Y): return -26 / np.sqrt(1 + (X * X + Y * Y) / 4.0) + 26 / math.sqrt(1 + 220 ** 2 / 4.0)
ZBH = -10.0


def C_cam(t):
    k = s1(46.0, 50.0, t)
    d = lerp(140, 62, k) - 8 * s1(50, 61, t)
    el = lerp(58, 42, k)
    return Cam((0, 0, ZBH + 2.0), d, 140 + 3.0 * (t - 46), el)


SST = [(9.0, 0.62, 0.3, 1.25), (12.0, 0.4, 2.2, 0.95), (7.0, 0.75, 4.1, 1.6), (15.0, 0.3, 5.2, 0.7)]


def C_sstars(t, tail=1.7, n=44):
    out = []
    for (a, e, w, sp) in SST:
        ts = np.linspace(t - tail, t, n); M = sp * ts; E = M.copy()
        for _ in range(8): E = M + e * np.sin(E)
        xo = a * (np.cos(E) - e); yo = a * math.sqrt(1 - e * e) * np.sin(E)
        X = xo * math.cos(w) - yo * math.sin(w); Y = xo * math.sin(w) + yo * math.cos(w)
        Z = np.maximum(C_h(X, Y), ZBH) + 1.4
        out.append(np.stack([X, Y, Z], -1))
    return out


def tde_path(s):
    """parabolic approach path, parameter s (s=0 pericentre)."""
    q = 3.6
    X = q * (1 - s * s); Y = 2 * q * s
    ang = 0.9
    x = X * math.cos(ang) - Y * math.sin(ang); y = X * math.sin(ang) + Y * math.cos(ang)
    return x, y


def C_tde(t):
    """star position before disruption, stream particles after."""
    sc = (t - T_D) * 0.55          # path parameter of the star centre
    if t < T_D - 0.05:
        x, y = tde_path(np.array(sc))
        return "star", np.array([float(x), float(y), max(float(C_h(x, y)), ZBH) + 1.4])
    k = t - T_D
    s = sc + T["s"] * k * 0.55
    bound = T["s"] < 0
    x, y = tde_path(s)
    # bound half spirals in
    shrink = np.where(bound, np.exp(-np.maximum(s, 0) * 1.4), 1.0)
    rr = np.hypot(x, y) * shrink + 0.0
    ang = np.arctan2(y, x) + np.where(bound, np.maximum(s, 0) * 2.5, 0)
    x, y = rr * np.cos(ang), rr * np.sin(ang)
    P = np.stack([x, y, np.maximum(C_h(x, y), ZBH) + 1.4], -1) + T["j"] * (1 + 3 * k)
    fade = (1 - s1(58.5, 60.5, t))
    return "stream", (P, fade)


def C_particles(t):
    th = C["th0"] + 1.6 * (3.3 / C["r"]) ** 1.5 * (t - 46)
    X, Y = C["r"] * np.cos(th), C["r"] * np.sin(th)
    Z = C_h(X, Y) + C["z"] + 0.12
    warm = clamp(1.3 - C["r"] / 9, 0.25, 1)
    col = np.stack([np.ones_like(warm), lerp(0.85, 0.62, warm), lerp(0.8, 0.30, warm)], -1)
    b = C["b"] * np.where(C["r"] < 5, 0.9, 0.35)
    return np.stack([X, Y, Z], -1), C["rad"] * (1 + C["r"] / 10), col, b, th


# ================================================================= ACT T : Theia hits Earth, the Moon forms
# Inserted between 22 s and 29 s of the story; everything after it runs 7 s later.
T_IN, T_OUT, SHIFT = 21.4, 28.6, 7.0
DUR = 61.0 + SHIFT
T_IMP = 24.3
RE, RT = 1.0, 0.55                       # Earth and Theia radii
GM = 20.0
ZE = 0.0                                  # Earth centre height in the act's local frame


def T_h(X, Y, t):
    r2 = X * X + Y * Y
    z = -1.25 / np.sqrt(1 + r2 / 1.3) + 0.25 - 0.06
    if t > T_IMP:
        k = t - T_IMP; d = np.sqrt(r2) - 6.0 * k - 1.0
        z = z + 0.35 * math.exp(-k / 1.8) * np.exp(-(d / 1.8) ** 2) * np.cos(d * 1.7)
    return z


def theia_pos(t):
    """Theia falls in on a curved path and grazes Earth at T_IMP."""
    k = T_IMP - t
    ang = math.pi * 0.95 + 0.35 * k
    rr = RE + RT * 0.85 + 2.1 * k ** 1.25
    return np.array([rr * math.cos(ang), rr * math.sin(ang), ZE + 0.18 * k])


# debris: integrate once with gravity + gentle settling into a ring
ND = 26000
_dt = 1.0 / 120
_steps = int((T_OUT + 1.0 - T_IMP) / _dt) + 2
_imp = theia_pos(T_IMP - 1e-3); _n = _imp / np.linalg.norm(_imp)
_tan = np.cross([0, 0, 1.0], _n); _tan /= np.linalg.norm(_tan)
_p = np.tile(_n * RE * 1.02, (ND, 1)) + rng.normal(0, 0.08, (ND, 3))
_vr = np.abs(rng.normal(1.3, 0.9, ND)); _vt = rng.normal(5.4, 0.6, ND); _vz = rng.normal(0, 0.45, ND)
_v = _n[None] * _vr[:, None] + (-_tan)[None] * _vt[:, None] + np.array([0, 0, 1.0])[None] * _vz[:, None]
_v += rng.normal(0, 0.25, (ND, 3))
_hist = np.zeros((_steps, ND, 3), np.float32); _alive = np.ones(ND, bool); _dead_at = np.full(ND, 10 ** 9)
for i in range(_steps):
    _hist[i] = _p
    rv = np.linalg.norm(_p, axis=1, keepdims=True)
    acc = -GM * _p / np.maximum(rv, 0.6) ** 3
    vz = _v[:, 2:3]
    acc[:, 2:3] += -1.2 * vz - 1.0 * _p[:, 2:3]            # settles into the orbital plane
    rhat = _p / rv
    vrad = (_v * rhat).sum(1, keepdims=True)
    acc += -0.55 * vrad * rhat                              # damp radial motion: orbits circularise
    _v += acc * _dt; _p = _p + _v * _dt
    hit = (np.linalg.norm(_p, axis=1) < RE * 0.98) & _alive
    _dead_at[hit] = i; _alive &= ~hit
D_b = rng.uniform(0.3, 1.0, ND) ** 1.5
D_rad = np.clip(rng.lognormal(math.log(0.016), 0.5, ND), 0.006, 0.05)
MOON_R = 3.1


def T_moon(t):
    g = s1(T_IMP + 2.0, T_IMP + 4.6, t)
    a = 0.7 + (GM / MOON_R ** 3) ** 0.5 * (t - T_IMP)
    return g, np.array([MOON_R * math.cos(a), MOON_R * math.sin(a), ZE + 0.05])


def T_debris(t):
    if t < T_IMP: return None
    i = min(int((t - T_IMP) / _dt), _steps - 1)
    P = _hist[i].astype(np.float64).copy()
    vis = _dead_at > i
    g, mp = T_moon(t)
    if g > 0:   # ring material clumps into the Moon
        ang = np.arctan2(P[:, 1], P[:, 0]); ma = math.atan2(mp[1], mp[0])
        d = wrap(ang - ma); rr = np.hypot(P[:, 0], P[:, 1])
        dd = d * (1 - g) ** 1.4; rr = lerp(rr, MOON_R, g)
        P[:, 0] = rr * np.cos(ma + dd); P[:, 1] = rr * np.sin(ma + dd); P[:, 2] = lerp(P[:, 2], mp[2], g)
    k = t - T_IMP
    heat = math.exp(-k / 1.8)
    col = np.stack([np.ones(ND), np.full(ND, lerp(0.55, 0.30, heat)), np.full(ND, lerp(0.38, 0.05, heat))], -1)
    b = D_b * vis * lerp(0.35, 0.9, heat) * (1 - s1(T_IMP + 2.4, T_IMP + 5.0, t) * 0.9)
    return P, D_rad * (1 + 1.5 * heat), col, b


def T_molten(t): return 0.0 if t < T_IMP else math.exp(-(t - T_IMP) / 1.3)


def T_cam(t):
    k = s1(T_IN, 23.5, t)
    d = lerp(40, 11.5, k); d = lerp(d, 13.5, s1(T_IMP, T_IMP + 2.5, t)); d = lerp(d, 30, s1(27.2, T_OUT + 1, t))
    az = 205 + 6.0 * (t - T_IN)
    el = lerp(32, 20, k) + 6 * s1(26, 29, t)
    return Cam((0.4, 0, ZE - 0.2), d, az, el)


T_CAPS = [
    (22.4, 24.2, "THEIA, ON A COLLISION COURSE", "A MARS-SIZED WORLD"),
    (24.5, 28.5, "THE IMPACT THAT MADE THE MOON", "MOLTEN DEBRIS GATHERS INTO A NEW WORLD"),
]


def story(t):
    """(act, act-local time, weight) for virtual time t (68 s)."""
    wi, wo = s1(T_IN, T_IN + 1.0, t), s1(T_OUT, T_OUT + 1.0, t)
    if t < T_IN: return [(n, t, w) for n, w in acts(t)]
    if t < T_OUT + 1.0:
        out = []
        if wi < 1: out.append(("A", t, 1 - wi))
        if wi * (1 - wo) > 1e-3: out.append(("T", t, wi * (1 - wo)))
        if wo > 0: out.append(("A", t - SHIFT, wo))
        return out
    return [(n, t - SHIFT, w) for n, w in acts(t - SHIFT)]


CAPS_V = [c for c in CAPS if c[1] <= 22.0] + T_CAPS + [(c[0] + SHIFT, c[1] + SHIFT, c[2], c[3]) for c in CAPS if c[0] >= 22.0]
