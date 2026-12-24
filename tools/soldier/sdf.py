"""Small signed-distance sculpting kit: primitives are combined into a Sculpt, then meshed with marching cubes.
Axes: Y up, +Z forward, +X = the character's left. Units: metres."""
import numpy as np
from skimage.measure import marching_cubes

V = lambda *a: np.array(a, dtype=np.float64)
def nrm(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25
def smax(a, b, k): return -smin(-a, -b, k)
def sstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def frame(z, up=(0, 1, 0)):
    """rows = local axes (x,y,z) for a given forward z"""
    z = nrm(z); x = np.cross(up, z); x = nrm(x); return np.array([x, np.cross(z, x), z])
def rot(ax, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return {'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), 'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), 'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[ax]

_rng = np.random.default_rng(5); _lat = _rng.random((32, 32, 32)).astype(np.float32)
def noise(x, y, z):
    xi, yi, zi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32), np.floor(z).astype(np.int32)
    fx, fy, fz = x - xi, y - yi, z - zi
    fx, fy, fz = [f * f * (3 - 2 * f) for f in (fx, fy, fz)]
    g = lambda a, b, c: _lat[(xi + a) & 31, (yi + b) & 31, (zi + c) & 31]
    l = lambda a, b, t: a + (b - a) * t
    return l(l(l(g(0,0,0), g(1,0,0), fx), l(g(0,1,0), g(1,1,0), fx), fy), l(l(g(0,0,1), g(1,0,1), fx), l(g(0,1,1), g(1,1,1), fx), fy), fz)
def fbm(p, f, o=3):
    s, a = 0, .5
    for i in range(o): s = s + a * noise(p[0] * f + i * 7.3, p[1] * f + i * 3.1, p[2] * f + i * 5.7); f *= 2.03; a *= .5
    return s / (1 - .5 ** o)

# ---- primitives: each returns (fn(p)->d, lo, hi); p is a tuple of 3 arrays
def capsule(a, b, ra, rb=None):
    a, b = V(*a), V(*b); rb = ra if rb is None else rb; ab = b - a; L2 = ab @ ab; R = max(ra, rb)
    def f(p):
        q = [p[i] - a[i] for i in range(3)]; t = np.clip((q[0]*ab[0] + q[1]*ab[1] + q[2]*ab[2]) / L2, 0, 1)
        return np.sqrt(sum((q[i] - ab[i]*t)**2 for i in range(3))) - (ra + (rb - ra) * t)
    return f, np.minimum(a, b) - R, np.maximum(a, b) + R
def ell(c, r, M=None):
    c, r = V(*c), V(*r); M = np.eye(3) if M is None else M
    def f(p):
        q = [p[i] - c[i] for i in range(3)]; l = [(M[k][0]*q[0] + M[k][1]*q[1] + M[k][2]*q[2]) for k in range(3)]
        k0 = np.sqrt(sum((l[k]/r[k])**2 for k in range(3))); k1 = np.sqrt(sum((l[k]/r[k]**2)**2 for k in range(3))) + 1e-9
        return k0 * (k0 - 1) / k1
    e = np.abs(M.T) @ r; return f, c - e, c + e
def box(c, h, M=None, r=.005):
    c, h = V(*c), V(*h); M = np.eye(3) if M is None else M; r = min(r, h.min()*.95)
    def f(p):
        q = [p[i] - c[i] for i in range(3)]; l = [np.abs(M[k][0]*q[0] + M[k][1]*q[1] + M[k][2]*q[2]) - h[k] + r for k in range(3)]
        return np.sqrt(sum(np.maximum(v, 0)**2 for v in l)) + np.minimum(np.maximum(np.maximum(l[0], l[1]), l[2]), 0) - r
    e = np.abs(M.T) @ h; return f, c - e, c + e
def cyl(a, b, R, r=.002, inner=0):
    a, b = V(*a), V(*b); ax = nrm(b - a); H = np.linalg.norm(b - a) / 2; c = (a + b) / 2
    def f(p):
        q = [p[i] - c[i] for i in range(3)]; h = q[0]*ax[0] + q[1]*ax[1] + q[2]*ax[2]
        rad = np.sqrt(np.maximum(sum(v*v for v in q) - h*h, 0)); dx = rad - R + r; dy = np.abs(h) - H + r
        d = np.sqrt(np.maximum(dx, 0)**2 + np.maximum(dy, 0)**2) + np.minimum(np.maximum(dx, dy), 0) - r
        return np.maximum(d, inner - rad) if inner else d
    e = np.abs(ax) * H + R * np.sqrt(np.maximum(1 - ax**2, 0)); return f, c - e, c + e
def torus(c, n, R, r):
    c, n = V(*c), nrm(n)
    def f(p):
        q = [p[i] - c[i] for i in range(3)]; h = q[0]*n[0] + q[1]*n[1] + q[2]*n[2]
        return np.sqrt((np.sqrt(np.maximum(sum(v*v for v in q) - h*h, 0)) - R)**2 + h*h) - r
    return f, c - R - r, c + R + r
def path(pts, r):
    ps = [capsule(pts[i], pts[i+1], r) for i in range(len(pts) - 1)]
    def f(p):
        d = ps[0][0](p)
        for q in ps[1:]: d = np.minimum(d, q[0](p))
        return d
    return f, np.min([q[1] for q in ps], 0), np.max([q[2] for q in ps], 0)
def cut(prim, *planes, k=.003):
    """keep the side where each plane fn(p) <= 0"""
    f0, lo, hi = prim
    def f(p):
        d = f0(p)
        for g in planes: d = smax(d, g(p), k)
        return d
    return f, lo, hi
def field(f, lo, hi): return f, V(*lo), V(*hi)

class Sculpt:
    def __init__(s): s.ops = []
    def add(s, prim, mat, k=0., sub=False):
        f, lo, hi = prim; s.ops.append((f, np.asarray(lo, float), np.asarray(hi, float), k, mat, sub)); return s
    def shift(s, x, y, z):
        t = V(x, y, z); s.ops = [((lambda p, f=f: f((p[0]-t[0], p[1]-t[1], p[2]-t[2]))), lo + t, hi + t, k, m, b) for f, lo, hi, k, m, b in s.ops]; return s
    def at(s, P):
        """distance and material at points P (n,3)"""
        d = np.full(len(P), .06, np.float32); m = np.zeros(len(P), np.int16)
        for f, lo, hi, k, mat, sub in s.ops:
            i = np.where(np.all((P > lo - .03) & (P < hi + .03), 1))[0]
            if not len(i): continue
            q = f((P[i,0], P[i,1], P[i,2]))
            if sub: h = -q > d[i] - .0008; n = smax(d[i], -q, k)
            else: h = q < d[i]; n = smin(d[i], q, k)
            if mat >= 0: m[i[h]] = mat
            d[i] = n
        return d, m
    def mesh(s, res):
        lo = np.min([o[1] for o in s.ops if not o[5]], 0) - 4*res; hi = np.max([o[2] for o in s.ops if not o[5]], 0) + 4*res
        n = np.ceil((hi - lo) / res).astype(int) + 1; D = np.full(n, .06, np.float32); ax = [lo[i] + np.arange(n[i]) * res for i in range(3)]
        for f, l, h, k, mat, sub in s.ops:
            a = np.clip(np.floor((l - .02 - lo) / res).astype(int), 0, n); b = np.clip(np.ceil((h + .02 - lo) / res).astype(int) + 1, 0, n)
            if np.any(b <= a): continue
            sl = tuple(slice(a[i], b[i]) for i in range(3))
            p = np.meshgrid(*[ax[i][sl[i]].astype(np.float32) for i in range(3)], indexing='ij', sparse=True)
            p = [np.broadcast_to(v, tuple(b - a)) for v in p]
            q = f(p).astype(np.float32); D[sl] = smax(D[sl], -q, k) if sub else smin(D[sl], q, k)
        v, t, nn, _ = marching_cubes(D, 0, spacing=(res,)*3); v = v + lo
        return v.astype(np.float32), t.astype(np.int32), s.at(v)[1]
