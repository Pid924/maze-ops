"""skeleton, skin weights and posing, shared by rig.py (soldiers) and rig_people.py (hostage and VIP)"""
import numpy as np
from soldier import *
AR = {s: arm(s, False)[1] for s in (1, -1)}
mirx = lambda v, s: v if s > 0 else mir(v)
J = [('hips', -1, V(0,.95,0)), ('chest', 0, V(0,1.06,0)), ('head', 1, V(0,1.47,-.012))]
for s, n in ((1,'L'), (-1,'R')): b = len(J); a = AR[s]; J += [('arm'+n, 1, a['s']), ('fore'+n, b, a['e']), ('hand'+n, b+1, a['w'])]
for s, n in ((1,'L'), (-1,'R')): b = len(J); J += [('thigh'+n, 0, mirx(HIP, s)), ('shin'+n, b, mirx(KNEE, s)), ('foot'+n, b+1, mirx(ANK, s))]
J.append(('gun', 1, RB)); ID = {j[0]: i for i, j in enumerate(J)}

def weights(pos, part, names):
    W = np.zeros((len(pos), len(J)))
    x, y, z = pos.T
    for i, n in enumerate(names):
        k = np.where(part == i)[0]; X, Y, P = x[k], y[k], pos[k]
        if n == 'head': w = sstep(1.42, 1.50, Y); W[k, ID['head']] = w; W[k, ID['chest']] = 1 - w
        elif n == 'up': w = sstep(1.00, 1.11, Y); W[k, ID['chest']] = w; W[k, ID['hips']] = 1 - w
        elif n == 'low':
            ch = sstep(1.03, 1.13, Y); W[k, ID['chest']] = ch; L = sstep(-.018, .018, X)
            th = np.maximum(sstep(.935, .815, Y), sstep(.17,.19,np.abs(X))*sstep(.935,.90,Y))
            for s, m, sd in ((1,'L',L), (-1,'R',1-L)):
                hh, kn, an = mirx(HIP,s), mirx(KNEE,s), mirx(ANK,s); d = nrm(an - hh); t = (P - kn) @ d
                sh = sstep(-.055, .055, t); ft = sstep(.225, .165, Y)
                W[k, ID['thigh'+m]] = (1-ch)*th*sd*(1-sh); W[k, ID['shin'+m]] = (1-ch)*th*sd*sh*(1-ft); W[k, ID['foot'+m]] = (1-ch)*th*sd*sh*ft
            W[k, ID['hips']] = (1-ch)*(1-th)
        else:
            s = 1 if n == 'armL' else -1; m = n[-1]; a = AR[s]; u, f = nrm(a['e']-a['s']), nrm(a['w']-a['e'])
            sh = sstep(-.05, .05, (P - a['s']) @ u); el = sstep(-.05, .05, (P - a['e']) @ nrm(u + f)); wr = sstep(-.022, .012, (P - a['w']) @ f)*(np.linalg.norm(P - a['c'], axis=1) < .16)
            W[k, ID['chest']] = (1-sh)*(1-el); W[k, ID['arm'+m]] = sh*(1-el); W[k, ID['fore'+m]] = el*(1-wr); W[k, ID['hand'+m]] = el*wr
    o = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, o, 1); return o.astype(np.uint8), (w/w.sum(1, keepdims=True)).astype(np.float32)

# ---------------------------------------------------------------- posing (global rotations -> local quaternions)
I = np.eye(3)
def quat(R):
    t = np.trace(R); q = np.array([1+R[0,0]-R[1,1]-R[2,2], 1-R[0,0]+R[1,1]-R[2,2], 1-R[0,0]-R[1,1]+R[2,2], 1+t]); i = np.argmax(q); s = np.sqrt(q[i])*2
    if i == 3: v = [(R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s, s/4]
    elif i == 0: v = [s/4, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s, (R[2,1]-R[1,2])/s]
    elif i == 1: v = [(R[0,1]+R[1,0])/s, s/4, (R[1,2]+R[2,1])/s, (R[0,2]-R[2,0])/s]
    else: v = [(R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, s/4, (R[1,0]-R[0,1])/s]
    v = np.array(v); return v/np.linalg.norm(v)
def bend(a, b, c):  # frame whose z runs a->b, x is the bend normal
    n = nrm(np.cross(b - a, c - b)); z = nrm(b - a); return np.array([n, np.cross(z, n), z])
def two_bone(a, w, pole, rest):
    (ra, rb, rc) = rest; L1, L2 = np.linalg.norm(rb-ra), np.linalg.norm(rc-rb); e = ik(a, w, pole, L1, L2); d = w - a; L = np.linalg.norm(d)
    if L > (L1+L2)*.999: w = a + d/L*(L1+L2)*.999
    n0, n1 = nrm(np.cross(rb-ra, rc-rb)), nrm(np.cross(e-a, w-e)); f = lambda n, z: np.array([n, np.cross(nrm(z), n), nrm(z)])
    return f(n1, e-a).T @ f(n0, rb-ra), f(n1, w-e).T @ f(n0, rc-rb)
def upper_pose(yaw=0, pitch=0, roll=0, hy=0, hp=0, hr=0, gp=RB, gax=None, left=None, poleR=(-1,-.55,-.38), poleL=(1,-.55,-.38)):
    """gax = (forward, up) of the gun in body space; left=(wrist position, rotation) frees the left hand"""
    P = {}; Rc = rot('y', yaw) @ rot('x', pitch) @ rot('z', roll); c = J[1][2]; T = lambda p: c + Rc @ (p - c); P['chest'] = quat(Rc)
    P['head'] = quat(Rc.T @ (rot('y', hy) @ rot('x', hp) @ rot('z', hr)))
    if gax is None: Rg = I
    else: f = nrm(gax[0]); u = nrm(V(*gax[1]) - f*(f @ V(*gax[1]))); Rg = np.array([np.cross(f, u), u, f]).T @ GUN  # GUN's x row points to the gun's right, so the target frame's does too
    gp = V(*gp); P['gun'] = quat(Rc.T @ Rg); P['gun_t'] = Rc.T @ (gp - c) + c - c
    for s, n in ((1,'L'), (-1,'R')):
        a = AR[s]; Rh = Rg; w = gp + Rg @ (a['w'] - RB)
        if s > 0 and left: w, Rh = V(*left[0]), left[1]
        Ru, Rf = two_bone(T(a['s']), w, V(*(poleL if s > 0 else poleR)), (a['s'], a['e'], a['w'])); P['arm'+n] = quat(Rc.T @ Ru); P['fore'+n] = quat(Ru.T @ Rf); P['hand'+n] = quat(Rf.T @ Rh)
    return P
def lower_pose(hip=(0,0,0), hr=(0,0,0), feet=None):
    P = {}; Rh = rot('y', hr[1]) @ rot('x', hr[0]) @ rot('z', hr[2]); h0 = J[0][2]; hp = h0 + V(*hip); P['hips'] = quat(Rh); P['hips_t'] = hp
    for s, n in ((1,'L'), (-1,'R')):
        a, k, f = mirx(HIP,s), mirx(KNEE,s), mirx(ANK,s); off, fp = (feet or {}).get(n, ((0,0,0), 0)); A = hp + Rh @ (a - h0)
        Rt, Rs = two_bone(A, f + V(*off), V(s*.22, 0, 1), (a, k, f)); Rf = rot('x', fp); P['thigh'+n] = quat(Rh.T @ Rt); P['shin'+n] = quat(Rt.T @ Rs); P['foot'+n] = quat(Rs.T @ Rf)
    return P
S_ = lambda t: np.sin(2*np.pi*t)
def step(ph, stance, travel, lift, pitch):
    ph %= 1
    if ph < stance: u = ph/stance; return (0, .012*max(0, (u-.75)/.25)*2, travel*(.5-u)), -10*max(0, 1-u*6) + pitch*.6*max(0, (u-.7)/.3)
    u = (ph-stance)/(1-stance); e = u*u*(3-2*u); return (0, lift*np.sin(np.pi*u)**.9 + .024*(1-u), travel*(-.5+e)), pitch*.6*(1-u)**2*1.6 - 10*u**3
def gait(T, stance, travel, lift, pitch, drop, bob, lean):
    def f(t):
        F = {n: step(t + o, stance, travel, lift, pitch) for n, o in (('L',0), ('R',.5))}
        return lower_pose((.012*S_(t+.1), -drop + bob*np.cos(4*np.pi*(t - stance/2 + .25)), 0), (lean, 4*S_(t+.25), 1.5*S_(t)), {n: ((-.02 if n=='L' else .02, v[0][1], v[0][2]), v[1]) for n, v in F.items()})
    return T, 20, f
K = lambda *a: V(*a)
def lerp_pose(a, b, u):
    o = {}
    for k in a:
        if k.endswith('_t'): o[k] = a[k]*(1-u) + b[k]*u
        else: q = b[k] if a[k] @ b[k] > 0 else -b[k]; q = a[k]*(1-u) + q*u; o[k] = q/np.linalg.norm(q)
    return o
def seq(T, n, keys):  # keys [(time 0..1, pose)]
    def f(t):
        for (t0, a), (t1, b) in zip(keys, keys[1:]):
            if t <= t1 + 1e-9: u = (t-t0)/(t1-t0); return lerp_pose(a, b, u*u*(3-2*u))
        return keys[-1][1]
    return T, n, f
