"""hostage, VIP and the scene props -> one GLB. usage: rig_people.py <builddir> <out.glb>"""
import sys, numpy as np, skel, people
from skel import *
D, OUT = sys.argv[1], sys.argv[2]
JT = people.joints('host')                                # both characters share one set of joints
for s, n in ((1,'L'), (-1,'R')):
    a = JT[s]; skel.AR[s] = dict(s=a['s'], e=a['e'], w=a['w'], c=a['w'] + a['d']*.06)
    for b, k in (('arm','s'), ('fore','e'), ('hand','w')): J[ID[b+n]] = (b+n, J[ID[b+n]][1], a[k])
import glb; from glb import *
def weigh(pos, part, names):
    """like the soldiers, but the jacket reaches over the hips and has to follow the thighs"""
    o, w = weights(pos, part, ['head' if n == 'case' else n for n in names]); W = np.zeros((len(pos), len(J))); np.put_along_axis(W, o.astype(int), w, 1)
    for i, n in enumerate(names):
        k = part == i
        if n == 'case': W[k] = 0; W[k, ID['handL']] = 1
        if n == 'up':
            x, y = pos[k,0], pos[k,1]; t = sstep(.960, .800, y)*.85; L = sstep(-.12, .12, x); r = W[k]*(1-t)[:,None]; r[:, ID['thighL']] += t*L; r[:, ID['thighR']] += t*(1-L); W[k] = r
    o = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, o, 1); return o.astype(np.uint8), (w/w.sum(1, keepdims=True)).astype(np.float32)
def arms(sw, bend, yaw=0, hy=0, hp=0, pitch=0, case=False, out=0):
    """sw > 0 swings the left arm forward; the hand with the briefcase stays level"""
    P = {}; Rc = rot('y', yaw) @ rot('x', pitch); P['chest'] = quat(Rc); P['head'] = quat(Rc.T @ rot('y', hy) @ rot('x', hp))
    for s, n in ((1,'L'), (-1,'R')):
        c = case and s > 0; u = sw*s*(.35 if c else 1); Ru = Rc @ rot('x', -u) @ rot('z', s*out); Rf = Ru @ rot('x', -(bend*(.15 if c else 1)*(1 + .5*np.sign(u)*min(abs(u)/20, 1)))); Rh = rot('x', -u*.35) if c else Rf
        P['arm'+n] = quat(Rc.T @ Ru); P['fore'+n] = quat(Ru.T @ Rf); P['hand'+n] = quat(Rf.T @ Rh)
    return P
def both(low, up): T, n, f = low; return T, n, lambda t: {**f(t), **up(t)}
idle = lambda c: (3.2, 12, lambda t: {**lower_pose((.006*S_(t), -.008 - .003*S_(2*t), 0), (0, 0, 0)), **arms(1.2*S_(t+.1), 7, 1.5*S_(t), 9*S_(t+.15), 1.5*S_(2*t), .8*S_(2*t+.3), c)})
CL = {}
for w, c in (('host', False), ('vip', True)):
    CL[w+'_Idle'] = idle(c)
    CL[w+'_Walk'] = both(gait(1.0, .60, .74, .085, 30, .030, .012, 1), lambda t, c=c: arms(-19*np.cos(2*np.pi*(t-.02)), 13, 4*np.cos(2*np.pi*t), 0, 0, 2, c))
    CL[w+'_Run'] = both(gait(.62, .38, 1.0, .20, 55, .070, .028, 8), lambda t, c=c: arms(-38*np.cos(2*np.pi*(t-.02)), 62, 7*np.cos(2*np.pi*t), 0, -2, 9, c, 5))
root, B0 = skeleton('people'); tris = {}
def static(name, d, k, mat, origin): mp = np.cumsum(k) - 1; f = d['idx'][k[d['idx'][:,0]]]; mnode(name, prim(d['pos'][k] - origin, d['nrm'][k], d['uv'][k], mp[f], mat), root, translation=[float(v) for v in origin]); tris[name] = len(f)
for w in ('host', 'vip'):
    d = np.load(f'{D}/{w}.npz'); mnode(w, prim(d['pos'], d['nrm'], d['uv'], d['idx'], material(w, D), weigh(d['pos'], d['part'], list(d['names']))), root, skin=0); tris[w] = len(d['idx'])
d = np.load(f'{D}/seat.npz'); m = material('seat', D); h = d['part'] == list(d['names']).index('head'); static('seat_body', d, ~h, m, V(0,0,0)); static('seat_head', d, h, m, V(0,1.49,-.02) + people.SEAT)
d = np.load(f'{D}/props.npz'); m = material('props', D)
for i, n in enumerate(d['names']): static(str(n), d, d['part'] == i, m, people.COIL*0)
clips(CL, B0); save(OUT, tris)
