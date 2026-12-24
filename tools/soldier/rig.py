"""skeleton, skin weights, animation clips -> one GLB. usage: rig.py <builddir> <out.glb>"""
import sys, json, struct, numpy as np, fast_simplification
from soldier import *
D, OUT = sys.argv[1], sys.argv[2]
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
HL = AR[1]; guard = (K(.13,1.24,.36), rot('y', 25) @ rot('x', -50) @ rot('z', 20))
ready = lambda t: upper_pose(yaw=1.2*S_(t), pitch=.8*S_(t+.2), hy=5*S_(t), hp=1.5*S_(t+.4), gp=RB + K(0,.004*S_(t+.1),.004*S_(t)))
aim = lambda t: upper_pose(yaw=-24, pitch=7, hp=9, hr=-9, hy=-3, gp=K(-.120,1.415 + .003*S_(t),.115), gax=(K(.0,.004*S_(t+.3),1), (.05,1,0)), poleR=(-1,-.75,-.1), poleL=(.55,-1,-.1))
kn = lambda gp, fw, up, yaw, l=guard, pit=8: upper_pose(yaw=yaw, pitch=pit, hp=3, gp=gp, gax=(K(*fw), up), left=l, poleR=(-1,-.4,-.5), poleL=(1,-.7,-.2))
def blade(hand, point, edge, yaw, l=guard, pit=8):
    """knife hand: hand = fist position, point = blade direction (gun up), edge = gun forward"""
    u = nrm(point); f = nrm(K(*edge) - u*(u @ K(*edge))); G = np.array([np.cross(u, f), u, f]).T; return kn(K(*hand) - G @ GRIP, f, u, yaw, l, pit)
k0 = lambda t: blade((-.24,1.20 + .012*S_(t),.27), (.25,.35,1), (0,-1,.3), -14)
rp = lambda t, z=.0: upper_pose(yaw=-14, pitch=2, hp=2, hy=2, hr=3, gp=K(-.178,1.520 + .003*S_(t),.02 + z), gax=(K(0,.02 + .004*S_(t+.3),1), (0,1,0)), poleR=(-1,-.9,.1), poleL=(.7,-1,.1))
fr = lambda h, yaw, l, pit=4: blade(h, (0,1,.1), (0,-.1,1), yaw, l, pit)
out = (K(.22,1.40,.42), rot('y', 10) @ rot('x', -70)); n0 = lambda t: fr((-.17,1.19 + .006*S_(t),.27), -6, (K(.17,1.12,.27), rot('y', 10) @ rot('x', -25)))
CL = {'Idle': (2.4, 8, lambda t: lower_pose((.004*S_(t), -.012 - .004*S_(t+.2), 0))), 'Walk': gait(.8, .58, .90, .11, 34, .045, .014, 3), 'Run': gait(.62, .38, 1.0, .20, 55, .075, .028, 9),
 'Ready': (2.4, 12, ready), 'Aim': (1.6, 8, aim), 'Knife': (.9, 8, k0), 'Stab': seq(.55, 11, [(0, k0(0)), (.28, blade((-.34,1.38,.06), (.1,.0,1), (0,-1,.2), -34)), (.5, blade((-.03,1.36,.56), (.05,.05,1), (0,-1,.2), 24, (K(.24,1.14,.20), guard[1]), 16)), (1, k0(0))]),
 'Rpg': (2, 8, rp), 'Kick': seq(.6, 9, [(0, rp(0)), (.2, rp(0, -.06)), (1, rp(0))]),
 'Nade': (2, 8, n0), 'Throw': seq(.9, 14, [(0, n0(0)), (.35, fr((-.34,1.55,-.16), -38, out, -8)), (.55, fr((-.16,1.62,.40), 22, (K(.22,1.10,.22), out[1]), 16)), (1, n0(0))])}

# ---------------------------------------------------------------- GLB
buf = bytearray(); bv, acc = [], []; g = dict(asset=dict(version='2.0', generator='maze-ops tools/soldier'), scene=0, scenes=[dict(nodes=[0])], nodes=[], meshes=[], skins=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], animations=[])
def raw(b, target=None):
    while len(buf) % 4: buf.append(0)
    bv.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(b), **({'target': target} if target else {}))); buf.extend(b); return len(bv) - 1
def ac(a, ty, ct=5126, target=None, norm=False):
    a = np.ascontiguousarray(a); d = dict(bufferView=raw(a.tobytes(), target), componentType=ct, count=len(a), type=ty)
    if norm: d['normalized'] = True
    if ct == 5126: r = a.reshape(len(a), -1); d['min'], d['max'] = [float(v) for v in r.min(0)], [float(v) for v in r.max(0)]
    acc.append(d); return len(acc) - 1
def img(f): g['images'].append(dict(mimeType='image/jpeg', bufferView=raw(open(f, 'rb').read()))); g['textures'].append(dict(source=len(g['images'])-1, sampler=0)); return len(g['textures']) - 1
def material(n): c, o, r = [img(f'{D}/{n}_{k}.jpg') for k in ('col','orm','nrm')]; g['materials'].append(dict(name=n, pbrMetallicRoughness=dict(baseColorTexture=dict(index=c), metallicRoughnessTexture=dict(index=o)), normalTexture=dict(index=r))); return len(g['materials']) - 1
def prim(p, n, uv, idx, mat, jw=None):
    a = dict(POSITION=ac(p.astype(np.float32), 'VEC3', target=34962), NORMAL=ac(n.astype(np.float32), 'VEC3', target=34962))
    if uv is not None: a['TEXCOORD_0'] = ac(uv.astype(np.float32), 'VEC2', target=34962)
    if jw: a['JOINTS_0'] = ac(jw[0], 'VEC4', 5121, 34962); a['WEIGHTS_0'] = ac(jw[1], 'VEC4', target=34962)
    return dict(attributes=a, indices=ac(idx.astype(np.uint16).ravel()[:,None], 'SCALAR', 5123, 34963), material=mat)
def node(**k): g['nodes'].append(k); return len(g['nodes']) - 1
node(name='soldier', children=[]); B0 = 1
for i, (n, p, q) in enumerate(J): node(name=n, translation=[float(v) for v in (q - (J[p][2] if p >= 0 else 0))], children=[])
for i, (n, p, q) in enumerate(J): g['nodes'][B0 + p if p >= 0 else 0]['children'].append(B0 + i)
ibm = np.tile(np.eye(4), (len(J),1,1)); ibm[:, 3, :3] = [-q for _, _, q in J]
g['skins'].append(dict(joints=[B0 + i for i in range(len(J))], skeleton=B0, inverseBindMatrices=ac(ibm.reshape(-1,16).astype(np.float32), 'MAT4')))
def mnode(name, pr, parent, **k): g['meshes'].append(dict(name=name, primitives=[pr])); g['nodes'][parent]['children'].append(node(name=name, mesh=len(g['meshes'])-1, **k))
tris = {}
for w in ('light','heavy'):
    d = np.load(f'{D}/{w}.npz'); mnode(w, prim(d['pos'], d['nrm'], d['uv'], d['idx'], material(w), weights(d['pos'], d['part'], list(d['names']))), 0, skin=0); tris[w] = len(d['idx'])
g['materials'].append(dict(name='lens', pbrMetallicRoughness=dict(baseColorFactor=[1,.05,.03,1], metallicFactor=0))); LM = len(g['materials']) - 1
for w, h in (('lens_light', False), ('lens_heavy', True)):
    v, f = fast_simplification.simplify(*lens(h).mesh(.003)[:2], target_count=420 if h else 160); nn = np.zeros_like(v); fn = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
    for k in range(3): np.add.at(nn, f[:,k], fn)
    mnode(w, prim(v - J[ID['head']][2], nn/np.linalg.norm(nn, axis=1, keepdims=True), None, f, LM), B0 + ID['head']); tris[w] = len(f)
d = np.load(f'{D}/weapons.npz'); WM = material('weapons')
XF = {'rifle': (I, V(0,0,0)), 'rpg': (I, GRIP - V(0,-.075,.27)), 'knife': (np.array([[1,0,0],[0,0,1],[0,-1,0]]), GRIP), 'frag': (I, GRIP + V(0,.012,.004))}
for i, n in enumerate(d['names']):
    k = d['part'] == i; mp = np.cumsum(k) - 1; f = d['idx'][k[d['idx'][:,0]]]; R, t = XF[str(n)]; R = np.diag([-1,1,1]) @ R; T = GUN.T @ R  # GUN is left-handed: mirror x so the weapon is not
    mnode('W_'+str(n), prim((d['pos'][k] @ R.T + t) @ GUN, d['nrm'][k] @ T.T, d['uv'][k], mp[f], WM), B0 + ID['gun']); tris[str(n)] = len(f)
for name, (T, n, fn) in CL.items():
    ts = np.linspace(0, 1, n + 1); ps = [fn(t) for t in ts]; ti = ac((ts*T).astype(np.float32)[:,None], 'SCALAR'); A = dict(name=name, channels=[], samplers=[])
    for k in ps[0]:
        a = np.array([p[k] for p in ps]); tr = k.endswith('_t')
        if not tr:
            for i in range(1, len(a)):
                if a[i] @ a[i-1] < 0: a[i] = -a[i]
        A['samplers'].append(dict(input=ti, output=ac(a.astype(np.float32), 'VEC3' if tr else 'VEC4'), interpolation='LINEAR')); A['channels'].append(dict(sampler=len(A['samplers'])-1, target=dict(node=B0 + ID[k[:-2] if tr else k], path='translation' if tr else 'rotation')))
    g['animations'].append(A)
for nd in g['nodes']:
    if not nd.get('children', 1): nd.pop('children')
while len(buf) % 4: buf.append(0)
g['bufferViews'], g['accessors'], g['buffers'] = bv, acc, [dict(byteLength=len(buf))]; js = json.dumps(g, separators=(',',':')).encode(); js += b' '*(-len(js) % 4)
open(OUT, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(buf)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf)); print(OUT, (28+len(js)+len(buf))//1024, 'KB', tris)
