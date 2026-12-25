"""skeleton, skin weights, animation clips -> one GLB. usage: rig.py <builddir> <out.glb>"""
import sys, json, struct, numpy as np, fast_simplification
from skel import *; from glb import *
D, OUT = sys.argv[1], sys.argv[2]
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

_, B0 = skeleton('soldier')
tris = {}
for w in ('light','heavy'):
    d = np.load(f'{D}/{w}.npz'); mnode(w, prim(d['pos'], d['nrm'], d['uv'], d['idx'], material(w, D), weights(d['pos'], d['part'], list(d['names']))), 0, skin=0); tris[w] = len(d['idx'])
g['materials'].append(dict(name='lens', pbrMetallicRoughness=dict(baseColorFactor=[1,.05,.03,1], metallicFactor=0))); LM = len(g['materials']) - 1
for w, h in (('lens_light', False), ('lens_heavy', True)):
    v, f = fast_simplification.simplify(*lens(h).mesh(.003)[:2], target_count=420 if h else 160); nn = np.zeros_like(v); fn = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
    for k in range(3): np.add.at(nn, f[:,k], fn)
    mnode(w, prim(v - J[ID['head']][2], nn/np.linalg.norm(nn, axis=1, keepdims=True), None, f, LM), B0 + ID['head']); tris[w] = len(f)
d = np.load(f'{D}/weapons.npz'); WM = material('weapons', D)
XF = {'rifle': (I, V(0,0,0)), 'rpg': (I, GRIP - V(0,-.075,.27)), 'knife': (np.array([[1,0,0],[0,0,1],[0,-1,0]]), GRIP), 'frag': (I, GRIP + V(0,.012,.004))}
for i, n in enumerate(d['names']):
    k = d['part'] == i; mp = np.cumsum(k) - 1; f = d['idx'][k[d['idx'][:,0]]]; R, t = XF[str(n)]; R = np.diag([-1,1,1]) @ R; T = GUN.T @ R  # GUN is left-handed: mirror x so the weapon is not
    mnode('W_'+str(n), prim((d['pos'][k] @ R.T + t) @ GUN, d['nrm'][k] @ T.T, d['uv'][k], mp[f], WM), B0 + ID['gun']); tris[str(n)] = len(f)
clips(CL, B0); save(OUT, tris)
