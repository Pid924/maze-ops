"""Gloved first-person hands. Points are millimetres in gun space (X right, Y forward, Z up) around the grip top,
the hand-guard centre line or the grenade centre."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'soldier'))
import numpy as np, fast_simplification
from sdf import Sculpt, capsule, ell, field, fbm, noise, smin, torus, V as v3
from kit import IDX
mm = lambda p: tuple(np.array(p, float)*1e-3)
def chain(S, pts, rs, k=.004):
    for i in range(len(pts)-1): S.add(capsule(mm(pts[i]), mm(pts[i+1]), rs[i]*1e-3, rs[i+1]*1e-3), 0, k if i == 0 else .0025)
def hand(wrist, elbow, palm, fingers, thumb, back):
    """back = unit-ish direction out of the back of the hand"""
    G, P, A = Sculpt(), Sculpt(), Sculpt(); w, e, b = v3(*wrist), v3(*elbow), v3(*back)/np.linalg.norm(back); ax = (e-w)/np.linalg.norm(e-w)
    G.add(capsule(mm(w + ax*30), mm(w), .029, .0265), 0)
    for f in fingers: G.add(capsule(mm(w), mm(np.array(palm)*.55 + np.array(f[0])*.45), .021, .0145), 0, .016); G.add(capsule(mm(np.array(palm)*.55 + np.array(f[0])*.45), mm(f[0]), .0145, .0118), 0, .010)
    G.add(ell(mm(palm), (.026,.026,.026)), 0, .014)
    for f in fingers: chain(G, f, (11.4, 10.2, 9.2, 8.2), .006)
    G.add(capsule(mm(w), mm(thumb[0]), .020, .0165), 0, .016); chain(G, thumb, (16, 13, 11, 9.4), .010)
    for f in fingers:  # knuckle and finger pads
        a, c = np.array(f[0], float), np.array(f[1], float); P.add(ell(mm(a + b*7.5), (.0092,.0092,.0092)), 0, .004); d = (a+c)/2; o = b - (b @ (c-a))*(c-a)/((c-a) @ (c-a)); o /= np.linalg.norm(o); P.add(capsule(mm(a*.62+c*.38 + o*6.4), mm(a*.25+c*.75 + o*5.6), .0062, .0056), 0, .002)
    s0 = w + ax*6; P.add(torus(mm(w + ax*14), ax, .0262, .0052), 0, .003)
    P.add(capsule(mm(w + ax*9 + b*26), mm(w + ax*19 + b*27), .0075), 0, .003)
    A.add(capsule(mm(w + ax*10), mm(w + ax*130), .0235, .0325), 0); A.add(capsule(mm(w + ax*130), mm(e), .0325, .042), 0, .03)
    V, F, N, M = [], [], [], []; n = 0
    for S, mat, t, amp in ((G,'glove',4200,.0011), (P,'gpad',1500,0), (A,'skin',500,0)):
        if amp:
            f0 = [o for o in S.ops]; lo = np.min([o[1] for o in f0], 0); hi = np.max([o[2] for o in f0], 0)
        v, f, _ = S.mesh(.0016)
        if amp: q = v.T + 3; fn = np.zeros_like(v); c = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]]); [np.add.at(fn, f[:,i], c) for i in range(3)]; fn /= np.linalg.norm(fn, axis=1)[:,None]+1e-12; v = (v + fn*((fbm(q, 55, 2) - .5)*2*amp)[:,None]).astype(np.float32)
        v, f = fast_simplification.simplify(v, f.astype(np.int32), target_count=t, agg=3); c = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
        k = np.linalg.norm(c, axis=1) > 1e-13; f, c = f[k], c[k]; fn = np.zeros_like(v); [np.add.at(fn, f[:,i], c) for i in range(3)]; fn /= np.linalg.norm(fn, axis=1)[:,None]+1e-12
        V.append(v); F.append(f+n); N.append(fn[f]); M.append(np.full(len(f), IDX[mat])); n += len(v)
    r = [np.concatenate(a) for a in (V, F, N, M)]; print('hand tris', len(r[1]), flush=True); return r
HANDS = {
 'R_grip': lambda: hand((24,-92,-52), (62,-330,-185), (24,-44,-40), [
    [(28,-6,-12),(28,30,-10),(23,50,-11),(17,62,-12)], [(31,-10,-31),(25,24,-37),(2,30,-39),(-20,14,-40)], [(30,-17,-50),(24,16,-55),(2,22,-57),(-20,6,-57)], [(27,-25,-67),(22,8,-72),(3,14,-73),(-17,0,-73)]],
    [(12,-46,-22),(-12,-42,-7),(-25,-14,-3),(-25,10,-3)], (1,-.35,.25)),
 'L_fore': lambda: hand((-30,-86,-54), (-150,-310,-200), (-10,-22,-42), [
    [(20,26,-38),(38,32,-18),(37,35,4),(30,36,18)], [(23,6,-40),(41,10,-19),(39,12,4),(31,13,19)], [(22,-14,-40),(40,-12,-19),(38,-11,3),(31,-10,16)], [(17,-33,-39),(35,-33,-20),(35,-32,-1),(29,-31,11)]],
    [(-26,-42,-36),(-37,-14,-19),(-36,14,-1),(-32,35,10)], (-.2,0,-1)),
 'L_pistol': lambda: hand((-46,-86,-72), (-128,-315,-205), (-38,-34,-46), [
    [(-34,12,-24),(-17,42,-28),(8,46,-30),(30,34,-31)], [(-34,6,-42),(-17,37,-47),(8,41,-49),(31,28,-50)], [(-34,-2,-60),(-17,28,-65),(7,33,-67),(30,20,-68)], [(-33,-12,-77),(-17,18,-82),(6,23,-84),(27,11,-84)]],
    [(-30,-42,-24),(-36,-18,-6),(-35,12,1),(-30,36,3)], (-1,-.1,.1)),
 'R_nade': lambda: hand((42,-82,-46), (74,-320,-180), (30,-38,-12), [
    [(37,-10,20),(33,22,22),(12,40,22),(-10,38,21)], [(41,-10,1),(37,23,3),(13,42,3),(-11,40,2)], [(39,-14,-18),(34,20,-17),(11,37,-16),(-11,35,-16)], [(33,-19,-34),(27,12,-34),(7,27,-32),(-12,24,-30)]],
    [(10,-46,2),(-16,-42,12),(-34,-20,16),(-37,4,17)], (1,-.4,.2))}
