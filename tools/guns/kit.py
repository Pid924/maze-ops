"""Hard-surface kit on top of Blender: side profiles are traced in reference pixels, extruded, cut and bevelled.
Model space (metres): X = the gun's right, Y = forward, Z = up."""
import bpy, bmesh, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
bpy.ops.wm.read_factory_settings(use_empty=True); SC = bpy.context.scene; SC.render.engine = 'CYCLES'
# name: (sRGB, roughness, metalness, edge wear, kind)
MATS = {'camo': ((150,148,108), .62, 0, .5, 'camo'), 'poly': ((50,51,54), .62, 0, .35, 'grain'), 'rubber': ((34,35,37), .85, 0, .12, 'grain'), 'metal': ((56,57,62), .42, .55, .8, ''),
 'dark': ((17,18,20), .7, .1, .1, ''), 'barrel': ((66,68,73), .34, .8, .7, ''), 'steel': ((128,130,134), .34, .9, .4, ''), 'green': ((86,95,60), .6, .1, .6, 'grain'), 'green2': ((132,140,112), .6, .1, .5, 'grain'),
 'olive': ((82,91,52), .5, .15, .55, 'grain'), 'brass': ((196,146,62), .3, .9, .3, ''), 'copper': ((178,96,56), .32, .9, .2, ''), 'red': ((150,24,16), .12, 0, 0, ''), 'glass': ((22,30,44), .08, .3, 0, ''),
 'f_r': ((168,36,46), .7, 0, 0, ''), 'f_w': ((238,238,240), .7, 0, 0, ''), 'f_b': ((42,46,104), .7, 0, 0, ''), 'glove': ((66,68,54), .85, 0, .5, 'grain'), 'gpad': ((36,37,36), .7, 0, .5, 'grain'), 'skin': ((190,140,112), .55, 0, 0, 'skin')}
IDX = {k: i for i, k in enumerate(MATS)}
SLOT = [bpy.data.materials.new(k) for k in MATS]

def fillet(p, r, n=3):
    p = [np.array(q[:2], float) for q in p]; out = []
    for i, b in enumerate(p):
        a, c = p[i-1], p[(i+1) % len(p)]; u, v = a-b, c-b; lu, lv = np.linalg.norm(u), np.linalg.norm(v); t = min(r, lu*.45, lv*.45)
        if t < 1e-6: out.append(b); continue
        s, e = b + u/lu*t, b + v/lv*t
        for k in range(n+1): w = k/n; out.append((1-w)**2*s + 2*w*(1-w)*b + w*w*e)
    return out
def area(p): p = np.array(p); q = np.roll(p, -1, 0); return (p[:,0]*q[:,1] - q[:,0]*p[:,1]).sum()/2
class Gun:
    def __init__(g, name, ox, oy, s): g.name, g.ox, g.oy, g.s, g.obs = name, ox, oy, s, []
    def P(g, px, py): return (px - g.ox)*g.s, (g.oy - py)*g.s
    def _ob(g, bm, mat, keep=True):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces); me = bpy.data.meshes.new('m'); bm.to_mesh(me); bm.free()
        for m in SLOT: me.materials.append(m)
        me.polygons.foreach_set('material_index', [IDX[mat]]*len(me.polygons)); o = bpy.data.objects.new(g.name, me); SC.collection.objects.link(o); o['bev'] = 0.; o['seg'] = 1
        if keep: g.obs.append(o)
        return o
    def prism(g, pts, off, ax, lo, hi, mat, keep=True):
        """extrude a closed 2D outline; ax 'x': pts are (f,u); ax 'y': pts are (x,u)"""
        bm = bmesh.new(); R = [[bm.verts.new((t, a, b) if ax == 'x' else (a, t, b)) for a, b in pts] for t in (lo, hi)]; n = len(pts)
        bm.faces.new(R[0]); bm.faces.new(R[1])
        for i in range(n): bm.faces.new((R[0][i], R[0][(i+1) % n], R[1][(i+1) % n], R[1][i]))
        return g._ob(bm, mat, keep)
    def poly(g, pts, w, mat, bev=1., x=0, rnd=0, cuts=(), seg=2, keep=True):
        """pts in reference pixels, w/bev/x in mm, rnd = corner radius in pixels"""
        if bev > 2.4 and keep: return g.pillow(pts, w, mat, bev, x, rnd, cuts, seg + 1)
        q = [g.P(*p) for p in (fillet(pts, rnd) if rnd else pts)]; o = g.prism(q, 0, 'x', (x - w/2)*1e-3, (x + w/2)*1e-3, mat, keep); o['bev'] = bev*1e-3; o['seg'] = seg
        if cuts: g.cut(o, cuts)
        return o
    def pillow(g, pts, w, mat, bev, x, rnd, cuts, seg):
        """extrusion with generously rounded sides: inset copies of the outline stepped along a quarter circle"""
        p = np.array(pts, float); p = p if area(p) > 0 else p[::-1]; e = np.roll(p, -1, 0) - p; e /= np.linalg.norm(e, axis=1)[:,None]; nr = np.c_[-e[:,1], e[:,0]]; pr = np.roll(nr, 1, 0); m = nr + pr; m /= np.maximum((m*nr).sum(1), .5)[:,None]
        bev = min(bev, w*.48); th = np.linspace(0, np.pi/2, seg + 1)
        L = [(-w/2 + bev*(1-np.sin(t)), bev*(1-np.cos(t))) for t in th[::-1]]; L = L + [(-a, b) for a, b in L[::-1]]
        bm = bmesh.new(); R = []
        for a, ins in L: q = fillet(p + m*(ins*1e-3/g.s), max(rnd, .5), 3) ; R.append([bm.verts.new(((x+a)*1e-3, *g.P(*c))) for c in q])
        n = min(len(c) for c in R); assert all(len(c) == n for c in R)
        for c, d in zip(R, R[1:]):
            for i in range(n): bm.faces.new((c[i], c[(i+1) % n], d[(i+1) % n], d[i]))
        bm.faces.new(R[0]); bm.faces.new(R[-1]); o = g._ob(bm, mat)
        if cuts: g.cut(o, cuts)
        return o
    def ribs(g, a, b, n, w, mat, h=1.1, t=1.7):
        """finger grooves along the front edge a->b (pixels)"""
        a, b = np.array(a, float), np.array(b, float); d = (b-a)/np.linalg.norm(b-a); nn = np.array([-d[1], d[0]]); nn = nn if nn[0] > 0 else -nn
        for i in range(n): c = a + (b-a)*(i+.5)/n; g.poly([c+nn*h-d*t*.4, c+nn*h+d*t*.4, c-nn*2.5+d*t*.5, c-nn*2.5-d*t*.5], w, mat, .9)
    def box(g, x0, x1, y0, y1, w, mat, bev=.8, x=0, **k): return g.poly([(x0,y0),(x1,y0),(x1,y1),(x0,y1)], w, mat, bev, x, **k)
    def sect(g, prof, px0, px1, py, mat, bev=.8, cuts=()):
        """cross-section (x mm, up mm) swept forward from px0 to px1"""
        f0, u = g.P(px0, py); f1 = g.P(px1, py)[0]; o = g.prism([(a*1e-3, u + b*1e-3) for a, b in prof], 0, 'y', f0, f1, mat); o['bev'] = bev*1e-3; o['seg'] = 2
        if cuts: g.cut(o, cuts)
        return o
    def lathe(g, prof, py, mat, x=0, n=24, bev=.6, bore=0, up=0, seg=2):
        """prof = [(px, radius mm)...] turned around the forward axis"""
        u = g.P(0, py)[1] + up*1e-3; bm = bmesh.new(); th = np.linspace(0, 2*np.pi, n, endpoint=False); prof = [(g.P(p, 0)[0], r*1e-3) for p, r in prof]
        if bore: prof = prof + [(prof[-1][0], bore*1e-3), (prof[-1][0] - .012, bore*1e-3)]
        rings = [[bm.verts.new((x*1e-3 + r*np.cos(t), f, u + r*np.sin(t))) for t in th] for f, r in prof]
        for a, b in zip(rings, rings[1:]):
            for i in range(n): bm.faces.new((a[i], a[(i+1) % n], b[(i+1) % n], b[i]))
        bm.faces.new(rings[0]); bm.faces.new(rings[-1]); o = g._ob(bm, mat); o['bev'] = bev*1e-3; o['seg'] = seg
        if bore: 
            me = o.data
            for p in me.polygons:
                if all(np.hypot(me.vertices[v].co.x - x*1e-3, me.vertices[v].co.z - u) < bore*1.01e-3 for v in p.vertices): p.material_index = IDX['dark']
        return o
    def rod(g, a, b, r, mat, r2=None, n=12, bev=.5, keep=True):
        """cylinder between model points in mm (x, px, py given as reference pixels)"""
        A = Vector((a[0]*1e-3, *g.P(a[1], a[2]))); B = Vector((b[0]*1e-3, *g.P(b[1], b[2]))); d = (B-A).normalized(); h = Vector((0,0,1)) if abs(d.z) < .9 else Vector((0,1,0)); i = d.cross(h).normalized(); j = d.cross(i); bm = bmesh.new()
        R = [[bm.verts.new(c + (i*np.cos(t) + j*np.sin(t))*q*1e-3) for t in np.linspace(0, 2*np.pi, n, endpoint=False)] for c, q in ((A, r), (B, r2 or r))]
        for k in range(n): bm.faces.new((R[0][k], R[0][(k+1) % n], R[1][(k+1) % n], R[1][k]))
        bm.faces.new(R[0]); bm.faces.new(R[1]); o = g._ob(bm, mat, keep); o['bev'] = bev*1e-3; o['seg'] = 1; return o
    def pin(g, px, py, r, w, mat='metal', x=0, bev=.5, n=14, keep=True): return g.rod((x - w/2, px, py), (x + w/2, px, py), r, mat, bev=bev, n=n, keep=keep)
    def strap(g, pts, w, t, mat, bev=.7, x=0, rnd=1.5, closed=False):
        """bent flat bar following pts (pixels), t mm thick, w mm wide"""
        q = [np.array(g.P(*p)) for p in pts]; h = t*.5e-3; L, R = [], []
        if not closed and rnd:
            z = [q[0]]
            for a, b, c in zip(q, q[1:], q[2:]):
                r = rnd*g.s; u, v = a-b, c-b; k = min(r, np.linalg.norm(u)*.45, np.linalg.norm(v)*.45); s, e = b + u/np.linalg.norm(u)*k, b + v/np.linalg.norm(v)*k; z += [(1-m)**2*s + 2*m*(1-m)*b + m*m*e for m in (0,.33,.67,1)]
            q = z + [q[-1]]
        for i, b in enumerate(q):
            d0 = b - q[i-1] if i else q[1]-b; d1 = q[i+1]-b if i < len(q)-1 else b-q[i-1]; d0, d1 = d0/np.linalg.norm(d0), d1/np.linalg.norm(d1); m = d0+d1; m /= np.linalg.norm(m); n = np.array([-m[1], m[0]]); k = h/max(.4, abs(n @ np.array([-d0[1], d0[0]]))); L.append(b+n*k); R.append(b-n*k)
        o = g.prism(L + R[::-1], 0, 'x', (x-w/2)*1e-3, (x+w/2)*1e-3, mat); o['bev'] = bev*1e-3; o['seg'] = 1; return o
    def torus(g, c, n, R, r, mat, N=28, M=8):
        c, n = Vector(c)*1e-3, Vector(n).normalized(); h = Vector((0,0,1)) if abs(n.z) < .9 else Vector((0,1,0)); i = n.cross(h).normalized(); j = n.cross(i); bm = bmesh.new(); V = []
        for a in np.linspace(0, 2*np.pi, N, endpoint=False): d = i*np.cos(a) + j*np.sin(a); V.append([bm.verts.new(c + (d*(R + r*np.cos(b)) + n*r*np.sin(b))*1e-3) for b in np.linspace(0, 2*np.pi, M, endpoint=False)])
        for a in range(N):
            for b in range(M): bm.faces.new((V[a][b], V[(a+1) % N][b], V[(a+1) % N][(b+1) % M], V[a][(b+1) % M]))
        return g._ob(bm, mat)
    def cut(g, o, tools):
        """boolean-subtract tool objects (their material shows on the cut faces)"""
        bpy.ops.object.select_all(action='DESELECT') if bpy.ops.object.select_all.poll() else None
        t = tools[0]
        if len(tools) > 1:
            with bpy.context.temp_override(active_object=t, object=t, selected_objects=list(tools), selected_editable_objects=list(tools)): bpy.ops.object.join()
        m = o.modifiers.new('b', 'BOOLEAN'); m.object = t; m.solver = 'EXACT'; m.use_self = True; dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.data = me; bpy.data.objects.remove(t)
    # cutters
    def cp(g, pts, w, x=0, mat='dark', rnd=0): return g.poly(pts, w, mat, 0, x, rnd, keep=False)
    def cb(g, x0, x1, y0, y1, w, x=0, mat='dark'): return g.cp([(x0,y0),(x1,y0),(x1,y1),(x0,y1)], w, x, mat)
    def cc(g, px, py, r, w, x=0, mat='dark'): return g.pin(px, py, r, w, mat, x, keep=False)
    # stock details
    def rail(g, x0, x1, y, w=21, mat='metal', step=10.):
        """picatinny rail: y = top of the teeth"""
        g.sect([(-w*.36,-6),(w*.36,-6),(w*.36,-3.5),(w/2,-2.6),(-w/2,-2.6),(-w*.36,-3.5)][::-1], x0, x1, y, mat, .3); st = step*1e-3/g.s; p = x0 + st*.25
        while p + st*.55 < x1: g.sect([(-w/2,-2.8),(w/2,-2.8),(w/2,-1.2),(w*.40,0),(-w*.40,0),(-w/2,-1.2)], p, p + st*.55, y, mat, .3); p += st
    def grip(g, pts, w=30, mat='poly', ribs=True):
        o = g.poly(pts, w, mat, 8, rnd=1.2, seg=4); return o
    def finish(g, cull=True):
        dg = bpy.context.evaluated_depsgraph_get()
        for o in g.obs:
            if o['bev'] > 0:
                m = o.modifiers.new('bev', 'BEVEL'); m.width = o['bev']; m.segments = o['seg']; m.limit_method = 'ANGLE'; m.angle_limit = np.radians(32); m.use_clamp_overlap = True; m.harden_normals = False; m.miter_outer = 'MITER_ARC' if False else 'MITER_SHARP'
            for p in o.data.polygons: p.use_smooth = True
            n = o.modifiers.new('wn', 'WEIGHTED_NORMAL'); n.weight = 60; n.keep_sharp = True
        dg = bpy.context.evaluated_depsgraph_get(); V, F, N, M, S = [], [], [], [], []; b = 0; si = 0
        for o in g.obs:
            e = o.evaluated_get(dg); me = e.to_mesh(); me.calc_loop_triangles(); nv = len(me.vertices); co = np.zeros(nv*3); me.vertices.foreach_get('co', co); nt = len(me.loop_triangles); t = np.zeros(nt*3, int); me.loop_triangles.foreach_get('vertices', t); lp = np.zeros(nt*3, int); me.loop_triangles.foreach_get('loops', lp); cn = np.zeros(len(me.loops)*3); me.corner_normals.foreach_get('vector', cn); mi = np.zeros(nt, int); me.loop_triangles.foreach_get('material_index', mi)
            V.append(co.reshape(-1,3)); F.append(t.reshape(-1,3) + b); N.append(cn.reshape(-1,3)[lp].reshape(-1,3,3)); M.append(mi); S.append(np.full(nt, si)); b += nv; si += 1; e.to_mesh_clear()
        V, F, N, M, S = [np.concatenate(a) for a in (V, F, N, M, S)]; A = np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]], V[F[:,2]]-V[F[:,0]]), axis=1); k = A > 1e-10; F, N, M, S = F[k], N[k], M[k], S[k]
        if cull:  # drop triangles that no outside viewer can see
            T = BVHTree.FromPolygons(V.tolist(), F.tolist()); rng = np.random.default_rng(1); D = rng.normal(size=(40,3)); D /= np.linalg.norm(D, axis=1)[:,None]; keep = np.zeros(len(F), bool); W = np.array([[1/3,1/3,1/3],[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]]); fn = np.cross(V[F[:,1]]-V[F[:,0]], V[F[:,2]]-V[F[:,0]]); fn /= np.linalg.norm(fn, axis=1)[:,None]
            for i in range(len(F)):
                P = W @ V[F[i]] + fn[i]*2e-5; d = D*np.where(D @ fn[i] < 0, -1, 1)[:,None]
                keep[i] = any(T.ray_cast(Vector(p), Vector(q))[0] is None for q in d for p in P)
            F, N, M, S = F[keep], N[keep], M[keep], S[keep]
        u, inv = np.unique(F, return_inverse=True); V = V[u]; F = inv.reshape(-1,3)
        for o in g.obs: bpy.data.objects.remove(o)
        g.obs = []; print(g.name, 'tris', len(F), 'verts', len(V), flush=True); return V, F, N, M
