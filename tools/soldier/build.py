"""sculpt -> decimated game mesh + baked atlas. usage: build.py <light|heavy|weapons|host|seat|vip|props> <outdir> [res]"""
import sys, os, time, numpy as np, bpy, fast_simplification, xatlas
from soldier import *; import people
which, out = sys.argv[1], sys.argv[2]; res = float(sys.argv[3]) if len(sys.argv) > 3 else .0022; heavy = which == 'heavy'
civ = which in people.PEOPLE; props = which == 'props'; loose = props or which == 'weapons'        # loose = separate objects, baked side by side
SZ = 1024 if which == 'weapons' else 2048; T0 = time.time()
def log(*a): print(round(time.time()-T0), *a, flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.use_denoising = False
b2 = lambda v: np.stack([v[:,0], -v[:,2], v[:,1]], 1)
def mesh(name, v, f):
    v = b2(v); me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co', v.astype(np.float32).ravel()); me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel().astype(np.int32)); me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, 3)); me.update(calc_edges=True); me.shade_smooth()
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o
RGB = np.array([(np.array(m[1])/255)**2.2 for m in MATS]); WEAR = np.array([{'pad':1,'dark':.6,'armor':1.2,'armor2':1,'gun':1,'gun2':.8,'helmet':.8,'boot':.8,'steel':.4,'olive':.8,'wood':.6,'metal':.5,'leather':.9,'leather2':.8,'beam':.6,'wood2':1,'boot2':.9,'ammo':1.1,'jacket':.45,'pants':.45,'rope':.5,'face':.08,'lip':0,'eye':0,'iris':0}.get(m[0], .25) for m in MATS])
def high(name, S, r, off):
    v, f, m = S.mesh(r); o = mesh(name, v, f); p = v.T + 3
    c = RGB[m]*(.80 + .40*fbm(p, 9))[:,None]*(.93 + .14*noise(p[0]*420, p[1]*420, p[2]*420))[:,None]
    if civ or props: c = people.paint(which, name[1:], v - off, m, c)
    dust = np.clip((.62 - v[:,1])/.6, 0, 1)*np.clip(fbm(p, 14)*1.9 - .75, 0, 1)*.35 if not loose and which != 'vip' else np.zeros(len(v))
    c = c*(1-dust[:,None]) + np.array([.20,.17,.135])*dust[:,None]
    for n, val in (('C', np.c_[c, np.ones(len(v))]), ('O', np.c_[np.array([x[4] for x in MATS])[m], np.clip(np.array([x[2] for x in MATS])[m]*(.88 + .24*fbm(p, 17)), .05, 1), np.array([x[3] for x in MATS])[m], np.ones(len(v))]), ('W', np.c_[WEAR[m], WEAR[m], WEAR[m], np.ones(len(v))])):
        a = o.data.color_attributes.new(n, 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', val.astype(np.float32).ravel())
    return o, len(f)
def low(S, r, tris):
    if hasattr(S, 'lines'): return people.tubes(S)
    if hasattr(S, 'bx'): return S.low()
    v, f, _ = S.mesh(r); return fast_simplification.simplify(v, f, target_count=tris, agg=4)
if which == 'weapons': parts = [('rifle', rifle(), 2600), ('rpg', rpg(), 1100), ('knife', knife(), 420), ('frag', frag(), 420)]
elif civ: parts = people.parts(which)
elif props: parts = [(n, f(), t) for n, f, t in people.PROPS]
else: parts = [('low', lower(heavy), 4600), ('up', upper(heavy), 3400), ('head', head(heavy), 3400), ('armL', arm(1, heavy)[0], 1800), ('armR', arm(-1, heavy)[0], 1800)]
HI, LO = [], []; OFF = {n: V(i*(1.6 if props else .5) if loose else 0, 0, 0) for i, (n, _, _) in enumerate(parts)}
for n, S, t in parts:
    k = {'head': .65, 'armL': .8, 'armR': .8}.get(n, 1) if not loose else {'ropes': .82, 'coil': .6, 'chair': .8, 'post': 1.4, 'ammo': .65}[n] if props else .42
    if civ: k *= {'head': .8, 'case': .7}.get(n, 1)
    rope = hasattr(S, 'lines') or hasattr(S, 'bx'); l = low(S, 0, t) if rope else None; S.shift(*OFF[n]); h, c = high('H'+n, S, res*k, OFF[n]); HI.append(h); l = (l[0] + OFF[n].astype(np.float32), l[1]) if rope else low(S, max(res*k*1.5, .0016 if which != 'weapons' else 0), t); LO.append(l); log(n, c, '->', len(l[1]))
# atlas: the head gets more texels
at = xatlas.Atlas(); co = xatlas.ChartOptions(); co.max_cost = 4; co.normal_deviation_weight = 1.2; co.straightness_weight = 2; co.max_iterations = 2; po = xatlas.PackOptions(); po.resolution = SZ; po.padding = 4; po.bilinear = True
for (v, f), (n, _, _) in zip(LO, parts): at.add_mesh((v*{'head': 2. if civ else 1.5, 'armL': 1.1, 'armR': 1.1, 'post': .3, 'chair': .7}.get(n, 1)).astype(np.float32), f.astype(np.uint32))
at.generate(co, po); UV = []
for i, (v, f) in enumerate(LO): vm, ix, uv = at[i]; assert (vm[ix] == f).all(); UV.append(uv[ix].reshape(-1, 2))
wh = np.array([at.width, at.height]); UV = np.concatenate(UV); UV = UV*wh/wh.max() if UV.max() <= 1.001 else UV/wh.max()
part = np.repeat(np.arange(len(parts)), [len(f) for _, f in LO]); base = np.cumsum([0] + [len(v) for v, _ in LO]); L = mesh('L', np.concatenate([v for v, _ in LO]), np.concatenate([f + b for (_, f), b in zip(LO, base)])); n = len(part)
L.data.uv_layers.new(name='UV').data.foreach_set('uv', UV.astype(np.float32).ravel()); print('charts', at.chart_count, 'util', at.utilization, wh)
log('uv')
# bake
hm = bpy.data.materials.new('h'); hm.use_nodes = True; nt = hm.node_tree; N = nt.nodes; N.clear(); O = N.new('ShaderNodeOutputMaterial'); E = N.new('ShaderNodeEmission'); nt.links.new(E.outputs[0], O.inputs[0])
A = {k: N.new('ShaderNodeAttribute') for k in 'COW'}
for k in A: A[k].attribute_name = k
G = N.new('ShaderNodeNewGeometry'); R = N.new('ShaderNodeMapRange'); R.inputs['From Min'].default_value = .42; R.inputs['From Max'].default_value = .60; R.inputs['To Min'].default_value = -.5; R.inputs['To Max'].default_value = 1.1; nt.links.new(G.outputs['Pointiness'], R.inputs['Value'])
X = N.new('ShaderNodeMath'); X.operation = 'MULTIPLY_ADD'; X.inputs[2].default_value = 1; nt.links.new(R.outputs[0], X.inputs[0]); nt.links.new(A['W'].outputs['Fac'], X.inputs[1])
Z = N.new('ShaderNodeVectorMath'); Z.operation = 'SCALE'; nt.links.new(A['C'].outputs['Color'], Z.inputs[0]); nt.links.new(X.outputs[0], Z.inputs['Scale'])
for h in HI: h.data.materials.append(hm)
lm = bpy.data.materials.new('l'); lm.use_nodes = True; T = lm.node_tree.nodes.new('ShaderNodeTexImage'); lm.node_tree.nodes.active = T; L.data.materials.clear(); L.data.materials.append(lm)
bpy.ops.object.select_all(action='DESELECT')
for h in HI: h.select_set(True)
L.select_set(True); bpy.context.view_layer.objects.active = L
def bake(kind, src=None, samples=1, ty='EMIT'):
    im = bpy.data.images.new(kind, SZ, SZ, alpha=False, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; T.image = im; sc.cycles.samples = samples
    if src: nt.links.new(src, E.inputs[0])
    bpy.ops.object.bake(type=ty, use_selected_to_active=True, cage_extrusion=.004 if loose else .010, max_ray_distance=.012 if loose else .03, margin=8, use_clear=True)
    a = np.zeros(SZ*SZ*4, np.float32); im.pixels.foreach_get(a); log(kind); return a.reshape(SZ, SZ, 4)[::-1,:,:3]
C = bake('C', Z.outputs[0]); ORM = bake('O', A['O'].outputs['Color']); NM = bake('N', ty='NORMAL'); w = bpy.data.worlds.new('w'); sc.world = w; w.light_settings.distance = .25; AO = bake('AO', samples=14, ty='AO')[:,:,:1]
from PIL import Image, ImageFilter
ao8 = Image.fromarray((np.clip(AO[:,:,0],0,1)*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)); AO = (np.asarray(ao8)/255.)[:,:,None]
C = np.clip(C, 0, 1)*(.28 + .72*AO**1.1); srgb = lambda c: np.where(c < .0031308, c*12.92, 1.055*np.maximum(c, 1e-9)**(1/2.4) - .055)
sv = lambda a, n, q: Image.fromarray((np.clip(a, 0, 1)*255 + .5).astype(np.uint8)).save(f'{out}/{which}_{n}.jpg', quality=q, subsampling=0 if n == 'nrm' else 2)
sv(srgb(C), 'col', 86); ORM = np.asarray(Image.fromarray((np.clip(ORM,0,1)*255).astype(np.uint8)).resize((SZ//2,)*2, Image.BOX))/255.; sv(ORM, 'orm', 86); sv(NM, 'nrm', 88)
# mesh out (unwelded per uv/normal, back to Y-up)
me = L.data; nv = len(me.vertices); co = np.zeros(nv*3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1,3); no = np.zeros(nv*3, np.float32); me.vertices.foreach_get('normal', no); no = no.reshape(-1,3)
li = np.zeros(n*3, np.int32); me.loops.foreach_get('vertex_index', li); uv = np.zeros(n*6, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1,2)
key = np.c_[li, np.round(uv*8192).astype(np.int64)]; _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); y = lambda v: np.stack([v[:,0], v[:,2], -v[:,1]], 1)
vp = np.repeat(part, 3)[first]; pos = y(co[li[first]]); 
for i, (nme, _, _) in enumerate(parts): pos[vp == i] -= OFF[nme]
np.savez(f'{out}/{which}.npz', pos=pos, nrm=y(no[li[first]]), uv=np.c_[uv[first,0], 1 - uv[first,1]], idx=inv.reshape(-1,3), part=vp, names=[p[0] for p in parts]); log('done', len(first), 'verts', n, 'tris')
