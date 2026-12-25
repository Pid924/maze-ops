"""bake.py <outdir> <gun name | hands>: model -> atlas -> baked colour / ORM / normal maps + npz"""
import sys, time; from models import *; from shade import build_shaders; import xatlas
from PIL import Image, ImageFilter
out, name = sys.argv[1:3]; T0 = time.time(); SZ = {'pistol': 1280, 'nade': 768, 'hands': 1024}.get(name, 1536)
def log(*a): print(round(time.time()-T0), *a, flush=True)
if name == 'hands':
    from hands import HANDS; parts = [(k, *f()) for k, f in HANDS.items()]
else: parts = [(name, *ALL[name]().finish())]
at = xatlas.Atlas(); co = xatlas.ChartOptions(); co.max_cost = 3; co.normal_deviation_weight = 2; co.max_iterations = 1; po = xatlas.PackOptions(); po.resolution = SZ; po.padding = 3; po.bilinear = True; po.bruteForce = False
for _, V, F, N, M in parts: at.add_mesh(V.astype(np.float32), F.astype(np.uint32))
at.generate(co, po); UV = []
for i, (_, V, F, N, M) in enumerate(parts): vm, ix, uv = at[i]; assert (vm[ix] == F).all(); UV.append(uv[ix])
UV = np.concatenate(UV); wh = np.array([at.width, at.height], float); UV = UV*wh/wh.max(); log('atlas', at.chart_count, 'util', round(at.utilization, 2), wh)
OF = [np.array([i*.7, 0, 0]) for i in range(len(parts))]; base = np.cumsum([0] + [len(p[1]) for p in parts]); V = np.concatenate([p[1] + o for p, o in zip(parts, OF)]); F = np.concatenate([p[2] + b for p, b in zip(parts, base)]); N = np.concatenate([p[3] for p in parts]); M = np.concatenate([p[4] for p in parts]); part = np.repeat(np.arange(len(parts)), [len(p[2]) for p in parts])
me = bpy.data.meshes.new('g'); me.from_pydata(V.tolist(), [], F.tolist())
for m in SLOT: me.materials.append(m)
me.polygons.foreach_set('material_index', M.astype(int)); me.polygons.foreach_set('use_smooth', [True]*len(F)); me.uv_layers.new(name='UV').data.foreach_set('uv', UV.astype(np.float32).ravel()); me.normals_split_custom_set(N.reshape(-1,3).tolist()); ob = bpy.data.objects.new('g', me); SC.collection.objects.link(ob); ob.select_set(True); bpy.context.view_layer.objects.active = ob
sh = build_shaders(name); BS = {}
for k, (t, col, r, mt, bmp, O) in sh.items():
    n = t.nodes; c = n.new('ShaderNodeCombineColor'); c.inputs[0].default_value = 1; t.links.new(r, c.inputs[1]); t.links.new(mt, c.inputs[2]); d = n.new('ShaderNodeBsdfDiffuse'); t.links.new(bmp, d.inputs['Normal']); e = n.new('ShaderNodeEmission'); T = n.new('ShaderNodeTexImage'); n.active = T; BS[k] = (t, col, c.outputs[0], d, e, O, T)
SC.cycles.use_denoising = False
def bake(kind, samples):
    im = bpy.data.images.new(kind, SZ, SZ, alpha=False, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; SC.cycles.samples = samples
    for t, col, orm, d, e, O, T in BS.values():
        T.image = im
        if kind == 'N': t.links.new(d.outputs[0], O.inputs[0])
        else: t.links.new(col if kind == 'C' else orm, e.inputs[0]); t.links.new(e.outputs[0], O.inputs[0])
    bpy.ops.object.bake(type='NORMAL' if kind == 'N' else 'EMIT', margin=6, use_clear=True); a = np.zeros(SZ*SZ*4, np.float32); im.pixels.foreach_get(a); log(kind); return a.reshape(SZ, SZ, 4)[::-1,:,:3]
C, R, Nm = bake('C', 10), bake('O', 6), bake('N', 4); srgb = lambda c: np.where(c < .0031308, c*12.92, 1.055*np.maximum(c, 1e-9)**(1/2.4) - .055)
def sv(a, n, q, sz): Image.fromarray((np.clip(a, 0, 1)*255 + .5).astype(np.uint8)).resize((sz, sz), Image.LANCZOS).save(f'{out}/{name}_{n}.jpg', quality=q, subsampling=0 if n == 'nrm' else 2)
sv(srgb(np.clip(C, 0, 1)), 'col', 87, SZ); sv(R, 'orm', 84, SZ//2); sv(Nm, 'nrm', 84, SZ*2//3)
key = np.c_[F.ravel(), np.round(UV.reshape(-1,2)*8192).astype(int), np.round(N.reshape(-1,3)*60).astype(int)]; _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); fp = np.repeat(part, 3)[first]; P = V[F.ravel()[first]] - np.array(OF)[fp]
y = lambda a: np.stack([a[:,0], a[:,2], -a[:,1]], 1); u = UV.reshape(-1,2)[first]
np.savez(f'{out}/{name}.npz', pos=y(P), nrm=y(N.reshape(-1,3)[first]), uv=np.c_[u[:,0], 1-u[:,1]], idx=inv.reshape(-1,3), part=fp, names=[p[0] for p in parts]); log('done', len(first), 'verts', len(F), 'tris')
