"""quick preview: look.py <out.png> <name> [res]"""
import sys; from models import *; from shade import build_shaders
if sys.argv[2] in ALL: V, F, N, M = ALL[sys.argv[2]]().finish()
else:  # gun+hand:x,y,z (hand offset in mm) ...
    from hands import HANDS; g, *hs = sys.argv[2].split('+'); L = [ALL[g]().finish()]
    for h in hs: n, o = h.split(':'); a = HANDS[n](); a[0] = a[0] + np.array([float(q) for q in o.split(',')])*1e-3; L.append(a)
    b = np.cumsum([0] + [len(a[0]) for a in L]); V, F, N, M = [np.concatenate([a[i] + (b[j] if i == 1 else 0) for j, a in enumerate(L)]) for i in range(4)]
me = bpy.data.meshes.new('g'); me.from_pydata(V.tolist(), [], F.tolist())
for m in SLOT: me.materials.append(m)
me.polygons.foreach_set('material_index', M); me.polygons.foreach_set('use_smooth', [True]*len(F)); me.normals_split_custom_set(N.reshape(-1,3).tolist()); o = bpy.data.objects.new('g', me); SC.collection.objects.link(o)
build_shaders(sys.argv[2].split('+')[0], preview=True)
w = bpy.data.worlds.new('w'); SC.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.35,.4,.48,1); w.node_tree.nodes['Background'].inputs[1].default_value = .5
def sun(d, e, s=.2): l = bpy.data.lights.new('l', 'SUN'); l.energy = e; l.angle = s; q = bpy.data.objects.new('l', l); q.rotation_euler = Vector(d).to_track_quat('Z','Y').to_euler(); SC.collection.objects.link(q)
sun((1,.6,1.6), 4); sun((.3,-1,.5), 1.6); sun((-1,.4,.6), 2)
c = bpy.data.cameras.new('c'); c.type = 'ORTHO'; C = bpy.data.objects.new('c', c); SC.collection.objects.link(C); SC.camera = C; lo, hi = V.min(0), V.max(0); mid = Vector((lo+hi)/2); SC.cycles.samples = 24; SC.cycles.use_denoising = False; SC.render.film_transparent = False
SC.render.resolution_x, SC.render.resolution_y = 1100, 520; SC.view_settings.view_transform = 'Standard'
for k, d in (('side',(1,0,0)),('angle',(.85,.55,.42)),('fps',(-.35,-1,.55))):
    C.location = mid + Vector(d).normalized()*3; C.rotation_euler = Vector(d).to_track_quat('Z','Y').to_euler(); c.ortho_scale = max((hi-lo)[1]*(1.05 if k == 'side' else .95), (hi-lo)[2]*2.3); SC.render.filepath = f'{sys.argv[1]}_{k}.png'; bpy.ops.render.render(write_still=True)
