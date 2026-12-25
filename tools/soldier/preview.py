import sys, time, numpy as np, bpy
from soldier import *; import people
who = next((a[2:] for a in sys.argv if a[2:] in people.PEOPLE), None)
heavy = '--heavy' in sys.argv; res = float(sys.argv[1]); out = sys.argv[2]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
def put(name, S, res, M4=None, glow=None, paint=None):
    t = time.time(); v, f, m = S.mesh(res)
    if M4 is not None: v = M4(v)
    print(name, len(v), len(f), round(time.time()-t,1), flush=True)
    v = np.stack([v[:,0], -v[:,2], v[:,1]], 1); me = bpy.data.meshes.new(name); me.from_pydata([], [], []); me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel()); me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel().astype(np.int32)); me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, 3)); me.update(calc_edges=True); me.shade_smooth()
    c = np.array([np.append((np.array(x[1])/255)**2.2, 1) for x in MATS])[m]; tint = {1: (.105,.135,.235), .5: (.25,.26,.235), 0: (1,1,1)} if not heavy else {1: (.15,.155,.17), .5: (.16,.16,.17), 0: (1,1,1)}
    c[:,:3] *= np.array([tint[x[4]] for x in MATS])[m]
    if paint is not None: w = np.stack([v[:,0], v[:,2], -v[:,1]], 1); c[:,:3] = people.paint(who, name, w, m, c[:,:3])
    a = me.color_attributes.new('C', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', c.ravel().astype(np.float32)); r = me.attributes.new('R', 'FLOAT', 'POINT'); r.data.foreach_set('value', np.array([x[2] for x in MATS], np.float32)[m]); r = me.attributes.new('MT', 'FLOAT', 'POINT'); r.data.foreach_set('value', np.array([x[3] for x in MATS], np.float32)[m])
    mt = bpy.data.materials.new(name); mt.use_nodes = True; n = mt.node_tree; b = n.nodes['Principled BSDF']
    if glow: b.inputs['Emission Color'].default_value = (*glow, 1); b.inputs['Emission Strength'].default_value = 3; b.inputs['Base Color'].default_value = (*glow, 1)
    else:
        for an, inp, k in (('C','Base Color','Color'),('R','Roughness','Fac'),('MT','Metallic','Fac')): q = n.nodes.new('ShaderNodeAttribute'); q.attribute_name = an; n.links.new(q.outputs[k], b.inputs[inp])
    me.materials.append(mt); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o
gw = lambda v: RB + v @ GUN
if who:
    for n, S, _ in people.parts(who):
      if '--headonly' not in sys.argv or n == 'head' or (n == 'up' and who == 'vip'): put(n, S, res*(.45 if n == 'head' else .8), paint=1)
    if who == 'seat' and '--headonly' not in sys.argv:
        for n, f, _ in people.PROPS: put(n, f() if n != 'coil' else f().shift(*people.COIL), res*(.5 if n in ('ropes','coil') else 1), paint=1)
else:
  put('low', lower(heavy), res); put('up', upper(heavy), res); put('head', head(heavy), res*.7); put('lens', lens(heavy), res*.6, glow=(1,.05,.03) if not heavy else (.35,.2,1))
for s in (1,-1) if not who else (): put('arm', arm(s, heavy)[0], res*.8)
if not who: put('rifle', rifle(), res*.6, gw)
import math
def light(loc, e, size, col=(1,1,1)):
    l = bpy.data.lights.new('l','AREA'); l.energy = e; l.size = size; l.color = col; o = bpy.data.objects.new('l', l); o.location = loc; sc.collection.objects.link(o); import mathutils; o.rotation_euler = (mathutils.Vector((0,0,1.1)) - o.location).to_track_quat('-Z','Y').to_euler()
light((-1.6,-2.2,2.9), 90, 1, (.85,1,1)); light((2.2,-1.4,2.6), 70, 1, (.85,.75,1)); light((0,2.4,2.6), 90, 1); light((0,-3.5,1.4), 25, 2)
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.05,.05,.06,1)
sc.render.engine = 'CYCLES'; sc.cycles.samples = 24; sc.cycles.use_denoising = False; sc.view_settings.view_transform = 'AgX'
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.lens = 85
import mathutils
views = {'f': ((.0,-4.9,1.15),(0,0,.95),(520,1000)), 'q': ((-3.1,-3.8,1.4),(0,0,.95),(520,1000)), 'b': ((2.6,4.2,1.5),(0,0,.95),(520,1000)), 's': ((-4.9,-.3,1.15),(0,0,.95),(520,1000)), 'H': ((-.25,-1.25,1.72),(0,0,1.655),(760,760)), 'I': ((-1.25,-.1,1.72),(0,0,1.655),(760,760)), 'h': ((-.35,-1.9,1.60),(0,0,1.45),(760,760))}
if who == 'seat': views = {k: (tuple(np.array(p)+[0,0,-.35 if k in 'fqbs' else -.405]), tuple(np.array(t)+[0,.13 if k in 'HI' else 0,-.35 if k in 'fqbs' else -.405]), r) for k, (p, t, r) in views.items()}
for k in (sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 'fqh'):
    p, t, r = views[k]; co.location = p; co.rotation_euler = (mathutils.Vector(t) - mathutils.Vector(p)).to_track_quat('-Z','Y').to_euler(); sc.render.resolution_x, sc.render.resolution_y = r; sc.render.filepath = f'{out}_{k}.png'; bpy.ops.render.render(write_still=True)
