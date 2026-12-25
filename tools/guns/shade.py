"""Procedural surface: camouflage, grain, edge wear and dirt, used for previews and for baking."""
from kit import *
lin = lambda c: tuple((np.array(c)/255.)**2.2) + (1,)
def build_shaders(name, preview=False):
    """each slot gets sockets for colour / roughness / metal; returns {slot: (tree, colour, orm, bump)}"""
    out = {}; big = name in ('pistol',)
    for (k, (rgb, ro, me, wear, kind)), m in zip(MATS.items(), SLOT):
        m.use_nodes = True; t = m.node_tree; N = t.nodes; N.clear(); L = t.links.new
        def nd(ty, **kw):
            n = N.new(ty)
            for a, b in kw.items(): setattr(n, a, b)
            return n
        def math(op, a, b=0., c=0., clamp=False):
            n = nd('ShaderNodeMath', operation=op, use_clamp=clamp)
            for i, v in enumerate((a, b, c)): L(v, n.inputs[i]) if hasattr(v, 'links') else setattr(n.inputs[i], 'default_value', v)
            return n.outputs[0]
        def mix(f, a, b, bt='MIX'):
            n = nd('ShaderNodeMix', data_type='RGBA', blend_type=bt); I = n.inputs
            for s, v in ((I[0], f), (I[6], a), (I[7], b)): L(v, s) if hasattr(v, 'links') else setattr(s, 'default_value', v)
            return n.outputs[2]
        def ss(v, lo, hi): n = nd('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); L(v, n.inputs[0]); n.inputs[1].default_value = lo; n.inputs[2].default_value = hi; return n.outputs[0]
        co = nd('ShaderNodeTexCoord').outputs['Object']
        def noise(scale, det=2., dist=0., off=0., rough=.5):
            mp = nd('ShaderNodeMapping'); mp.inputs[1].default_value = (off, off*1.7, off*.6); L(co, mp.inputs[0]); n = nd('ShaderNodeTexNoise'); L(mp.outputs[0], n.inputs['Vector']); n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = det; n.inputs['Distortion'].default_value = dist; n.inputs['Roughness'].default_value = rough; return n.outputs[0]
        if kind == 'camo':
            s = 42. if big else 26.; d = 1.6 if big else 4.; e = .0015 if big else .012
            a, b, c = noise(s, d, .5, 3.), noise(s*1.05, d, .6, 11.), noise(s*1.3, d, .4, 23.)
            col = mix(ss(a, .47-e, .47+e), lin((168,165,122)), lin((108,107,72))); col = mix(ss(b, .555-e, .555+e), col, lin((58,61,41))); col = mix(ss(c, .60-e, .60+e), col, lin((84,75,52)))
        elif kind == 'skin': col = mix(ss(noise(30, 4, 0, 2.), .3, .7), lin((190,140,112)), lin((180,128,101)))
        else: col = mix(1., lin(rgb), lin(rgb))
        big_n = noise(18, 4, 0, 5.); fine = noise(900, 2, 0, 1.); gv = math('MULTIPLY_ADD', big_n, .5, .75); col = mix(1., col, nd_comb(nd, L, gv), 'MULTIPLY')
        if kind: gf = math('MULTIPLY_ADD', fine, .36, .82); col = mix(1., col, nd_comb(nd, L, gf), 'MULTIPLY')
        # worn edges: compare the rounded normal with the true one
        bv = nd('ShaderNodeBevel', samples=8); bv.inputs[0].default_value = .0016 if name != 'nade' else .001; ge = nd('ShaderNodeNewGeometry'); dt = nd('ShaderNodeVectorMath', operation='DOT_PRODUCT'); L(bv.outputs[0], dt.inputs[0]); L(ge.outputs['Normal'], dt.inputs[1])
        edge = ss(math('SUBTRACT', 1., dt.outputs['Value']), .012, .13); ao = nd('ShaderNodeAmbientOcclusion', samples=8); ao.inputs['Distance'].default_value = .018; cav = ss(ao.outputs['AO'], .25, .85); convex = ss(ao.outputs['AO'], .62, .95)
        scr = ss(noise(75, 5, 0, 31., .7), .40, .62); wm = math('MULTIPLY', math('MULTIPLY', edge, convex), math('MULTIPLY', scr, wear, clamp=True), clamp=True)
        bare = lin((112,110,92)) if k == 'glove' else lin((150,150,152)) if kind != 'camo' else lin((206,204,178)); col = mix(wm, col, bare); dirt = math('MULTIPLY_ADD', cav, .62, .38); 
        if k not in ('red','glass'): col = mix(1., col, nd_comb(nd, L, dirt), 'MULTIPLY')
        r = math('ADD', math('MULTIPLY_ADD', big_n, .3, ro - .15), math('MULTIPLY', wm, -.15), clamp=True) if k not in ('red','glass') else math('ADD', ro, 0.); mt = math('ADD', me, math('MULTIPLY', wm, .5 if kind != 'camo' else 0.), clamp=True)
        bmp = nd('ShaderNodeBump'); bmp.inputs['Strength'].default_value = .5 if kind else .12; bmp.inputs['Distance'].default_value = .00035; L(noise(620 if kind else 300, 2, 0, 7.), bmp.inputs['Height'])
        O = nd('ShaderNodeOutputMaterial')
        if preview:
            P = nd('ShaderNodeBsdfPrincipled'); L(col, P.inputs['Base Color']); L(r, P.inputs['Roughness']); L(mt, P.inputs['Metallic']); L(bmp.outputs[0], P.inputs['Normal']); L(P.outputs[0], O.inputs[0])
        out[k] = (t, col, r, mt, bmp.outputs[0], O)
    return out
def nd_comb(nd, L, v): n = nd('ShaderNodeCombineColor'); [L(v, n.inputs[i]) for i in range(3)]; return n.outputs[0]
