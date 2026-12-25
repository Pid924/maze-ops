"""export.py <bakedir> <out.glb>: packs the seven guns and the shared hands, with quantized vertices"""
import sys, json, struct, numpy as np
D, OUT = sys.argv[1:3]; mm = lambda x, y, z: [x*1e-3, z*1e-3, -y*1e-3]  # (right, forward, up) -> game axes
HOLD = {'pistol': {'R_grip': (0,0,0), 'L_pistol': (0,0,0)}, 'smg': {'R_grip': (0,0,0), 'L_fore': (0,226,41)}, 'shotgun': {'R_grip': (0,0,0), 'L_fore': (0,365,24)}, 'rifle': {'R_grip': (0,0,0), 'L_fore': (0,244,42)},
 'sniper': {'R_grip': (0,0,0), 'L_fore': (0,297,29)}, 'lmg': {'R_grip': (0,0,0), 'L_fore': (0,279,26)}, 'nade': {'R_nade': (0,0,0)}}
buf = bytearray(); g = dict(asset=dict(version='2.0', generator='maze-ops tools/guns'), extensionsUsed=['KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'], scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], accessors=[], bufferViews=[])
def raw(b, **k):
    while len(buf) % 4: buf.append(0)
    g['bufferViews'].append(dict(buffer=0, byteOffset=len(buf), byteLength=len(b), **k)); buf.extend(b); return len(g['bufferViews']) - 1
def acc(bv, ct, n, ty, **k): g['accessors'].append(dict(bufferView=bv, componentType=ct, count=n, type=ty, **k)); return len(g['accessors']) - 1
def tex(f): g['images'].append(dict(mimeType='image/jpeg', bufferView=raw(open(f, 'rb').read()))); g['textures'].append(dict(source=len(g['images'])-1, sampler=0)); return dict(index=len(g['textures'])-1)
def mesh(name, d, k, mat):
    """returns (mesh index, translation, scale) - positions are int16 inside the bounding cube"""
    m = np.cumsum(k) - 1; idx = m[d['idx'][k[d['idx'][:,0]]]].astype(np.uint16); p, n, uv = d['pos'][k], d['nrm'][k], d['uv'][k]; assert len(p) < 65536; c = (p.min(0) + p.max(0))/2; s = np.abs(p - c).max(); q = np.round((p - c)/s*32767).astype(np.int16)
    pv = raw(np.c_[q, np.zeros(len(q), np.int16)].tobytes(), byteStride=8, target=34962); nv = raw(np.c_[np.round(n*127).astype(np.int8), np.zeros(len(n), np.int8)].tobytes(), byteStride=4, target=34962); tv = raw(np.round(np.clip(uv, 0, 1)*65535).astype(np.uint16).tobytes(), byteStride=4, target=34962); iv = raw(idx.tobytes(), target=34963)
    a = dict(POSITION=acc(pv, 5122, len(q), 'VEC3', normalized=True, min=[int(v) for v in q.min(0)], max=[int(v) for v in q.max(0)]), NORMAL=acc(nv, 5120, len(q), 'VEC3', normalized=True), TEXCOORD_0=acc(tv, 5123, len(q), 'VEC2', normalized=True))
    g['meshes'].append(dict(name=name, primitives=[dict(attributes=a, indices=acc(iv, 5123, idx.size, 'SCALAR'), material=mat)])); return len(g['meshes'])-1, c, float(s)
def material(n): g['materials'].append(dict(name=n, pbrMetallicRoughness=dict(baseColorTexture=tex(f'{D}/{n}_col.jpg'), metallicRoughnessTexture=tex(f'{D}/{n}_orm.jpg')), normalTexture=tex(f'{D}/{n}_nrm.jpg'))); return len(g['materials'])-1
def node(**k): g['nodes'].append(k); return len(g['nodes'])-1
H = {}; d = np.load(f'{D}/hands.npz'); hm = material('hands')
for i, n in enumerate(d['names']): H[str(n)] = mesh(str(n), d, d['part'] == i, hm)
for n, hold in HOLD.items():
    d = np.load(f'{D}/{n}.npz'); mi, c, s = mesh(n, d, np.ones(len(d['pos']), bool), material(n)); p = d['pos']; front = p[p[:,2] < p[:,2].min() + .012]
    ch = [node(name='gun_'+n, mesh=mi, translation=c.tolist(), scale=[s]*3)]
    for h, o in hold.items(): a, hc, hs = H[h]; ch.append(node(name=f'hand_{n}_{h}', mesh=a, translation=(hc + np.array(mm(*o))).tolist(), scale=[hs]*3))
    g['scenes'][0]['nodes'].append(node(name=n, children=ch, extras=dict(muzzle=[float(front[:,1].mean()), float(p[:,2].min())])))
while len(buf) % 4: buf.append(0)
g['buffers'] = [dict(byteLength=len(buf))]; j = json.dumps(g, separators=(',', ':')).encode(); j += b' '*(-len(j) % 4)
open(OUT, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + buf); print(OUT, (28+len(j)+len(buf))//1024, 'KB')
