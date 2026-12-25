"""minimal GLB writer: module-level buffers, one file per process"""
import json, struct, numpy as np
from skel import J, ID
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
def material(n, D): c, o, r = [img(f'{D}/{n}_{k}.jpg') for k in ('col','orm','nrm')]; g['materials'].append(dict(name=n, pbrMetallicRoughness=dict(baseColorTexture=dict(index=c), metallicRoughnessTexture=dict(index=o)), normalTexture=dict(index=r))); return len(g['materials']) - 1
def prim(p, n, uv, idx, mat, jw=None):
    a = dict(POSITION=ac(p.astype(np.float32), 'VEC3', target=34962), NORMAL=ac(n.astype(np.float32), 'VEC3', target=34962))
    if uv is not None: a['TEXCOORD_0'] = ac(uv.astype(np.float32), 'VEC2', target=34962)
    if jw: a['JOINTS_0'] = ac(jw[0], 'VEC4', 5121, 34962); a['WEIGHTS_0'] = ac(jw[1], 'VEC4', target=34962)
    return dict(attributes=a, indices=ac(idx.astype(np.uint16).ravel()[:,None], 'SCALAR', 5123, 34963), material=mat)
def node(**k): g['nodes'].append(k); return len(g['nodes']) - 1
def skeleton(name):
    global B0
    root = node(name=name, children=[]); B0 = root + 1
    for n, p, q in J: node(name=n, translation=[float(v) for v in (q - (J[p][2] if p >= 0 else 0))], children=[])
    for i, (n, p, q) in enumerate(J): g['nodes'][B0 + p if p >= 0 else root]['children'].append(B0 + i)
    ibm = np.tile(np.eye(4), (len(J),1,1)); ibm[:, 3, :3] = [-q for _, _, q in J]
    g['skins'].append(dict(joints=[B0 + i for i in range(len(J))], skeleton=B0, inverseBindMatrices=ac(ibm.reshape(-1,16).astype(np.float32), 'MAT4'))); return root, B0
def mnode(name, pr, parent, **k): g['meshes'].append(dict(name=name, primitives=[pr])); g['nodes'][parent]['children'].append(node(name=name, mesh=len(g['meshes'])-1, **k))
def clips(CL, B0):
    for name, (T, n, fn) in CL.items():
        ts = np.linspace(0, 1, n + 1); ps = [fn(t) for t in ts]; ti = ac((ts*T).astype(np.float32)[:,None], 'SCALAR'); A = dict(name=name, channels=[], samplers=[])
        for k in ps[0]:
            a = np.array([p[k] for p in ps]); tr = k.endswith('_t')
            if not tr:
                for i in range(1, len(a)):
                    if a[i] @ a[i-1] < 0: a[i] = -a[i]
            A['samplers'].append(dict(input=ti, output=ac(a.astype(np.float32), 'VEC3' if tr else 'VEC4'), interpolation='LINEAR')); A['channels'].append(dict(sampler=len(A['samplers'])-1, target=dict(node=B0 + ID[k[:-2] if tr else k], path='translation' if tr else 'rotation')))
        g['animations'].append(A)
def save(OUT, note=''):
    for nd in g['nodes']:
        if not nd.get('children', 1): nd.pop('children')
    while len(buf) % 4: buf.append(0)
    g['bufferViews'], g['accessors'], g['buffers'] = bv, acc, [dict(byteLength=len(buf))]; js = json.dumps(g, separators=(',',':')).encode(); js += b' '*(-len(js) % 4)
    open(OUT, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(buf)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf)); print(OUT, (28+len(js)+len(buf))//1024, 'KB', note)
