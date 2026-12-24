"""The tactical soldier: anatomy, uniform with folds, and gear. sculpt(heavy) -> parts, joints."""
import numpy as np
from sdf import *

# name: sRGB, roughness, metalness, tint class (0 fixed, .5 gear, 1 cloth)
MATS = [('cloth',(150,152,158),.88,0,1),('mask',(118,120,126),.9,0,1),('vest',(142,142,138),.86,0,.5),('strap',(104,104,102),.8,0,.5),
 ('helmet',(118,120,120),.55,.05,.5),('skin',(188,138,108),.55,0,0),('glove',(38,40,42),.75,0,0),('boot',(52,44,38),.7,0,0),('sole',(20,19,18),.9,0,0),
 ('pad',(44,45,45),.5,.05,0),('dark',(24,25,27),.45,.25,0),('eye',(226,222,216),.2,0,0),('iris',(40,28,20),.15,0,0),('brow',(46,32,24),.8,0,0),
 ('metal',(120,122,126),.35,.9,0),('patch',(170,168,160),.85,0,.5),('armor',(70,72,78),.38,.35,0),('armor2',(38,39,44),.5,.3,0),('gun',(27,28,30),.42,.45,0),
 ('gun2',(40,41,42),.6,.15,0),('steel',(150,155,160),.25,.95,0),('olive',(76,84,52),.65,.1,0),('tan',(112,96,68),.75,0,0),('wood',(96,62,36),.6,0,0)]
M = {m[0]: i for i, m in enumerate(MATS)}

# ---------------------------------------------------------------- joints (rest pose = low ready)
HIP, KNEE, ANK = V(.098,.925,0), V(.132,.505,.022), V(.152,.105,-.02)
SH = V(.202,1.418,-.012); UA, FA = .290, .255
RB = V(-.150,1.335,.205); RD = nrm(V(.60,-.70,.16)); RU = nrm(V(.70,.62,.10)); RU = nrm(RU - RD*(RU@RD)); RS = np.cross(RD, RU)
GUN = np.array([RS, RU, RD])                      # rows: gun x (its left), y up, z forward
def g2w(p): return RB + GUN.T @ V(*p)
GRIP, HAND = V(0,-.062,.262), V(0,.0,.480)         # pistol grip and handguard centre, gun space
def ik(s, w, pole, a=UA, b=FA):
    d = w - s; L = min(np.linalg.norm(d), (a+b)*.999); u = nrm(d); x = (a*a - b*b + L*L) / (2*L); h = np.sqrt(max(a*a - x*x, 0)); n = nrm(pole - u*(pole@u)); return s + u*x + n*h
HEAD_DY = -.034
mir = lambda v: V(-v[0], v[1], v[2])

def limb(a, b, prof, folds, seed, amp=1., ell_z=1.):
    """cloth tube around a->b. prof: [(t, radius)], folds: [(t, width, height, wavelength)]"""
    a, b = V(*a), V(*b); ax = b - a; L = np.linalg.norm(ax); ax = ax / L; F = frame(ax, (0.1,0,1)); ts, rs = zip(*prof); R = max(rs) + .014
    def f(p):
        q = [p[i] - a[i] for i in range(3)]; s = q[0]*ax[0]+q[1]*ax[1]+q[2]*ax[2]; x = q[0]*F[0][0]+q[1]*F[0][1]+q[2]*F[0][2]; y = q[0]*F[1][0]+q[1]*F[1][1]+q[2]*F[1][2]
        t = s / L; tc = np.clip(t, 0, 1); rho = np.sqrt(x*x + y*y) + 1e-6; cx, sy = x/rho, y/rho
        r = np.interp(tc, ts, rs); h = 0
        for t0, w, A, lam in folds:
            e = np.exp(-((t - t0)/w)**2); u = s/lam + 1.1*noise(cx*1.3+seed, sy*1.3, s*9+seed) + .55*cx*(1 if seed%2 else -1)
            n = noise(u + 40, cx*.9 + seed*3.7 + 40, sy*.9 + 40); h = h + e*A*(1 - np.abs(2*n - 1)*1.7)
        h = h + .0022*(noise(p[0]*38+40, p[1]*22+40, p[2]*38+40) - .5)
        cap = np.maximum(np.maximum(-s, s - L), 0); rr = np.sqrt(rho*rho + cap*cap)
        return (rr - r - h*amp) * .85
    return f, np.minimum(a, b) - R, np.maximum(a, b) + R

TY = [.84,.90,.97,1.03,1.10,1.20,1.30,1.38,1.43,1.47,1.50,1.54]
TX = [.158,.180,.182,.172,.165,.176,.194,.198,.176,.120,.082,.068]; TZ = [.100,.118,.122,.114,.108,.117,.128,.124,.108,.086,.072,.066]; TC = [-.008,-.010,-.006,0,.002,.004,.002,-.004,-.008,-.010,-.010,-.008]
def torso(p, g=0.):
    x, y, z = p; wx, wz, cz = [np.interp(y, TY, a) for a in (TX, TZ, TC)]; e = 2.35
    k = ((np.abs(x)/wx)**e + (np.abs(z-cz)/wz)**e)**(1/e); return np.maximum((k - 1)*np.minimum(wx, wz)*.95, np.maximum(.86 - y, y - 1.53)) - g
def torso_z(x, y, back=False):
    wx, wz, cz = [np.interp(y, TY, a) for a in (TX, TZ, TC)]; v = wz*max(1 - (abs(x)/wx)**2.35, 0)**(1/2.35); return cz + (-v if back else v)

def hand(S, C, ax, palm, R, side, spread=.0205, trigger=False):
    """gloved fist round a bar: C grip centre, ax = index->pinky direction, palm = from the bar towards the palm"""
    ax, palm = nrm(ax), nrm(palm); t = np.cross(ax, palm)*side; mt = M['glove']; r = .0098
    pt = lambda i, ang, rad: C + ax*((i - 1.5)*spread) + (palm*np.cos(ang) + t*np.sin(ang))*rad
    for i in range(4):
        rad = R + r*.95; a = [np.radians(v) for v in ((28, 85, 150, 215) if not (trigger and i == 0) else (28, 60, 95, 118))]; q = [pt(i, a[0], rad+.016), pt(i, a[1], rad+.004), pt(i, a[2], rad), pt(i, a[3], rad)]
        rr = r*(1 if i < 3 else .88)
        for j in range(3): S.add(capsule(q[j], q[j+1], rr*(1.08 - j*.07), rr*(1.0 - j*.07)), mt, .003)
        S.add(ell(q[0], (.0125,.0125,.0125)), M['pad'], .003)
    c = C + palm*(R + .021) - t*.004; F = np.array([t, ax, palm]); S.add(box(c, (.034,.043,.0135), F, .013), mt, .012)
    S.add(capsule(C + palm*(R+.016) - t*.030 - ax*.030, C - t*(R+.011) - ax*.034 + palm*.004, .0145, .0115), mt, .008)
    S.add(capsule(C - t*(R+.011) - ax*.034 + palm*.004, C - palm*(R*.7+.006) - t*(R*.5) - ax*.036, .0115, .0098), mt, .003)
    return c

def arm(side, heavy):
    S = Sculpt(); sg = side; s = SH if sg > 0 else mir(SH)
    if sg < 0: C, ax, palm, tg = g2w(GRIP), -GUN[1]*.96 + GUN[2]*-.28, nrm(-GUN[2]*.72 - GUN[0]*.6), True
    else: C, ax, palm, tg = g2w(HAND), -GUN[2], nrm(-GUN[1]*.62 + GUN[0]*.70), False
    hs = 1 if sg > 0 else -1
    c = hand(S, C, ax, palm, .0185 if sg < 0 else .0245, hs, trigger=tg)
    wr = c + palm_dir(sg, palm, ax)*.062; el = ik(s, wr, V(sg*1.0, -.55, -.38))
    fd = nrm(c - wr)
    S.add(capsule(wr - fd*.012, c - fd*.018, .027, .030), M['glove'], .012)
    S.add(cyl(wr - fd*.030, wr + fd*.004, .0355, .006), M['strap'], .002)
    A = 1.
    S.add(limb(s, el, [(0,.062),(.25,.069),(.7,.063),(1,.059)], [(.92,.28,.0125,.030),(.16,.24,.0115,.038),(.5,.3,.0075,.045)], 3 if sg > 0 else 6, A), M['cloth'], .012)
    S.add(limb(el, wr - fd*.004, [(0,.058),(.25,.060),(.75,.050),(1,.040)], [(.06,.24,.0125,.028),(.72,.3,.009,.028)], 8 if sg > 0 else 11, A), M['cloth'], .014)
    # deltoid, shoulder seam
    S.add(ell(s + V(-sg*.006,-.004,0), (.064,.066,.070)), M['cloth'], .03)
    ua, fa = nrm(el - s), nrm(wr - el); out = nrm(V(sg, .1, .15) - ua*(V(sg,.1,.15)@ua)); Fo = np.array([np.cross(ua, out), ua, out])
    if not heavy:
        # arm band + patch, elbow pad
        L = limb(s, el, [(0,.062),(.25,.069),(.7,.063),(1,.059)], [], 1)[0]; mid = s + ua*.155
        bx = box(mid, (.09,.030,.09), Fo, .003); S.add((lambda p: smax(L(p) - .0075, bx[0](p), .002), bx[1], bx[2]), M['cloth'], .001)
        b2 = box(mid + out*.066, (.022,.026,.018), Fo, .002); S.add((lambda p: smax(L(p) - .0105, b2[0](p), .001), b2[1], b2[2]), M['patch'], 0)
    bk = nrm(-nrm(nrm(s - el) + nrm(wr - el))); Fe = np.array([np.cross(nrm(wr - s), bk), nrm(wr - s), bk])
    S.add(ell(el + bk*.030, (.043,.058,.036), Fe), M['pad' if not heavy else 'armor'], .004)
    S.add(ell(el + bk*.046, (.027,.038,.026), Fe), M['dark' if not heavy else 'armor2'], .002)
    if heavy:
        S.add(ell(s + out*.018 + V(0,.012,0), (.088,.086,.074), Fo), M['armor'], .004); S.add(ell(s + out*.034 - ua*-.05, (.074,.066,.062), Fo), M['armor2'], .002); S.add(ell(s + out*.036 - ua*-.09, (.070,.060,.052), Fo), M['armor'], .002)
        o2 = nrm(out - fa*(out@fa)); Ff = np.array([np.cross(fa, o2), fa, o2])
        S.add(box(el + fa*.13 + o2*.034, (.040,.075,.019), Ff, .016), M['armor'], .002); S.add(box(el + fa*.13 + o2*.050, (.022,.052,.009), Ff, .006), M['armor2'], .001)
        for t in (.075,.185): S.add((lambda p, q=cyl(el+fa*(t-.009), el+fa*(t+.009), .056, .003)[0]: q(p),)+cyl(el+fa*(t-.009), el+fa*(t+.009), .056, .003)[1:], M['strap'], .001)
        S.add(box(s + ua*.17 + out*.052, (.034,.045,.014), Fo, .012), M['armor2'], .002)
    return S, dict(s=s, e=el, w=wr, c=c)
def palm_dir(sg, palm, ax):
    # direction from the hand towards the wrist
    return nrm(palm*.55 - ax*.0 + (V(-.35,-.55,-.75) if sg < 0 else V(.62,-.42,-.72))*.95)

def lower(heavy):
    S = Sculpt(); LF = {}
    for sg in (1, -1):
        h, k, a = [v if sg > 0 else mir(v) for v in (HIP, KNEE, ANK)]; sd = 21 if sg > 0 else 34
        a2 = a + V(0,.115,0)
        up = limb(h, k, [(0,.100),(.2,.106),(.55,.092),(.85,.077),(1,.073)], [(.02,.22,.014,.040),(.95,.22,.0125,.030),(.5,.35,.008,.055)], sd)
        lo = limb(k, a2, [(0,.073),(.3,.077),(.7,.075),(.92,.076),(1,.060)], [(.02,.2,.012,.028),(.90,.26,.016,.026),(.5,.3,.009,.042)], sd+3)
        S.add(up, M['cloth'], .03 if sg < 0 else 0); S.add(lo, M['cloth'], .02)
        # boot
        toe = nrm(V(sg*.20,0,1)); side = V(toe[2],0,-toe[0]); F = np.array([side, V(0,1,0), toe]); hb = V(a[0], 0, a[2])
        S.add(capsule(a2 + V(0,.02,0), V(a[0],.10,a[2]), .053, .046), M['boot'], .003)
        S.add(capsule(hb + V(0,.062,0) - toe*.022, hb + V(0,.062,0) + toe*.03, .044, .046), M['boot'], .02)
        S.add(ell(hb + V(0,.052,0) + toe*.115, (.049,.043,.086), F), M['boot'], .03); S.add(ell(hb + V(0,.085,0) + toe*.055, (.038,.045,.065), F), M['boot'], .03)
        S.add((lambda p, c0=hb + toe*.052, F=F: sole(p, c0, F),)+(hb - V(.16,0,.16), hb + V(.16,.034,.2)), M['sole'], .002)
        for i in range(6):                                 # laces
            y = .115 + i*.021; z = .047 if y > .13 else .058; c = V(a[0], y, a[2]) + toe*z; S.add(capsule(c - side*.019 + V(0,.006,0), c + side*.019 - V(0,.004,0), .0028), M['dark'], .001)
        S.add(cyl(V(a[0],.205,a[2]), V(a[0],.222,a[2]), .056, .004), M['boot'], .002)
        # knee pad
        kn = nrm(V(sg*.12,.02,1)); Fk = np.array([np.cross(V(0,1,0), kn), V(0,1,0), kn]); pm, pd = (M['pad'], M['dark']) if not heavy else (M['armor'], M['armor2'])
        S.add(ell(k + kn*.050, (.071,.094,.052), Fk), pm, .004); S.add(ell(k + kn*.070 + V(0,.004,0), (.054,.070,.043), Fk), pd, .0015); S.add(ell(k + kn*.092 + V(0,.010,0), (.030,.038,.025), Fk), pm, .0015)
        leg = lambda p, u=up[0], l=lo[0]: np.minimum(u(p), l(p))
        def band(t0, seg, w=.012, th=.0045, mt='strap', seg_a=None):
            A, B = (h, k) if seg == 0 else (k, a2); ax = nrm(B - A); c = A + (B - A)*t0; e = np.sqrt(np.maximum(1 - ax**2, 0))*.115 + .02
            S.add((lambda p: smax(leg(p) - th, np.abs((p[0]-c[0])*ax[0]+(p[1]-c[1])*ax[1]+(p[2]-c[2])*ax[2]) - w, .002), c - e, c + e), M[mt], .001)
        band(.86, 0, .010); band(.14, 1, .010)
        band(.34, 0, .013); band(.53, 0, .013)              # drop-leg straps
        if not heavy:
            # cargo pocket flap
            pc = h + (k - h)*.62; o = nrm(V(sg,0,.18)); Fp = np.array([np.cross(V(0,1,0), o), V(0,1,0), o])
            S.add(box(pc + o*.082 - V(0,.02,0), (.045,.058,.013), Fp, .010), M['cloth'], .008); S.add(box(pc + o*.091 + V(0,.034,0), (.046,.015,.009), Fp, .005), M['cloth'], .002)
            if sg < 0:                                       # holster + pistol on the right thigh
                c = h + (k - h)*.42 + o*.108; S.add(box(c, (.040,.080,.017), Fp, .012), M['dark'], .002); S.add(box(c + V(0,.098,-.006) + o*.004, (.017,.034,.013), Fp @ rot('x', 0), .006), M['gun'], .001); S.add(box(c + V(0,.07,.012) + o*.012, (.030,.011,.014), Fp, .004), M['strap'], .001)
                S.add(box(c + V(0,.10,0) - o*.018, (.016,.09,.004), Fp, .002), M['strap'], 0)
            else:
                c = h + (k - h)*.40 + o*.117; S.add(box(c, (.050,.078,.028), Fp, .012), M['vest'], .002); S.add(box(c + V(0,.048,0) + o*.006, (.053,.032,.028), Fp, .008), M['vest'], .001); S.add(box(c + V(0,.02,0) + o*.033, (.009,.040,.003), Fp, .002), M['strap'], 0)
                S.add(box(c + V(0,.13,0) - o*.02, (.016,.07,.004), Fp, .002), M['strap'], 0)
        else:
            tf = nrm(V(sg*.5,0,1)); Ft = np.array([np.cross(V(0,1,0), tf), V(0,1,0), tf]); c = h + (k - h)*.45
            S.add(ell(c + tf*.060, (.078,.130,.056), Ft), M['armor'], .003); S.add(box(c + tf*.112, (.032,.070,.008), Ft, .006), M['armor2'], .001)
            sc = k + (a2 - k)*.62; sf = nrm(V(sg*.12,0,1)); Fs = np.array([np.cross(V(0,1,0), sf), V(0,1,0), sf])
            S.add(ell(sc + sf*.044, (.076,.140,.062), Fs), M['armor'], .003); S.add(box(sc + sf*.102, (.013,.100,.008), Fs, .005), M['armor2'], .002); S.add(box(sc + V(0,-.10,0) + sf*.072, (.060,.02,.03), Fs, .012), M['armor2'], .002)
            o = nrm(V(sg,0,0)); Fp = np.array([np.cross(V(0,1,0), o), V(0,1,0), o]); S.add(box(h + V(0,-.10,0) + o*.112, (.048,.066,.026), Fp, .012), M['vest'], .002); S.add(box(h + V(0,-.055,0) + o*.120, (.050,.028,.024), Fp, .008), M['vest'], .001)
            S.add(ell(hb + V(0,.066,0) + toe*.115, (.053,.040,.082), F), M['armor'], .003)
    S.add(field(torso_low, (-.20,.80,-.15), (.20,1.16,.15)), M['cloth'], .035)
    # belt
    by = .985; tb = lambda p: torso_low(p)
    S.add(field(lambda p: smax(tb(p) - .0165, np.abs(p[1] - by) - .025, .003), (-.21,.94,-.16), (.21,1.03,.16)), M['strap'], .001)
    S.add(field(lambda p: smax(smax(tb(p) - .0225, np.abs(p[1] - by) - .017, .002), np.abs(p[0]) - .030, .002), (-.05,.95,.05), (.05,1.02,.18)), M['dark'], .001)
    def bp(ang, y, h, mt='vest', lift=.018):
        a = np.radians(ang); o = V(np.sin(a), 0, np.cos(a)); lo, hi = 0, .3
        for _ in range(30):
            m = (lo + hi)/2; q = o*m; lo, hi = (m, hi) if torso_low((q[0], y, q[2])) < 0 else (lo, m)
        F = np.array([np.cross(V(0,1,0), o), V(0,1,0), o]); c = V(o[0]*lo, y, o[2]*lo) + o*(lift + h[2]*.7); S.add(box(c, h, F, min(h)*.45), M[mt], .002); S.add(box(c + V(0,h[1]*.55,0) + o*.004, (h[0]+.002, h[1]*.45, h[2]+.001), F, min(h)*.35), M[mt], .001); return c, o, F
    bp(52, .965, (.032,.046,.018)); bp(-52, .965, (.032,.046,.018)); bp(86, .955, (.042,.056,.024)); bp(128, .96, (.045,.055,.026)); bp(-128, .96, (.045,.055,.026)); bp(180, .97, (.075,.050,.030)); bp(-88, .97, (.028,.044,.016), 'dark')
    cb = V(.088,.915,.140); S.add((lambda p, t=torus(cb, (0,.15,1), .0165, .0030)[0]: t((p[0], cb[1] + (p[1]-cb[1])*.55, p[2])), cb - V(.03,.045,.02), cb + V(.03,.045,.02)), M['metal'], 0)
    return S
def torso_low(p):
    y = p[1]; f = torso(p); n = noise(p[0]*16+40, y*42+40, p[2]*16+40); return np.where(y < 1.2, f, f) - .006*(1 - np.abs(2*n-1)*1.7)*np.exp(-((y-1.04)/.05)**2)
def sole(p, c, F):
    q = [p[i] - c[i] for i in range(3)]; x, y, z = [F[k][0]*q[0]+F[k][1]*q[1]+F[k][2]*q[2] for k in range(3)]
    w = np.interp(z, [-.14,-.115,-.06,.0,.06,.115,.145], [.026,.040,.042,.040,.050,.046,.026])
    return smax(smax(np.abs(x) - w, np.abs(z - .012) - .140, .03), np.abs(y - .017) - .016, .006)*.8

def upper(heavy):
    S = Sculpt()
    S.add(field(lambda p: torso(p) - .005*(1 - np.abs(2*noise(p[0]*14+40, p[1]*30+40, p[2]*14+40) - 1)*1.6), (-.21,1.0,-.15), (.21,1.56,.15)), M['cloth'])
    for sg in (1,-1): S.add(capsule((sg*.045,1.485,-.018), (sg*.175,1.440,-.014), .052, .058), M['cloth'], .03)
    base = lambda p: smin(torso(p), np.minimum(capsule((.045,1.485,-.018), (.175,1.440,-.014), .052, .058)[0](p), capsule((-.045,1.485,-.018), (-.175,1.440,-.014), .052, .058)[0](p)), .03)
    vm, am = M['vest'], M['strap']; ax = np.abs
    # cummerbund, plates, shoulder straps
    S.add(field(lambda p: smax(torso(p) - .021, ax(p[1] - 1.185) - .078, .006), (-.23,1.08,-.18), (.23,1.29,.18)), vm, .002)
    for y in (1.135,1.175,1.215): S.add(field(lambda p, y=y: smax(smax(torso(p) - .0245, ax(p[1]-y) - .0115, .001), .10 - ax(p[0]), .001), (-.23,y-.03,-.18), (.23,y+.03,.18)), am, 0)
    def plate(z):
        top = lambda p: ax(p[0]) - np.interp(p[1], [1.08,1.30,1.415], [.160,.156,.108])
        return lambda p, g=0.: smax(smax(torso(p) - .044 - g, np.where(True, top(p), 0) - g*.0, .012), smax(ax(p[1] - 1.253) - .173, z*(.012 - z*p[2]) if False else (.012 - z*p[2]), .008), .012)
    F_, B_ = plate(1), plate(-1)
    S.add(field(F_, (-.17,1.06,0), (.17,1.44,.20)), vm, .002); S.add(field(B_, (-.17,1.06,-.20), (.17,1.44,0)), vm, .002)
    S.add(field(lambda p: smax(smax(base(p) - .020, ax(ax(p[0]) - .102 - .10*np.maximum(p[1]-1.40,0)) - .030, .004), 1.355 - p[1], .004), (-.16,1.33,-.19), (.16,1.56,.19)), vm, .002)
    S.add(field(lambda p: smax(smax(base(p) - .0245, ax(ax(p[0]) - .102 - .10*np.maximum(p[1]-1.40,0)) - .017, .002), ax(p[1]-1.405) - .012, .001), (-.16,1.37,0), (.16,1.44,.19)), M['dark'], 0)
    if not heavy:
        st = lambda p: np.where(ax(((p[0]*26) % 1) - .5) < .035, .0028, 0)
        for z, G in ((1,F_),(-1,B_)):
            for y in (1.108,1.146,1.184,1.222,1.260,1.298) if z > 0 else (1.12,1.16,1.20,1.24,1.28,1.32,1.36):
                S.add(field(lambda p, y=y, G=G: smax(smax(G(p) - .0036 + st(p), ax(p[1]-y) - .0115, .001), ax(p[0]) - .142, .001), (-.15,y-.03,min(0,z*.22)), (.15,y+.03,max(0,z*.22))), am, 0)
        surf = lambda x, y: torso_z(x, y) + .044
        for x in (-.083,0,.083):                             # triple magazine pouch
            z = surf(x, 1.15); a = np.degrees(np.arctan2(x, .16))*.75; F = rot('y', a).T; c = V(x,1.142,z + .013)
            S.add(box(c + V(0,.052,.002), (.029,.030,.0135), F, .004), M['gun2'], 0); S.add(box(c, (.0375,.060,.0205), F, .008), vm, .002)
            S.add(box(c + F.T @ V(0,.030,.018), (.0385,.022,.006), F, .003), vm, .001); S.add(box(c + F.T @ V(0,.006,.0225), (.0085,.036,.0025), F, .001), am, 0); S.add(box(c + F.T @ V(0,-.045,.0205), (.037,.006,.002), F, .001), am, 0)
        c = V(0,1.342,surf(0,1.342) - .001); S.add(box(c, (.074,.036,.014), None, .007), vm, .002); S.add(box(c + V(0,.0,.0135), (.052,.026,.0035), None, .002), M['patch'], .0); S.add(box(c + V(0,.0,.0165), (.044,.019,.0020), None, .001), am, 0); S.add(ell(c + V(0,0,.0175), (.012,.013,.003)), M['patch'], .001)
        for x in (-.108,.108): S.add(box((x,1.300,surf(x,1.300)+.006), (.020,.034,.016), rot('y', np.sign(x)*32).T, .007), vm, .002)
        c = V(.150,1.255,-.095); F = rot('y', 125).T; S.add(box(c, (.034,.070,.022), F, .008), vm, .002); S.add(box(c + V(0,.085,0), (.027,.030,.015), F, .005), M['dark'], 0); S.add(cyl(c + V(0,.11,0), c + V(.010,.31,-.01), .0042), M['dark'], 0)
        S.add(box((0,1.23,torso_z(0,1.23,True) - .062), (.085,.095,.026), None, .014), vm, .002); S.add(box((0,1.30,torso_z(0,1.23,True) - .072), (.088,.030,.022), None, .010), vm, .001)
        S.add(path([(.098,1.44,.10),(.075,1.39,.150),(.06,1.36,.166),(.085,1.31,.172)], .0032), M['dark'], 0)
    else:
        z = torso_z(0,1.33) + .044
        for sg in (1,-1):
            S.add(box((sg*.066,1.335,z - .006), (.062,.062,.020), rot('y', sg*17).T @ rot('z', -sg*7).T, .014), M['armor'], .002); S.add(box((sg*.070,1.340,z + .012), (.040,.038,.006), rot('y', sg*17).T @ rot('z', -sg*7).T, .004), M['armor2'], .001)
            S.add(box((sg*.135,1.19,.075), (.028,.080,.050), rot('y', sg*48).T, .016), M['armor'], .003)
            S.add(ell((sg*.115,1.465,.0), (.075,.030,.085)), M['armor'], .004)
        for i, y in enumerate((1.225,1.160,1.100)): S.add(box((0,y,torso_z(0,y) + .046), (.092 - i*.010,.028,.016), None, .010), M['armor' if i % 2 == 0 else 'armor2'], .002)
        S.add(box((0,1.25,torso_z(0,1.25,True) - .062), (.120,.140,.034), None, .022), M['armor'], .003); S.add(box((0,1.25,torso_z(0,1.25,True) - .096), (.050,.095,.012), None, .007), M['armor2'], .001)
        S.add(cyl((.105,1.38,-.17), (.115,1.62,-.18), .0045), M['dark'], 0)
        S.add(field(lambda p: smax(smax(np.sqrt(p[0]**2 + (p[2]+.005)**2) - .098, .078 - np.sqrt(p[0]**2 + (p[2]+.005)**2), .004), ax(p[1] - 1.505 + p[2]*.35) - .030, .006), (-.11,1.42,-.12), (.11,1.60,.11)), M['armor2'], .003)
    return S

def head(heavy):
    S = Sculpt(); ax = np.abs
    fo = Sculpt(); K = -1
    fo.add(ell((0,1.708,-.008), (.0785,.098,.098)), K); fo.add(ell((0,1.648,.022), (.060,.078,.074)), K, .03); fo.add(ell((0,1.602,.058), (.030,.024,.032)), K, .03)
    fo.add(ell((0,1.664,.080), (.050,.020,.018)), K, .02); fo.add(ell((0,1.702,.080), (.054,.013,.018)), K, .018)
    fo.add(capsule((0,1.690,.090), (0,1.652,.111), .0085, .0125), K, .014); fo.add(ell((0,1.625,.090), (.026,.013,.012)), K, .012)
    for sg in (1,-1): fo.add(ell((sg*.031,1.683,.101), (.019,.0125,.016)), K, .012, True)
    def face(p):
        sh = np.shape(p[0]); return fo.at(np.stack([np.ravel(v) for v in p], 1))[0].reshape(sh)
    bb = ((-.10,1.52,-.13), (.10,1.82,.14))
    if not heavy:
        S.add(field(face, *bb), M['skin'])
        for sg in (1,-1):
            c = V(sg*.0315,1.6835,.0790); S.add(ell(c, (.0128,)*3), M['eye']); S.add(ell(c + V(0,0,.0092), (.0062,.0062,.0045)), M['iris'])
            S.add(cut(ell(c, (.0148,)*3), lambda p, c=c: c[1] + .0032 - p[1], k=.001), M['skin'], .002); S.add(cut(ell(c, (.0146,)*3), lambda p, c=c: p[1] - c[1] + .0052, k=.001), M['skin'], .002)
            S.add(capsule((sg*.016,1.7005,.0975), (sg*.047,1.7030,.0840), .0040, .0028), M['brow'], .002)
    # balaclava: everything but an eye slot
    slot = lambda p: smax(ax(p[1] - 1.6865 - .00*p[0]) - .0195 + .25*np.maximum(.04 - ax(p[0]), 0)*0, .02 - p[2], .004)
    wr = lambda p: .0030*(noise(p[0]*30+40, p[1]*55+40, p[2]*30+40) - .5)*(p[1] < 1.66)
    S.add(field(lambda p: smax(face(p) - .0052 - wr(p), -slot(p), .003), *bb), M['mask'], 0)
    S.add(field(lambda p: capsule((0,1.49,-.012), (0,1.60,-.004), .073, .064)[0](p) - .006*(1 - ax(2*noise(p[0]*9+40, p[1]*48+40, p[2]*9+40) - 1)*1.6), (-.09,1.44,-.10), (.09,1.66,.08)), M['mask'], .012)
    # helmet: high-cut shell
    hc = V(0,1.712,-.012); HR = V(.111,.116,.131); hm = M['helmet'] if not heavy else M['armor2']
    out, inn = ell(hc, HR)[0], ell(hc, HR - .011)[0]
    bot = lambda p: np.interp(p[2] + .30*ax(p[0])*0, [-.14,-.08,-.045,-.01,.05,.075,.13], [1.640,1.645,1.668,1.712,1.716,1.722,1.728]) - p[1]
    S.add(field(lambda p: smax(smax(out(p), -inn(p), .002), bot(p), .003), hc - HR, hc + HR), hm, 0)
    S.add(field(lambda p: smax(smax(out(p) - .0028, -inn(p), .001), ax(bot(p) + .003) - .0045, .002), hc - HR, hc + HR), M['dark'], .001)
    for sg in (1,-1):
        S.add(field(lambda p, sg=sg: smax(smax(out(p) - .0065, ax(p[1] - 1.7385 + (p[2])*.10) - .0095, .002), smax(ax(p[2] + .012) - .062, -sg*p[0], .002), .002), hc - HR, hc + HR), M['dark'], .001)
        S.add(cyl((sg*.095,1.765,.040), (sg*.106,1.765,.043), .005), M['dark'], 0)
        # headset cup, band
        S.add(ell((sg*.093,1.672,-.004), (.026,.041,.034)), M['strap'], .003); S.add(ell((sg*.105,1.672,-.004), (.017,.030,.024)), M['dark'], .001); S.add(capsule((sg*.103,1.70,-.004), (sg*.110,1.745,-.008), .007), M['dark'], .002)
        S.add(path([(sg*.0835,1.690,.030),(sg*.0755,1.645,.040),(sg*.050,1.604,.052),(sg*.018,1.584,.060)], .0050), M['strap'], .001); S.add(path([(sg*.0835,1.690,-.045),(sg*.080,1.650,-.010),(sg*.0755,1.645,.040)], .0045), M['strap'], .001)
    S.add(ell((0,1.594,.066), (.024,.012,.024)), M['strap'], .002)
    S.add(path([(.108,1.655,.012),(.106,1.625,.055),(.080,1.612,.098),(.045,1.622,.120)], .0030), M['dark'], 0); S.add(ell((.036,1.625,.123), (.013,.0065,.0065)), M['dark'], .002)
    S.add(field(lambda p: smax(out(p) - .0022, smax(ax(p[0]) - .030, ax(p[1]-1.800) - .024, .003), .001), hc - HR, hc + HR), M['strap'], 0)
    # NVG mount, flipped up
    S.add(box((0,1.775,.110), (.022,.024,.010), rot('x', 25), .004), M['dark'], .001); S.add(box((0,1.808,.108), (.012,.022,.012), rot('x', 14), .003), M['gun2'], 0)
    S.add(box((0,1.838,.098), (.046,.0085,.014), None, .004), M['gun2'], .002)
    for sg in (1,-1):
        c = V(sg*.034,1.852,.098); d = nrm(V(0,.16,1)); S.add(cyl(c - d*.052, c + d*.030, .0172, .004), M['dark'], .001); S.add(cyl(c + d*.022, c + d*.052, .0212, .004, .0175), M['gun2'], 0); S.add(cyl(c - d*.066, c - d*.045, .0195, .004), M['gun2'], 0); S.add(cyl(c - d*.012, c - d*.004, .0188, .001), M['gun2'], 0)
    if heavy:
        S.add(field(lambda p: smax(smax(face(p) - .017, ax(p[1]-1.690) - .034, .008), .0 - p[2], .004), bb[0], (.12,1.75,.16)), M['dark'], .002)   # goggle frame
        S.add(ell((0,1.628,.060), (.058,.040,.058)), M['armor2'], .006); S.add(box((0,1.628,.115), (.022,.018,.010), None, .007), M['armor'], .003)
        for x in (-.011,0,.011): S.add(box((x,1.628,.126), (.0025,.012,.003), None, .001), M['dark'], 0)
        S.add(ell((0,1.76,-.012), (.040,.076,.136)), M['armor'], .003)
    return S.shift(0, HEAD_DY, 0)
def lens(heavy):
    """glowing parts: NVG objectives, plus the visor on the heavy"""
    S = Sculpt()
    for sg in (1,-1):
        c = V(sg*.034,1.852,.098); d = nrm(V(0,.16,1)); S.add(cut(ell(c + d*.030, (.0172,.0172,.0172)), lambda p, c=c, d=d: d[2]*(c[2]+.032-p[2]) + d[1]*(c[1]+.005-p[1]), k=.001), 0)
    if heavy: S.add(ell((0,1.688,.052), (.0760,.0235,.0800)), 0)
    return S.shift(0, HEAD_DY, 0)

# ---------------------------------------------------------------- weapons, gun space (z forward, y up)
def rifle():
    S = Sculpt(); g, g2, dk = M['gun'], M['gun2'], M['dark']; a = np.abs
    S.add(box((0,-.004,.325), (.0155,.0185,.098), None, .004), g); S.add(box((0,-.030,.318), (.0125,.014,.085), None, .004), g, .003)      # upper, lower
    S.add(cyl((0,.0,.235), (0,.0,.05), .0145), dk, .001); S.add(box((0,-.004,.075), (.0165,.027,.070), None, .010), g2, .002); S.add(box((0,-.045,.035), (.0145,.034,.030), rot('x', 28), .008), g2, .008); S.add(box((0,-.022,.004), (.0165,.058,.0075), None, .005), dk, .002)
    S.add(box((0,-.074,.258), (.0135,.044,.0185), rot('x', -20), .010), g2, .003); S.add(box((0,-.056,.300), (.0045,.0025,.026), None, .002), g); S.add(box((0,-.046,.326), (.0045,.012,.003), None, .002), g); S.add(box((0,-.045,.298), (.0025,.010,.003), rot('x', 15), .001), M['metal'])
    S.add(box((0,-.052,.352), (.0135,.020,.031), None, .004), g, .002)
    for i in range(6): S.add(box((0,-.075 - i*.0225,.354 + i*i*.0014), (.0112,.0135,.0275), rot('x', -4 - i*3.4), .003), g2, .001)
    for z in np.arange(.236, .66, .0125): S.add(box((0,.0245,z), (.0105,.0035,.0036), None, .001), g)
    S.add(box((0,.019,.445), (.0085,.004,.213), None, .001), g)
    S.add(cyl((0,.0,.415), (0,.0,.655), .0232, .003), g2, .001)
    for k in range(8):
        t = k*np.pi/4 + np.pi/8
        for z in np.arange(.44,.64,.034): S.add(box((np.sin(t)*.0235, np.cos(t)*.0235, z), (.0040,.0035,.0110), np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1]]), .003), dk, .001, True)
    S.add(cyl((0,0,.65), (0,0,.70), .0085), g); S.add(cyl((0,0,.692), (0,0,.905), .0192, .004), dk)
    for z in (.712,.728,.744): S.add(torus((0,0,z), (0,0,1), .0192, .0014), g2, .001)
    S.add(cyl((0,0,.89), (0,0,.93), .0055), g, 0, True)
    S.add(box((0,.036,.345), (.0165,.009,.036), None, .003), g2); S.add(field(lambda p: smax(smax(box((0,.062,.352), (.0205,.023,.024), None, .009)[0](p), -box((0,.062,.352), (.0155,.0175,.05), None, .006)[0](p), .001), .04 - p[1], .002), (-.03,.03,.32), (.03,.09,.39)), dk); S.add(box((0,.041,.318), (.0175,.012,.017), None, .004), dk)
    S.add(box((.0265,.0,.60), (.008,.011,.036), None, .003), M['tan'], .001); S.add(cyl((-.024,-.004,.565), (-.024,-.004,.655), .0115, .002), dk); S.add(cyl((-.024,-.004,.645), (-.024,-.004,.668), .0145, .002, .010), g2)
    S.add(box((0,-.0,.225), (.012,.005,.012), None, .002), g); S.add(box((-.0165,-.004,.345), (.0015,.0085,.026), None, .001), M['metal'])
    return S
def rlens():
    return Sculpt().add(box((0,.0625,.356), (.0158,.0178,.0015), None, .001), 0)
def rpg():
    S = Sculpt(); o, d = M['olive'], M['dark']
    S.add(cyl((0,0,-.30), (0,0,.52), .0225, .002), o); S.add(cyl((0,0,-.02), (0,0,.24), .031, .008), M['wood'], .002)
    S.add(field(lambda p: smax(np.abs(np.sqrt(p[0]**2+p[1]**2) - np.interp(p[2], [-.46,-.30], [.052,.0225])) - .003, np.abs(p[2]+.38) - .08, .002), (-.06,-.06,-.47), (.06,.06,-.29)), o)
    for z in (-.05,.27,.42,.50): S.add(cyl((0,0,z-.008), (0,0,z+.008), .027, .003), d, .001)
    S.add(box((0,-.075,.27), (.013,.048,.018), rot('x', -16), .009), M['wood'], .003); S.add(box((0,-.035,.30), (.009,.016,.045), None, .005), d, .002); S.add(box((0,-.07,.10), (.012,.042,.016), rot('x', 6), .009), M['wood'], .003)
    S.add(box((.036,.030,.22), (.010,.030,.022), None, .005), d, .002); S.add(cyl((.040,.055,.16), (.040,.055,.30), .016, .003), d, .001)
    S.add(field(lambda p: np.sqrt(p[0]**2+p[1]**2) - np.interp(p[2], [.50,.545,.60,.66,.70,.76,.81,.823], [.017,.019,.034,.0445,.0445,.030,.012,.004]), (-.05,-.05,.505), (.05,.05,.822)), M['olive'])
    S.add(cyl((0,0,.668), (0,0,.690), .0462, .002), d); S.add(cyl((0,0,.80), (0,0,.835), .006), M['metal'])
    return S
def knife():
    S = Sculpt(); S.add(box((0,0,0), (.011,.016,.058), None, .009), M['gun2'])
    for z in np.arange(-.04,.05,.016): S.add(torus((0,0,z), (0,0,1), .0165, .0022), M['dark'], .001)
    S.add(box((0,0,.064), (.008,.030,.005), None, .003), M['dark'])
    S.add(field(lambda p: smax(np.abs(p[0]) - np.interp(p[1], [-.018,.004], [.0006,.0028]), smax(np.abs(p[1]) - .018, (p[2]-.262) + np.maximum(p[1]+.018,0)*1.2, .002), .001), (-.005,-.02,.06), (.005,.02,.265)), M['steel']); return S
def frag():
    S = Sculpt(); S.add(ell((0,0,0), (.030,.038,.030)), M['olive'])
    S.add(cyl((0,.030,0), (0,.052,0), .012), M['metal'], .002); S.add(path([(0,.054,.0),(.018,.050,0),(.033,.020,0),(.036,-.015,0)], .0045), M['metal'], .001); S.add(torus((-.022,.050,0), (0,0,1), .013, .0018), M['metal']); S.add(cyl((0,.009,0), (0,.015,0), .0312), M['tan']); return S
