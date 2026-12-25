"""Civilians: the hostage (standing, and seated with the arms tied behind the back) and the VIP. Same sculpting kit as the soldiers."""
from soldier import *
for m in [('jacket',(86,83,57),.88,0,0),('jacket2',(72,69,47),.9,0,0),('pants',(80,71,53),.9,0,0),('pants2',(68,60,45),.9,0,0),('face',(190,142,114),.60,0,0),('lip',(172,114,96),.45,0,0),('hair',(58,42,31),.7,0,0),('beanie',(54,58,52),.95,0,0),
          ('tape',(134,137,141),.42,.1,0),('tee',(52,54,54),.9,0,0),('suit',(44,45,50),.8,0,0),('suit2',(36,37,41),.8,0,0),('shirt',(226,227,230),.8,0,0),('tie',(134,20,30),.55,0,0),('shoe',(26,24,24),.28,0,0),('lens',(10,10,12),.08,.1,0),
          ('card',(228,230,234),.4,0,0),('card2',(46,84,156),.4,0,0),('card3',(178,40,46),.4,0,0),('snap',(46,44,38),.4,.6,0),('boot2',(70,54,39),.7,0,0),('sole2',(40,34,29),.9,0,0),('beam',(92,89,85),.78,.2,0),('wood2',(66,59,52),.8,0,0),('rope',(160,132,92),.9,0,0),('leather',(94,50,29),.42,0,0),('leather2',(74,38,22),.45,0,0),('brass',(186,146,72),.3,.9,0),('shell',(176,34,28),.45,0,0),('ammo',(72,80,50),.55,.15,0)]:
    M[m[0]] = len(MATS); MATS.append(m)
SEAT = V(0,-.405,-.13)                                # how far the seated torso moves from the standing one
def joints(kind):
    """per side (+1 = left): shoulder, elbow, wrist, hand direction, palm normal; hip, knee, ankle"""
    out = {}
    for s in (1, -1):
        m = lambda *v: V(v[0]*s, v[1], v[2])
        if kind == 'seat': out[s] = dict(s=m(.200,1.418,-.012)+SEAT, e=m(.292,.775,-.262), w=m(.150,.585,-.345), d=nrm(m(-.55,-.80,-.05)), n=nrm(m(-.62,.42,-.66)), h=m(.100,.520,-.120), k=m(.158,.545,.300), a=m(.168,.105,.300), curl=.8)
        else:
            c = kind == 'vip' and s > 0
            out[s] = dict(s=m(.198,1.418,-.012), e=m(.262,1.145,-.030), w=m(.292,.905,.030), d=nrm(m(.03,-1,.10)), n=nrm(m(-1,-.02,.12)), h=m(*HIP), k=m(*KNEE), a=m(*ANK), curl=1.9 if c else .55)
    return out

# ---------------------------------------------------------------- head
HA = [-.115,-.06,-.030,-.012,.012,.026,.040,.056,.080,.1]; HL = [1.612,1.622,1.650,1.704,1.690,1.690,1.750,1.768,1.7745,1.777]     # hair line: z -> y
def face_field():
    F = Sculpt(); a = lambda pr, k=0., sub=False: F.add(pr, -1, k, sub)
    a(ell((0,1.724,-.014), (.0765,.090,.099))); a(ell((0,1.660,.018), (.0610,.076,.072)), .03); a(ell((0,1.601,.062), (.024,.018,.022)), .028)
    for s in (1,-1): a(ell((s*.045,1.630,.010), (.021,.034,.038)), .026); a(ell((s*.0385,1.650,.050), (.0215,.034,.027)), .024); a(ell((s*.042,1.667,.060), (.024,.020,.022)), .026)
    a(ell((0,1.7125,.078), (.052,.0105,.0175)), .018); a(capsule((0,1.700,.089), (0,1.661,.1075), .0062, .0092), .011); a(ell((0,1.6555,.1070), (.0105,.0095,.0100)), .005)
    for s in (1,-1): a(ell((s*.0112,1.6535,.0965), (.0070,.0066,.0090)), .005); a(ell((s*.0056,1.6462,.1035), (.0030,.0028,.0042)), .002, True)
    a(ell((0,1.628,.0755), (.029,.020,.0165)), .015); a(ell((0,1.6115,.0850), (.012,.0036,.009)), .012, True)
    for s in (1,-1): a(ell((s*.0315,1.6945,.1000), (.0175,.0100,.0130)), .012, True)
    for s in (1,-1):
        E = rot('y', s*-22) @ rot('x', -8); a(ell((s*.0795,1.684,-.012), (.0085,.0310,.0190), E.T), .005); a(ell((s*.0865,1.6880,-.0065), (.0055,.0175,.0105), E.T), .003, True); a(ell((s*.0768,1.660,-.004), (.0060,.0090,.0085)), .003)
    return F
def bald_head(S, hair=True, beanie=False, tape=False, glasses=False):
    ff = face_field(); bb = ((-.105,1.52,-.13), (.105,1.83,.14)); fc = M['face']
    def face(p):
        sh = np.shape(p[0]); return ff.at(np.stack([np.ravel(v) for v in p], 1))[0].reshape(sh)
    S.add(field(face, *bb), fc); S.add(capsule((0,1.455,-.022), (0,1.625,-.014), .060, .0565), fc, .018)
    S.add(capsule((0,1.560,.030), (0,1.585,.034), .010, .008), fc, .012)
    lip = M['lip']
    S.add(path([(-.0245,1.6272,.0800),(-.0085,1.6300,.0900),(0,1.6288,.0912),(.0085,1.6300,.0900),(.0245,1.6272,.0800)], .0030), lip, .003); S.add(path([(-.0205,1.6252,.0815),(-.007,1.6212,.0896),(.007,1.6212,.0896),(.0205,1.6252,.0815)], .0036), lip, .003)
    for s in (1,-1):
        c = V(s*.0315,1.6945,.0752); S.add(ell(c, (.0128,)*3), M['eye']); S.add(ell(c + V(0,-.0002,.0040), (.0092,.0092,.0092)), M['eye'], .002)
        S.add(cut(ell(c, (.0149,)*3), lambda p, c=c: c[1] + .0038 + .05*(p[0]-c[0])*np.sign(c[0])*-1 - p[1], k=.001), fc, .002); S.add(cut(ell(c, (.0146,)*3), lambda p, c=c: p[1] - c[1] + .0050, k=.001), fc, .002)
        S.add(path([(s*.0130,1.7112,.0958),(s*.027,1.7138,.0945),(s*.040,1.7135,.0868),(s*.0465,1.7100,.0808)], .0029), M['hair'], .002)
    if hair:
        def hr(p):
            n = noise(p[0]*150+40, p[1]*60+40, p[2]*60+40); t = .0045 + .0125*sstep(1.70,1.80,p[1]) + .007*sstep(.0,.07,p[2])*sstep(1.765,1.785,p[1])
            t = t if not beanie else .0045
            return smax(face(p) - t - .0070*(n - .5) - .011*(noise(p[0]*48+40+p[2]*18, p[1]*22+40, p[2]*24+40) - .5)*sstep(1.69,1.77,p[1]), np.interp(p[2], HA, HL) + .006*(noise(p[0]*120+40, p[1]*30+40, p[2]*90+40) - .5) - p[1], .005)
        S.add(field(hr, *bb), M['hair'])
        for s in (1,-1): S.add(ell((s*.0795,1.684,-.012), (.0080,.030,.018), (rot('y', s*-22) @ rot('x', -8)).T), fc)
    if beanie:
        rib = lambda p: .0016*np.cos(np.arctan2(p[0], p[2]+.012)*64)
        S.add(field(lambda p: smax(face(p) - .0085 - .013*sstep(1.77,1.83,p[1]) - .006*(noise(p[0]*22+40,p[1]*22+40,p[2]*22+40)-.5) - rib(p)*sstep(1.83,1.79,p[1]), 1.735 + .25*p[2] - p[1], .005), bb[0], (.12,1.86,.14)), M['beanie'])
        S.add(field(lambda p: smax(face(p) - .0125 - rib(p), np.abs(p[1] - 1.752 - .22*p[2]) - .0200, .008), (-.12,1.68,-.15), (.12,1.80,.14)), M['beanie'], .002)
    if tape:
        S.add(field(lambda p: smax(smax(np.maximum(face(p), -1) - .0052 - .0022*(noise(p[0]*40+40, p[1]*260+40, p[2]*40+40) - .5), np.abs(p[1] - 1.6245 + .05*(p[2]-.08)) - .0215 - .004*(noise(p[0]*70+40, 40.5+p[1]*0, p[2]*70+40) - .5), .002), -.030 - p[2], .002), (-.10,1.58,-.05), (.10,1.67,.13)), M['tape'], .004)
        S.add(field(lambda p: smax(face(p) - .0068, np.abs(p[1] - 1.632 - .06*p[0]) - .010, .002), (-.10,1.60,.03), (.10,1.66,.13)), M['tape'], .001)
    if glasses:
        for s in (1,-1):
            Fg = rot('y', s*14).T @ np.eye(3); c = V(s*.0335,1.6925,.0945); S.add(smooth_lens(c, Fg, .0290, .0215, .0022), M['lens'], .001); S.add(box(c + V(0,.0185,.0003), (.0255,.0026,.0034), Fg, .002), M['shoe'], .002)
            S.add(path([(s*.0600,1.7050,.0845),(s*.0790,1.7030,.035),(s*.0845,1.7000,-.008),(s*.0835,1.688,-.024)], .0028), M['shoe'], 0)
        S.add(capsule((-.010,1.702,.1020), (.010,1.702,.1020), .0026), M['shoe'], 0)
def smooth_lens(c, F, w, h, t):
    def f(p):
        q = [sum((p[i]-c[i])*F[k][i] for i in range(3)) for k in range(3)]; return smax((((np.abs(q[0])/w)**2.8 + (np.abs(q[1] + .12*q[0]*0)/h)**2.8)**(1/2.8) - 1)*h, np.abs(q[2] + 5*q[0]**2) - t, .001)
    return (f, c - .04, c + .04)
def paint_face(v, m, c):
    """stubble, blush and darker sockets on top of the flat skin colour; v in standing coordinates"""
    k = m == M['eye']; x, y, z = v[k].T; d = np.hypot(np.abs(x) - .0312, y - 1.6945); e = c[k]; g = .75 + .5*noise(np.arctan2(y - 1.6945, np.abs(x) - .0312)*7 + 40, d*200 + 40, x*0 + 40.5)
    e = np.array([.50,.46,.43])*np.clip(1.15 - 14*d - 18*np.maximum(y - 1.6965, 0), .35, 1.1)[:,None]; ir = np.array([.085,.062,.038])*g[:,None]*(1 - .7*sstep(.0040,.0056,d))[:,None]; e = e + (ir - e)*sstep(.0060,.0052,d)[:,None]; e = e*(1 - .97*sstep(.0027,.0021,d))[:,None]; hl = sstep(.0013,.0007,np.hypot(np.abs(x) - .0312 + .0016*np.sign(x), y - 1.6968))[:,None]; c[k] = e*(1-hl) + .8*hl
    k = m == M['face']; x, y, z = v[k].T; b = c[k]
    st = sstep(1.652,1.632,y)*sstep(-.035,.010,z)*sstep(1.566,1.592,y); st = np.maximum(st, sstep(1.690,1.665,y)*sstep(.036,.018,z)*sstep(-.02,.0,z)*.8*(np.abs(x) > .05)*(y > 1.58)); st = st*(.45 + .75*noise(x*900+40, y*900+40, z*900+40))
    b = b*(1 - .58*np.clip(st,0,1)[:,None]*np.array([.85,.95,1.])); bl = np.exp(-(((np.abs(x)-.043)/.018)**2 + ((y-1.660)/.017)**2))*(z > .03) + .8*np.exp(-((x/.012)**2 + ((y-1.656)/.012)**2))*(z > .08)
    b = b*(1 + .14*bl[:,None]*np.array([.35,-.55,-.5])); so = np.exp(-(((np.abs(x)-.0315)/.017)**2 + ((y-1.690)/.010)**2))*(z > .05); c[k] = b*(1 - .26*so[:,None]); return c

# ---------------------------------------------------------------- hands, arms, legs
def bare_hand(S, w, d, n, side, curl):
    d = nrm(d); n = nrm(n - d*(n@d)); a = nrm(np.cross(n, d))*side; a = a if a[2] > 0 or abs(a[2]) < .3 else -a; mt = M['face']; F = np.array([a, d, n])      # a points to the thumb side
    S.add(capsule(w - d*.030, w + d*.020, .0245, .0235), mt, .008); S.add(box(w + d*.052, (.0385,.044,.0135), F, .013), mt, .016); S.add(ell(w + d*.040 + a*.024 + n*.007, (.018,.030,.014), F), mt, .010)
    for i in range(4):
        b = w + d*(.090 - .003*abs(i-1)) + a*(.0290 - i*.0193); L = [(.043,.027,.020),(.047,.030,.021),(.044,.028,.021),(.034,.021,.018)][i]; r = [.0086,.0089,.0085,.0074][i]; ang = .12*curl; q = b
        for j in range(3): ang += curl*(.38,.55,.35)[j]; e = q + (d*np.cos(ang) + n*np.sin(ang))*L[j]; S.add(capsule(q, e, r*(1-.07*j), r*(.95-.07*j)), mt, .004 if j else .007); q = e
    t0 = w + d*.026 + a*.028 + n*.004; t1 = t0 + nrm(d*.72 + a*.50 + n*.34)*.043; t2 = t1 + nrm(d*.92 + a*.10 + n*.40*max(.6,curl))*.031; S.add(capsule(t0, t1, .0150, .0112), mt, .010); S.add(capsule(t1, t2 , .0108, .0088), mt, .003)
def arm_p(kind, sd):
    S = Sculpt(); j = joints(kind)[sd]; s, e, w = j['s'], j['e'], j['w']; suit = kind == 'vip'; mt = M['suit' if suit else 'jacket']; q = .86 if suit else 1.; fa = nrm(w - e); A = .55 if suit else 1.
    bare_hand(S, w, j['d'], j['n'], sd, j['curl'])
    S.add(limb(s, e, [(0,.071*q),(.25,.074*q),(.7,.067*q),(1,.062*q)], [(.92,.28,.0120,.032),(.16,.24,.010,.040),(.5,.3,.0065,.048)], 3 if sd > 0 else 6, A), mt, .006)
    S.add(limb(e, w - fa*.022, [(0,.062*q),(.25,.062*q),(.75,.053*q),(1,.045*q)], [(.06,.24,.0125,.030),(.78,.3,.0090,.030)], 8 if sd > 0 else 11, A), mt, .014)
    S.add(ell(s + V(-sd*.006,-.004,0), (.068*q,.070*q,.074*q)), mt, .03)
    if suit: S.add(cyl(w - fa*.030, w - fa*.008, .0330, .004), M['shirt'], .001); [S.add(ell(e + fa*(.185 + i*.012) - nrm(V(0,0,1))*.0425, (.0045,.0045,.003)), M['shoe'], 0) for i in range(3)]
    else:
        S.add(cyl(w - fa*.052, w - fa*.016, .0475, .007), M['jacket2'], .002); ua = nrm(e - s); o = nrm(V(sd,.05,.1) - ua*(V(sd,.05,.1)@ua)); Fo = np.array([np.cross(ua, o), ua, o])
        if kind != 'seat': S.add(box(s + ua*.135 + o*.071, (.036,.045,.008), Fo, .006), mt, .004); S.add(box(s + ua*.098 + o*.077, (.038,.015,.006), Fo, .004), M['jacket2'], .001)
    return S
def legs_p(kind):
    S = Sculpt(); J_ = joints(kind); suit = kind == 'vip'; seat = kind == 'seat'; mt = M['suit2' if suit else 'pants']; q = .88 if suit else 1.; A = .30 if suit else 1.0
    for sg in (1,-1):
        h, k, a = J_[sg]['h'], J_[sg]['k'], J_[sg]['a']; a2 = a + V(0,-.030 if suit else .085,0); sd = 21 if sg > 0 else 34
        S.add(limb(h, k, [(0,.104*q),(.2,.106*q),(.55,.092*q),(.85,.078*q),(1,.074*q)], [(.02,.22,.013,.042),(.95,.22,.013,.030),(.5,.35,.008,.055)], sd, A), mt, .03)
        S.add(limb(k, a2, *(([(0,.066),(.3,.069),(.7,.068),(.9,.070),(1,.071)], [(.02,.2,.012,.030),(.90,.14,.016,.030),(.5,.3,.008,.05)]) if suit else ([(0,.074),(.3,.077),(.7,.073),(.92,.074),(1,.068)], [(.02,.2,.013,.030),(.90,.26,.017,.028),(.5,.3,.010,.045)])), sd+3, A*(1.6 if suit else 1)), mt, .02)
        if suit: S.add(box(V(a2[0],a2[1]-.062,a2[2]), (.12,.060,.12), np.eye(3), .001), -1, .003, True)
        toe = nrm(V(sg*.17,0,1)); side = V(toe[2],0,-toe[0]); F = np.array([side, V(0,1,0), toe]); hb = V(a[0],0,a[2])
        if suit:
            sh = M['shoe']; S.add(capsule(hb + V(0,.050,0) - toe*.030, hb + V(0,.115,0) - toe*.012, .037, .036), sh); S.add(ell(hb + V(0,.044,0) + toe*.045, (.040,.036,.095), F), sh, .02); S.add(ell(hb + V(0,.034,0) + toe*.130, (.036,.026,.060), F), sh, .02)
            S.add((lambda p, c0=hb + toe*.052, F=F: smax(sole(p, c0, F) + .004, p[1] - .016, .002),)+(hb - V(.16,0,.16), hb + V(.16,.034,.22)), sh, .003)
            for i in range(4): y = .064 + i*.0095; c = hb + V(0,y+.012,0) + toe*(.092 - i*.014); S.add(capsule(c - side*.014, c + side*.014, .0022), M['suit2'], .001)
        else:
            bt = M['boot2']; S.add(capsule(a2 + V(0,.02,0), V(a[0],.10,a[2]), .055, .048), bt); S.add(capsule(hb + V(0,.062,0) - toe*.022, hb + V(0,.062,0) + toe*.03, .044, .046), bt, .02)
            S.add(ell(hb + V(0,.052,0) + toe*.115, (.050,.044,.086), F), bt, .03); S.add(ell(hb + V(0,.085,0) + toe*.055, (.039,.046,.065), F), bt, .03); S.add(ell(hb + V(0,.046,0) + toe*.150, (.047,.038,.050), F), bt, .02)
            S.add((lambda p, c0=hb + toe*.052, F=F: sole(p, c0, F),)+(hb - V(.16,0,.16), hb + V(.16,.034,.2)), M['sole2'], .002)
            for i in range(5): y = .108 + i*.018; z = .050 if y > .13 else .064; c = V(a[0],y,a[2]) + toe*z; S.add(capsule(c - side*.019 + V(0,.006,0), c + side*.019 - V(0,.004,0), .0028), M['tan'], .001)
            ax = nrm(k - h); o = V(sg,0,0) - ax*(ax[0]*sg); o = nrm(o + (V(0,.12,0) if seat else V(0,0,.12))); Fp = np.array([np.cross(-ax, o), -ax, o]); pc = h + ax*(.225 if not seat else .215)
            S.add(box(pc + o*.090, (.052,.064,.013), Fp, .010), mt, .006); S.add(box(pc + o*.101 - ax*.045, (.054,.018,.008), Fp, .005), M['pants2'], .002); S.add(ell(pc + o*.110 - ax*.040, (.005,.005,.003), Fp), M['snap'], 0)
            s2 = nrm(a2 - k); kn = nrm(V(0,0,1) - s2*s2[2]) if not seat else nrm(V(0,.8,1)); Fk = np.array([np.cross(-s2, kn), -s2, kn])
            S.add(ell(k + kn*.040, (.058,.080,.036), Fk), mt, .030)
    if seat: S.add(ell((0,.525,-.135), (.185,.100,.135)), mt, .04); S.add(ell((0,.545,-.02), (.10,.06,.10)), mt, .05)
    else:
        S.add(field(torso_low, (-.20,.80,-.15), (.20,1.12,.15)), mt, .035)
    return S

# ---------------------------------------------------------------- upper bodies
JY = [.80,.90,1.0,1.10,1.20,1.30,1.38,1.43,1.47,1.50,1.54]
JX = dict(j=[.198,.197,.190,.183,.188,.198,.202,.184,.130,.090,.076], s=[.186,.186,.178,.170,.180,.198,.202,.180,.122,.082,.068]); JZ = dict(j=[.140,.140,.135,.127,.130,.137,.134,.116,.092,.078,.070], s=[.128,.128,.122,.114,.122,.134,.128,.110,.086,.070,.062])
def coat(k): return lambda p, g=0.: (lambda wx, wz, cz: ((((np.abs(p[0])/wx)**2.5 + (np.abs(p[2]-cz)/wz)**2.5)**(1/2.5) - 1)*np.minimum(wx, wz)*.95 - g))(np.interp(p[1], JY, JX[k]), np.interp(p[1], JY, JZ[k]), np.interp(p[1], TY, TC))
def coat_z(k, x, y): wx, wz = np.interp(y, JY, JX[k]), np.interp(y, JY, JZ[k]); return np.interp(y, TY, TC) + wz*max(1 - (abs(x)/wx)**2.5, 0)**.4
def yoke(q): return lambda p: np.minimum(capsule((.045,1.482,-.018), (.172,1.436,-.014), .054*q, .062*q)[0](p), capsule((-.045,1.482,-.018), (-.172,1.436,-.014), .054*q, .062*q)[0](p))
def folds(p, a=1.): n = noise(p[0]*13+40, p[1]*26+40, p[2]*13+40); m = noise(p[0]*7+40, p[1]*9+40, p[2]*7+40); return a*(.0060*(1 - np.abs(2*n-1)*1.7)*(.4 + np.exp(-((p[1]-1.05)/.14)**2)) + .007*(m - .5))
def jacket(kind):
    S = Sculpt(); ax = np.abs; C, Y_ = coat('j'), yoke(1.08); jk, j2 = M['jacket'], M['jacket2']; bot = .925 if kind == 'seat' else .800; seat = kind == 'seat'
    S.add(field(lambda p: smax(torso(p) - .002, 1.30 - p[1], .01), (-.21,1.28,-.15), (.21,1.53,.15)), M['tee'])
    S.add(cyl((0,1.44,-.020), (0,1.536,-.017), .0665, .006), M['tee'], .012); S.add(cyl((0,1.50,-.018), (0,1.70,-.017), .0600, .002), -1, .003, True)
    vee = lambda p: np.where(p[2] > -.02, smax(ax(p[0]) - (.008 + np.maximum(p[1]-1.375,0)*.62), 1.375 - p[1], .004), .1)
    body = lambda p, g=0.: smax(smin(C(p), Y_(p), .03) - folds(p) - g, bot - p[1], .010)
    shell = lambda p, g=0.: smax(smax(body(p, g), -vee(p), .006), p[1] - 1.50, .01)
    lo, hi = (-.24,bot-.02,-.17), (.24,1.54,.18); S.add(field(shell, lo, hi), jk, .001)
    if seat:                                                # the hem spreads over the lap
        for s in (1,-1): S.add(ell((s*.095,.985,.075), (.112,.082,.115), rot('x', 12)), jk, .035)
        S.add(ell((0,.955,-.03), (.205,.075,.135)), jk, .03)
    B = lambda y0, y1, x0, x1, g, z=1: field(lambda p: smax(smax(smax(shell(p, g), y0 - p[1], .002), smax(p[1] - y1, ax(p[0] - (x0+x1)/2) - (x1-x0)/2, .003), .002), .0 - z*p[2], .002), (x0-.02,y0-.02,-.01 if z > 0 else -.19), (x1+.02,y1+.02,.19 if z > 0 else .01))
    S.add(B(bot+.005 if not seat else 1.04, 1.385, -.020, .026, .0052), jk, .001); S.add(B(bot+.01 if not seat else 1.05, 1.38, .0225, .0245, .0066), j2, 0)
    for y in np.arange(.86 if not seat else 1.07, 1.37, .085): S.add(ell((.004,y,coat_z('j',.004,y)+.008), (.0058,.0058,.003)), M['snap'], 0)
    for s in (1,-1):
        if not seat: S.add(B(1.205,1.325, min(s*.050,s*.142), max(s*.050,s*.142), .0085), jk, .003)
        S.add(B(1.300,1.338, min(s*.046,s*.146), max(s*.046,s*.146), .0135), j2, .001); S.add(ell((s*.096,1.308,coat_z('j',.096,1.308)+.0165), (.005,.005,.003)), M['snap'], 0)
        if not seat: S.add(B(.850,.985, min(s*.050,s*.165), max(s*.050,s*.165), .0100), jk, .003); S.add(B(.965,1.008, min(s*.046,s*.170), max(s*.046,s*.170), .0155), j2, .001); S.add(ell((s*.107,.975,coat_z('j',.107,.975)+.019), (.005,.005,.003)), M['snap'], 0)
    if not seat: S.add(field(lambda p: smax(body(p, .0035), ax(p[1] - .815) - .013, .002), (-.24,.78,-.18), (.24,.85,.19)), j2, .001)
    S.add(field(lambda p: smax(shell(p, .0030), ax(p[1] - 1.075) - .0065, .003), (-.23,1.05,-.18), (.23,1.10,.19)), j2, .002)
    # hood lying on the shoulders, collar flaps in front
    nz = lambda p: .008*(1 - ax(2*noise(p[0]*16+40, p[1]*22+40, p[2]*16+40) - 1)*1.7); hp = [(.030,1.392,.137),(.066,1.445,.108),(.098,1.498,.052),(.108,1.532,-.010),(.092,1.550,-.070),(.045,1.556,-.108)]; pts = hp + [(0,1.556,-.116)] + [(-x,y,z) for x, y, z in hp[::-1]]
    P = path(pts, .0205); S.add((lambda p: P[0](p) - nz(p), P[1]-.01, P[2]+.01), jk, .010); P2 = path([(x*1.10,y-.030,z*1.05-.004) for x, y, z in pts], .0200); S.add((lambda p: P2[0](p) - nz(p), P2[1]-.01, P2[2]+.01), jk, .014)
    bag = ell((0,1.478,-.128), (.115,.078,.054)); S.add((lambda p: bag[0](p) - nz(p)*1.3, bag[1]-.015, bag[2]+.015), jk, .025)
    for s in (1,-1): S.add(path([(s*.052,1.425,.128),(s*.050,1.36,.150),(s*.053,1.31,.158)], .0024), M['tan'], 0)
    return S
def suit():
    S = Sculpt(); ax = np.abs; C0 = coat('s'); C = lambda p: smin(C0(p), smin(torso(p) - .010, smax(torso_low(p) - .013, p[1] - 1.12, .01), .01), .012); Y_ = yoke(.93); su, s2 = M['suit'], M['suit2']
    S.add(field(lambda p: smax(torso(p) - .0005, 1.125 - p[1], .01), (-.21,1.10,-.15), (.21,1.53,.15)), M['shirt'])
    S.add(cyl((0,1.43,-.022), (0,1.532,-.016), .0660, .005), M['shirt'], .010); S.add(cyl((0,1.50,-.018), (0,1.72,-.017), .0600, .002), -1, .003, True)
    for s in (1,-1): S.add(box((s*.031,1.502,.057), (.027,.020,.0040), rot('x', -28) @ rot('y', s*-26).T @ rot('z', s*24).T, .002), M['shirt'], .002)
    # tie
    tz = lambda y: torso_z(0, y) + .004
    S.add(field(lambda p: smax(smax(torso(p) - .0095 - .008*sstep(1.40,1.455,p[1]), ax(p[0]) - np.interp(p[1], [1.12,1.18,1.41,1.45], [.032,.034,.018,.013]), .004), smax(smax(1.125 - p[1], -p[2], .002), p[1] - 1.468, .002), .002), (-.05,1.10,.0), (.05,1.49,.17)), M['tie'], .001)
    S.add(capsule((0,1.447,.0960), (0,1.482,.0690), .0120, .0165), M['tie'], .003)
    V_ = lambda y: np.interp(y, [1.120,1.145,1.30,1.45,1.50], [0,.004,.040,.066,.070]); vee = lambda p: np.where(p[2] > -.01, smax(ax(p[0]) - V_(p[1]), 1.122 - p[1], .003), .1); skirt = lambda p: np.where(p[2] > 0, smax(ax(p[0]) - np.maximum(1.065 - p[1], 0)**1.4*.62, p[1] - 1.065, .004), .1)
    vent = lambda p: np.where(p[2] < 0, smax(ax(p[0]) - .0018, p[1] - 1.00, .002), .1)
    shell = lambda p, g=0.: smax(smax(smax(smax(smin(C(p), Y_(p), .03) - folds(p, .55) - g, .825 - p[1], .006), -vee(p), .004), -skirt(p), .006), smax(p[1] - 1.515, -vent(p), .002), .004)
    S.add(field(shell, (-.23,.80,-.17), (.23,1.54,.17)), su, .001)
    L_ = lambda y: np.interp(y, [1.125,1.340,1.372,1.380,1.392,1.47,1.50], [.004,.064,.070,.044,.056,.040,.030])
    S.add(field(lambda p: smax(smax(smin(C(p), Y_(p), .03) - folds(p, .55) - .0075, smax(V_(p[1]) - ax(p[0]), ax(p[0]) - V_(p[1]) - L_(p[1]), .002), .002), smax(1.125 - p[1], smax(p[1] - 1.505, -p[2], .003), .002), .0025), (-.17,1.10,0), (.17,1.53,.17)), s2, .0005)
    cl = path([(.072,1.478,.050),(.082,1.512,-.012),(.062,1.532,-.066),(0,1.540,-.088),(-.062,1.532,-.066),(-.082,1.512,-.012),(-.072,1.478,.050)], .0125); S.add(cl, su, .008)
    for y in (1.108,): S.add(ell((0.004,y,coat_z('s',0,y)+.006), (.0085,.0085,.0035)), M['shoe'], 0)
    for s in (1,-1): S.add(field(lambda p, s=s: smax(smax(shell(p, .0052), ax(p[1] - .985 - .05*(p[0]*s-.11)) - .017, .002), smax(ax(p[0] - s*.112) - .052, -p[2], .002), .002), (s*.112-.07,.94,0), (s*.112+.07,1.03,.17)), s2, .001)
    S.add(field(lambda p: smax(smax(shell(p, .0030), ax(p[1] - 1.292 - .12*(p[0]-.1)) - .0085, .002), smax(ax(p[0] - .108) - .036, -p[2], .002), .002), (.06,1.26,0), (.16,1.32,.17)), s2, .001)
    # visitor badge
    z = coat_z('s', .112, 1.255); F = rot('y', 20).T; c = V(.112,1.248,z + .010); S.add(box(c, (.0265,.0375,.0022), F, .0015), M['card'], 0); S.add(box(c + F.T @ V(0,.024,.0022), (.0235,.0085,.0010), F, .0008), M['card2'], 0); S.add(box(c + F.T @ V(-.008,-.004,.0022), (.0110,.0135,.0010), F, .0008), M['tan'], 0); S.add(box(c + F.T @ V(.0135,-.004,.0022), (.0065,.0120,.0010), F, .0008), M['card3'], 0); S.add(box(c + F.T @ V(0,-.027,.0022), (.0225,.0040,.0010), F, .0008), M['card2'], 0); S.add(box(c + V(0,.044,0), (.006,.010,.004), F, .002), M['metal'], 0)
    return S
def head_p(kind):
    S = Sculpt(); bald_head(S, beanie=kind == 'host', tape=kind == 'seat', glasses=kind == 'vip'); return S.shift(0, HEAD_DY, 0)
def parts(kind):
    up = suit() if kind == 'vip' else jacket(kind); hd = head_p(kind)
    if kind == 'seat': up.shift(*SEAT); hd.shift(*SEAT)
    return [('low', legs_p(kind), 4000), ('up', up, 4400), ('head', hd, 4200), ('armL', arm_p(kind, 1), 1700), ('armR', arm_p(kind, -1), 1700)] + ([('case', case(), 700)] if kind == 'vip' else [])
# ---------------------------------------------------------------- props
POST_Z = -.50
def strands(P, closed=False, r1=.0062, rs=.0072, pitch=.050):
    """three-strand twisted rope along a polyline; returns an SDF primitive"""
    P = np.asarray(P, float); P = np.r_[P, P[:1]] if closed else P; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = int(d[-1]/.0022); s = np.linspace(0, d[-1], n); C = np.stack([np.interp(s, d, P[:,k]) for k in range(3)], 1)
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:,None]; U = np.zeros_like(C); u = nrm(np.cross(T[0], V(.3,1,.2)))
    for i in range(n): u = nrm(u - T[i]*(u @ T[i])); U[i] = u
    W = np.cross(T, U); turns = round(d[-1]/pitch); ph = 2*np.pi*turns*s/d[-1]; Q = np.concatenate([C + r1*(np.cos(ph+a)[:,None]*U + np.sin(ph+a)[:,None]*W) for a in (0, 2.0944, 4.1888)])
    from scipy.spatial import cKDTree
    K = cKDTree(Q); R = r1 + rs
    def f(p): sh = np.shape(p[0]); q = np.stack([np.ravel(v) for v in p], 1); return (np.minimum(K.query(q, distance_upper_bound=.05, workers=-1)[0], .05) - rs).reshape(sh)
    return (f, C.min(0) - R - .004, C.max(0) + R + .004, C, U, W, closed)
def tubes(S, step=.045, sides=6, rad=.0140):
    """game mesh of a rope sculpt: plain tubes, the strands come from the normal map"""
    Vs, Fs, b = [], [], 0
    for C, U, W, cl in S.lines:
        n = max(6, int(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()/step)); i = np.linspace(0, len(C)-1, n + 1).astype(int); i = i[:-1] if cl else i; m = len(i); a = np.arange(sides)*2*np.pi/sides
        if cl:                                               # untwist so that the last ring meets the first
            t = np.arctan2(U[-1] @ W[0], U[-1] @ U[0]); a = a[None] - t*np.arange(m)[:,None]/m
        else: a = np.repeat(a[None], m, 0)
        Vs.append((C[i][:,None] + rad*(np.cos(a)[:,:,None]*U[i][:,None] + np.sin(a)[:,:,None]*W[i][:,None])).reshape(-1,3)); q = np.arange(m if cl else m-1)
        for k in range(sides): x, y = b + q*sides + k, b + ((q+1) % m)*sides + k; k2 = (k+1) % sides - k; Fs += [np.stack([x, x+k2, y+k2], 1), np.stack([x, y+k2, y], 1)]
        if not cl:
            for e, o in ((b, 1), (b + (m-1)*sides, 0)): Fs.append(np.array([(e, e+k+1, e+k) if o else (e, e+k, e+k+1) for k in range(1, sides-1)]))
        b += m*sides
    return np.concatenate(Vs).astype(np.float32), np.concatenate(Fs).astype(np.int32)
class Rope(Sculpt):
    def __init__(s): super().__init__(); s.lines = []
    def lay(s, pts, closed=False): p = strands(pts, closed); s.add(p[:3], M['rope']); s.lines.append(p[3:])
def smooth_loop(P, k=9):
    P = np.asarray(P); w = np.hanning(k + 2)[1:-1]; w /= w.sum(); return sum(np.roll(P, i - k//2, 0)*w[i] for i in range(k))
def ropes():
    from scipy.spatial import ConvexHull
    S = Rope(); B = [d[1] for d in parts('seat') if d[0] in ('up','armL','armR')]; gx, gz = np.meshgrid(np.arange(-.42,.42,.008), np.arange(-.62,.12,.008)); g = np.c_[gx.ravel(), gz.ravel()]
    for y, tx, tz, o in ((.985,.05,.10,0),(.945,-.10,.02,.003),(.905,.12,.06,.006),(.880,-.03,-.04,0),(.840,.09,.10,.004),(.800,-.12,.0,.007),(.765,.02,.05,0)):
        yy = y + tx*g[:,0] + tz*(g[:,1] + .3); q = np.c_[g[:,0], yy, g[:,1]]; ins = np.minimum.reduce([b.at(q)[0] for b in B]) < 0; ins |= (np.abs(g[:,0]) < .100) & (np.abs(g[:,1]-POST_Z) < .100)
        h = g[ins]; h = h[ConvexHull(h).vertices]; c = h.mean(0); e = np.r_[h, h[:1]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]; t = np.linspace(0, d[-1], 160, endpoint=False); l = smooth_loop(np.stack([np.interp(t, d, e[:,k]) for k in (0,1)], 1), 7); n = np.roll(l,-1,0) - np.roll(l,1,0); n = np.c_[n[:,1], -n[:,0]]/np.linalg.norm(n, axis=1)[:,None]; n *= np.sign((n*(l-c)).sum(1))[:,None]; l = l + n*(.0085 + o)
        S.lay(np.c_[l[:,0], y + tx*l[:,0] + tz*(l[:,1]+.3), l[:,1]], True)
    t = np.linspace(0, 1, 60)[:,None]; a, b, c = V(-.315,.80,-.17), V(-.40,.30,.02), V(-.52,.016,.20); p = (1-t)**2*a + 2*t*(1-t)*b + t*t*c; u = np.linspace(0, 5.2, 50); q = np.stack([c[0] - .10*np.sin(u) - .02*u, np.full(50,.016), c[2] + .10*(1-np.cos(u)) + .012*u], 1); S.lay(smooth_open(np.r_[p, q[1:]]))
    return S
def smooth_open(P): Q = P.copy(); [Q.__setitem__(slice(1,-1), (Q[:-2] + 2*Q[1:-1] + Q[2:])/4) for _ in range(6)]; return Q
def coil():
    S = Rope()
    for i, (r, z) in enumerate(((.082,-.022),(.086,.0),(.080,.022))): u = np.linspace(0, 2*np.pi, 90, endpoint=False); S.lay(np.stack([r*np.cos(u), r*np.sin(u), z + .006*np.sin(u+i*2)], 1), True)
    for x in (-.018,.012): u = np.linspace(0, 2*np.pi, 60, endpoint=False); S.lay(np.stack([x + .008*np.sin(u), -.083 + .027*np.cos(u), .044*np.sin(u)], 1), True)
    return S
class Boxes(Sculpt):
    """box construction that also records a clean 12-triangle game mesh per box"""
    def __init__(s): super().__init__(); s.bx = []
    def b(s, c, h, F, r, mat, k=0.): s.add(box(c, h, F, r), mat, k); s.bx.append((V(*c), V(*h), F))
    def low(s):
        v, f = [], []
        for c, h, F in s.bx:
            for a in range(3):
                for e in (1, -1): i, j = (a+1) % 3, (a+2) % 3; n = len(v); q = np.zeros((4, 3)); q[:,a] = e; q[:,i] = np.array([-1,1,1,-1])*e; q[:,j] = [-1,-1,1,1]; v += list(c + (q*h) @ F); f += [(n, n+1, n+2), (n, n+2, n+3)]
        return np.array(v, np.float32), np.array(f, np.int32)
def chair():
    S = Boxes(); w = M['wood2']; I3 = np.eye(3); S.b((0,.414,-.105), (.205,.017,.200), I3, .008, w); S.b((0,.378,.070), (.165,.022,.010), I3, .003, w, 0); S.b((0,.378,-.275), (.140,.022,.010), I3, .003, w, 0)
    def bar(a, b, wx, wz):
        a, b = V(*a), V(*b); u = nrm(b-a); z = nrm(V(0,0,1) - u*u[2]) if abs(u[2]) < .9 else V(1,0,0); x = np.cross(u, z); S.b((a+b)/2, (wx, np.linalg.norm(b-a)/2, wz), np.array([x, u, z]), .004, w, 0)
    for s in (1,-1):
        bar((s*.178,.0,.095), (s*.165,.405,.065), .019, .019); bar((s*.150,.0,-.325), (s*.135,.42,-.272), .018, .020); bar((s*.135,.41,-.272), (s*.128,.68,-.312), .016, .018); bar((s*.174,.375,.055), (s*.142,.375,-.265), .008, .020); bar((s*.176,.215,.075), (s*.148,.215,-.290), .010, .012)
    bar((-.172,.145,.080), (.172,.145,.080), .012, .009); bar((-.145,.240,-.292), (.145,.240,-.292), .012, .009); bar((-.128,.650,-.306), (.128,.650,-.306), .030, .009); bar((-.130,.545,-.290), (.130,.545,-.290), .020, .008); return S
def post():
    S = Boxes(); b = M['beam']; I3 = np.eye(3); h = 1.7
    for z in (-.091,.091): S.b((0,h,POST_Z+z), (.100,h,.009), I3, .003, b, 0)
    S.b((0,h,POST_Z), (.007,h,.090), I3, .001, b, .010); S.b((0,.010,POST_Z), (.165,.010,.165), I3, .003, b, .004)
    for x in (-.135,.135):
        for z in (-.135,.135): S.add(cyl((x,.018,POST_Z+z), (x,.036,POST_Z+z), .013, .002), b, .001)
    return S
def ammo():
    S = Sculpt(); a = M['ammo']; F = rot('y', 22).T; c = V(.66,0,-.02); at = lambda x, y, z: c + F.T @ V(x,y,z); S.add(box(at(0,.062,0), (.150,.062,.085), F, .010), a); S.add(box(at(0,.126,0), (.157,.013,.092), F, .006), a, .001); S.add(box(at(0,.108,0), (.153,.003,.088), F, .001), -1, .002, True)
    S.add(box(at(0,.095,.089), (.022,.030,.006), F, .003), M['snap'], .001); S.add(box(at(0,.030,.084), (.100,.012,.003), F, .002), a, .002)
    for i in range(5): x = -.090 + i*.036; S.add(cyl(at(x,.150,.01), at(x,.205,.01), .0118, .003), M['shell'], 0); S.add(cyl(at(x,.136,.01), at(x,.153,.01), .0128, .002), M['brass'], 0)
    p, d = V(.36,.0125,.42), nrm(V(.7,0,.5)); S.add(cyl(p, p + d*.045, .0118, .003), M['shell'], 0); S.add(cyl(p - d*.014, p + d*.003, .0128, .002), M['brass'], 0); return S
CASE = V(.268,.812,.046)
def case():
    S = Sculpt(); l, l2, br = M['leather'], M['leather2'], M['brass']; c = CASE; I3 = np.eye(3); a = lambda x, y, z: c + V(x,y,z)
    S.add(path([a(0,-.050,-.062),a(0,-.018,-.056),a(0,-.002,-.034),a(0,0,0),a(0,-.002,.034),a(0,-.018,.056),a(0,-.050,.062)], .0085), l2, .002)
    for z in (-.062,.062): S.add(box(a(0,-.050,z), (.010,.006,.013), I3, .002), br, 0)
    S.add(box(a(0,-.190,0), (.040,.135,.192), I3, .010), l); S.add(box(a(0,-.200,0), (.030,.132,.198), I3, .006), l2, .002)
    bot = lambda z: -.185 - .030*np.sqrt(np.clip(1 - (z/.21)**2, 0, 1)); F = box(a(.020,-.150,0), (.030,.100,.196), I3, .010)
    S.add((lambda p: smax(F[0](p), c[1] + bot(p[2]-c[2]) - p[1], .003), F[1], F[2]), l, .0005); S.add((lambda p: smax(F[0](p) - .0012, np.abs(p[1] - c[1] - bot(p[2]-c[2]) - .008) - .0022, .001), F[1]-.004, F[2]+.004), l2, 0)
    S.add(box(a(.052,-.212,0), (.0035,.022,.015), I3, .002), br, 0); S.add(box(a(.054,-.238,0), (.004,.010,.011), I3, .002), br, 0); return S
COIL = V(0,.722,.085)                                 # the spare coil stands on the lap
PROPS = [('ropes', ropes, 5200), ('coil', coil, 1300), ('chair', chair, 900), ('post', post, 420), ('ammo', ammo, 900)]
PEOPLE = ('host', 'seat', 'vip')
def paint(kind, name, v, m, c):
    q = v.T + 5
    if name == 'post': n = np.clip(fbm(q, 4.5)*2.6 - 1.05 + .35*np.exp(-v[:,1]/.25), 0, 1)[:,None]; g = fbm(q, 30)[:,None]; return c*(.75 + .5*g)*(1-n) + np.array([.115,.050,.026])*(.5 + g)*n
    if name == 'chair': g = noise(q[0]*160, q[1]*12, q[2]*160); return c*(.55 + .9*g)[:,None]
    if name == 'case': return c*(.75 + .5*fbm(q, 40))[:,None]
    if name != 'head': return c
    return paint_face(v - V(0,HEAD_DY,0) - (SEAT if kind == 'seat' else 0), m, c)
