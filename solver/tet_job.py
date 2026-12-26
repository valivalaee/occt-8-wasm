"""Gmsh (TETRA10) -> Code_Aster, with mesh-convergence report. Engine 'tetaster'.

Adaptive h-refinement: after each solve a Zienkiewicz-Zhu type error (element vs. nodal-averaged stress,
energy norm) gives a new local element size. Stops when displacement and reactions change < 2% and the
estimated error is below `target`, or at `loops` / `max_nodes`.

job = {engine:'tetaster', breps:[brep_text,...], E, nu, sy?, H?, h, loops?(5), target?(5 %), max_nodes?(200000), steps?(10),
       bcs:[{faces:[[x,y,z, x,y,z,...]], type:'disp', dx?,dy?,dz?} |
            {faces:..., type:'force', F:[Fx,Fy,Fz]} | {faces:..., type:'pressure', p}],
       contacts:[{master:[pts...], slave:[pts...]}]}
faces = one list of sample points per picked face (same convention as mesh_job.py). Units: mm, N, MPa.
"""
import os, sys, subprocess, tempfile, math
import numpy as np, gmsh

ASTER_CMD = os.environ.get('ASTER_CMD')      # e.g. 'run_aster' on your own server; default: Docker
ASTER_IMAGE = os.environ.get('ASTER_IMAGE', 'simvia/code_aster:stable')

def mesh(job, h, tmp, size=None):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    try:
        occ = gmsh.model.occ; vols = []
        for i, br in enumerate(job['breps']):
            p = os.path.join(tmp, f'p{i}.brep'); open(p, 'w').write(br)
            v = [t for d, t in occ.importShapes(p) if d == 3]
            assert v, f'part {i+1} is not a closed solid'
            vols.append(v)
        if len(vols) > 1 and not job.get('contacts'):      # bonded parts
            flat = [(3, t) for v in vols for t in v]
            occ.fragment(flat[:1], flat[1:])
        occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [t for _, t in gmsh.model.getEntities(3)], name='BODY')
        surfs = [s for _, s in gmsh.model.getEntities(2)]
        def pick(pts, what):
            P = np.reshape(pts, (-1, 3)); score = []
            for s in surfs:
                c = np.reshape(gmsh.model.getClosestPoint(2, s, P.ravel())[0], (-1, 3))
                d = np.linalg.norm(c - P, axis=1)
                ins = np.array([gmsh.model.isInside(2, s, q) > 0 for q in c])
                score.append(np.where(ins, d, 1e30))
            M = np.array(score); tol = max(0.05, min(0.2 * h, 1.0))
            found = {surfs[k] for j, k in enumerate(M.argmin(0)) if M[k, j] < tol}
            assert found, what + ': picked face not found'
            return sorted(found)
        def group(name, faces, what):
            S = sorted({s for pts in faces for s in pick(pts, what)})
            gmsh.model.addPhysicalGroup(2, S, name=name)
        for i, b in enumerate(job['bcs']):
            group(f'B{i}', b['faces'], f'condition {i+1}')
        for i, c in enumerate(job.get('contacts', [])):
            group(f'CM{i}', c['master'], f'contact {i+1} master')
            group(f'CS{i}', c['slave'], f'contact {i+1} slave')
        for k, v in {'Mesh.MeshSizeMax': h, 'Mesh.MeshSizeMin': h / 20, 'Mesh.MeshSizeFromCurvature': 20,
                     'Mesh.ElementOrder': 2, 'Mesh.HighOrderOptimize': 2, 'Mesh.OptimizeNetgen': 1}.items():
            gmsh.option.setNumber(k, v)
        if size:                      # (corner coords per old element, new size per old element)
            corners, new = size
            data = []
            for c, v in zip(corners, new):
                data += c[:, 0].tolist() + c[:, 1].tolist() + c[:, 2].tolist() + [float(v)] * 4
            view = gmsh.view.add('size')
            gmsh.view.addListData(view, 'SS', len(new), data)
            f = gmsh.model.mesh.field.add('PostView')
            gmsh.model.mesh.field.setNumber(f, 'ViewTag', view)
            gmsh.model.mesh.field.setAsBackgroundMesh(f)
            for k in ('Mesh.MeshSizeExtendFromBoundary', 'Mesh.MeshSizeFromPoints'):
                gmsh.option.setNumber(k, 0)
            gmsh.option.setNumber('Mesh.MeshSizeMin', h / 16)
        gmsh.model.mesh.generate(3)
        return write_mail(job, os.path.join(tmp, 'mesh.mail'))
    finally:
        gmsh.finalize()

def write_mail(job, path):
    """ASTER native mesh (independent of MED library versions). Returns nodes, elements, face areas."""
    m = gmsh.model.mesh
    tags, xyz, _ = m.getNodes(); X = dict(zip(tags.tolist(), np.reshape(xyz, (-1, 3))))
    def cells(dim, ent, gtype, n):
        out = []
        for e in ent:
            t, _, nd = m.getElements(dim, e)
            for et, a in zip(t, nd):
                assert et == gtype, 'unexpected element type'
                out += np.reshape(a, (-1, n)).tolist()
        return out
    tets = cells(3, [e for _, e in gmsh.model.getEntities(3)], 11, 10)
    used = sorted({k for t in tets for k in t})
    L = ['TITRE', 'tet', 'FINSF', 'COOR_3D']
    L += ['N%d %.12g %.12g %.12g' % (k, *X[k]) for k in used]
    L += ['FINSF', 'TETRA10']
    for i, t in enumerate(tets):   # gmsh edges 2-3 / 1-3 are swapped with respect to Aster
        t = t[:8] + [t[9], t[8]]
        L += ['M%d' % (i + 1), ' '.join('N%d' % k for k in t)]
    L.append('FINSF')
    areas, groups, nf = {}, [], 0
    L.append('TRIA6')
    for d, p in gmsh.model.getPhysicalGroups(2):
        name = gmsh.model.getPhysicalName(d, p); ids = []; A = 0.0
        for tri in cells(2, gmsh.model.getEntitiesForPhysicalGroup(d, p), 9, 6):
            nf += 1; ids.append('F%d' % nf)
            L.append('F%d %s' % (nf, ' '.join('N%d' % k for k in tri)))
            a, b, c = X[tri[0]], X[tri[1]], X[tri[2]]
            A += 0.5 * np.linalg.norm(np.cross(b - a, c - a))
        areas[name] = float(A); groups.append((name, ids))
    L.append('FINSF')
    for name, ids in groups:
        L.append('GROUP_MA NOM = %s' % name)
        L += [' '.join(ids[i:i + 8]) for i in range(0, len(ids), 8)]
        L.append('FINSF')
    L.append('FIN')
    open(path, 'w').write('\n'.join(L) + '\n')
    corners = [np.array([X[k] for k in t[:4]]) for t in tets]
    return len(used), len(tets), areas, corners

ERROR_CODE = """res = CALC_CHAMP(reuse=res, RESULTAT=res, CONTRAINTE=('SIGM_ELNO',))
fe = res.getField('SIGM_ELNO', res.getLastIndex())
conn = mesh.getConnectivity()
S = None
for j, cmp in enumerate(('SIXX', 'SIYY', 'SIZZ', 'SIXY', 'SIXZ', 'SIYZ')):
    val, where = fe.getValuesWithDescription(cmp)
    cells, pts = where[0], where[2]
    val, cells, pts = np.array(val), np.array(cells), np.array(pts)
    if S is None:
        ne = sum(1 for c in conn if len(c) == 10)
        nid = np.array([conn[c][p] for c, p in zip(cells, pts)])
        S = np.zeros((len(val), 6))
    S[:, j] = val
nn = int(nid.max()) + 1
avg = np.zeros((nn, 6))
np.add.at(avg, nid, S)
avg /= np.maximum(np.bincount(nid, minlength=nn), 1)[:, None]
def energy(T):   # sigma : C^-1 : sigma
    n = T[:, :3]
    return ((n ** 2).sum(1) - 2 * {nu} * (n[:, 0] * n[:, 1] + n[:, 1] * n[:, 2] + n[:, 0] * n[:, 2])
            + 2 * (1 + {nu}) * (T[:, 3:] ** 2).sum(1)) / {E}
count = np.bincount(cells, minlength=ne)[:ne]
err = np.bincount(cells, weights=energy(S - avg[nid]), minlength=ne)[:ne] / np.maximum(count, 1)
tot = np.bincount(cells, weights=energy(avg[nid]), minlength=ne)[:ne] / np.maximum(count, 1)
np.savetxt('REPE_OUT/err.txt', np.column_stack([err, tot]))"""

def next_size(job, corners, data, h):
    """Equal error per element: h_new = h_old * (allowed / error)^(1/2) (quadratic elements)."""
    c = np.array(corners)
    vol = np.abs(np.linalg.det(c[:, 1:] - c[:, :1])) / 6
    e2, u2 = data[:, 0] * vol, data[:, 1] * vol
    rel = float(math.sqrt(e2.sum() / max(u2.sum() + e2.sum(), 1e-300)))
    allowed = job.get('target', 5.0) / 100 * math.sqrt((u2.sum() + e2.sum()) / len(vol))
    he = (6 * math.sqrt(2) * vol) ** (1 / 3)
    fac = np.clip((allowed / np.maximum(np.sqrt(e2), 1e-300)) ** 0.5, 0.4, 1.3)
    return 100 * rel, np.clip(he * fac, h / 16, h)

def comm(job):
    E, nu, sy, H = job['E'], job['nu'], job.get('sy'), job.get('H', 0.0)
    steps = int(job.get('steps', 10)) if (sy or job.get('contacts')) else 1
    mat = f"ELAS=_F(E={E}, NU={nu})"
    rel = 'ELAS'
    if sy:
        mat += f", ECRO_LINE=_F(D_SIGM_EPSI={E*H/(E+H) if H else 0.0}, SY={sy})"; rel = 'VMIS_ISOT_LINE'
    C = ["DEBUT()", "mesh = LIRE_MAILLAGE(FORMAT='ASTER', UNITE=20)",
         "mesh = MODI_MAILLAGE(reuse=mesh, MAILLAGE=mesh, ORIE_PEAU=_F(GROUP_MA_PEAU=(%s)))",
         "model = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
         f"mat = DEFI_MATERIAU({mat})",
         "chm = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mat))",
         "ramp = DEFI_FONCTION(NOM_PARA='INST', VALE=(0.0, 0.0, 1.0, 1.0))"]
    names = [f"'B{i}'" for i in range(len(job['bcs']))]
    for i in range(len(job.get('contacts', []))):
        names += [f"'CM{i}'", f"'CS{i}'"]
    C[2] = C[2] % (', '.join(names) + ',')
    exc = []
    for i, b in enumerate(job['bcs']):
        if b['type'] == 'disp':
            dof = ', '.join(f"{k.upper()}={b[k]}" for k in ('dx', 'dy', 'dz') if k in b)
            C.append(f"c{i} = AFFE_CHAR_MECA(MODELE=model, DDL_IMPO=_F(GROUP_MA='B{i}', {dof}))")
        elif b['type'] == 'force':
            F = b['F']
            C.append(f"c{i} = AFFE_CHAR_MECA(MODELE=model, FORCE_FACE=_F(GROUP_MA='B{i}', "
                     f"FX={F[0]}/AREA_{i}, FY={F[1]}/AREA_{i}, FZ={F[2]}/AREA_{i}))")
        elif b['type'] == 'pressure':
            C.append(f"c{i} = AFFE_CHAR_MECA(MODELE=model, PRES_REP=_F(GROUP_MA='B{i}', PRES={b['p']}))")
        exc.append(f"_F(CHARGE=c{i}, FONC_MULT=ramp)")
    cont = ''
    if job.get('contacts'):
        z = ', '.join(f"_F(GROUP_MA_MAIT='CM{i}', GROUP_MA_ESCL='CS{i}')" for i in range(len(job['contacts'])))
        C.append(f"cont = DEFI_CONTACT(MODELE=model, FORMULATION='CONTINUE', ZONE=({z},))")
        cont = 'CONTACT=cont, '
    # with contact the load is zero until the gap closes: a relative residual would be 0/0
    sumF = sum(math.hypot(*b['F']) for b in job['bcs'] if b['type'] == 'force')
    tol = f", RESI_GLOB_MAXI={1e-6 * max(sumF, 1e-3 * E * job['h'] ** 2)}" if job.get('contacts') else ''
    C += [f"tl = DEFI_LIST_REEL(DEBUT=0.0, INTERVALLE=_F(JUSQU_A=1.0, NOMBRE={steps}))",
          "lst = DEFI_LIST_INST(DEFI_LIST=_F(LIST_INST=tl), ECHEC=_F(EVENEMENT='ERREUR', ACTION='DECOUPE', SUBD_METHODE='MANUEL', SUBD_PAS=4, SUBD_NIVEAU=5))",
          f"res = STAT_NON_LINE(MODELE=model, CHAM_MATER=chm, EXCIT=({', '.join(exc)},), {cont}"
          f"COMPORTEMENT=_F(RELATION='{rel}', DEFORMATION='PETIT'), INCREMENT=_F(LIST_INST=lst), "
          f"NEWTON=_F(REAC_ITER=1), CONVERGENCE=_F(ITER_GLOB_MAXI=40{tol}))",
          "res = CALC_CHAMP(reuse=res, RESULTAT=res, CONTRAINTE=('SIGM_NOEU',), CRITERES=('SIEQ_NOEU',), FORCE=('REAC_NODA',))",
          "d = res.getField('DEPL', res.getLastIndex())",
          "import numpy as np",
          "def col(field, cmp):",
          "    return np.array(field.getValuesWithDescription(cmp)[0])",
          "umax = float(np.sqrt(col(d,'DX')**2 + col(d,'DY')**2 + col(d,'DZ')**2).max())",
          "s = res.getField('SIEQ_NOEU', res.getLastIndex())",
          "out = ['umax %.10e' % umax, 'vmis %.10e' % col(s,'VMIS').max()]"]
    for i, b in enumerate(job['bcs']):
        if b['type'] == 'disp':
            C.append(f"t = CREA_TABLE(RESU=_F(RESULTAT=res, NOM_CHAM='REAC_NODA', INST=1.0, GROUP_MA='B{i}', NOM_CMP=('DX','DY','DZ'))).EXTR_TABLE().values()")
            C.append(f"out.append('reac{i} %.10e %.10e %.10e' % (sum(t['DX']), sum(t['DY']), sum(t['DZ'])))")
    C += ERROR_CODE.format(E=E, nu=nu).split('\n')
    C += ["open('REPE_OUT/out.txt','w').write('\\n'.join(out))", "FIN()"]
    return '\n'.join(C) + '\n'

def run_level(job, h, tmp, size=None):
    nodes, els, areas, corners = mesh(job, h, tmp, size)
    text = comm(job)
    for i, b in enumerate(job['bcs']):
        if b['type'] == 'force':
            text = text.replace(f'AREA_{i}', repr(areas[f'B{i}']))
    open(os.path.join(tmp, 'job.comm'), 'w').write(text)
    os.makedirs(os.path.join(tmp, 'out'), exist_ok=True)
    open(os.path.join(tmp, 'study.export'), 'w').write(
        'P actions make_etude\nP ncpus 1\nP memory_limit 6000.0\nP time_limit 18000.0\n'
        'F comm job.comm D 1\nF libr mesh.mail D 20\nF mess job.mess R 6\nR repe out R 0\n')
    if ASTER_CMD:
        cmd = ['bash', '-c', ASTER_CMD + ' study.export']
    else:
        for root, _, _ in os.walk(tmp):
            os.chmod(root, 0o777)
        cmd = ['docker', 'run', '--rm', '-v', tmp + ':/home/user/data', '-w', '/home/user/data', ASTER_IMAGE,
               'bash', '-i', '-c', 'run_aster study.export']
    r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=5.5 * 3600)
    out = os.path.join(tmp, 'out', 'out.txt')
    if r.returncode or not os.path.exists(out):
        log = r.stdout or ''
        k = log.find('<EXCEPTION>'); k = k if k >= 0 else log.find('<F>')
        raise RuntimeError('Code_Aster failed: ' + (log[k:k + 1500] if k >= 0 else (log + r.stderr)[-2500:]))
    res = {'h': h, 'nodes': nodes, 'elements': els}
    for line in open(out):
        k, *v = line.split()
        res[k] = float(v[0]) if len(v) == 1 else [float(x) for x in v]
    error, new = next_size(job, corners, np.loadtxt(os.path.join(tmp, 'out', 'err.txt'), ndmin=2), job['h'])
    res['error_percent'] = error
    return res, (corners, new)

def from_panel(q):
    """Translate the CAD multiphysics-panel job (mats + bcs with type/v) into this engine's job."""
    if 'mats' not in q:
        return q
    m = q['mats'][0]
    assert all((x['E'], x['nu']) == (m['E'], m['nu']) for x in q['mats']), 'parts with different materials are not supported yet'
    assert not any(float(x.get('c10') or 0) > 0 or x.get('fl') for x in q['mats']), 'rubber / fluid materials are not supported yet'
    bcs, index, master, slave = [], [], [], []
    for n, b in enumerate(q['bcs']):
        t, v, f = b['type'], b.get('v') or [], b['faces']
        if t == 'cm':
            master.append(f); continue
        if t == 'cs':
            slave.append(f); continue
        if t == 'fix':
            bcs.append({'type': 'disp', 'faces': f, 'dx': 0, 'dy': 0, 'dz': 0})
        elif t == 'disp':
            bcs.append({'type': 'disp', 'faces': f, 'dx': v[0], 'dy': v[1], 'dz': v[2]})
        elif t == 'force':
            bcs.append({'type': 'force', 'faces': f, 'F': v[:3]})
        elif t == 'press':
            bcs.append({'type': 'pressure', 'faces': f, 'p': v[0]})
        else:
            raise AssertionError(f'condition type "{t}" is not supported by the high-accuracy solver')
        index.append(n)
    assert len(master) == len(slave), 'every contact master face needs one slave face (same order)'
    assert any(b['type'] == 'disp' for b in bcs), 'at least one fixed or prescribed-displacement face is required'
    return dict(q, E=m['E'], nu=m['nu'], bcs=bcs, bc_index=index,
                contacts=[{'master': a, 'slave': b} for a, b in zip(master, slave)])

def sanitize(job):
    """Values are written into the Code_Aster command file (which is Python): force them to numbers."""
    job = dict(job)
    for k in ('E', 'nu', 'h', 'sy', 'H', 'target', 'max_nodes', 'loops'):
        if job.get(k) is not None:
            job[k] = float(job[k])
    bcs = []
    for b in job['bcs']:
        assert b['type'] in ('disp', 'force', 'pressure'), 'unknown condition type'
        b = dict(b)
        for k in ('dx', 'dy', 'dz', 'p'):
            if k in b:
                b[k] = float(b[k])
        if 'F' in b:
            b['F'] = [float(v) for v in b['F']]
        bcs.append(b)
    job['bcs'] = bcs
    return job

def solve(job, tmp, tag=None):
    job = sanitize(from_panel(job))
    levels, size, change, converged = [], None, {}, False
    for L in range(int(job.get('loops', 5))):
        d = os.path.join(tmp, f'L{L}'); os.makedirs(d, exist_ok=True)
        res, size = run_level(job, job['h'], d, size)
        levels.append(res)
        if L == 0:
            continue
        a, b = levels[-2], res
        change = {}
        for k in b:
            if k in ('umax', 'vmis'):
                change[k] = 100 * abs(b[k] - a[k]) / max(abs(b[k]), 1e-30)
            elif k.startswith('reac'):
                # relative to the largest support reaction: a support carrying ~0 N must not block convergence
                scale = max(math.hypot(*b[r]) for r in b if r.startswith('reac'))
                change[k] = 100 * math.dist(a[k], b[k]) / max(scale, 1e-30)
        converged = all(v < 2 for k, v in change.items() if k != 'vmis')
        if converged and b['error_percent'] <= job.get('target', 5.0):
            break
        if b['nodes'] * 2 > job.get('max_nodes', 200000):
            break
    last = levels[-1]
    res = {'levels': levels, 'change_percent': change, 'converged': converged,
           'target': job.get('target', 5.0),
           'bc_index': job.get('bc_index', list(range(len(job['bcs'])))),
           'maxU': last['umax'], 'nodes': last['nodes'], 'rc': 0, 'log': ''}
    return True, res, {'engine': 'tetaster', 'maxU': last['umax'], 'nodes': last['nodes'], 'rc': 0, 'converged': converged}

try:                       # register next to the other engines (same pattern as febio_job.py)
    import engines
    engines.ENGINES['tetaster'] = {'solve': solve, 'available': lambda: True}
except ImportError:
    pass

if __name__ == '__main__':
    import run_job
    run_job.main()
