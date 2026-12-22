"""FEBio engine. Adds 'febio' to the solver engines without touching engines.py / run_job.py.
Job: {engine:'febio', feb:'<xml>', name}. Result: {febio:{blocks:[{t, DISP:{id:[..]}, STRESS:{id:[sx,sy,sz,sxy,syz,sxz]}}]}}"""
import os, subprocess, shutil, xml.etree.ElementTree as ET
import engines

def read_log(path):
    """FEBio logfile: '*Time  = t' followed by rows 'id v1 v2 ...' -> [(t, {id: [values]})]"""
    out, t = [], None
    if not os.path.exists(path):
        return out
    for ln in open(path, encoding='utf8', errors='replace'):
        if ln.startswith('*Time'):
            t = float(ln.split('=')[1])
            out.append((t, {}))
        elif not ln.startswith('*') and out:
            p = ln.replace(',', ' ').split()
            if len(p) > 1:
                out[-1][1][p[0]] = [float(x) for x in p[1:]]
    return out

def solve_febio(job, tmp, tag=None):
    exe = os.environ.get('FEBIO') or shutil.which('febio4')
    if not exe:
        raise RuntimeError('febio4 is not installed')
    open(os.path.join(tmp, 'job.feb'), 'w', encoding='utf8').write(job['feb'])
    r = subprocess.run([exe, '-i', 'job.feb', '-silent'], cwd=tmp, capture_output=True, text=True, timeout=5.5 * 3600)
    log = (r.stdout or '') + (r.stderr or '')
    lp = os.path.join(tmp, 'job.log')
    if os.path.exists(lp):
        log += open(lp, encoding='utf8', errors='replace').read()[-15000:]
    ok = r.returncode == 0 and 'N O R M A L' in log
    disp = read_log(os.path.join(tmp, 'disp.txt'))
    stress = read_log(os.path.join(tmp, 'stress.txt'))
    disp = [d for d in disp if d[0] > 0]
    blocks = [{'t': t, 'DISP': d, 'STRESS': {}, 'PE': {}} for t, d in disp]
    if blocks and stress:
        # element stress -> nodal average
        root = ET.fromstring(job['feb'].encode('utf8'))
        acc = {}
        last = stress[-1][1]
        for block in root.iter('Elements'):
            for el in block.findall('elem'):
                s = last.get(el.get('id'))
                if s is None:
                    continue
                for n in el.text.split(','):
                    a = acc.setdefault(n.strip(), [0.0] * 7)
                    for k in range(6):
                        a[k] += s[k]
                    a[6] += 1
        blocks[-1]['STRESS'] = {n: [a[k] / a[6] for k in range(6)] for n, a in acc.items()}
    mx, n = 0.0, 0
    if blocks:
        d = blocks[-1]['DISP']
        n = len(d)
        mx = max([(v[0]**2 + v[1]**2 + v[2]**2) ** 0.5 for v in d.values()] or [0.0])
    ok = ok and bool(blocks)
    res = {'log': log[-20000:], 'rc': r.returncode, 'febio': {'blocks': blocks}, 'maxU': mx, 'nodes': n}
    summary = {'maxU': mx, 'nodes': n, 'rc': r.returncode, 'engine': 'febio'}
    if not ok:
        errs = [l.strip() for l in log.splitlines() if 'ERROR' in l.replace(' ', '') or 'rror' in l or 'FATAL' in l]
        res['error'] = summary['error'] = (errs[-1] if errs else 'febio rc=%d' % r.returncode)[:300]
    return ok, res, summary

engines.ENGINES['febio'] = {'solve': solve_febio, 'available': lambda: bool(os.environ.get('FEBIO') or shutil.which('febio4'))}

if __name__ == '__main__':
    import run_job
    run_job.main()
