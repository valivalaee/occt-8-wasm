import os, sys, re, json, gzip, time, shutil, subprocess, tempfile, base64, argparse
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

ITER = 200000

def derive(pw, salt):
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITER).derive(pw.encode())

def enc(pw, data):
    salt, nonce = os.urandom(16), os.urandom(12)
    return salt + nonce + AESGCM(derive(pw, salt)).encrypt(nonce, data, None)

def dec(pw, blob):
    salt, nonce, ct = blob[:16], blob[16:28], blob[28:]
    return AESGCM(derive(pw, salt)).decrypt(nonce, ct, None)

def parse_dat(text):
    mx, n, on = 0.0, 0, False
    for ln in text.splitlines():
        if 'displacements' in ln:
            on = True
            continue
        if on:
            p = ln.split()
            if len(p) == 4:
                try:
                    u = [float(x) for x in p[1:]]
                except ValueError:
                    on = False
                    continue
                n += 1
                mx = max(mx, (u[0]**2 + u[1]**2 + u[2]**2) ** 0.5)
            elif p:
                on = False
    return mx, n

def parse_aster(text, times=None, tmax=None):
    """job.resu (IMPR_TABLE ... FORMAT='TABLEAU') -> blocks [{t, DISP:{id:[..]}, STRESS:{..}, PE:{..}}].
    Tables are recognised by their header line (contains NOEUD) and the columns (DX / SIXX / V1..V9);
    the k-th DEPL table is the k-th requested time (TITRE is not relied upon)."""
    times = list(times or [])
    blocks, cur, kind, cols, nd = {}, None, None, None, 0
    for ln in text.splitlines():
        p = ln.replace('#', ' ').replace(',', ' ').split()
        if not p:
            continue
        if 'NOEUD' in p:
            cols = p
            if 'DX' in p:
                kind = 'DEPL'
                t = times[nd] if nd < len(times) else float(nd + 1)
                nd += 1
            elif 'SIXX' in p:
                kind, t = 'SIEF', (tmax if tmax is not None else (times[-1] if times else 1.0))
            elif any(re.fullmatch(r'V\d+', c) for c in p):
                kind, t = 'PEEQ', (tmax if tmax is not None else (times[-1] if times else 1.0))
            else:
                kind = None
                cur = None
                continue
            cur = blocks.setdefault(round(t, 9), {'t': t, 'DISP': {}, 'STRESS': {}, 'PE': {}})
            continue
        if cur is None or kind is None:
            continue
        m = re.fullmatch(r"'?N?(\d+)'?", p[0])
        if not m:
            continue
        try:
            v = [float(x) for x in p[1:]]
        except ValueError:
            continue
        i = m.group(1)
        if kind == 'DEPL' and len(v) >= 3:
            cur['DISP'][i] = v[-3:] if len(v) > 3 and 'INST' in cols else v[:3]
        elif kind == 'SIEF' and len(v) >= 6:
            cur['STRESS'][i] = v[-6:] if len(v) > 6 else v[:6]
        elif kind == 'PEEQ' and len(v) >= 1:
            cur['PE'][i] = [v[-1]]
    return [blocks[k] for k in sorted(blocks)]

def run_aster(job, tmp):
    for name, key in (('job.comm', 'comm'), ('job.mail', 'mail'), ('study.export', 'export')):
        open(os.path.join(tmp, name), 'w', encoding='utf8').write(job[key])
    os.chmod(tmp, 0o777)
    img = os.environ.get('ASTER_IMAGE', 'simvia/code_aster:stable')
    cmd = ['docker', 'run', '--rm', '-v', tmp + ':/home/user/data', '-w', '/home/user/data', img,
           'bash', '-i', '-c', 'run_aster study.export']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=5.5 * 3600)
    log = (r.stdout or '') + (r.stderr or '')
    mess = os.path.join(tmp, 'job.mess')
    if os.path.exists(mess):
        log += '\n--- job.mess (tail) ---\n' + open(mess, encoding='utf8', errors='replace').read()[-12000:]
    resu = os.path.join(tmp, 'job.resu')
    txt = open(resu, encoding='utf8', errors='replace').read() if os.path.exists(resu) else ''
    blocks = parse_aster(txt, job.get('times'), job.get('tmax'))
    diag = {'files': sorted(os.listdir(tmp)), 'resu_bytes': len(txt), 'resu_head': txt[:1500]}
    # first Aster error/alarm block with context (the real cause is usually here, not in the tail)
    L = [l for l in log.splitlines() if 'DIAGNOSTIC JOB' not in l]
    dv = [i for i, l in enumerate(L) if re.search(r'erreur d.veloppeur', l)]
    ex = [i for i, l in enumerate(L) if '<EXCEPTION>' in l]
    parts = []
    if ex:  # the box text AFTER the <EXCEPTION> header is the real message
        parts.append('\n'.join(L[max(0, ex[0] - 1): ex[0] + 18]))
    if dv:  # erreur développeur: the real text sits in the box just BEFORE this line
        parts.append('\n'.join(L[max(0, dv[0] - 28): dv[0] + 3]))
    if parts:
        diag['err'] = '\n...\n'.join(parts)[:3500]
    else:
        for pat in (r'<[EF]>\s*<', r'<[EFS]>', r'<A>\s*<', r'<A>'):
            idx = [i for i, l in enumerate(L) if re.search(pat, l)]
            if idx:
                diag['err'] = '\n'.join(L[max(0, idx[0] - 2): idx[0] + 22])[:2500]
                break
    return r.returncode, log, blocks, diag

def write_status(jd, **kw):
    kw['t'] = int(time.time())
    with open(os.path.join(jd, 'status.json'), 'w') as f:
        json.dump(kw, f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True)
    ap.add_argument('--data', required=True)
    a = ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', a.job):
        sys.exit('invalid job id')
    pw = ''.join(os.environ.get('SOLVER_KEY', '').split())
    if len(pw) < 8:
        sys.exit('SOLVER_KEY secret is missing or shorter than 8 characters')
    import hashlib
    print('KEY FINGERPRINT (compare with the app):', hashlib.sha256(('fp:' + pw).encode()).hexdigest()[:6], 'len', len(pw), flush=True)
    jd = os.path.join(a.data, 'jobs', a.job)
    os.makedirs(jd, exist_ok=True)
    t0 = time.time()
    write_status(jd, state='running')
    try:
        inp_path = os.path.join(jd, 'input.enc')
        here = os.path.dirname(os.path.abspath(__file__))
        if os.path.exists(inp_path):
            raw = dec(pw, open(inp_path, 'rb').read())
            if raw[:2] == b'\x1f\x8b':   # the CAD sends the payload gzipped; plain JSON is still accepted
                raw = gzip.decompress(raw)
            job = json.loads(raw.decode('utf8'))
        elif a.job.startswith('selftest') and os.path.exists(os.path.join(here, a.job + '.inp')):
            # selftest / selftest_roller ... : built-in verification models kept next to this script
            job = {'inp': open(os.path.join(here, a.job + '.inp'), encoding='utf8').read(), 'name': a.job}
        else:
            raise RuntimeError('input.enc not found')
        tmp = tempfile.mkdtemp()
        if job.get('engine') == 'aster':
            rc, log, blocks, diag = run_aster(job, tmp)
            mx, n = 0.0, 0
            if blocks:
                d = blocks[-1]['DISP']
                n = len(d)
                mx = max([(v[0]**2 + v[1]**2 + v[2]**2) ** 0.5 for v in d.values()] or [0.0])
            ok = rc == 0 and bool(blocks) and mx > 0
            errs = [l.strip() for l in log.splitlines() if '<F>' in l or 'Erreur' in l or 'ERROR' in l]
            res = {'log': log[-20000:], 'rc': rc, 'aster': {'blocks': blocks}, 'maxU': mx, 'nodes': n}
            if not ok:
                res['diag'] = diag
            if not ok:
                res['error'] = (errs[-1] if errs else 'code_aster rc=%d' % rc)[:300]
            open(os.path.join(jd, 'result.enc'), 'wb').write(enc(pw, gzip.compress(json.dumps(res).encode('utf8'))))
            extra = {} if ok else {'error': res['error']}
            write_status(jd, state='done' if ok else 'failed', secs=round(time.time() - t0, 1), maxU=mx, nodes=n, rc=rc, engine='aster', **extra)
            print('aster maxU =', mx, 'nodes =', n, 'rc =', rc)
            print(log[-3000:])
            if not ok:
                sys.exit(1)
            return
        base = os.path.join(tmp, 'job')
        open(base + '.inp', 'w', encoding='utf8').write(job['inp'])
        ccx = shutil.which('ccx') or shutil.which('ccx_2.21') or shutil.which('ccx_2.19')
        if not ccx:
            raise RuntimeError('ccx is not installed')
        env = dict(os.environ, OMP_NUM_THREADS=str(os.cpu_count() or 2))
        r = subprocess.run([ccx, '-i', 'job'], cwd=tmp, env=env, capture_output=True, text=True, timeout=5.5 * 3600)
        log = (r.stdout or '') + (r.stderr or '')
        res = {'log': log[-20000:], 'rc': r.returncode}
        for ext in ('dat', 'frd', 'sta', 'cvg'):
            p = base + '.' + ext
            if os.path.exists(p):
                b = open(p, 'rb').read()
                res[ext] = base64.b64encode(gzip.compress(b)).decode() if ext == 'frd' else b.decode('utf8', 'replace')
        mx, n = parse_dat(res.get('dat', ''))
        res['maxU'], res['nodes'] = mx, n
        ok = r.returncode == 0 and 'frd' in res
        open(os.path.join(jd, 'result.enc'), 'wb').write(enc(pw, gzip.compress(json.dumps(res).encode('utf8'))))
        errs = [l.strip() for l in log.splitlines() if '*ERROR' in l]
        extra = {} if ok else {'error': (errs[-1] if errs else 'ccx rc=%d' % r.returncode)[:300]}
        write_status(jd, state='done' if ok else 'failed', secs=round(time.time() - t0, 1), maxU=mx, nodes=n, rc=r.returncode, **extra)
        print('maxU =', mx, 'nodes =', n, 'rc =', r.returncode)
        print(log[-3000:])
        if not ok:
            sys.exit(1)
    except Exception as e:
        write_status(jd, state='failed', error=(str(e) or type(e).__name__)[:500], secs=round(time.time() - t0, 1))
        raise

if __name__ == '__main__':
    main()
