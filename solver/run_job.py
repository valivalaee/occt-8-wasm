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
    pw = os.environ.get('SOLVER_KEY', '')
    if len(pw) < 8:
        sys.exit('SOLVER_KEY secret is missing or shorter than 8 characters')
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
