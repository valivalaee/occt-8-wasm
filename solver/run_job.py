import os, sys, re, json, gzip, time, tempfile, argparse
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from engines import execute

ITER = 200000

def derive(pw, salt):
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITER).derive(pw.encode())

def enc(pw, data):
    salt, nonce = os.urandom(16), os.urandom(12)
    return salt + nonce + AESGCM(derive(pw, salt)).encrypt(nonce, data, None)

def dec(pw, blob):
    salt, nonce, ct = blob[:16], blob[16:28], blob[28:]
    return AESGCM(derive(pw, salt)).decrypt(nonce, ct, None)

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
        ok, res, summary = execute(job, tmp)
        with open(os.path.join(jd, 'result.enc'), 'wb') as f:
            f.write(enc(pw, gzip.compress(json.dumps(res).encode('utf8'))))
        write_status(jd, state='done' if ok else 'failed', secs=round(time.time() - t0, 1), **summary)
        print('maxU =', res.get('maxU'), 'nodes =', res.get('nodes'), 'rc =', res.get('rc'))
        print(res.get('log', '')[-3000:])
        if not ok:
            sys.exit(1)
    except Exception as e:
        write_status(jd, state='failed', error=(str(e) or type(e).__name__)[:500], secs=round(time.time() - t0, 1))
        raise

if __name__ == '__main__':
    main()
