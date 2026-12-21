#!/usr/bin/env python3
"""HTTP solver server for the CAD app ("my own server" backend). Standard library only.

  POST   /v1/jobs              -> {"id": ...}
  GET    /v1/jobs/<id>         -> {"state": queued|running|done|failed, ...}
  GET    /v1/jobs/<id>/result  -> result JSON
  DELETE /v1/jobs/<id>         -> cancel and remove
  GET    /v1/health            -> {"ok", "schema", "version", "engines"}
"""
import os, sys, re, json, gzip, zlib, time, hmac, queue, shutil, signal, secrets, threading, subprocess
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'solver'))
import engines

SCHEMA, VERSION = 1, '0.1'
TOKEN = os.environ.get('SOLVER_TOKEN', '')
DATA = os.path.abspath(os.environ.get('SOLVER_DATA', os.path.join(HERE, 'jobs')))
WORKERS = int(os.environ.get('SOLVER_WORKERS', '1'))
MAX_BODY = int(os.environ.get('SOLVER_MAX_MB', '200')) * 1024 * 1024
ORIGIN = os.environ.get('SOLVER_ORIGIN', '*')
KEEP_HOURS = float(os.environ.get('SOLVER_KEEP_HOURS', '48'))
ID_RE = re.compile(r'[A-Za-z0-9_-]{4,80}')

todo = queue.Queue()
lock = threading.RLock()
running = {}          # job id -> Popen
cancelled = set()

def path(jid, name=''):
    return os.path.join(DATA, jid, name)

def write_json(file, obj):
    with open(file + '.tmp', 'w', encoding='utf8') as f:
        json.dump(obj, f)
    os.replace(file + '.tmp', file)

def read_json(file):
    with open(file, encoding='utf8') as f:
        return json.load(f)

def set_status(jid, **kw):
    kw['t'] = int(time.time())
    write_json(path(jid, 'status.json'), kw)

def kill(jid, proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    if shutil.which('docker'):   # killing the docker client does not stop the container
        subprocess.run(['docker', 'kill', 'solve-' + jid], capture_output=True)

def run_one(jid):
    t0 = time.time()
    with lock:
        if jid in cancelled or not os.path.isdir(path(jid)):
            cancelled.discard(jid)
            return
        set_status(jid, state='running')
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, 'worker.py'), path(jid), 'solve-' + jid],
                                start_new_session=True)
        running[jid] = proc
    try:
        proc.wait(timeout=6 * 3600)
    except subprocess.TimeoutExpired:
        kill(jid, proc)
        proc.wait()
    with lock:
        running.pop(jid, None)
        if jid in cancelled:
            cancelled.discard(jid)
            shutil.rmtree(path(jid), ignore_errors=True)
            return
        try:
            end = read_json(path(jid, 'summary.json'))
        except (OSError, ValueError):
            end = {'state': 'failed', 'error': 'solver process stopped (exit %s)' % proc.returncode}
        set_status(jid, secs=round(time.time() - t0, 1), **end)

def worker_loop():
    while True:
        jid = todo.get()
        try:
            run_one(jid)
        except Exception as e:
            print('job', jid, 'error:', e, flush=True)

def cleanup_loop():
    while True:
        limit = time.time() - KEEP_HOURS * 3600
        for jid in os.listdir(DATA):
            try:
                st = read_json(path(jid, 'status.json'))
                if st['state'] in ('done', 'failed') and st['t'] < limit:
                    shutil.rmtree(path(jid), ignore_errors=True)
            except (OSError, ValueError, KeyError):
                pass
        time.sleep(3600)

class Handler(BaseHTTPRequestHandler):
    server_version = 'cad-solver/' + VERSION

    def send(self, code, obj=None):
        body = b'' if obj is None else json.dumps(obj).encode('utf8')
        gz = len(body) > 100000 and 'gzip' in self.headers.get('Accept-Encoding', '')
        if gz:
            body = gzip.compress(body, 5)
        self.send_response(code)
        self.send_header('Access-Control-Allow-Origin', ORIGIN)
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type, Content-Encoding, Accept')
        self.send_header('Access-Control-Allow-Private-Network', 'true')
        self.send_header('Cache-Control', 'no-store')
        if obj is not None:
            self.send_header('Content-Type', 'application/json')
        if gz:
            self.send_header('Content-Encoding', 'gzip')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        got = self.headers.get('Authorization', '').encode('utf8', 'replace')
        if hmac.compare_digest(got, ('Bearer ' + TOKEN).encode('utf8')):
            return True
        self.send(401, {'error': 'bad token'})
        return False

    def job_path(self):
        p = self.path.split('?')[0].strip('/').split('/')
        if len(p) >= 3 and p[:2] == ['v1', 'jobs'] and ID_RE.fullmatch(p[2]) and os.path.isdir(path(p[2])):
            return p[2], p[3:]
        return None, None

    def do_OPTIONS(self):
        self.send(204)

    def do_GET(self):
        if not self.allowed():
            return
        if self.path.split('?')[0] == '/v1/health':
            names = [n for n, e in engines.ENGINES.items() if e['available']()]
            return self.send(200, {'ok': True, 'schema': SCHEMA, 'version': VERSION, 'engines': names})
        jid, rest = self.job_path()
        try:
            if jid and rest == []:
                return self.send(200, read_json(path(jid, 'status.json')))
            if jid and rest == ['result']:
                return self.send(200, read_json(path(jid, 'result.json')))
        except OSError:
            pass
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        if not self.allowed():
            return
        if self.path.split('?')[0] != '/v1/jobs':
            return self.send(404, {'error': 'not found'})
        try:
            n = int(self.headers.get('Content-Length', ''))
            if n < 0:
                raise ValueError
        except ValueError:
            return self.send(411, {'error': 'length required'})
        if n > MAX_BODY:
            return self.send(413, {'error': 'model too large'})
        raw = self.rfile.read(n)
        try:
            if self.headers.get('Content-Encoding', '') == 'gzip':
                d = zlib.decompressobj(31)
                raw = d.decompress(raw, MAX_BODY * 4)
                if d.unconsumed_tail:
                    return self.send(413, {'error': 'model too large'})
            job = json.loads(raw.decode('utf8'))
            if job.get('schema') != SCHEMA:
                return self.send(400, {'error': 'unsupported schema'})
            if (job.get('engine') or 'ccx') not in engines.ENGINES:
                return self.send(400, {'error': 'unknown engine'})
        except (ValueError, zlib.error, AttributeError, TypeError):
            return self.send(400, {'error': 'bad request'})
        jid = secrets.token_hex(12)
        os.makedirs(path(jid))
        write_json(path(jid, 'job.json'), job)
        set_status(jid, state='queued')
        todo.put(jid)
        self.send(201, {'id': jid})

    def do_DELETE(self):
        if not self.allowed():
            return
        with lock:
            jid, rest = self.job_path()
            if not jid or rest:
                return self.send(404, {'error': 'not found'})
            proc = running.get(jid)
            if proc:
                cancelled.add(jid)
                kill(jid, proc)
            else:
                shutil.rmtree(path(jid), ignore_errors=True)
        self.send(200, {'ok': True})

def main():
    if len(TOKEN) < 16:
        sys.exit('set SOLVER_TOKEN (at least 16 characters)')
    os.makedirs(DATA, exist_ok=True)
    for jid in os.listdir(DATA):      # jobs interrupted by a restart
        try:
            st = read_json(path(jid, 'status.json'))['state']
        except (OSError, ValueError, KeyError):
            continue
        if st == 'queued':
            todo.put(jid)
        elif st == 'running':
            set_status(jid, state='failed', error='server restarted')
    for _ in range(WORKERS):
        threading.Thread(target=worker_loop, daemon=True).start()
    threading.Thread(target=cleanup_loop, daemon=True).start()
    addr = (os.environ.get('SOLVER_HOST', '127.0.0.1'), int(os.environ.get('SOLVER_PORT', '8080')))
    print('solver server on %s:%d' % addr, flush=True)
    ThreadingHTTPServer(addr, Handler).serve_forever()

if __name__ == '__main__':
    main()
