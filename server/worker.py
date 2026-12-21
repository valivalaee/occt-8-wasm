"""Runs one job in its own process so the server can cancel it."""
import os, sys, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solver'))
from engines import execute

jd, tag = sys.argv[1], sys.argv[2]
try:
    with open(os.path.join(jd, 'job.json'), encoding='utf8') as f:
        job = json.load(f)
    with tempfile.TemporaryDirectory() as tmp:
        ok, res, summary = execute(job, tmp, tag)
    with open(os.path.join(jd, 'result.json'), 'w', encoding='utf8') as f:
        json.dump(res, f)
    end = dict(summary, state='done' if ok else 'failed')
except Exception as e:
    end = {'state': 'failed', 'error': (str(e) or type(e).__name__)[:500]}
with open(os.path.join(jd, 'summary.json'), 'w', encoding='utf8') as f:
    json.dump(end, f)
