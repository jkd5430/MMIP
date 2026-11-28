"""LLM client (standard library only) with an on-disk response cache. Two backends:

- LLM_BACKEND=local  (default) an OpenAI-compatible local server - LM Studio with Qwen3-VL-8B (GGUF, vision)
                     on the RTX 2080 Ti; no quota, used for all experiments in this project.
- LLM_BACKEND=gemini Google Gemini REST API (free-tier keys are limited to ~15 req/min and 20-500 req/day
                     per model, so a rate limiter rotates over a pool of models).

- generate(prompt | parts, system=..., schema=...) -> dict(text, json, in_tokens, out_tokens, latency_s, cached)
- Every call is cached by a hash of (model, system, contents, config). Re-running experiments or the report
  therefore costs nothing and gives identical numbers; pass cache=False for live chat.
- A global usage counter lets each experiment report its own token cost.
"""
import base64
import hashlib
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request

from .common import DATA, api_cost_twd

URL = 'https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'
CACHE = DATA / 'cache' / 'llm'
_lock = threading.Lock()
USAGE = {'calls': 0, 'cached': 0, 'in_tokens': 0, 'out_tokens': 0, 'errors': 0}


def backend():
    return (os.environ.get('LLM_BACKEND') or 'local').lower()


def gemini_available():
    k = os.environ.get('GEMINI_API_KEY', '')
    return bool(k) and 'replace_with' not in k and bool(os.environ.get('GEMINI_MODEL'))


def available():
    return bool(os.environ.get('LOCAL_LLM_MODEL', 'qwen/qwen3-vl-8b')) if backend() == 'local' else gemini_available()


def model_name(role='gen'):
    if backend() == 'local':
        return os.environ.get('LOCAL_LLM_MODEL', 'qwen/qwen3-vl-8b')
    if role in ('judge', 'strong'):
        return os.environ.get('GEMINI_JUDGE_MODEL') or os.environ.get('GEMINI_MODEL')
    return os.environ.get('GEMINI_MODEL')


# ----------------------------------------------------------------------------------- local backend
def _to_json_schema(s):
    """Gemini responseSchema (OBJECT/STRING/... + nullable) -> standard JSON Schema."""
    if not isinstance(s, dict):
        return s
    out = {}
    t = s.get('type', '').lower()
    if t:
        out['type'] = [t, 'null'] if s.get('nullable') else t
    if 'enum' in s:
        out['enum'] = s['enum']
    if 'properties' in s:
        out['properties'] = {k: _to_json_schema(v) for k, v in s['properties'].items()}
        out['required'] = s.get('required', list(s['properties']))
        out['additionalProperties'] = False
    if 'items' in s:
        out['items'] = _to_json_schema(s['items'])
    return out


def _to_openai_messages(contents, system):
    msgs = [{'role': 'system', 'content': system}] if system else []
    for turn in contents:
        role = 'assistant' if turn.get('role') == 'model' else 'user'
        parts, has_img = [], False
        for p in turn['parts']:
            if 'text' in p:
                parts.append({'type': 'text', 'text': p['text']})
            elif 'inline_data' in p:
                has_img = True
                parts.append({'type': 'image_url', 'image_url': {
                    'url': 'data:%s;base64,%s' % (p['inline_data']['mime_type'], p['inline_data']['data'])}})
        if has_img:
            msgs.append({'role': role, 'content': parts})
        else:
            msgs.append({'role': role, 'content': chr(10).join(x['text'] for x in parts)})
    return msgs


_local_sem = None


def _generate_local(contents, system, schema, temperature, max_output_tokens, model, timeout):
    global _local_sem
    if _local_sem is None:
        _local_sem = threading.Semaphore(int(os.environ.get('LOCAL_LLM_PARALLEL', '2')))
    url = os.environ.get('LOCAL_LLM_URL', 'http://127.0.0.1:1234/v1') + '/chat/completions'
    body = {'model': model, 'messages': _to_openai_messages(contents, system), 'temperature': temperature,
            'max_tokens': max_output_tokens or int(os.environ.get('LOCAL_LLM_MAX_TOKENS', '1200')), 'stream': False}
    if schema is not None:
        body['response_format'] = {'type': 'json_schema',
                                   'json_schema': {'name': 'output', 'strict': True, 'schema': _to_json_schema(schema)}}
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    t0, err, resp = time.perf_counter(), None, None
    with _local_sem:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=max(timeout, 600)) as r:
                    resp = json.loads(r.read().decode('utf-8'))
                break
            except urllib.error.HTTPError as e:
                err = 'HTTP %d %s' % (e.code, e.read()[:300].decode('utf-8', 'replace'))
            except Exception as e:
                err = '%s: %s (is the LM Studio server running? see README)' % (type(e).__name__, e)
            time.sleep(3)
    return resp, err, time.perf_counter() - t0


def _ssl_context():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_ctx = None
NO_THINKING_CFG = set()


def pool_for(role):
    """Free-tier keys allow ~15 requests/minute PER MODEL, so each role rotates over a pool of models."""
    if role in ('judge', 'strong'):
        v = os.environ.get('GEMINI_JUDGE_POOL') or '%s,gemini-3.7-flash,gemini-3.8-flash,gemini-3.5-flash' % (
            os.environ.get('GEMINI_JUDGE_MODEL') or 'gemini-3.6-flash')
    else:
        v = os.environ.get('GEMINI_GEN_POOL') or '%s,gemini-3.1-flash-lite' % os.environ.get('GEMINI_MODEL')
    out = []
    for m in v.split(','):
        if m.strip() and m.strip() not in out:
            out.append(m.strip())
    return out


class RateLimiter:
    """Sliding-window limiter per model (GEMINI_RPM, default 14/min) with cool-downs after 429/503 and a
    per-session 'exhausted' flag when the daily free-tier quota is hit."""

    def __init__(self):
        self.lock = threading.Lock()
        self.win, self.until, self.dead = {}, {}, set()

    def acquire(self, pool, max_wait=900):
        rpm = int(os.environ.get('GEMINI_RPM', '14'))
        t_end = time.time() + max_wait
        while time.time() < t_end:
            with self.lock:
                now = time.time()
                best, best_wait = None, 1e9
                for m in pool:
                    if m in self.dead:
                        continue
                    w = [t for t in self.win.get(m, []) if now - t < 60]
                    self.win[m] = w
                    wait = max(self.until.get(m, 0) - now, 0, (w[0] + 60 - now) if len(w) >= rpm else 0)
                    if wait < best_wait:
                        best, best_wait = m, wait
                if best is None:
                    return None
                if best_wait <= 0:
                    self.win[best].append(now)
                    return best
            time.sleep(min(best_wait, 5) + 0.05)
        return None

    def penalize(self, m, seconds=30, daily=False):
        with self.lock:
            if daily:
                self.dead.add(m)
                print('  [llm] %s: daily quota exhausted / unavailable, removed from pool' % m, flush=True)
            else:
                self.until[m] = time.time() + seconds


LIMITER = RateLimiter()


def image_part(img, max_side=640, quality=85):
    """PIL image or path -> inline JPEG part."""
    from PIL import Image
    if not hasattr(img, 'save'):
        img = Image.open(img)
    img = img.convert('RGB')
    s = max(img.size)
    if s > max_side:
        img = img.resize((round(img.size[0] * max_side / s), round(img.size[1] * max_side / s)))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    return {'inline_data': {'mime_type': 'image/jpeg', 'data': base64.b64encode(buf.getvalue()).decode()}}


class Track:
    """Per-request usage that counts cached calls at their originally measured tokens and latency, so a re-run
    from cache reports the same cost as the first run. Thread-local: concurrent requests do not mix."""

    def __init__(self):
        self.calls = self.cached = self.in_tokens = self.out_tokens = 0
        self.cached_latency_s = 0.0
        self.t0 = time.perf_counter()

    def add(self, out, cached):
        with _lock:
            self.calls += 1
            self.cached += int(cached)
            self.in_tokens += out.get('in_tokens', 0) or 0
            self.out_tokens += out.get('out_tokens', 0) or 0
            if cached:
                self.cached_latency_s += out.get('latency_s', 0) or 0

    def latency(self):
        """Wall time of live calls + the recorded latency of calls served from cache."""
        return time.perf_counter() - self.t0 + self.cached_latency_s

    def usage(self):
        return {'calls': self.calls, 'cached': self.cached, 'in_tokens': self.in_tokens, 'out_tokens': self.out_tokens,
                'cost_twd': api_cost_twd(self.in_tokens, self.out_tokens)}


_tl = threading.local()


def _stack():
    if not hasattr(_tl, 'stack'):
        _tl.stack = []
    return _tl.stack


class track:
    """with llm.track() as t: ... ; t.usage(), t.latency()"""

    def __enter__(self):
        self.t = Track()
        _stack().append(self.t)
        return self.t

    def __exit__(self, *exc):
        _stack().remove(self.t)
        return False


def _record(out, cached):
    for t in list(_stack()):
        t.add(out, cached)


def usage_snapshot():
    with _lock:
        d = {k: v for k, v in USAGE.items() if k != 'by_model'}
        d['by_model'] = dict(USAGE.get('by_model', {}))
        return d


def usage_since(snap):
    now = usage_snapshot()
    d = {k: now[k] - snap.get(k, 0) for k in now if k != 'by_model'}
    d['by_model'] = {m: c - snap.get('by_model', {}).get(m, 0) for m, c in now['by_model'].items()
                     if c - snap.get('by_model', {}).get(m, 0)}
    d['cost_twd'] = api_cost_twd(d['in_tokens'], d['out_tokens'])
    return d


def generate(content, system=None, schema=None, temperature=0.0, role='gen', cache=True, timeout=120,
             max_output_tokens=None, model=None):
    """content: str | list of parts | list of {'role','parts'} turns."""
    global _ctx
    if not available():
        raise RuntimeError('LLM 未設定：LLM_BACKEND=gemini 時需在 week10/.env 填入 GEMINI_API_KEY 與 GEMINI_MODEL')
    explicit = model is not None
    model = model or model_name(role)
    if isinstance(content, str):
        contents = [{'role': 'user', 'parts': [{'text': content}]}]
    elif content and isinstance(content[0], dict) and 'role' in content[0]:
        contents = content
    else:
        contents = [{'role': 'user', 'parts': [p if isinstance(p, dict) else {'text': p} for p in content]}]
    cfg = {'temperature': temperature}
    if max_output_tokens:
        cfg['maxOutputTokens'] = max_output_tokens
    if schema is not None:
        cfg.update({'responseMimeType': 'application/json', 'responseSchema': schema})
    tb = os.environ.get('GEMINI_THINKING_BUDGET')
    if tb not in (None, ''):
        cfg['thinkingConfig'] = {'thinkingBudget': int(tb)}
    body = {'contents': contents, 'generationConfig': cfg}
    if system:
        body['systemInstruction'] = {'parts': [{'text': system}]}
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True)
    key = hashlib.sha256((model + '\n' + raw).encode('utf-8')).hexdigest()
    cpath = CACHE / key[:2] / (key + '.json')
    if cache and cpath.exists():
        out = json.loads(cpath.read_text(encoding='utf-8'))
        out['cached'] = True
        with _lock:
            USAGE['cached'] += 1
        _record(out, True)
        return out
    if backend() == 'local':
        resp, err, lat = _generate_local(contents, system, schema, temperature, max_output_tokens, model, timeout)
        if resp is None:
            with _lock:
                USAGE['errors'] += 1
            print('  [llm] local call failed: %s' % (err or '')[:200], flush=True)
            return {'text': '', 'json': None, 'in_tokens': 0, 'out_tokens': 0, 'latency_s': lat, 'error': err}
        msg = resp['choices'][0]['message']
        text = (msg.get('content') or '').strip()
        if '</think>' in text:  # reasoning models: keep only the final answer
            text = text.split('</think>')[-1].strip()
        u = resp.get('usage', {})
        out = {'text': text, 'in_tokens': u.get('prompt_tokens', 0), 'out_tokens': u.get('completion_tokens', 0),
               'latency_s': lat, 'model': model}
        out['json'] = parse_json(text) if schema is not None else None
        with _lock:
            USAGE['calls'] += 1
            USAGE.setdefault('by_model', {})
            USAGE['by_model'][model] = USAGE['by_model'].get(model, 0) + 1
            USAGE['in_tokens'] += out['in_tokens']
            USAGE['out_tokens'] += out['out_tokens']
        if text and cache and (schema is None or out['json'] is not None):
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
        out['cached'] = False
        _record(out, False)
        return out
    if _ctx is None:
        _ctx = _ssl_context()
    pool = [model] if explicit else pool_for(role)
    t0 = time.perf_counter()
    resp, err, used = None, None, model
    for attempt in range(12):
        mdl = LIMITER.acquire(pool)
        if mdl is None:
            err = err or 'all models in pool %s exhausted (daily quota)' % pool
            break
        b = dict(body)
        tb = os.environ.get('GEMINI_JUDGE_THINKING_BUDGET', '512')
        if role in ('judge', 'strong') and tb and 'lite' not in mdl and mdl not in NO_THINKING_CFG:
            b['generationConfig'] = dict(cfg, thinkingConfig={'thinkingBudget': int(tb)})
        req = urllib.request.Request(URL % mdl, data=json.dumps(b, ensure_ascii=False).encode('utf-8'),
                                     headers={'Content-Type': 'application/json',
                                              'x-goog-api-key': os.environ['GEMINI_API_KEY']})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_ctx) as r:
                resp = json.loads(r.read().decode('utf-8'))
            used = mdl
            break
        except urllib.error.HTTPError as e:
            msg = e.read()[:2000].decode('utf-8', 'replace')
            err = 'HTTP %d %s' % (e.code, msg[:300])
            if e.code == 429:
                LIMITER.penalize(mdl, daily='PerDay' in msg or 'per day' in msg.lower())
            elif e.code in (500, 502, 503, 504):
                LIMITER.penalize(mdl, seconds=8)
            elif e.code == 400 and 'thinking' in msg.lower():
                NO_THINKING_CFG.add(mdl)
            elif e.code == 404:
                LIMITER.penalize(mdl, daily=True)
            else:
                break
        except Exception as e:  # timeouts, connection resets
            err = '%s: %s' % (type(e).__name__, e)
            time.sleep(2)
    lat = time.perf_counter() - t0
    if resp is None:
        with _lock:
            USAGE['errors'] += 1
        return {'text': '', 'json': None, 'in_tokens': 0, 'out_tokens': 0, 'latency_s': lat, 'error': err}
    try:
        text = ''.join(p.get('text', '') for p in resp['candidates'][0]['content']['parts'] if not p.get('thought'))
    except (KeyError, IndexError):
        text = ''
    u = resp.get('usageMetadata', {})
    out = {'text': text, 'in_tokens': u.get('promptTokenCount', 0),
           'out_tokens': u.get('candidatesTokenCount', 0) + u.get('thoughtsTokenCount', 0), 'latency_s': lat,
           'model': used}
    out['json'] = parse_json(text) if schema is not None else None
    with _lock:
        USAGE['calls'] += 1
        USAGE.setdefault('by_model', {})
        USAGE['by_model'][used] = USAGE['by_model'].get(used, 0) + 1
        USAGE['in_tokens'] += out['in_tokens']
        USAGE['out_tokens'] += out['out_tokens']
    if text and cache:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    out['cached'] = False
    _record(out, False)
    return out


def parse_json(text):
    if not text:
        return None
    t = text.strip()
    if t.startswith('```'):
        t = t.strip('`')
        t = t[t.find('\n') + 1:] if '\n' in t else t
    try:
        return json.loads(t)
    except ValueError:
        for o, c in (('{', '}'), ('[', ']')):
            i, j = t.find(o), t.rfind(c)
            if i >= 0 and j > i:
                try:
                    return json.loads(t[i:j + 1])
                except ValueError:
                    pass
    return None


def pmap(fn, items, workers=4, desc=''):
    """Thread-pool map that keeps order and prints progress."""
    from concurrent.futures import ThreadPoolExecutor
    out = [None] * len(items)
    done = [0]

    parent = list(_stack())   # nested pmap (e.g. GraphRAG global map step) still counts toward the caller

    def run(i):
        _tl.stack = list(parent)
        out[i] = fn(items[i])
        with _lock:
            done[0] += 1
            if desc and (done[0] % 20 == 0 or done[0] == len(items)):
                print('  %s %d/%d' % (desc, done[0], len(items)), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, range(len(items))))
    return out


def tracked(fn):
    """Decorator for answer functions: replaces latency_s / usage in the returned dict with per-request values
    (thread-local, cached calls counted at their recorded cost)."""
    import functools

    @functools.wraps(fn)
    def wrap(*a, **kw):
        with track() as t:
            out = fn(*a, **kw)
        if isinstance(out, dict):
            out['wall_s'] = out.get('latency_s')
            out['latency_s'] = t.latency()
            out['usage'] = t.usage()
        return out
    return wrap
