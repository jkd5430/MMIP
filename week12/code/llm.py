"""Chat client for the two LLMs used this week (standard library only).

- 'local'  : LM Studio OpenAI-compatible server, Qwen3-VL-8B on the RTX 2080 Ti (default brain of every agent)
- 'gemini' : Google Gemini REST API (second LLM for HW1 advanced; free tier, so calls are rate-limited)

chat(messages, model='local', stop=[...], cache=True) -> {text, in_tokens, out_tokens, latency_s, cached, model}

The response cache (data/cache/llm) is the "LLM cache" layer of the HW2 cache experiment: it is keyed by a hash
of (model, messages, stop, temperature) and can be switched off per call. A cached response keeps the latency
and tokens measured the first time, and `cached=True` tells the caller it cost nothing now.
embed(texts) uses LM Studio's nomic-embed-text for the semantic cache.
"""
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request

from .common import DATA, urlopen

CACHE = DATA / 'cache' / 'llm'
GEMINI_URL = 'https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'
MODELS = ('local', 'gemini')
_lock = threading.Lock()
_sem = threading.Semaphore(int(os.environ.get('LOCAL_LLM_PARALLEL', '2')))


def model_id(model):
    if model == 'gemini':
        return os.environ.get('GEMINI_AGENT_MODEL') or os.environ.get('GEMINI_MODEL') or 'gemini-3.5-flash-lite'
    return os.environ.get('LOCAL_LLM_MODEL', 'qwen/qwen3-vl-8b')


def describe(model):
    return {'local': 'Qwen3-VL-8B (LM Studio, local GPU)', 'gemini': 'Google %s (API)' % model_id('gemini')}.get(
        model, model) if model in MODELS else model


def gemini_available():
    k = os.environ.get('GEMINI_API_KEY', '')
    return bool(k) and 'replace_with' not in k


# ------------------------------------------------------------------------------------------- backends
def _post(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                                 headers=dict({'Content-Type': 'application/json'}, **headers))
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def _local(messages, stop, temperature, max_tokens, timeout):
    url = os.environ.get('LOCAL_LLM_URL', 'http://127.0.0.1:1234/v1') + '/chat/completions'
    body = {'model': model_id('local'), 'messages': messages, 'temperature': temperature,
            'max_tokens': max_tokens, 'stream': False}
    if stop:
        body['stop'] = stop
    err = None
    with _sem:
        for attempt in range(3):
            try:
                r = _post(url, body, {}, timeout)
                text = (r['choices'][0]['message'].get('content') or '')
                if '</think>' in text:
                    text = text.split('</think>')[-1]
                u = r.get('usage', {})
                return {'text': text.strip(), 'in_tokens': u.get('prompt_tokens', 0),
                        'out_tokens': u.get('completion_tokens', 0)}
            except urllib.error.HTTPError as e:
                err = 'HTTP %d %s' % (e.code, e.read()[:300].decode('utf-8', 'replace'))
            except Exception as e:
                err = '%s: %s（LM Studio 伺服器有開嗎？見 README）' % (type(e).__name__, e)
            time.sleep(2)
    raise RuntimeError(err)


class _Gate:
    """Minimum spacing between Gemini calls (free tier ~15 requests / minute)."""

    def __init__(self):
        self.lock, self.last = threading.Lock(), 0.0

    def wait(self):
        gap = 60.0 / float(os.environ.get('GEMINI_RPM', '12'))
        with self.lock:
            d = self.last + gap - time.time()
            if d > 0:
                time.sleep(d)
            self.last = time.time()


_gate = _Gate()


def _gemini(messages, stop, temperature, max_tokens, timeout):
    if not gemini_available():
        raise RuntimeError('Gemini 未設定：請在 week12/.env 或 week10/.env 填入 GEMINI_API_KEY')
    system = '\n\n'.join(m['content'] for m in messages if m['role'] == 'system')
    contents = []
    for m in messages:
        if m['role'] == 'system':
            continue
        role = 'model' if m['role'] == 'assistant' else 'user'
        if contents and contents[-1]['role'] == role:          # Gemini wants alternating turns
            contents[-1]['parts'][0]['text'] += '\n\n' + m['content']
        else:
            contents.append({'role': role, 'parts': [{'text': m['content']}]})
    cfg = {'temperature': temperature, 'maxOutputTokens': max_tokens}
    if stop:
        cfg['stopSequences'] = stop[:5]
    body = {'contents': contents, 'generationConfig': cfg}
    if system:
        body['systemInstruction'] = {'parts': [{'text': system}]}
    pool = [model_id('gemini')] + [m for m in os.environ.get('GEMINI_FALLBACK', 'gemini-3.1-flash-lite').split(',')
                                   if m and m != model_id('gemini')]
    err = None
    for attempt in range(8):
        mdl = pool[min(attempt // 3, len(pool) - 1)]
        _gate.wait()
        try:
            r = _post(GEMINI_URL % mdl, body, {'x-goog-api-key': os.environ['GEMINI_API_KEY']}, timeout)
            parts = r.get('candidates', [{}])[0].get('content', {}).get('parts', [])
            text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
            u = r.get('usageMetadata', {})
            return {'text': text.strip(), 'in_tokens': u.get('promptTokenCount', 0),
                    'out_tokens': u.get('candidatesTokenCount', 0) + u.get('thoughtsTokenCount', 0), 'model': mdl}
        except urllib.error.HTTPError as e:
            msg = e.read()[:400].decode('utf-8', 'replace')
            err = 'HTTP %d %s' % (e.code, msg)
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 8 * (attempt + 1)))
                continue
            raise RuntimeError(err)
        except Exception as e:
            err = '%s: %s' % (type(e).__name__, e)
            time.sleep(3)
    raise RuntimeError(err)


# ------------------------------------------------------------------------------------------- public API
STATS = {'calls': 0, 'cached': 0}


def chat(messages, model='local', stop=None, temperature=0.0, max_tokens=900, cache=True, timeout=300):
    mid = model_id(model)
    raw = json.dumps({'m': mid, 'msg': messages, 'stop': stop, 't': temperature, 'mx': max_tokens},
                     ensure_ascii=False, sort_keys=True)
    key = hashlib.sha256(raw.encode('utf-8')).hexdigest()
    path = CACHE / key[:2] / (key + '.json')
    if cache and path.exists():
        out = json.loads(path.read_text(encoding='utf-8'))
        out['cached'] = True
        with _lock:
            STATS['cached'] += 1
        return out
    t0 = time.perf_counter()
    fn = _gemini if model == 'gemini' else _local
    out = fn(messages, stop, temperature, max_tokens, timeout)
    out['latency_s'] = round(time.perf_counter() - t0, 3)
    out.setdefault('model', mid)
    with _lock:
        STATS['calls'] += 1
    if out['text']:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    out['cached'] = False
    return out


def embed(texts):
    url = os.environ.get('LOCAL_LLM_URL', 'http://127.0.0.1:1234/v1') + '/embeddings'
    model = os.environ.get('LOCAL_EMBED_MODEL', 'text-embedding-nomic-embed-text-v1.5')
    r = _post(url, {'model': model, 'input': list(texts)}, {}, 120)
    return [d['embedding'] for d in r['data']]
