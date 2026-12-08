"""Web UI (standard library http.server).

GET  /                    web/index.html
GET  /api/info            functions (by homework), skills, styles
POST /api/chat            {text, history, mode, style, cache, tts}         -> {trace, tts}
POST /api/voice           {audio_b64, ext, history, mode, style, cache}    -> {stt, trace, tts}
POST /api/tool            {name, args}                                     -> one function call (tool console)
GET  /files/<path>        images / audio under results/ or data/
"""
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from . import skills as sk
from . import toolsets
from .agent import Agent
from .cache import SemanticCache
from .common import DATA, RESULTS, ROOT
from .experiments import VOICE_CONTEXT

WEB = ROOT / 'web'
MIME = {'.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8',
        '.css': 'text/css; charset=utf-8', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
        '.wav': 'audio/wav', '.webm': 'audio/webm', '.json': 'application/json; charset=utf-8'}
MAX_BODY = 25 * 1024 * 1024
_lock = threading.Lock()
_sem = None


def _semantic():
    global _sem
    if _sem is None:
        _sem = SemanticCache(threshold=0.92, path=DATA / 'cache' / 'semantic_web.json')
    return _sem


def run_agent(text, history, mode, style, cache):
    reg = toolsets.get(mode)
    hw3 = mode == 'hw3'
    extra = (sk.CODE_GUIDE if hw3 else '') + (VOICE_CONTEXT if mode in ('all', 'hw3') else '')
    ag = Agent(reg, style=style, skills=sk.list_skills() if hw3 else None, decision=hw3, extra=extra,
               max_steps=14 if hw3 else 10, use_tool_cache=cache, use_llm_cache=cache,
               semantic_cache=_semantic() if cache else None, max_tokens=1600 if hw3 else 900)
    with _lock:     # one agent at a time: the local GPU serves the LLM, Whisper and OpenCV
        return ag.run(text, history=history)


def info():
    reg = toolsets.get('hw3')
    return {'tools': [{'name': t.name, 'number': t.number, 'category': t.category, 'signature': t.signature(),
                       'description': t.description, 'params': t.params} for t in reg.tools.values()],
            'sets': {k: v for k, v in toolsets.SETS.items()}, 'skills': sk.list_skills(),
            'styles': ['zeroshot', 'fewshot', 'plan']}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        pass

    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = unquote(self.path.split('?')[0])
        if path == '/':
            path = '/index.html'
        if path == '/api/info':
            return self._send(200, info())
        if path.startswith('/files/'):
            p = (ROOT / path[len('/files/'):]).resolve()
            ok = any(base.resolve() in p.parents for base in (RESULTS, DATA))
        else:
            p = (WEB / path.lstrip('/')).resolve()
            ok = WEB.resolve() in p.parents
        if not ok or not p.is_file():
            return self._send(404, {'error': 'not found'})
        self._send(200, p.read_bytes(), MIME.get(p.suffix.lower(), 'application/octet-stream'))

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        if n > MAX_BODY:
            return self._send(413, {'error': 'too large'})
        try:
            req = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            if self.path == '/api/tool':
                reg = toolsets.get('hw3')
                if req['name'] in ('run_skill_script', 'read_skill_file'):   # console: load Level 2 first
                    sk.load_skill((req.get('args') or {}).get('skill', ''))
                return self._send(200, reg.call(req['name'], req.get('args') or {}))
            if self.path in ('/api/chat', '/api/voice'):
                from . import tools_speech as sp
                out = {}
                text = req.get('text', '')
                if self.path == '/api/voice':
                    wav = sp.save_upload(req['audio_b64'], req.get('ext', 'webm'))
                    out['stt'] = sp.speech_to_text(str(wav))
                    text = out['stt'].get('text', '')
                    if not text:
                        return self._send(200, dict(out, error='沒有辨識到語音'))
                tr = run_agent(text, req.get('history') or [], req.get('mode', 'all'), req.get('style', 'zeroshot'),
                               bool(req.get('cache')))
                out['trace'] = tr
                if req.get('tts') and tr.get('final'):
                    out['tts'] = sp.text_to_speech(tr['final'][:400])
                return self._send(200, out)
            return self._send(404, {'error': 'unknown endpoint'})
        except Exception as e:
            traceback.print_exc()
            return self._send(500, {'error': '%s: %s' % (type(e).__name__, e)})


def serve(port=8012, host='127.0.0.1'):
    srv = ThreadingHTTPServer((host, port), Handler)
    print('Week 12 agent UI on http://%s:%d' % (host, port), flush=True)
    srv.serve_forever()
