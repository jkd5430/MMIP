"""Part 3 chat server (Python standard library only): serves web/ and a small JSON API.

POST /api/session            -> {session_id}
POST /api/chat               {session_id, text, images:[dataURL]} -> bubbles, ticket, events ...
GET  /api/info               -> backend + current optimisation switches
POST /api/config             {switch: bool, ...} -> toggle optimisations live (for demos/ablation)
"""
import base64
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .dialogue import DEFAULT_CFG, DialogueManager, Session
from .guard import validate_images

MAX_BODY = 25 * 1024 * 1024
MIME = {'.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8',
        '.css': 'text/css; charset=utf-8', '.png': 'image/png', '.svg': 'image/svg+xml'}


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(b)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/api/info':
                return self._json({'backend': app['backend'], 'cfg': app['dm'].cfg,
                                   'fallback': app['dm'].fallback is not None,
                                   'ocr': app['dm'].guard is not None and app['dm'].guard.ocr is not None})
            name = 'index.html' if path in ('/', '') else path.lstrip('/')
            f = (app['web'] / name).resolve()
            if app['web'] not in f.parents or not f.is_file():
                self.send_error(404)
                return
            b = f.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', MIME.get(f.suffix, 'application/octet-stream'))
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            n = int(self.headers.get('Content-Length', 0))
            if n > MAX_BODY:
                return self._json({'error': '上傳內容太大（上限 25MB）'}, 413)
            try:
                body = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            except ValueError:
                return self._json({'error': 'bad json'}, 400)
            path = self.path.split('?')[0]
            if path == '/api/session':
                sid = uuid.uuid4().hex[:12]
                app['sessions'][sid] = Session(sid)
                return self._json({'session_id': sid})
            if path == '/api/config':
                for k, v in body.items():
                    if k in DEFAULT_CFG and isinstance(v, bool):
                        app['dm'].cfg[k] = v
                return self._json({'cfg': app['dm'].cfg})
            if path == '/api/chat':
                s = app['sessions'].get(body.get('session_id'))
                if s is None:
                    return self._json({'error': 'session expired'}, 404)
                blobs = []
                for d in (body.get('images') or [])[:6]:
                    try:
                        blobs.append(base64.b64decode(d.split(',', 1)[-1], validate=False))
                    except Exception:
                        pass
                pil, errs = validate_images(blobs)
                paths = []
                udir = app['uploads'] / s.id
                udir.mkdir(parents=True, exist_ok=True)
                for im in pil:
                    p = udir / ('%03d.png' % len(list(udir.iterdir())))
                    im.save(p)
                    paths.append(str(p))
                with app['lock']:
                    try:
                        out = app['dm'].handle(s, str(body.get('text') or ''), paths)
                    except Exception as e:  # never leak stack traces to the client
                        print('[server] error:', repr(e))
                        out = {'bubbles': [{'text': '系統忙碌中，請稍後再試。', 'delay_ms': 300}], 'ticket': None,
                               'events': ['server_error'], 'quick_replies': [], 'tickets': s.tickets}
                out['input_warnings'] = errs
                return self._json(out)
            self._json({'error': 'not found'}, 404)
    return H


def serve(args):
    from .guard import Guard
    from .part3 import build_stack
    router, fallback, guard, scope = build_stack(args)
    dm = DialogueManager(router, dict(DEFAULT_CFG), fallback=fallback, guard=guard, scope=scope,
                         ticket_log=args.output_dir / 'tickets' / 'tickets.jsonl', backend_name=args.backend)
    app = {'dm': dm, 'backend': args.backend, 'sessions': {}, 'lock': threading.Lock(),
           'web': (args.root / 'web').resolve(), 'uploads': args.root / 'data' / 'uploads'}
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print('NovaHome chatbot: http://%s:%d  (backend=%s, Ctrl+C to stop)' % (args.host, args.port, args.backend), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
