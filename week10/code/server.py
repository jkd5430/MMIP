"""Web UI server (standard library http.server). One page, three chatbots:

POST /api/rag/chat    {history:[{role,content}], text, settings:{size,overlap,top_k,mode,pipeline}}
POST /api/video/chat  {history, text, selector}
POST /api/graph/chat  {history, text, mode}
GET  /api/info        status of all three systems + options
GET  /api/graph/data  graph nodes / edges for the visualisation
GET  /video_frames/<vid>/<file>   sampled frame
GET  /video_file/<vid>            the source video (HTTP Range, so the player can seek to a citation)
"""
import json
import re
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import llm
from .common import DATA, RESULTS, ROOT, read_json

MIME = {'.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8',
        '.css': 'text/css; charset=utf-8', '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml',
        '.mp4': 'video/mp4', '.webm': 'video/webm', '.mov': 'video/quicktime', '.mkv': 'video/x-matroska'}
MAX_BODY = 2 * 1024 * 1024


class App:
    def __init__(self):
        self.lock = threading.Lock()
        self._rag = self._video = self._graph = None
        self.rag_cfg = None

    def rag(self):
        with self.lock:
            if self._rag is None:
                from .rag import default_rag
                self._rag, self.rag_cfg = default_rag()
            return self._rag

    def video(self):
        with self.lock:
            if self._video is None:
                from .video_rag import VideoRAG
                self._video = VideoRAG()
            return self._video

    def graph(self):
        with self.lock:
            if self._graph is None:
                from .graph_rag import GraphRAG
                self._graph = GraphRAG()
            return self._graph

    def info(self):
        from .rag import PIPELINES
        out = {'gemini': llm.available(), 'model': llm.model_name(), 'pipelines': list(PIPELINES)}
        p = RESULTS / 'part1' / 'best_config.json'
        out['rag_best'] = read_json(p) if p.exists() else None
        st = DATA / 'qa' / 'dataset_stats.json'
        out['qa_stats'] = read_json(st) if st.exists() else None
        if self._rag is not None:
            out['rag_now'] = {'size': self._rag.index.size, 'overlap': self._rag.index.overlap, 'top_k': self._rag.top_k,
                              'mode': self._rag.mode, 'pipeline': self._rag.pipeline, 'chunks': len(self._rag.index.chunks)}
        vc = DATA / 'video_index' / 'corpus.json'
        out['videos'] = read_json(vc)['videos'] if vc.exists() else []
        gs = RESULTS / 'part4' / 'graph_stats.json'
        out['graph'] = {k: v for k, v in read_json(gs).items() if k != 'usage'} if gs.exists() else None
        return out


def make_handler(app):
    web = (ROOT / 'web').resolve()

    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj, ensure_ascii=False, default=str).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(b)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(b)

        def _file(self, f):
            data_len = f.stat().st_size
            ctype = MIME.get(f.suffix.lower(), 'application/octet-stream')
            rng = self.headers.get('Range')
            start, end = 0, data_len - 1
            if rng:
                m = re.match(r'bytes=(\d*)-(\d*)', rng)
                if m:
                    if m.group(1):
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else data_len - 1
                    elif m.group(2):
                        start = data_len - int(m.group(2))
                end = min(end, data_len - 1, start + 8 * 1024 * 1024 - 1)
                self.send_response(206)
                self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, data_len))
            else:
                self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            self.end_headers()
            with f.open('rb') as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(65536, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
                    left -= len(chunk)

        def do_GET(self):
            path = self.path.split('?')[0]
            try:
                if path == '/api/info':
                    return self._json(app.info())
                if path == '/api/graph/data':
                    g = app.graph()
                    return self._json({'nodes': [{'key': n['key'], 'name': n['name'], 'type': n['type'],
                                                  'description': n['description'], 'community': n.get('community', -1)}
                                                 for n in g.data['nodes']],
                                       'edges': [{'a': e['a'], 'b': e['b'], 'weight': e['weight'],
                                                  'label': e['rels'][0]['relation']} for e in g.data['edges']],
                                       'communities': [{k: c.get(k) for k in ('community', 'title', 'summary', 'size')}
                                                       for c in g.data['communities']]})
                if path.startswith('/video_frames/'):
                    _, _, vid, name = path.split('/', 3)
                    f = (DATA / 'video_index' / vid / 'frames' / name).resolve()
                    if (DATA / 'video_index').resolve() in f.parents and f.is_file():
                        return self._file(f)
                    return self.send_error(404)
                if path.startswith('/video_file/'):
                    vid = path.split('/')[2]
                    idx = DATA / 'video_index' / vid / 'index.json'
                    if re.fullmatch(r'[\w\-.]+', vid) and idx.exists():
                        f = Path(read_json(idx)['file'])
                        if f.is_file():
                            return self._file(f)
                    return self.send_error(404)
                name = 'index.html' if path in ('/', '') else path.lstrip('/')
                f = (web / name).resolve()
                if web not in f.parents or not f.is_file():
                    return self.send_error(404)
                return self._file(f)
            except Exception as e:
                traceback.print_exc()
                return self._json({'error': '%s: %s' % (type(e).__name__, e)}, 500)

        def do_POST(self):
            n = int(self.headers.get('Content-Length', 0))
            if n > MAX_BODY:
                return self._json({'error': 'request too large'}, 413)
            try:
                body = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            except ValueError:
                return self._json({'error': 'bad json'}, 400)
            path = self.path.split('?')[0]
            hist = [m for m in (body.get('history') or []) if m.get('role') in ('user', 'assistant')][-12:]
            text = (body.get('text') or '').strip()[:2000]
            if not text:
                return self._json({'error': 'empty message'}, 400)
            try:
                if path == '/api/rag/chat':
                    R = app.rag()
                    s = body.get('settings') or {}
                    with app.lock:
                        R.set_params(int(s.get('size', R.index.size)), int(s.get('overlap', R.index.overlap)),
                                     int(s.get('top_k', R.top_k)), s.get('mode') or R.mode, s.get('pipeline') or R.pipeline)
                    out = R.answer(hist, text, cache=False)
                    out['settings'] = {'size': R.index.size, 'overlap': R.index.overlap, 'top_k': R.top_k,
                                       'mode': R.mode, 'pipeline': R.pipeline, 'chunks': len(R.index.chunks)}
                    return self._json(out)
                if path == '/api/video/chat':
                    V = app.video()
                    if body.get('reload'):
                        V.reload()
                    return self._json(V.answer(hist, text, selector=body.get('selector') or 'relevance', cache=False))
                if path == '/api/graph/chat':
                    G = app.graph()
                    out = G.answer(hist, text, mode=body.get('mode') or 'auto', cache=False)
                    return self._json(out)
                return self._json({'error': 'not found'}, 404)
            except FileNotFoundError as e:
                return self._json({'error': str(e)}, 409)
            except Exception as e:
                traceback.print_exc()
                return self._json({'error': '%s: %s' % (type(e).__name__, e)}, 500)

    return H


def serve(args):
    app = App()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print('MMIP week10 UI: http://%s:%d  (Ctrl+C to stop)' % (args.host, args.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
