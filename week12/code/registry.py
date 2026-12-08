"""Tool registry: every function the agent may call is registered here with a description and parameters.

The description block (`describe()`) is exactly what the LLM sees in its system prompt, so the agent "knows"
which functions exist. `call()` runs a tool, times it and (optionally) goes through the tool-result cache —
the "tool cache" layer of the HW2 cache experiment. File arguments are part of the cache key via their size and
modification time, so editing an image invalidates its cached features.
"""
import hashlib
import json
import time
import traceback
from pathlib import Path

from .common import DATA, resolve

TOOL_CACHE = DATA / 'cache' / 'tools'


class Tool:
    def __init__(self, name, func, description, params, category='function', number=None, cacheable=True,
                 file_args=()):
        self.name, self.func, self.description, self.params = name, func, description, params
        self.category, self.number, self.cacheable, self.file_args = category, number, cacheable, file_args

    def signature(self):
        return '%s(%s)' % (self.name, ', '.join(self.params))

    def doc(self):
        lines = ['- %s: %s' % (self.signature(), self.description)]
        for k, v in self.params.items():
            lines.append('    %s: %s' % (k, v))
        return '\n'.join(lines)


class Registry:
    def __init__(self, tools=()):
        self.tools = {}
        for t in tools:
            self.add(t)

    def add(self, tool):
        self.tools[tool.name] = tool
        return tool

    def names(self):
        return list(self.tools)

    def subset(self, names):
        return Registry([self.tools[n] for n in names])

    def describe(self):
        cats = {t.category for t in self.tools.values()}
        if cats == {'function'}:
            return '\n'.join(t.doc() for t in self.tools.values())
        titles = {'function': '### (B) Function：函數（編號 1-%d）' % sum(t.category == 'function' for t in self.tools.values()),
                  'skill': '### (A) Skill：使用 Agent Skill 的工具', 'code': '### (C) Code：自行撰寫程式碼'}
        out = []
        for c in ('function', 'skill', 'code'):
            ts = [t for t in self.tools.values() if t.category == c]
            if ts:
                out.append(titles[c])
                out += ['%s%s' % ('[%d] ' % t.number if t.number else '', t.doc()[2:]) for t in ts]
        return '\n'.join(out)

    # ------------------------------------------------------------------ calling
    def _key(self, tool, args):
        sig = {'tool': tool.name, 'args': args}
        files = []
        for a in tool.file_args:
            vals = args.get(a)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    p = resolve(v)
                    if p.exists():
                        s = p.stat()
                        files.append([str(v), s.st_size, int(s.st_mtime)])
        sig['files'] = files
        raw = json.dumps(sig, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode('utf-8')).hexdigest()

    def call(self, name, args, use_cache=False):
        """-> {ok, result | error, latency_s, cached}"""
        t0 = time.perf_counter()
        tool = self.tools.get(name)
        if tool is None:
            return {'ok': False, 'error': '沒有名為 %s 的工具。可用工具：%s' % (name, ', '.join(self.tools)),
                    'latency_s': 0.0, 'cached': False}
        if not isinstance(args, dict):
            args = {}
        unknown = [k for k in args if k not in tool.params]
        if unknown:
            for k in unknown:
                args.pop(k)
        path = None
        if use_cache and tool.cacheable:
            key = self._key(tool, args)
            path = TOOL_CACHE / key[:2] / (key + '.json')
            if path.exists():
                rec = json.loads(path.read_text(encoding='utf-8'))
                outputs_exist = all(resolve(p).exists() for p in rec.get('files', []))
                if outputs_exist:
                    return {'ok': True, 'result': rec['result'], 'latency_s': round(time.perf_counter() - t0, 4),
                            'cached': True, 'original_latency_s': rec['latency_s']}
        try:
            result = tool.func(**args)
            ok = not (isinstance(result, dict) and result.get('error'))
            out = {'ok': ok, 'result': result, 'latency_s': round(time.perf_counter() - t0, 3), 'cached': False}
            if not ok:
                out['error'] = result['error']
        except TypeError as e:
            out = {'ok': False, 'error': '參數錯誤：%s。正確格式：%s' % (e, tool.signature()),
                   'latency_s': round(time.perf_counter() - t0, 3), 'cached': False}
        except Exception as e:
            out = {'ok': False, 'error': '%s: %s' % (type(e).__name__, e), 'trace': traceback.format_exc()[-800:],
                   'latency_s': round(time.perf_counter() - t0, 3), 'cached': False}
        if path is not None and out['ok']:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'result': out['result'], 'latency_s': out['latency_s'],
                                        'files': _files_in(out['result'])}, ensure_ascii=False, default=str),
                            encoding='utf-8')
        return out


def _files_in(obj):
    """Output files mentioned in a result (so a cache hit is rejected if the file was deleted)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and k in ('output', 'visualization', 'path', 'audio', 'panorama'):
                out.append(v)
            elif k == 'new_files' and isinstance(v, list):
                out += [x for x in v if isinstance(x, str)]
            elif isinstance(v, (dict, list)):
                out += _files_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _files_in(v)
    return out


def clear_tool_cache():
    import shutil
    if TOOL_CACHE.exists():
        shutil.rmtree(TOOL_CACHE)


def observation_text(res, limit=900):
    """Compact text the LLM receives as Observation."""
    if not res.get('ok'):
        return 'ERROR: ' + str(res.get('error'))[:limit]
    r = res['result']
    s = r if isinstance(r, str) else json.dumps(r, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + ' …(截斷)'
