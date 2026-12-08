"""Render function returns and ReAct traces as HTML cards and capture them as PNG with headless Microsoft Edge.

results/screenshots/functions/NN_<name>.png    one per function (HW1 basic 1, HW2 basic 1)
results/screenshots/traces/<id>.png            selected ReAct runs (HW1, HW2, HW3)
These are generated from the saved JSON, i.e. they show exactly what the functions returned in the recorded run.
The web UI's tool console (python main.py serve) shows the same thing live if a real screen capture is preferred.
"""
import html
import json
import subprocess
from pathlib import Path

from .common import RESULTS, ROOT, read_json

SHOTS = RESULTS / 'screenshots'
EDGE = [r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
        r'C:\Program Files\Microsoft\Edge\Application\msedge.exe']
CSS = """body{font-family:"Microsoft JhengHei","Noto Sans TC",sans-serif;margin:0;padding:22px;background:#fff;color:#1d2330;width:980px}
h2{margin:0 0 6px;font-size:20px} .sig{font-family:Consolas,monospace;color:#2f6fde;font-size:15px}
.muted{color:#6b7280;font-size:13px} pre{background:#f5f6f8;border:1px solid #e3e6eb;border-radius:8px;padding:10px;
font-size:12.5px;white-space:pre-wrap;word-break:break-word;margin:8px 0} img{max-width:940px;max-height:420px;border:1px solid #ddd;border-radius:6px;margin:6px 0}
.step{border-left:4px solid #ccc;padding:4px 10px;margin:8px 0;white-space:pre-wrap;font-size:13px}
.Function{border-color:#0f766e}.Skill{border-color:#7c3aed}.Code{border-color:#c2410c}.Answer{border-color:#6b7280}
.badge{display:inline-block;color:#fff;font-size:11px;padding:1px 6px;border-radius:5px;margin-right:6px}
.bFunction{background:#0f766e}.bSkill{background:#7c3aed}.bCode{background:#c2410c}.bAnswer{background:#6b7280}
.final{background:#eef6ee;border:1px solid #cfe5cf;border-radius:8px;padding:10px;white-space:pre-wrap;font-size:14px}"""


def _edge():
    for p in EDGE:
        if Path(p).exists():
            return p
    return None


def capture(html_text, png, height):
    png = Path(png)
    png.parent.mkdir(parents=True, exist_ok=True)
    src = png.with_suffix('.html')
    src.write_text('<!doctype html><meta charset="utf-8"><style>%s</style>%s' % (CSS, html_text), encoding='utf-8')
    edge = _edge()
    if edge is None:
        return False
    subprocess.run([edge, '--headless=new', '--disable-gpu', '--hide-scrollbars', '--force-device-scale-factor=1',
                    '--window-size=1024,%d' % min(max(height, 300), 7000), '--screenshot=%s' % png, src.as_uri()],
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return png.exists()


def _img(path):
    p = ROOT / path
    return '<img src="%s">' % p.as_uri() if p.exists() else ''


def _files(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and k in ('output', 'visualization', 'path') and v.lower().endswith(('.jpg', '.png')):
                out.append(v)
            elif k == 'new_files' and isinstance(v, list):
                out += [x for x in v if str(x).lower().endswith(('.jpg', '.png'))]
            else:
                _files(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _files(v, out)
    return out


def functions():
    rows = read_json(RESULTS / 'functions' / 'demo.json', [])
    for r in rows:
        js = json.dumps(r['result'] if r['ok'] else {'error': r['error']}, ensure_ascii=False, indent=1)
        imgs = ''.join(_img(f) for f in _files(r['result']))
        body = ('<h2>Function %d：%s</h2><div class="sig">%s</div><p class="muted">%s<br>用途：%s</p>'
                '<b>呼叫</b><pre>%s(%s)</pre><b>回傳（%.2f 秒）</b><pre>%s</pre>%s') % (
            r['number'], r['name'], html.escape(r['signature']), html.escape(r['description']), html.escape(r['purpose']),
            r['name'], html.escape(json.dumps(r['args'], ensure_ascii=False)), r['latency_s'], html.escape(js), imgs)
        h = 260 + js.count('\n') * 17 + len(js) // 120 * 17 + 430 * len(_files(r['result']))
        capture(body, SHOTS / 'functions' / ('%02d_%s.png' % (r['number'], r['name'])), h)


def trace_html(tr, title):
    parts = ['<h2>%s</h2><p class="muted">模型：%s · prompting：%s · %d 步 · %.1f 秒</p><b>使用者問題</b><pre>%s</pre>' % (
        html.escape(title), tr.get('model'), tr.get('style'), tr.get('n_steps', 0), tr.get('wall_s', 0),
        html.escape(tr['question']))]
    lines = 10
    for s in tr['steps']:
        cat = s.get('category') or 'Answer'
        txt = s['raw']
        if s.get('observation'):
            txt += '\nObservation: ' + s['observation'][:900]
        lines += txt.count('\n') + len(txt) // 110 + 3
        parts.append('<div class="step %s"><span class="badge b%s">%s</span>第 %d 步\n%s</div>' % (
            cat, cat, cat, s['i'], html.escape(txt)))
    parts.append('<b>Final Answer</b><div class="final">%s</div>' % html.escape(tr.get('final') or ''))
    imgs = [f for f in tr.get('files', []) if f.lower().endswith(('.jpg', '.png'))][-2:]
    parts += [_img(f) for f in imgs]
    return ''.join(parts), 200 + lines * 18 + len(tr.get('final') or '') // 60 * 20 + 430 * len(imgs)


def traces():
    jobs = []
    for f in sorted((RESULTS / 'hw1').glob('runs_*.json')):
        runs = read_json(f)
        cell = f.stem.replace('runs_', '')
        for r in runs:
            if cell == 'local_zeroshot' or r['phrasing'].startswith('b'):
                jobs.append(('hw1_%s_%s_%s' % (cell, r['task'], r['phrasing'][0]),
                             '作業一 %s %s（%s）' % (r['task_name'], r['phrasing'], cell), r))
    b = read_json(RESULTS / 'hw2' / 'basic.json', {})
    if b:
        jobs.append(('hw2_stitch', '作業二 Image Stitching（8 個 Function）', b['stitch']))
        for r in b.get('fetch', []):
            jobs.append(('hw2_%s' % r['task'], '作業二 %s（9 個 Function）' % r['task_name'], r))
    v = read_json(RESULTS / 'hw2' / 'voice.json', {})
    for t in v.get('turns', []):
        jobs.append(('hw2_voice_turn%d' % t['turn'], '作業二 語音對話第 %d 輪（STT：%s）' % (t['turn'], t['stt']['text']),
                     t['trace']))
    m = read_json(RESULTS / 'hw2' / 'voice_mic.json', {})
    for t in m.get('turns', []):
        jobs.append(('hw2_mic_turn%d' % t['turn'], '作業二 真人麥克風對話第 %d 輪（STT：%s）' % (t['turn'], t['stt']['text']),
                     t['trace']))
    h3 = read_json(RESULTS / 'hw3' / 'agent_runs.json', {})
    for r in h3.get('runs', []):
        jobs.append(('hw3_%s' % r['task'], '作業三 %s' % r['task_name'], r))
    for name, title, tr in jobs:
        body, h = trace_html(tr, title)
        capture(body, SHOTS / 'traces' / (name + '.png'), h)


def render_all(args):
    if _edge() is None:
        print('Microsoft Edge not found: HTML cards are written but no PNG')
    functions()
    traces()
    for f in SHOTS.rglob('*.html'):
        f.unlink()
    print('screenshots ->', SHOTS)
