"""HW3 — Agent Skills tested with a commercial agent (Claude Code), and our own ReAct agent choosing between
2 skills, 11 functions and self-written code.

claude_code_test  copies skills/ -> .claude/skills/ and runs `claude -p` headless on two prompts; the stream-json
                  log shows whether Claude Code picked the right Skill and what it ran.
run               three tasks for our agent (decision=True). Each step records the declared Decision and the actual
                  category of the tool it called, so the report can expand the ReAct loop step by step.
"""
import json
import os
import re
import shutil
import subprocess
import time

from . import skills as sk
from . import toolsets
from .agent import Agent
from .common import RESULTS, ROOT, imread, resolve, save_json

H3 = RESULTS / 'hw3'

CC_PROMPTS = [
    {'id': 'CC1', 'expect_skill': 'panorama-stitching',
     'prompt': '請把 data/stitch/boat 資料夾裡的照片拼接成一張全景圖，輸出到 results/hw3/claude_code/boat_panorama.jpg，'
               '完成後告訴我圖片尺寸。'},
    {'id': 'CC2', 'expect_skill': 'photo-enhancement',
     'prompt': 'data/images/wikimedia/demo_taipei101_1.jpg 這張照片看起來有點灰灰的，請檢查畫質並改善，'
               '輸出到 results/hw3/claude_code/taipei101_enhanced.jpg，並說明你做了哪些處理、前後指標差多少。'},
]


def _claude_exe():
    return os.environ.get('CLAUDE_CODE_EXECPATH') or shutil.which('claude') or 'claude'


def sync_skills():
    dst = ROOT / '.claude' / 'skills'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ROOT / 'skills', dst)
    return dst


def _parse_stream(lines):
    tools, skills_used, result = [], [], {}
    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get('type') == 'assistant':
            for c in ev.get('message', {}).get('content', []):
                if c.get('type') == 'tool_use':
                    inp = c.get('input', {})
                    tools.append({'tool': c['name'], 'input': {k: (str(v)[:300]) for k, v in inp.items()}})
                    if c['name'] == 'Skill':
                        skills_used.append(inp.get('skill') or inp.get('command') or inp.get('name'))
        elif ev.get('type') == 'result':
            result = {k: ev.get(k) for k in ('result', 'duration_ms', 'num_turns', 'total_cost_usd', 'is_error')}
    return tools, skills_used, result


def claude_code_test(args):
    sync_skills()
    out_dir = H3 / 'claude_code'
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith('CLAUDE_CODE_') and k != 'CLAUDECODE'}
    rows = []
    for p in CC_PROMPTS:
        print('== Claude Code', p['id'], flush=True)
        cmd = [_claude_exe(), '-p', p['prompt'], '--output-format', 'stream-json', '--verbose', '--max-turns', '25',
               '--allowedTools', 'Skill', 'Bash', 'Read', 'Glob', 'Grep', 'Write', '--permission-mode', 'acceptEdits']
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=1200)
        lines = r.stdout.decode('utf-8', 'replace').splitlines()
        (out_dir / ('%s_stream.jsonl' % p['id'])).write_text('\n'.join(lines), encoding='utf-8')
        tools, used, result = _parse_stream(lines)
        out_file = re.search(r'results/hw3/claude_code/\S+\.jpg', p['prompt']).group(0)
        rows.append({'id': p['id'], 'prompt': p['prompt'], 'expect_skill': p['expect_skill'], 'skills_used': used,
                     'picked_expected_skill': p['expect_skill'] in [str(u) for u in used], 'tool_calls': tools,
                     'result': result, 'output_exists': resolve(out_file).exists(), 'output': out_file,
                     'returncode': r.returncode, 'stderr': r.stderr.decode('utf-8', 'replace')[-500:],
                     'wall_s': round(time.perf_counter() - t0, 1)})
        print('   skills=%s output=%s turns=%s' % (used, rows[-1]['output_exists'], result.get('num_turns')), flush=True)
    save_json(H3 / 'claude_code.json', {'claude_version': _version(), 'runs': rows})


def _version():
    try:
        return subprocess.run([_claude_exe(), '--version'], stdout=subprocess.PIPE, timeout=30).stdout.decode().strip()
    except Exception as e:
        return str(e)


# ================================================================================ our agent
TASKS = [
    {'id': 'H3_main', 'name': '全景＋畫質＋小行星（Skill + Code）',
     'q': '請把 data/stitch/boat 資料夾裡的 6 張照片拼接成全景圖，接著檢查並改善全景圖的畫質，最後把它做成彩色的'
          '「小行星（tiny planet）」效果正方形圖片，存成 results/outputs/tiny_planet.jpg。'},
    {'id': 'H3_func', 'name': '純 Function 任務',
     'q': '台北現在的氣溫是幾度？換算成華氏是多少度？'},
    {'id': 'H3_mix', 'name': '上網取得照片＋技能增強（Function + Skill）',
     'q': '請上網找一張「Chihkan Tower Tainan at dusk」的照片，檢查它的畫質，依建議改善後存成 '
          'results/outputs/chihkan_enhanced.jpg，並說明改善了哪些指標。'},
]


def _declared(decision):
    m = re.match(r'\s*\(?([A-Za-z]+)', decision or '')
    return m.group(1).capitalize() if m else None


def run(args):
    reg = toolsets.get('hw3')
    skills = sk.list_skills()
    action_space = {'skills': [s['name'] for s in skills],
                    'functions': [t.name for t in reg.tools.values() if t.category == 'function'],
                    'skill_tools': [t.name for t in reg.tools.values() if t.category == 'skill'],
                    'code_tools': [t.name for t in reg.tools.values() if t.category == 'code']}
    out = {'action_space': action_space, 'system_prompt': None, 'runs': []}
    only = [x for x in (args.question or '').split(',') if x]
    for t in TASKS:
        if only and t['id'] not in only:
            continue
        print('== %s %s' % (t['id'], t['name']), flush=True)
        if args.model != 'local':           # comparison run with another brain: separate output file
            t = dict(t, q=t['q'].replace('tiny_planet.jpg', 'tiny_planet_%s.jpg' % args.model))
        ag = Agent(reg, model=args.model, style=args.style, skills=skills, decision=True, extra=sk.CODE_GUIDE, max_steps=20,
                   use_llm_cache=False, max_tokens=1600)
        out['system_prompt'] = ag.system
        tr = ag.run(t['q'])
        for s in tr['steps']:
            s['declared'] = _declared(s.get('decision'))
            s['agree'] = s['declared'] == s['category'] if s['category'] else None
        tr.update({'task': t['id'], 'task_name': t['name']})
        if t['id'] == 'H3_main':
            p = resolve(re.search(r'results/outputs/\S+?\.jpg', t['q']).group(0))
            tr['output_check'] = {'exists': p.exists()}
            if p.exists():
                img = imread(p)
                tr['output_check'].update({'size': [int(img.shape[1]), int(img.shape[0])],
                                           'square': abs(img.shape[0] - img.shape[1]) <= 2,
                                           'color': bool(img.ndim == 3 and (img[..., 0] != img[..., 2]).mean() > 0.05)})
        out['runs'].append(tr)
        cats = [s['category'] for s in tr['steps']]
        print('   steps=%d categories=%s files=%s' % (tr['n_steps'], cats, tr['files']), flush=True)
    old = H3 / ('agent_runs.json' if args.model == 'local' else 'agent_runs_%s.json' % args.model)
    if only and old.exists():                       # re-running one task keeps the others
        prev = json.loads(old.read_text(encoding='utf-8'))
        keep = [r for r in prev['runs'] if r['task'] not in only]
        out['runs'] = sorted(keep + out['runs'], key=lambda r: [t['id'] for t in TASKS].index(r['task']))
    save_json(old, out)
