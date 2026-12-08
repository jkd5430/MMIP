"""results/report.md — every number comes from the JSON files under results/ (nothing is typed in by hand)."""
import re
import statistics as st

from .common import RESULTS, ROOT, read_json

STYLE = {'zeroshot': 'Zero-shot ReAct', 'fewshot': 'Few-shot ReAct', 'plan': 'Plan-and-Solve ReAct'}
LLM = {'local': 'Qwen3-VL-8B（本機）', 'gemini': 'Gemini（API）'}


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        out.append('| ' + ' | '.join(str(x).replace('|', '／').replace('\n', ' ') for x in r) + ' |')
    return '\n'.join(out)


def pct(x):
    return '%.0f%%' % (100 * x)


def short(s, n=90):
    s = re.sub(r'\s+', ' ', str(s or ''))
    return s if len(s) <= n else s[:n] + '…'


def link(path, text=None):
    return '[%s](../%s)' % (text or path.split('/')[-1], path)


def img(path, alt=''):
    return '![%s](../%s)' % (alt, path) if (ROOT / path).exists() else '（找不到 %s）' % path


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else 0


# ============================================================================ HW1
def hw1(out):
    out.append('## 作業一：LLM AI Agent\n')
    demo = read_json(RESULTS / 'functions' / 'demo.json', [])
    out.append('### 1. 五個 Function（呼叫結果與截圖）\n')
    rows = []
    for r in demo[:5]:
        res = r['result'] or {}
        summ = {k: v for k, v in res.items() if not isinstance(v, (dict, list))} if isinstance(res, dict) else res
        rows.append([r['number'], '`%s`' % r['signature'], r['purpose'], '`%s`' % short(str(r['args']), 50),
                     short(str(summ), 110), link('results/screenshots/functions/%02d_%s.png' % (r['number'], r['name']),
                                                 '截圖')])
    out.append(table(['#', 'Function', '用途', '呼叫參數', '回傳（節錄）', '截圖'], rows) + '\n')

    cells = {}
    for f in sorted((RESULTS / 'hw1').glob('runs_*.json')):
        m, s = f.stem.replace('runs_', '').split('_', 1)
        cells[(m, s)] = read_json(f)
    base = cells.get(('local', 'zeroshot'), [])
    if not base:
        return
    tasks = []
    for r in base:
        if r['task'] not in [t[0] for t in tasks]:
            tasks.append((r['task'], r['task_name']))
    out.append('### 2. 任務與 Function 對照（每個任務至少用到 2 個 Function，5 個都有用到）\n')
    fns = ['get_current_time', 'get_weather', 'search_wikipedia', 'calculator', 'convert_currency']
    rows = []
    for tid, tname in tasks:
        used = set(x for r in base if r['task'] == tid for x in r['tools_used'])
        rows.append(['%s %s' % (tid, tname)] + ['✔' if f in used else '' for f in fns])
    out.append(table(['任務'] + fns, rows) + '\n')

    out.append('### 3. ReAct 基礎測試（Qwen3-VL-8B、Zero-shot ReAct；同一任務換 3 種問法）\n')
    rows = []
    for r in base:
        c = r['check']
        rows.append([r['task'], r['phrasing'], short(r['question'], 60), ' → '.join(r['tools_used']), r['n_steps'],
                     '✔' if c['correct'] else '✘', '%.1f' % r['wall_s'], short(r['final'], 120)])
    out.append(table(['任務', '問法', '問題', 'Function 呼叫順序', '步數', '正確', '秒', 'Final Answer（節錄）'], rows))
    out.append('\n正確與否由程式依「同一次執行」的工具回傳值判定（天氣、匯率是即時資料）：T1 要答出東京氣溫與兩地溫差，'
               'T2 要答出 634 公尺與扣掉門票後的日圓，T3 要答出 126 公尺與東京目前時間。\n')

    out.append('### 4. 進階：2 個 LLM × 3 種 Prompting（共 6 組測試，每組 %d 題）\n' % len(base))
    rows = []
    for m in ('local', 'gemini'):
        for s in ('zeroshot', 'fewshot', 'plan'):
            runs = cells.get((m, s))
            if not runs:
                continue
            by_task = ' / '.join('%s %d/%d' % (t, sum(r['check']['correct'] for r in runs if r['task'] == t),
                                               sum(1 for r in runs if r['task'] == t)) for t, _ in tasks)
            rows.append([LLM[m], STYLE[s], '%d/%d（%s）' % (sum(r['check']['correct'] for r in runs), len(runs),
                                                           pct(mean([r['check']['correct'] for r in runs]))), by_task,
                         pct(mean([r['check']['tools_ok'] for r in runs])), '%.1f' % mean([r['n_steps'] for r in runs]),
                         '%.0f' % mean([r['in_tokens'] for r in runs]), '%.0f' % mean([r['out_tokens'] for r in runs]),
                         '%.1f' % mean([r['wall_s'] for r in runs]),
                         sum(r['format_errors'] for r in runs), sum(r['tool_errors'] for r in runs)])
    out.append(table(['LLM', 'Prompting', '正確', '各任務', '必要工具都有用', '平均步數', '平均輸入 tokens',
                      '平均輸出 tokens', '平均秒數', '格式錯誤', '工具錯誤'], rows) + '\n')
    fails = [(m, s, r) for (m, s), runs in cells.items() for r in runs if not r['check']['correct']]
    if fails:
        out.append('答錯的題目：\n')
        rows = [[LLM[m], STYLE[s], r['task'], r['phrasing'], ' → '.join(r['tools_used']),
                 short({k: v for k, v in r['check'].items() if k not in ('expected',)}, 120), short(r['final'], 120)]
                for m, s, r in fails]
        out.append(table(['LLM', 'Prompting', '任務', '問法', '工具', '檢查結果', 'Final Answer（節錄）'], rows) + '\n')

    pick = None
    for key in (('local', 'plan'), ('local', 'zeroshot')):
        for r in cells.get(key, []):
            if r['task'] == 'T3' and r['phrasing'].startswith('b'):
                pick = (key, r)
                break
        if pick:
            break
    if pick:
        (m, s), r = pick
        out.append('### 5. 進階：展開一次 ReAct 流程（%s、%s、%s 問法 %s）\n' % (LLM[m], STYLE[s], r['task'], r['phrasing']))
        out.append('使用者問題：%s\n' % r['question'])
        rows = []
        for stp in r['steps']:
            rows.append([stp['i'], short(stp.get('plan'), 120) if stp.get('plan') else '', short(stp['thought'], 120),
                         stp['action'] or 'Final Answer', short(stp['action_input'], 70) if stp['action'] else '',
                         short(stp.get('observation') or r['final'], 140), '%.1f' % stp['llm_latency_s']])
        out.append(table(['步', 'Plan', 'Thought（Reason）', 'Action', 'Action Input', 'Observation / 回答', 'LLM 秒'], rows))
        out.append('\n完整過程截圖：%s\n' % link('results/screenshots/traces/hw1_%s_%s_%s_b.png' % (m, s, r['task']), '截圖'))


# ============================================================================ HW2
def hw2(out):
    out.append('## 作業二：多模態 AI Agent\n')
    demo = read_json(RESULTS / 'functions' / 'demo.json', [])
    out.append('### 1. 影像相關 Function（6–8）、取得照片（9）、語音（10–11）\n')
    rows = []
    for r in demo[5:]:
        res = r['result'] or {}
        summ = {k: v for k, v in res.items() if not isinstance(v, (dict, list))} if isinstance(res, dict) else res
        rows.append([r['number'], '`%s`' % r['signature'], r['purpose'], short(str(summ), 120),
                     link('results/screenshots/functions/%02d_%s.png' % (r['number'], r['name']), '截圖')])
    out.append(table(['#', 'Function', '用途', '回傳（節錄）', '截圖'], rows) + '\n')
    b = read_json(RESULTS / 'hw2' / 'basic.json', {})
    if b:
        tr = b['stitch']
        c = tr['check']
        out.append('### 2. Image Stitching（Agent 只知道 8 個 Function）\n')
        out.append('可用函數：%s\n' % '、'.join('`%s`' % x for x in b['n_functions']['stitch']))
        out.append('問題：%s\n' % tr['question'])
        rows = [[s['i'], s['action'] or 'Final Answer', short(s['action_input'], 80) if s['action'] else '',
                 short(s.get('observation') or tr['final'], 150)] for s in tr['steps']]
        out.append(table(['步', 'Action', 'Action Input', 'Observation / 回答'], rows))
        out.append('\n結果：%s；%d 張、輸出 %s（%s）；有檢查特徵點：%s、有檢查重疊：%s；%d 步、%.1f 秒。\n' % (
            '成功' if c['correct'] else '未完全達成', c.get('n_images', 0), c.get('output'), c.get('size'),
            c.get('checked_features'), c.get('checked_overlap'), tr['n_steps'], tr['wall_s']))
        if c.get('output'):
            out.append(img(c['output'], 'panorama') + '\n')
        out.append('### 3. 取得照片（第九個 Function）＋指定的影像處理任務\n')
        rows = []
        for r in b['fetch']:
            rows.append([r['task'], r['task_name'], ' → '.join(r['tools_used']), r['n_steps'], '%.1f' % r['wall_s'],
                         short(r['final'], 200)])
        out.append(table(['任務', '內容', 'Function 呼叫順序', '步數', '秒', 'Final Answer（節錄）'], rows) + '\n')
        for r in b['fetch']:
            ims = [f for f in r['files'] if f.endswith('.jpg')]
            if ims:
                out.append('**%s** 產生的影像：%s\n' % (r['task'], '、'.join(link(f) for f in ims)))
                out.append(img(ims[-1], r['task']) + '\n')
    c = read_json(RESULTS / 'hw2' / 'cache.json', {})
    if c.get('configs'):
        out.append('### 4. 進階：快取設計前後比較（每種設定同一組問題重複 %d 次）\n' % c['repeats'])
        out.append('三層快取：(1) 工具結果快取（同工具＋同參數＋同輸入檔）(2) LLM 回應快取（完全相同的 prompt）'
                   '(3) 語意快取（問題的 embedding 相似度 ≥ 0.92 直接回傳先前答案）。\n')
        rows = []
        names = {'no_cache': '無快取', 'tool_llm_cache': '工具＋LLM 快取', 'semantic_cache': '＋語意快取'}
        for cfg, runs in c['configs'].items():
            for q in ('stitch', 'fetch'):
                rs = [r for r in runs if r['question_id'] == q]
                if not rs:
                    continue
                first, rest = rs[0], rs[1:]
                rows.append([names[cfg], q, '%.1f' % first['wall_s'], '%.1f' % mean([r['wall_s'] for r in rest]),
                             '%d → %.1f' % (first['llm_calls_live'], mean([r['llm_calls_live'] for r in rest])),
                             '%d → %.1f' % (first['tool_calls'] - first['tool_cached'],
                                            mean([r['tool_calls'] - r['tool_cached'] for r in rest])),
                             '%d → %.0f' % (first['in_tokens'], mean([r['in_tokens'] for r in rest])),
                             '%d/%d' % (sum(r['quality_ok'] for r in rs), len(rs)),
                             '%d 種' % len(set(r['final'] for r in rs))])
        out.append(table(['設定', '問題', '第 1 次秒數', '第 2 次起平均秒數', '實際 LLM 呼叫（第1次→之後）',
                          '實際執行的工具（第1次→之後）', '輸入 tokens（第1次→之後）', '任務成功', '不同答案數'], rows) + '\n')
        extra = [r for r in c['configs'].get('semantic_cache', []) if r['question_id'] not in ('stitch', 'fetch')]
        if extra:
            out.append('語意快取的換句話說／相似但不同的問題：\n')
            rows = [[r['question_id'], short(r['question'], 70),
                     ('命中（%.3f）' % r['semantic_hit']['similarity']) if r['semantic_hit'] else '未命中',
                     '%.1f' % r['wall_s'], '✔' if r['quality_ok'] else '✘（答錯）'] for r in extra]
            out.append(table(['類型', '問題', '語意快取', '秒', '答案正確'], rows) + '\n')
        if c.get('similarities'):
            rows = [[s['question_id'], short(s['question'], 60), s['best'][0] if s['best'] else '',
                     short(s['best'][1], 50) if s['best'] else ''] for s in c['similarities']]
            out.append(table(['探測問題', '內容', '與快取中最相似問題的 cosine', '最相似的快取問題'], rows) + '\n')
    v = read_json(RESULTS / 'hw2' / 'voice.json', {})
    if v.get('turns'):
        out.append('### 5. 進階：TTS（第十個）＋STT（第十一個）語音對話\n')
        out.append('流程：使用者語音 → `speech_to_text`（Whisper-medium）→ ReAct Agent（11 個 Function，保留對話歷史）'
                   '→ `text_to_speech`（Windows SAPI 中文語音）→ 播放。下表的使用者語音由 TTS 合成代替麥克風，'
                   '真人麥克風對話請用網頁介面。\n')
        rows = []
        for t in v['turns']:
            rows.append([t['turn'], t['intended'], t['stt']['text'], t['cer'], ' → '.join(t['agent']['tools_used']) or '（無）',
                         short(t['agent']['final'], 120), '%.1f' % t['stt']['asr_seconds'], '%.1f' % t['agent']['wall_s'],
                         '%.1f' % t['tts']['synth_seconds'], link(t['user_audio'], '使用者') + '／' + link(t['tts']['audio'], 'Agent')])
        out.append(table(['輪', '使用者說的話', 'STT 結果', 'CER', 'Agent 用的 Function', 'Agent 回答（節錄）',
                          'STT 秒', 'Agent 秒', 'TTS 秒', '音檔'], rows) + '\n')
    m = read_json(RESULTS / 'hw2' / 'voice_mic.json', {})
    if m.get('turns'):
        out.append('**真人麥克風錄音**（`python main.py hw2_mic`）：一段手機錄音依停頓切成 %d 句，依序送進同一個流程。'
                   'CER 是和事先準備的講稿比，講的時候用字和講稿不完全一樣，所以 CER 同時包含口誤與辨識錯誤。'
                   '第 1 輪的 STT 秒數包含第一次載入 Whisper。\n' % len(m['turns']))
        rows = []
        for t in m['turns']:
            rows.append([t['turn'], '%.1f–%.1f' % tuple(t['segment_s']), t['script'], t['stt']['text'],
                         '' if t['cer_vs_script'] is None else t['cer_vs_script'],
                         ' → '.join(t['agent']['tools_used']) or '（無）', short(t['agent']['final'], 120),
                         '%.1f' % t['stt']['asr_seconds'], '%.1f' % t['agent']['wall_s'], '%.1f' % t['tts']['synth_seconds'],
                         link(t['tts']['audio'], 'Agent')])
        out.append(table(['輪', '錄音片段（秒）', '講稿', 'STT 結果', 'CER（對講稿）', 'Agent 用的 Function',
                          'Agent 回答（節錄）', 'STT 秒', 'Agent 秒', 'TTS 秒', '音檔'], rows) + '\n')
        if m.get('note'):
            out.append('註：%s。\n' % m['note'])


# ============================================================================ HW3
def hw3(out):
    out.append('## 作業三：更全能的 AI Agent\n')
    from . import skills as sk
    out.append('### 1. 兩個 Agent Skills\n')
    rows = []
    for s in sk.list_skills():
        d = ROOT / 'skills' / s['dir']
        rows.append(['`%s`' % s['name'], short(s['description'], 150),
                     '、'.join('`%s`' % p.relative_to(d).as_posix() for p in sorted(d.rglob('*')) if p.is_file() and p.name != 'SKILL.md'),
                     link('skills/%s/SKILL.md' % s['dir'], 'SKILL.md')])
    out.append(table(['Skill', 'description（Level 1，常駐 prompt）', 'Level 3 資源', '說明'], rows) + '\n')
    cc = read_json(RESULTS / 'hw3' / 'claude_code.json', {})
    if not cc.get('runs'):
        out.append('用商用 AI Agent 測試：**尚未執行**。技能已放在 `.claude/skills/`，請依 README「需要你做的事」在 '
                   'Claude Code（或 Codex）中測試並截圖；若電腦上的 `claude` CLI 已登入，也可執行 `python main.py hw3_claude` '
                   '自動測試並記錄。\n')
    if cc.get('runs'):
        out.append('用商用 AI Agent 測試：%s（headless `claude -p`，技能放在 `.claude/skills/`）\n' % cc.get('claude_version'))
        rows = []
        for r in cc['runs']:
            res = r['result'] or {}
            bash = [t['input'].get('command', '') for t in r['tool_calls'] if t['tool'] == 'Bash']
            rows.append([r['id'], short(r['prompt'], 60), r['expect_skill'], '、'.join(map(str, r['skills_used'])) or '（未使用）',
                         '✔' if r['picked_expected_skill'] else '✘', short(' ; '.join(bash), 140),
                         '✔' if r['output_exists'] else '✘', res.get('num_turns'),
                         '%.0f' % ((res.get('duration_ms') or 0) / 1000), short(res.get('result'), 140)])
        out.append(table(['測試', '指令', '應選技能', '實際呼叫的 Skill', '選對', '執行的指令（節錄）', '輸出檔', '回合',
                          '秒', 'Claude Code 回覆（節錄）'], rows) + '\n')
    a = read_json(RESULTS / 'hw3' / 'agent_runs.json', {})
    if not a.get('runs'):
        return
    sp = a['action_space']
    out.append('### 2–3. 自己的 ReAct Agent：影像任務＋自行撰寫程式碼\n')
    out.append('動作空間：Skill %d 個（%s，透過 %s 使用）、Function %d 個、Code 1 個（`%s`）。\n' % (
        len(sp['skills']), '、'.join(sp['skills']), '、'.join('`%s`' % x for x in sp['skill_tools']), len(sp['functions']),
        sp['code_tools'][0]))
    for r in a['runs']:
        cats = [s['category'] for s in r['steps'] if s['category']]
        out.append('#### %s %s\n' % (r['task'], r['task_name']))
        out.append('問題：%s\n' % r['question'])
        out.append('類別順序：%s；%d 步、%.1f 秒；格式錯誤 %d、工具錯誤 %d。\n' % (
            ' → '.join(cats), r['n_steps'], r['wall_s'], r['format_errors'], r['tool_errors']))
        codes = [s for s in r['steps'] if s['action'] == 'write_and_run_code']
        for s in codes:
            res = s.get('result') or {}
            out.append('- 第 %d 步自行撰寫程式：%s（%s）\n' % (
                s['i'], link(res.get('code_file', '')) if res.get('code_file') else '（未存檔）',
                '執行成功' if s.get('ok') else '失敗：' + short(res.get('error') or s.get('observation'), 120)))
        if r.get('output_check'):
            out.append('輸出檢查：%s\n' % r['output_check'])
        ims = [f for f in r['files'] if f.endswith('.jpg')]
        if ims:
            out.append(img(ims[-1], r['task']) + '\n')
    out.append('### 4. 進階：展開 ReAct——每一步都在「2 個 Skill／11 個 Function／自行撰寫」之間選擇\n')
    out.append('每一步模型都要先寫 `Decision:`（宣告選哪一類與理由），程式再依實際呼叫的工具判定類別。兩者一致代表模型確實是在三類之間做選擇。\n')
    allsteps = []
    for r in a['runs']:
        rows = []
        for s in r['steps']:
            if not s['category']:
                continue
            allsteps.append(s)
            rows.append([s['i'], s['declared'] or '（未寫）', s['category'], s['action'] or 'Final Answer',
                         short(s['action_input'], 60) if s['action'] else '', short(s['decision'], 110),
                         '✔' if s['agree'] else '✘', '✔' if s.get('ok', True) else '✘'])
        out.append('**%s**\n' % r['task'])
        out.append(table(['步', '宣告的 Decision', '實際類別', '工具', '參數', 'Decision 理由', '一致', '成功'], rows) + '\n')
    if allsteps:
        n = len(allsteps)
        agree = sum(1 for s in allsteps if s['agree'])
        by = {}
        for s in allsteps:
            by[s['category']] = by.get(s['category'], 0) + 1
        out.append('合計 %d 步：%s；宣告與實際一致 %d/%d（%s）。\n' % (
            n, '、'.join('%s %d' % kv for kv in by.items()), agree, n, pct(agree / n)))


def build(args):
    env = read_json(RESULTS / 'environment.json', {})
    out = ['# 第十二週作業結果（由 `python main.py report` 從 results/*.json 自動產生）\n',
           '環境：%s；GPU：%s；LLM：%s\n' % (env.get('platform', ''), env.get('gpu', ''),
                                         '、'.join(env.get('models', {}).values()))]
    hw1(out)
    hw2(out)
    hw3(out)
    (RESULTS / 'report.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('report ->', RESULTS / 'report.md')
