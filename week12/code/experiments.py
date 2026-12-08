"""Experiments for HW1 and HW2. Every run is saved as JSON under results/; report.py turns them into tables.

functions_demo  call each of the 11 functions once (evidence + screenshots)
hw1             2 tasks x 3 phrasings, ReAct + 5 functions, local LLM, zero-shot prompt
hw1_prompting   2 LLMs x 3 prompting styles x the same 6 questions (the local/zeroshot cell is hw1 itself)
hw2             stitching with 8 functions; three fetch-then-process tasks with 9 functions
hw2_cache       no cache vs tool+LLM cache vs + semantic cache, 3 repeats each
hw2_voice       3-turn spoken conversation: user speech (synthesised) -> STT -> agent -> TTS
"""
import re
import shutil
import time

from . import llm, registry, toolsets
from .agent import Agent
from .common import DATA, OUT, RESULTS, read_json, resolve, save_json

H1 = RESULTS / 'hw1'
H2 = RESULTS / 'hw2'


def _p(*a):
    print(*a, flush=True)


# ============================================================================ functions demo
DEMO_ARGS = [
    ('get_current_time', {'location': '東京'}),
    ('get_weather', {'city': '台北'}),
    ('search_wikipedia', {'query': '東京晴空塔'}),
    ('calculator', {'expression': '(19.0 - 9.6) * 1.8'}),
    ('convert_currency', {'amount': 30000, 'from_currency': 'TWD', 'to_currency': 'JPY'}),
    ('detect_features', {'image_path': 'data/stitch/boat/boat1.jpg'}),
    ('match_images', {'image_a': 'data/stitch/boat/boat1.jpg', 'image_b': 'data/stitch/boat/boat2.jpg'}),
    ('stitch_images', {'image_paths': ['data/stitch/boat/boat%d.jpg' % i for i in range(1, 7)],
                       'output_name': 'demo_boat_panorama'}),
    ('fetch_image', {'query': 'Taipei 101', 'source': 'wikimedia', 'count': 1, 'save_as': 'demo_taipei101'}),
    ('text_to_speech', {'text': '你好，我是第十二週作業的 AI Agent。', 'output_name': 'demo_tts'}),
    ('speech_to_text', {'audio_path': 'results/outputs/audio/demo_tts.wav'}),
]
PURPOSE = {
    'get_current_time': '查詢任一城市/時區的目前時間與星期（旅遊、跨時區會議）',
    'get_weather': '取得即時天氣與明天預報（Open-Meteo，免金鑰）',
    'search_wikipedia': '查詢事實型知識（建築高度、人物、年份），避免 LLM 憑記憶亂答',
    'calculator': '精確計算；LLM 心算常出錯，所有數字運算交給它',
    'convert_currency': '即時匯率換算',
    'detect_features': '拼接第一步：檢查每張照片的特徵點是否足夠、分布是否均勻',
    'match_images': '拼接第二步：確認兩張照片是否重疊、重疊多少、誰在左誰在右',
    'stitch_images': '拼接第三步：把多張照片合成全景圖並裁黑邊',
    'fetch_image': '取得照片：Wikimedia Commons 搜尋、指定網址下載，或 AI 繪圖生成',
    'text_to_speech': '把 Agent 的回答念出來（離線 Windows SAPI 中文語音）',
    'speech_to_text': '把使用者說的話轉成文字（Whisper-medium）',
}


def functions_demo(args):
    reg = toolsets.all_tools()
    rows = []
    for name, a in DEMO_ARGS:
        res = reg.call(name, dict(a))
        t = reg.tools[name]
        rows.append({'number': t.number, 'name': name, 'signature': t.signature(), 'description': t.description,
                     'purpose': PURPOSE[name], 'args': a, 'ok': res['ok'], 'result': res.get('result'),
                     'error': res.get('error'), 'latency_s': res['latency_s']})
        _p('[%d] %s ok=%s %.2fs' % (t.number, name, res['ok'], res['latency_s']))
    save_json(RESULTS / 'functions' / 'demo.json', rows)


# ============================================================================ HW1 tasks
TASKS = [
    {'id': 'T1', 'name': '東京旅遊：時間＋天氣＋溫差',
     'required': ['get_current_time', 'get_weather', 'calculator'],
     'phrasings': {
         'a_條列': '請告訴我：(1) 東京現在幾點？(2) 東京現在天氣如何？(3) 台北和東京目前的氣溫相差幾度？',
         'b_口語': '我人在台北，下禮拜要去東京玩，想知道那邊現在大概幾點、天氣怎樣，跟台北比起來現在冷了幾度啊？',
         'c_英文': "I'm in Taipei and flying to Tokyo next week. What time is it in Tokyo right now, how is the "
                   "weather there, and how many degrees colder is Tokyo than Taipei at the moment?"}},
    {'id': 'T2', 'name': '晴空塔預算：維基＋匯率＋計算',
     'required': ['search_wikipedia', 'convert_currency', 'calculator'],
     'phrasings': {
         'a_條列': '請回答：(1) 東京晴空塔有多高？(2) 30000 新台幣可以換多少日圓？(3) 買一張 3100 日圓的門票後還剩多少日圓？',
         'b_口語': '我帶了三萬塊台幣要去日本，想上晴空塔看看。先幫我查一下晴空塔多高，再算算錢換成日幣、扣掉一張 3100 日圓的票以後還剩多少。',
         'c_英文': 'How tall is the Tokyo Skytree? I have 30,000 New Taiwan dollars — how many Japanese yen is that, '
                   'and how many yen will I have left after buying one 3,100-yen ticket?'}},
    {'id': 'T3', 'name': '多跳比較：維基×2＋時間＋計算（較難）',
     'required': ['search_wikipedia', 'get_current_time', 'calculator'],
     'phrasings': {
         'a_條列': '請回答：(1) 台北 101 和東京晴空塔各有多高？(2) 晴空塔比台北 101 高幾公尺？(3) 現在台北和東京各是幾點？',
         'b_口語': '朋友說東京晴空塔比台北 101 高很多，到底高多少公尺？順便跟我說一下現在台北跟東京各幾點，我在想要不要現在打給他。',
         'c_英文': 'How much taller (in metres) is the Tokyo Skytree than Taipei 101? Also, what time is it right now in '
                   'Taipei and in Tokyo?'}},
]


def _numbers(text):
    return [float(x.replace(',', '')) for x in re.findall(r'-?\d[\d,]*\.?\d*', text or '')
            if x.replace(',', '').replace('.', '').lstrip('-').isdigit()]


def _results(trace, tool):
    return [s['result'] for s in trace['steps'] if s.get('action') == tool and s.get('ok')]


def check(task, trace):
    """Ground truth comes from the tool observations of the same run (weather and FX are live data)."""
    used = set(trace['tools_used'])
    final = trace.get('final') or ''
    nums = _numbers(final)
    out = {'tools_ok': all(t in used for t in task['required']), 'missing_tools': [t for t in task['required']
                                                                                  if t not in used]}
    if task['id'] == 'T1':
        w = {r['city']: r['temperature_c'] for r in _results(trace, 'get_weather')}
        tok = next((v for k, v in w.items() if '東京' in k or 'Tokyo' in k), None)
        tpe = next((v for k, v in w.items() if '北' in k or 'Taipei' in k), None)
        if tok is None or tpe is None:
            out.update({'correct': False, 'why': '沒有同時查到兩地天氣'})
            return out
        diff = round(abs(tpe - tok), 1)
        ok_diff = any(abs(n - diff) <= 0.15 for n in nums)
        ok_tok = any(abs(n - tok) <= 0.05 for n in nums)
        times = _results(trace, 'get_current_time')
        ok_time = bool(times) and any(r['timezone'] == 'Asia/Tokyo' for r in times)
        out.update({'expected': {'tokyo_c': tok, 'taipei_c': tpe, 'diff_c': diff}, 'diff_in_answer': ok_diff,
                    'tokyo_temp_in_answer': ok_tok, 'tokyo_time_queried': ok_time,
                    'correct': ok_diff and ok_tok and ok_time})
    elif task['id'] == 'T3':
        from datetime import datetime, timedelta
        times = {r['timezone']: r['datetime'] for r in _results(trace, 'get_current_time')}
        tokyo = times.get('Asia/Tokyo')
        if tokyo is None and 'Asia/Taipei' in times:      # Tokyo = Taipei + 1 h is also a valid derivation
            tokyo = (datetime.strptime(times['Asia/Taipei'], '%Y-%m-%d %H:%M:%S') + timedelta(hours=1)).strftime(
                '%Y-%m-%d %H:%M:%S')
        ok_diff = any(abs(n - 126) < 0.5 for n in nums)
        ok_time = False
        if tokyo:
            h, m = int(tokyo[11:13]), tokyo[14:16]
            ok_time = any(('%d:%s' % (x, m)) in final or ('%02d:%s' % (x, m)) in final or ('%d點%s' % (x, m)) in final
                          for x in {h, h % 12 or 12})
        out.update({'expected': {'diff_m': 126, 'tokyo_time': tokyo}, 'diff_in_answer': ok_diff,
                    'tokyo_time_in_answer': ok_time, 'correct': ok_diff and ok_time})
    else:
        fx = _results(trace, 'convert_currency')
        wiki = _results(trace, 'search_wikipedia')
        if not fx:
            out.update({'correct': False, 'why': '沒有查匯率'})
            return out
        yen = fx[-1]['converted'] if fx[-1]['from'] == 'TWD' else None
        if yen is None:
            out.update({'correct': False, 'why': '換算方向錯誤'})
            return out
        left = round(yen - 3100, 2)
        ok_h = any(abs(n - 634) < 0.5 for n in nums)
        ok_left = any(abs(n - left) <= max(2.0, left * 0.002) for n in nums)
        out.update({'expected': {'yen': yen, 'left_yen': left, 'height_m': 634}, 'height_in_answer': ok_h,
                    'left_in_answer': ok_left, 'wiki_queried': bool(wiki), 'correct': ok_h and ok_left})
    return out


def _cell(model, style, reg, path=None):
    """Run every (task, phrasing) not yet in `path` (so adding a task later only runs the new questions)."""
    runs = read_json(path, []) if path is not None and path.exists() else []
    done = {(r['task'], r['phrasing']) for r in runs if not r.get('error')}
    runs = [r for r in runs if not r.get('error')]
    for task in TASKS:
        for pid, q in task['phrasings'].items():
            if (task['id'], pid) in done:
                continue
            ag = Agent(reg, model=model, style=style, max_steps=8, use_llm_cache=False)
            tr = ag.run(q)
            tr.update({'task': task['id'], 'task_name': task['name'], 'phrasing': pid, 'llm': model})
            tr['check'] = check(task, tr)
            _p('  %s/%s %s %s correct=%s tools=%s steps=%d %.1fs %s' % (
                model, style, task['id'], pid, tr['check']['correct'], tr['tools_used'], tr['n_steps'],
                tr['wall_s'], tr.get('error', '')))
            if tr.get('error'):
                continue                      # API failure (e.g. quota): retried on the next invocation
            runs.append(tr)
            if path is not None:
                order = [(t['id'], p) for t in TASKS for p in t['phrasings']]
                runs.sort(key=lambda r: order.index((r['task'], r['phrasing'])))
                save_json(path, runs)
    return runs


def hw1(args):
    reg = toolsets.get('hw1')
    _cell('local', 'zeroshot', reg, H1 / 'runs_local_zeroshot.json')
    save_json(H1 / 'system_prompts.json', {s: Agent(reg, style=s).system for s in ('zeroshot', 'fewshot', 'plan')})


def hw1_prompting(args):
    reg = toolsets.get('hw1')
    for model in args.models.split(','):
        if model == 'gemini' and not llm.gemini_available():
            _p('Gemini key not configured; skipped')
            continue
        for style in args.styles.split(','):
            _p('== %s / %s' % (model, style))
            _cell(model, style, reg, H1 / ('runs_%s_%s.json' % (model, style)))
    prompts = {s: Agent(reg, style=s).system for s in ('zeroshot', 'fewshot', 'plan')}
    save_json(H1 / 'system_prompts.json', prompts)


# ============================================================================ HW2 basic
STITCH_Q = ('data/stitch/boat 資料夾裡有 boat1.jpg 到 boat6.jpg 六張依序拍攝的照片。請先確認照片的特徵點是否足夠、'
            '相鄰的照片有沒有重疊，再把六張拼接成一張全景圖，最後告訴我全景圖的檔案路徑與尺寸。')
NEWS_URL = 'https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/newspaper%d.jpg'
FETCH_TASKS = [
    {'id': 'F1', 'name': '下載網路照片並拼接（URL）',
     'q': '請從網路下載 OpenCV 官方的 4 張 newspaper 測試照片（網址是 %s，把 N 換成 1、2、3、4），'
          '確認相鄰照片有重疊後，把它們拼接成一整張報紙，告訴我輸出檔案與尺寸。' % NEWS_URL.replace('%d', 'N')},
    {'id': 'F2', 'name': '搜尋網路照片並判斷能否拼接（Wikimedia）',
     'q': '幫我在網路上找兩張「Taipei 101」的照片，判斷這兩張照片能不能拼接成一張全景圖，並根據比對結果說明原因。'},
    {'id': 'F3', 'name': 'AI 繪圖後分析特徵點（AI 服務失敗時 Agent 自行改用網路搜尋）',
     'q': '請用 AI 繪圖生成一張「Chihkan Tower in Tainan at night, photo」的照片，分析它的特徵點數量與分布，'
          '判斷它適不適合拿來做影像比對或拼接。'},
]


def hw2(args):
    out = {}
    reg8 = toolsets.get('hw2')
    _p('== stitching with %d functions' % len(reg8.tools))
    tr = Agent(reg8, style=args.style, max_steps=12, use_llm_cache=False).run(STITCH_Q)
    tr['check'] = _check_stitch(tr)
    out['stitch'] = tr
    _p('  correct=%s tools=%s steps=%d %.1fs' % (tr['check']['correct'], tr['tools_used'], tr['n_steps'], tr['wall_s']))
    reg9 = toolsets.get('hw2f')
    out['fetch'] = []
    for t in FETCH_TASKS:
        _p('== %s %s (%d functions)' % (t['id'], t['name'], len(reg9.tools)))
        tr = Agent(reg9, style=args.style, max_steps=12, use_llm_cache=False).run(t['q'])
        tr.update({'task': t['id'], 'task_name': t['name']})
        out['fetch'].append(tr)
        _p('  tools=%s steps=%d %.1fs files=%s' % (tr['tools_used'], tr['n_steps'], tr['wall_s'], tr['files']))
    out['n_functions'] = {'stitch': reg8.names(), 'fetch': reg9.names()}
    save_json(H2 / 'basic.json', out)


def _check_stitch(tr, want=6):
    st = [r for r in _results(tr, 'stitch_images') if r.get('status') == 'OK']
    if not st:
        return {'correct': False, 'why': '沒有成功呼叫 stitch_images'}
    r = st[-1]
    final = tr.get('final') or ''
    nums = _numbers(final)
    ok_path = r['output'] in final or r['output'].split('/')[-1] in final
    ok_size = r['panorama_size'][0] in nums and r['panorama_size'][1] in nums
    used = set(tr['tools_used'])
    return {'correct': ok_path and ok_size and r['n_images'] == want, 'output': r['output'], 'size': r['panorama_size'],
            'n_images': r['n_images'], 'path_in_answer': ok_path, 'size_in_answer': ok_size,
            'checked_features': 'detect_features' in used, 'checked_overlap': 'match_images' in used}


# ============================================================================ HW2 cache
CACHE_Q = [('stitch', STITCH_Q), ('fetch', FETCH_TASKS[0]['q'])]
PARAPHRASE = [('stitch', '把 data/stitch/boat 的六張照片（boat1～boat6）檢查特徵點和重疊之後拼成全景圖，並回報輸出路徑跟尺寸。'),
              ('fetch', FETCH_TASKS[0]['q'].replace('請從網路下載', '幫我上網下載').replace('告訴我', '並回報'))]
NEAR_MISS = [('near_miss', STITCH_Q.replace('boat1.jpg 到 boat6.jpg 六張', 'boat1.jpg 到 boat3.jpg 三張')
              .replace('六張拼接', '三張拼接'))]


def _quality(name, tr):
    """stitch: 6-image panorama reported; near_miss: a 3-image panorama; fetch: an existing output file reported.
    A semantic-cache hit has no steps — it returns the stored answer of the question it matched."""
    final = tr.get('final') or ''
    files = [f for f in re.findall(r'results/outputs/[\w\-./]+\.jpg', final) if resolve(f).exists()]
    if not tr['steps']:
        matched = tr['semantic_cache_hit']['matched_question']
        same_task = ('boat3.jpg 三張' in matched) == (name == 'near_miss')
        return bool(files) and same_task
    if name in ('stitch', 'near_miss'):
        return _check_stitch(tr, want=6 if name == 'stitch' else 3)['correct']
    return bool(files)


def hw2_cache(args):
    old_llm, old_tool = llm.CACHE, registry.TOOL_CACHE
    llm.CACHE = DATA / 'cache' / 'llm_cache_exp'
    registry.TOOL_CACHE = DATA / 'cache' / 'tools_cache_exp'
    from .cache import SemanticCache
    res = {'configs': {}, 'repeats': args.repeats}
    reg = toolsets.get('hw2f')
    for cfg in ('no_cache', 'tool_llm_cache', 'semantic_cache'):
        for d in (llm.CACHE, registry.TOOL_CACHE):
            if d.exists():
                shutil.rmtree(d)
        sem = SemanticCache(threshold=0.92, path=DATA / 'cache' / 'semantic_exp.json', persist=False) \
            if cfg == 'semantic_cache' else None
        on = cfg != 'no_cache'
        runs = []
        plan = [(n, q, r) for r in range(args.repeats) for n, q in CACHE_Q]
        if cfg == 'semantic_cache':
            plan += [(n + '_paraphrase', q, 0) for n, q in PARAPHRASE] + [(n, q, 0) for n, q in NEAR_MISS]
        for name, q, rep in plan:
            _p('== %s %s #%d' % (cfg, name, rep + 1))
            ag = Agent(reg, style=args.style, max_steps=12, use_tool_cache=on, use_llm_cache=on, semantic_cache=sem)
            tr = ag.run(q)
            base = name.replace('_paraphrase', '')
            row = {'config': cfg, 'question_id': name, 'repeat': rep + 1, 'question': q,
                   'wall_s': tr['wall_s'], 'llm_calls_live': tr['llm_calls'] - tr['llm_cached'],
                   'llm_cached': tr['llm_cached'], 'llm_live_s': tr['llm_live_s'], 'tool_s': tr['tool_s'],
                   'tool_cached': tr['tool_cached'], 'tool_calls': sum(1 for s in tr['steps'] if s.get('action')),
                   'in_tokens': tr['in_tokens'], 'out_tokens': tr['out_tokens'],
                   'semantic_hit': tr.get('semantic_cache_hit'), 'final': tr['final'],
                   'quality_ok': _quality(base, tr), 'tools_used': tr['tools_used']}
            runs.append(row)
            _p('   %.1fs live_llm=%d cached_llm=%d tool_cached=%d sem=%s ok=%s' % (
                row['wall_s'], row['llm_calls_live'], row['llm_cached'], row['tool_cached'],
                bool(row['semantic_hit']), row['quality_ok']))
        if sem is not None:   # similarity of every probe to the cached questions, for the threshold discussion
            res['similarities'] = [{'question_id': n, 'question': q, 'best': sem.best(q)}
                                   for n, q in PARAPHRASE + NEAR_MISS + [('unrelated', '東京現在幾點？')]]
        res['configs'][cfg] = runs
        save_json(H2 / 'cache.json', res)
    llm.CACHE, registry.TOOL_CACHE = old_llm, old_tool


# ============================================================================ HW2 voice
VOICE_TURNS = ['台北現在的天氣怎麼樣？', '那東京呢？兩個地方現在差幾度？', '好，最後幫我把船的那組照片拼成一張全景圖。']
VOICE_CONTEXT = '\n## 本機影像資料\n- data/stitch/boat：船的照片 boat1.jpg～boat6.jpg（依序拍攝、可拼接）\n' \
                '- 使用者是用語音和你對話：回答請口語、簡短（三句以內），不要用 Markdown 或表格。\n'


def cer(ref, hyp):
    norm = lambda t: re.sub(r'[\s，。、？！,.?!]', '', t).replace('臺', '台')   # variant forms are not errors
    ref, hyp = norm(ref), norm(hyp)
    d = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
            prev, d[j] = d[j], cur
    return round(d[len(hyp)] / max(len(ref), 1), 3)


def hw2_voice(args):
    from . import tools_speech as sp
    reg = toolsets.get('all')
    history, turns = [], []
    for i, said in enumerate(VOICE_TURNS, 1):
        _p('== turn %d: %s' % (i, said))
        user_wav = sp.text_to_speech(said, output_name='voice_user_%d' % i, rate=0)    # stands in for the mic
        t0 = time.perf_counter()
        stt = sp.speech_to_text(user_wav['audio'])
        ag = Agent(reg, style=args.style, max_steps=12, use_llm_cache=False, extra=VOICE_CONTEXT, max_tokens=700)
        tr = ag.run(stt['text'], history=history)
        tts = sp.text_to_speech(tr['final'] or '', output_name='voice_agent_%d' % i)
        total = time.perf_counter() - t0
        history += [{'role': 'user', 'content': stt['text']}, {'role': 'assistant', 'content': tr['final'] or ''}]
        turns.append({'turn': i, 'intended': said, 'user_audio': user_wav['audio'], 'stt': stt, 'cer': cer(said, stt['text']),
                      'agent': {k: tr[k] for k in ('final', 'tools_used', 'n_steps', 'wall_s', 'files')},
                      'trace': tr, 'tts': tts, 'turn_seconds': round(total, 2)})
        _p('   STT: %s (CER %.3f)\n   Agent: %s\n   %.1fs' % (stt['text'], turns[-1]['cer'], tr['final'], total))
    save_json(H2 / 'voice.json', {'turns': turns, 'tools': reg.names()})


def split_utterances(audio, out_dir, min_gap=1.5, noise_db=-35):
    """Cut one recording into utterances at pauses >= min_gap seconds (ffmpeg silencedetect)."""
    import subprocess
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run([ff, '-hide_banner', '-i', str(audio), '-af', 'silencedetect=noise=%ddB:d=0.3' % noise_db,
                        '-f', 'null', '-'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    log = r.stderr.decode('utf-8', 'replace')
    dur = float(re.search(r'Duration: (\d+):(\d+):([\d.]+)', log).group(3)) + \
        60 * int(re.search(r'Duration: (\d+):(\d+)', log).group(2))
    starts = [float(x) for x in re.findall(r'silence_start: ([\d.]+)', log)]
    ends = [float(x) for x in re.findall(r'silence_end: ([\d.]+)', log)]
    silences = list(zip(starts, ends + [dur] * (len(starts) - len(ends))))
    speech, t = [], 0.0                       # speech = gaps between silences
    for s, e in silences:
        if s - t > 0.2:
            speech.append([t, s])
        t = e
    if dur - t > 0.2:
        speech.append([t, dur])
    utts = []
    for seg in speech:                        # merge pieces separated by short pauses
        if utts and seg[0] - utts[-1][1] < min_gap:
            utts[-1][1] = seg[1]
        else:
            utts.append(seg)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i, (s, e) in enumerate(utts, 1):
        s, e = max(0.0, s - 0.3), min(dur, e + 0.3)
        f = out_dir / ('mic_utt_%d.wav' % i)
        subprocess.run([ff, '-y', '-hide_banner', '-loglevel', 'error', '-i', str(audio), '-ss', '%.2f' % s,
                        '-to', '%.2f' % e, '-ac', '1', '-ar', '16000', str(f)], check=True)
        files.append({'file': f, 'start': round(s, 2), 'end': round(e, 2)})
    return files


MIC_SCRIPT = ['台北現在的天氣怎麼樣？', '那東京呢？兩個地方差幾度？', '幫我把船的那組照片拼成一張全景圖。']   # what the user planned to say


def hw2_mic(args):
    """Same 3-turn conversation, but the user speech is a real microphone recording (one file, split at pauses)."""
    from . import tools_speech as sp
    src = resolve(args.question or 'data/audio/mic/mic_recording.m4a')
    reg = toolsets.get('all')
    utts = split_utterances(src, DATA / 'audio' / 'mic')
    _p('%d utterances: %s' % (len(utts), [(u['start'], u['end']) for u in utts]))
    history, turns = [], []
    for i, u in enumerate(utts, 1):
        said = MIC_SCRIPT[i - 1] if i <= len(MIC_SCRIPT) else ''
        t0 = time.perf_counter()
        stt = sp.speech_to_text(str(u['file']))
        ag = Agent(reg, style=args.style, max_steps=12, use_llm_cache=False, extra=VOICE_CONTEXT, max_tokens=700)
        tr = ag.run(stt['text'], history=history)
        tts = sp.text_to_speech(tr['final'] or '', output_name='mic_agent_%d' % i)
        total = time.perf_counter() - t0
        history += [{'role': 'user', 'content': stt['text']}, {'role': 'assistant', 'content': tr['final'] or ''}]
        turns.append({'turn': i, 'script': said, 'segment_s': [u['start'], u['end']],
                      'user_audio': str(u['file'].relative_to(DATA.parent)).replace('\\', '/'),
                      'stt': stt, 'cer_vs_script': cer(said, stt['text']) if said else None,
                      'agent': {k: tr[k] for k in ('final', 'tools_used', 'n_steps', 'wall_s', 'files')},
                      'trace': tr, 'tts': tts, 'turn_seconds': round(total, 2)})
        _p('== turn %d  STT: %s\n   Agent: %s\n   %.1fs' % (i, stt['text'], tr['final'], total))
    save_json(H2 / 'voice_mic.json', {'source': str(src.name), 'turns': turns, 'tools': reg.names()})
