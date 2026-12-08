"""ReAct agent (Yao et al., 2022) written from scratch — no LangChain — so every step is visible.

Loop (lecture p.13):  state -> LLM -> (Thought, Action, Action Input) -> tool -> Observation -> ... -> Final Answer

Prompting styles (HW1 advanced compares them on two LLMs):
  zeroshot  tool list + output format only
  fewshot   + one worked ReAct example on an unrelated question
  plan      + "Plan-and-Solve": write a numbered plan first, then execute and revise it step by step
Options:
  decision=True   (HW3) every step must state which branch it takes: Skill / Function / Code / Answer
  skills=[...]    (HW3) Level-1 metadata (name + description) of each Agent Skill goes into the system prompt
  use_tool_cache / use_llm_cache / semantic_cache   (HW2 advanced cache experiment)
"""
import json
import re
import time

from . import llm
from .registry import observation_text

STOP = ['\nObservation:', 'Observation:', '\nObservation：']

BASE = """你是一個依照 ReAct（Reasoning + Acting）框架運作的 AI Agent。即時資料、事實與數字都必須透過工具取得，不可以憑記憶猜測。

## 可用工具（共 {n} 個）
{tools}
{skills}
## 回覆格式
每一輪只做「一個」動作，格式如下（關鍵字保持英文）：
Thought: 目前知道什麼、還缺什麼、為什麼下一步選這個動作
{decision_line}Action: 工具名稱（必須是上面列出的名稱之一）
Action Input: 一個 JSON 物件，例如 {{"參數名": "值"}}

寫完 Action Input 就停止輸出，系統會回傳：
Observation: 工具的執行結果

資訊足夠時，用以下格式結束：
Thought: 我已經有足夠的資訊
{decision_final}Final Answer: 給使用者的完整回答（繁體中文，引用工具結果中的數字或檔案路徑）

## 規則
1. 絕對不要自己寫出 Observation，也不要捏造工具結果。
2. 任何數字計算（加減乘除、溫差、扣除金額）都要用 calculator，不要心算。
3. 工具回傳 ERROR 時，閱讀錯誤訊息、修正參數後再試，不要重複完全相同的呼叫。
4. 檔案路徑一律使用工具回傳的相對路徑（例如 data/... 或 results/...）。
{extra}"""

FEWSHOT = """
## 範例（只示範格式；範例的問題和你的任務無關，不要沿用範例中的城市或數字）
使用者問題：巴黎現在是星期幾？100 歐元可以換多少美元？
Thought: 需要巴黎的日期與歐元兌美元的匯率。先查巴黎時間。
Action: get_current_time
Action Input: {"location": "巴黎"}
Observation: {"location": "巴黎", "timezone": "Europe/Paris", "datetime": "2026-01-05 09:12:30", "weekday": "星期一", "utc_offset": "UTC+1"}
Thought: 巴黎今天是星期一。接著用匯率工具換算 100 歐元。
Action: convert_currency
Action Input: {"amount": 100, "from_currency": "EUR", "to_currency": "USD"}
Observation: {"amount": 100.0, "from": "EUR", "to": "USD", "rate": 1.083, "converted": 108.3}
Thought: 我已經有足夠的資訊
Final Answer: 巴黎現在是 2026-01-05 星期一 09:12；以匯率 1.083 計算，100 歐元約可換 108.3 美元。
"""

PLAN = """
## 解題策略：先規劃再執行（Plan-and-Solve）
第一輪回覆的最前面先寫：
Plan:
1. 第一步要做什麼、用哪個工具
2. ...
接著在同一則回覆寫第一步的 Thought / Action / Action Input。之後每次收到 Observation，都在 Thought 開頭註明「計畫第 N 步」，並判斷計畫是否需要調整。
"""

DECISION = """
## 每一步的決策
你的動作空間有三類，每一步都要從中選一類：
(A) Skill：2 個 Agent Skill。load_skill、read_skill_file、run_skill_script 這三個工具都算 Skill
(B) Function：直接呼叫 11 個函數之一（編號 [1]-[11]）
(C) Code：技能與函數都沒有合適功能時，用 write_and_run_code 自己寫 Python 程式執行
選擇原則：
- 任務有好幾個子任務時，一次只處理一個子任務，並分別判斷它該用哪一類。
- 子任務能用 Skill 或 Function 完成就不要自己寫程式；技能的腳本一律用 run_skill_script 執行，不要在自己寫的程式裡呼叫。
- 讀完相關技能（SKILL.md 與參考文件）後確定沒有合適的腳本或函數，才選 Code。
- 選 Code 之前，如果 SKILL.md 提到與這個子任務有關的參考文件（references/...），先用 read_skill_file 讀它，依照裡面的原理或公式寫程式。
每一輪在 Thought 之後加一行 Decision，開頭只寫一個類別英文單字（Skill、Function、Code、Answer 四選一，不要寫工具名稱），
再接一句話說明為什麼選這一類、為什麼不選另外兩類。例如：
Decision: Skill — 這個子任務有技能腳本可以做，不需要自己寫程式，也沒有對應的函數
"""


def system_prompt(registry, style='zeroshot', skills=None, decision=False, extra=''):
    sk = ''
    if skills:
        sk = '\n## 可用技能（Agent Skills；這裡只有名稱與描述，需要時用 load_skill 載入完整說明）\n' + '\n'.join(
            '- %s: %s' % (s['name'], s['description']) for s in skills) + '\n'
    ex = extra
    if style == 'fewshot':
        ex += FEWSHOT
    elif style == 'plan':
        ex += PLAN
    if decision:
        ex += DECISION
    return BASE.format(n=len(registry.tools), tools=registry.describe(), skills=sk,
                       decision_line='Decision: ...\n' if decision else '',
                       decision_final='Decision: Answer — ...\n' if decision else '', extra=ex)


# ----------------------------------------------------------------------------------------- parsing
def _json_obj(s):
    s = s.strip()
    s = re.sub(r'^```(?:json)?', '', s).strip()
    i = s.find('{')
    if i < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[i:])
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    try:  # python-literal style {'a': 1}
        import ast
        j = s.rfind('}')
        obj = ast.literal_eval(s[i:j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _unescape(s):
    return s.replace('\\n', '\n').replace('\\t', '\t').replace('\\"', '"').replace("\\'", "'").replace('\\\\', '\\')


def _code_input(raw, fenced):
    """write_and_run_code input: a fenced ```python block (real newlines) or JSON {"code": "..."} — the JSON is often
    invalid (unescaped quotes) or cut off by max_tokens, so the "code" string is also recovered by hand."""
    obj = _json_obj(raw)
    if obj and obj.get('code'):
        obj['code'] = re.sub(r'^```(?:python|py)?\s*|```\s*$', '', str(obj['code']).strip())
        return obj
    out = {}
    m = re.search(r'"purpose"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if m:
        out['purpose'] = _unescape(m.group(1))
    if fenced:
        out['code'] = fenced.group(1)
        return out
    m = re.search(r'"code"\s*:\s*"(.*)', raw, re.S)
    if m:
        body = re.sub(r'"\s*\}?\s*$', '', m.group(1).rstrip())
        out['code'] = re.sub(r'^```(?:python|py)?\s*|```\s*$', '', _unescape(body).strip())
    return out


def parse(text, registry):
    out = {'thought': '', 'plan': '', 'decision': '', 'action': None, 'action_input': None, 'final': None}
    m = re.search(r'Plan\s*[:：]\s*(.*?)(?=\n\s*Thought\s*[:：]|\Z)', text, re.S)
    if m:
        out['plan'] = m.group(1).strip()
    m = re.search(r'Thought\s*[:：]\s*(.*?)(?=\n\s*(Decision|Action|Final Answer)\s*[:：]|\Z)', text, re.S)
    if m:
        out['thought'] = m.group(1).strip()
    m = re.search(r'Decision\s*[:：]\s*(.*?)(?=\n|\Z)', text)
    if m:
        out['decision'] = m.group(1).strip()
    act = re.search(r'Action\s*[:：]\s*`?([A-Za-z_][\w\-]*)', text)
    if act and act.group(1) in registry.tools:
        out['action'] = act.group(1)
        m = re.search(r'Action Input\s*[:：]\s*(.*)', text, re.S)
        raw = m.group(1) if m else ''
        code = re.search(r'```(?:python|py)\s*\n(.*?)(?:```|\Z)', raw, re.S) or \
            re.search(r'```(?:python|py)\s*\n(.*?)```', text, re.S)      # block written before Action:
        tool = registry.tools[out['action']]
        if 'code' in tool.params:
            out['action_input'] = _code_input(raw, code)
        else:
            obj = _json_obj(raw)
            if obj is None and len(tool.params) >= 1 and raw.strip():
                obj = {list(tool.params)[0]: raw.strip().strip('"').split('\n')[0]}
            out['action_input'] = obj or {}
        return out
    m = re.search(r'Final Answer\s*[:：]\s*(.*)', text, re.S)
    if m:
        out['final'] = m.group(1).strip()
    elif act:
        out['bad_action'] = act.group(1)
    return out


def category(registry, action):
    if action is None:
        return 'Answer'
    return {'function': 'Function', 'skill': 'Skill', 'code': 'Code'}.get(registry.tools[action].category, 'Function')


# ------------------------------------------------------------------------------------------- agent
class Agent:
    def __init__(self, registry, model='local', style='zeroshot', skills=None, decision=False, max_steps=10,
                 use_tool_cache=False, use_llm_cache=True, semantic_cache=None, extra='', max_tokens=900,
                 on_step=None):
        self.registry, self.model, self.style = registry, model, style
        self.skills, self.decision, self.max_steps = skills, decision, max_steps
        self.use_tool_cache, self.use_llm_cache, self.semantic_cache = use_tool_cache, use_llm_cache, semantic_cache
        self.system = system_prompt(registry, style, skills, decision, extra)
        self.max_tokens, self.on_step = max_tokens, on_step

    def run(self, question, history=None):
        t0 = time.perf_counter()
        trace = {'question': question, 'model': llm.model_id(self.model), 'style': self.style,
                 'tools': self.registry.names(), 'steps': [], 'final': None}
        if self.semantic_cache is not None:
            hit = self.semantic_cache.lookup(question)
            if hit:
                trace.update({'final': hit['final'], 'semantic_cache_hit': hit, 'wall_s': time.perf_counter() - t0})
                return self._totals(trace, t0)
        if self.skills:
            from . import skills as sk
            sk.reset_session()          # Level 2 (load_skill) must happen again in every run before Level 3
        messages = [{'role': 'system', 'content': self.system}]
        for h in history or []:
            messages.append({'role': h['role'], 'content': h['content']})
        messages.append({'role': 'user', 'content': question})
        for i in range(self.max_steps + 1):
            force = i == self.max_steps
            if force:
                messages.append({'role': 'user', 'content': '已達步數上限。請不要再呼叫工具，根據目前的 Observation 直接寫出 Final Answer。'})
            try:
                r = llm.chat(_compact(messages), self.model, stop=STOP, cache=self.use_llm_cache,
                             max_tokens=self.max_tokens)
            except Exception as e:
                trace['error'] = str(e)
                break
            text = r['text'].split('Observation:')[0].rstrip()
            looped = _degenerate(text)
            if looped:      # 8B models sometimes repeat one sentence until max_tokens: cut it, keep the context clean
                text = looped
            p = parse(text, self.registry)
            step = {'i': i + 1, 'raw': text, 'thought': p['thought'], 'plan': p['plan'], 'decision': p['decision'],
                    'action': p['action'], 'action_input': p['action_input'],
                    'category': category(self.registry, p['action']) if p['action'] or p['final'] else None,
                    'llm_latency_s': r.get('latency_s', 0), 'llm_cached': r['cached'],
                    'in_tokens': r.get('in_tokens', 0), 'out_tokens': r.get('out_tokens', 0)}
            trace['steps'].append(step)
            truncated = r.get('out_tokens', 0) >= self.max_tokens - 2
            if p['action'] and not force and truncated and self.registry.tools[p['action']].category == 'code':
                # never run half a program: tell the model why instead
                obs = 'ERROR: 你的回覆超過輸出長度上限，程式碼被截斷，沒有執行。請把程式寫短一點（刪掉多餘註解），或拆成兩段執行。'
                step.update({'ok': False, 'truncated': True})
                if self.skills:
                    obs += _reference_hint(trace['steps'])
                step['observation'] = obs
                messages += [{'role': 'assistant', 'content': text[:1500] + ' …(截斷)'},
                             {'role': 'user', 'content': 'Observation: ' + obs}]
            elif p['action'] and not force and self.skills and self.registry.tools[p['action']].category == 'code' \
                    and not any(s.get('action') == 'load_skill' and s.get('ok') or s.get('code_nudged')
                                for s in trace['steps'][:-1]):
                # Code is the last resort: once per run, before any skill was opened, list the skills and ask again
                obs = ('（系統檢查，程式沒有執行）選 Code 之前要先確認技能與函數都做不到。可用技能：%s。'
                       '如果其中有技能符合這個子任務，請改用 load_skill；確定都不符合，再寫一次 Code（下次會直接執行）。'
                       % '；'.join('%s：%s' % (s['name'], s['description'][:80]) for s in self.skills))
                step.update({'observation': obs, 'ok': False, 'code_nudged': True})
                messages += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': 'Observation: ' + obs}]
            elif p['action'] and not force and self.registry.tools[p['action']].category == 'code' and \
                    not str((p['action_input'] or {}).get('code') or '').strip():
                # the model wrote only {"purpose": ...}: say exactly what is missing instead of a bare TypeError
                obs = ('ERROR: 沒有收到程式碼，所以沒有執行。請在同一則回覆裡附上程式碼，順序：Decision → 完整的 '
                       '```python 程式碼區塊``` → Action: write_and_run_code → Action Input: {"purpose": "..."}。')
                step.update({'observation': obs, 'ok': False, 'missing_code': True})
                messages += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': 'Observation: ' + obs}]
            elif p['action'] and not force and self.skills and \
                    self.registry.tools[p['action']].category == 'code' and _unread_cited(trace['steps'][:-1], text):
                # the model claims to follow a reference it never opened: make it read the file first
                miss = _unread_cited(trace['steps'][:-1], text)
                obs = ('ERROR: 你在這一步引用了 %s，但還沒讀過它，程式沒有執行。請先用 read_skill_file 讀取該文件，'
                       '再依照裡面的方法寫程式。' % '、'.join('%s 的 %s' % m for m in miss))
                step.update({'observation': obs, 'ok': False, 'unread_reference': True})
                messages += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': 'Observation: ' + obs}]
            elif p['action'] and not force and _repeat_of_failure(trace['steps'][:-1], p):
                obs = ('ERROR: 這個呼叫和第 %d 步完全相同，而那一步已經失敗了，所以沒有再執行。請換一個做法'
                       '（修改參數或程式、查文件，或讀技能的參考文件）。' % _repeat_of_failure(trace['steps'][:-1], p))
                step.update({'observation': obs, 'ok': False, 'repeated_failure': True})
                messages += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': 'Observation: ' + obs}]
            elif p['action'] and not force:
                res = self.registry.call(p['action'], dict(p['action_input'] or {}), use_cache=self.use_tool_cache)
                cat = self.registry.tools[p['action']].category
                obs = observation_text(res, {'skill': 2600, 'code': 1400}.get(cat, 900))
                if cat == 'code' and not res['ok'] and self.skills:
                    step['ok'] = False                     # count this step in the failure streak
                    obs += _reference_hint(trace['steps'])
                step.update({'observation': obs, 'ok': res['ok'], 'tool_latency_s': res['latency_s'],
                             'tool_cached': res.get('cached', False), 'result': res.get('result')})
                messages += [{'role': 'assistant', 'content': text},
                             {'role': 'user', 'content': 'Observation: ' + obs}]
            elif p['final'] is not None:
                trace['final'] = p['final']
                break
            else:
                hint = ('「%s」不是可用的工具名稱。' % p['bad_action']) if p.get('bad_action') else '找不到 Action 或 Final Answer。'
                if looped:
                    hint = '你的回覆一直重複同一句話（已截斷）。請換一個做法，直接寫出下一個 Action，或用 Final Answer 說明目前結果。'
                obs = 'ERROR: 格式錯誤，%s請依照「Thought / Action / Action Input」或「Final Answer」格式回覆。' % hint
                step.update({'observation': obs, 'ok': False, 'format_error': True, 'repetition': bool(looped)})
                messages += [{'role': 'assistant', 'content': text or '(空白)'},
                             {'role': 'user', 'content': 'Observation: ' + obs}]
            if self.on_step:
                self.on_step(step)
        if trace['final'] is None and trace['steps']:
            trace['final'] = trace['steps'][-1]['raw']
            trace['forced'] = True
        out = self._totals(trace, t0)
        if self.semantic_cache is not None and out.get('final') and not out.get('error'):
            self.semantic_cache.add(question, out)
        return out

    def _totals(self, trace, t0):
        st = trace['steps']
        trace['wall_s'] = round(time.perf_counter() - t0, 3)
        trace['n_steps'] = len(st)
        trace['llm_calls'] = len(st)
        trace['llm_cached'] = sum(1 for s in st if s['llm_cached'])
        trace['llm_live_s'] = round(sum(s['llm_latency_s'] for s in st if not s['llm_cached']), 3)
        trace['tool_s'] = round(sum(s.get('tool_latency_s', 0) for s in st), 3)
        trace['tool_cached'] = sum(1 for s in st if s.get('tool_cached'))
        trace['in_tokens'] = sum(s['in_tokens'] for s in st if not s['llm_cached'])
        trace['out_tokens'] = sum(s['out_tokens'] for s in st if not s['llm_cached'])
        trace['tools_used'] = [s['action'] for s in st if s.get('action') and s.get('ok')]
        trace['format_errors'] = sum(1 for s in st if s.get('format_error'))
        trace['tool_errors'] = sum(1 for s in st if s.get('action') and s.get('ok') is False)
        trace['files'] = _collect_files(st)
        return trace


def _compact(messages, limit_chars=20000, keep_last=6):
    """Keep long runs inside the local model's 16k context: older code blocks and observations are shortened,
    the system prompt, the question and the last `keep_last` messages stay verbatim."""
    total = sum(len(m['content']) for m in messages)
    if total <= limit_chars:
        return messages
    out = []
    n = len(messages)
    for i, m in enumerate(messages):
        c = m['content']
        if m['role'] == 'system' or i <= 1 or i >= n - keep_last:
            out.append(m)
            continue
        if m['role'] == 'assistant':
            c = re.sub(r'```(?:python|py)?\n.*?(```|\Z)', '```python\n# …(較早的程式碼已省略)\n```', c, flags=re.S)
            c = re.sub(r'("code"\s*:\s*")(.{200}).*', r'\1\2…(省略)"}', c, flags=re.S)
        elif len(c) > 400:
            c = c[:400] + ' …(較早的內容已省略)'
        out.append({'role': m['role'], 'content': c})
    return out


def _reference_hint(steps):
    """After two failed programs in a row, remind the agent of reference files of the skills it loaded but has not
    read (generic: lists whatever the loaded skills ship, nothing task-specific)."""
    streak = 0
    for s in reversed(steps):
        if s.get('category') == 'Code' and s.get('ok') is False:
            streak += 1
        else:
            break
    if streak < 2:
        return ''
    read = {(s['action_input'] or {}).get('file') for s in steps if s.get('action') == 'read_skill_file' and s.get('ok')}
    refs = []
    for s in steps:
        if s.get('action') == 'load_skill' and s.get('ok') and isinstance(s.get('result'), dict):
            refs += ['%s 的 %s' % (s['result']['skill'], f) for f in s['result'].get('files', [])
                     if f.startswith('references/') and f not in read]
    if not refs:
        return '\n（系統提示：程式已連續失敗 %d 次，請換一種實作方式。）' % streak
    return '\n（系統提示：程式已連續失敗 %d 次。已載入的技能還有沒讀過的參考文件：%s。可以先用 read_skill_file 讀取相關的文件，再依照裡面的方法重寫程式。）' % (
        streak, '、'.join(refs))


def _unread_cited(steps, text):
    """[(skill, 'references/x.md')] that this step's text cites but the run has not read with read_skill_file.
    Only files shipped by skills loaded in this run count (generic grounding check, nothing task-specific)."""
    read = {((s['action_input'] or {}).get('skill'), (s['action_input'] or {}).get('file'))
            for s in steps if s.get('action') == 'read_skill_file' and s.get('ok')}
    out = []
    for s in steps:
        if s.get('action') == 'load_skill' and s.get('ok') and isinstance(s.get('result'), dict):
            for f in s['result'].get('files', []):
                key = (s['result']['skill'], f)
                if f.startswith('references/') and f.split('/')[-1] in text and key not in read and key not in out:
                    out.append(key)
    return out


def _repeat_of_failure(prev, p):
    """Step number of an earlier failed step with the same action and input, else 0."""
    key = json.dumps([p['action'], p['action_input']], ensure_ascii=False, sort_keys=True)
    for s in prev:
        if s.get('action') and s.get('ok') is False and not s.get('missing_code') and not s.get('unread_reference') and \
                not s.get('code_nudged') and \
                json.dumps([s['action'], s['action_input']], ensure_ascii=False, sort_keys=True) == key:
            return s['i']
    return 0


def _degenerate(text, min_len=15, times=3):
    """If some sentence of >= min_len chars repeats >= times, return the text cut after its first occurrence."""
    sents = [s for s in re.split(r'(?<=[。．.!?！？])\s*', text) if len(s) >= min_len]
    seen = {}
    for s in sents:
        seen[s] = seen.get(s, 0) + 1
        if seen[s] >= times:
            i = text.find(s)
            return text[:i + len(s)] + ' …(重複內容已截斷)'
    return None


def _collect_files(steps):
    from .registry import _files_in
    files = []
    for s in steps:
        for f in _files_in(s.get('result')):
            if f not in files:
                files.append(f)
    return files
