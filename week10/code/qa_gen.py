"""Part 1 (5 pts): self-made topic QA dataset.

1. Knowledge-base QA (kb_qa.jsonl): for every passage (consecutive paragraphs, ~600 chars) Gemini writes up to 3
   QA pairs, each with an *exact* evidence quote. Code verifies the quote really occurs in the article and stores
   its character span, so every QA is traceable. These questions are embedded as a second index (lecture p12).
2. Evaluation set (eval_single.jsonl / eval_dialogues.jsonl): different passages sampled with a fixed seed,
   questions written colloquially (paraphrased, not copied) + 3-turn dialogues whose follow-ups use pronouns /
   ellipsis, each turn with gold answer, evidence span and gold standalone rewrite.
"""
import random
import re

from . import llm
from .common import DATA, save_json, save_jsonl
from .wiki import load_corpus

QA_DIR = DATA / 'qa'


def passages(docs, target=600):
    out = []
    for d in docs:
        cur = None
        for p in d['paragraphs']:
            if cur is None:
                cur = {'doc_id': d['doc_id'], 'title': d['title'], 'start': p['start'], 'end': p['end']}
            else:
                cur['end'] = p['end']
            if cur['end'] - cur['start'] >= target:
                out.append(cur)
                cur = None
        if cur and cur['end'] - cur['start'] >= 120:
            out.append(cur)
    for i, p in enumerate(out):
        p['pid'] = 'P%04d' % i
        p['text'] = next(d for d in docs if d['doc_id'] == p['doc_id'])['text'][p['start']:p['end']]
    return out


def _norm(s):
    return re.sub(r'\s+', '', s)


def locate(doc_text, evidence, lo=0, hi=None):
    """Exact (whitespace-insensitive) location of an evidence quote inside doc_text[lo:hi]."""
    hi = len(doc_text) if hi is None else hi
    i = doc_text.find(evidence, lo, hi)
    if i >= 0:
        return i, i + len(evidence)
    # whitespace-insensitive fallback
    e = _norm(evidence)
    if len(e) < 6:
        return None
    seg = doc_text[lo:hi]
    idx_map = [k for k, ch in enumerate(seg) if not ch.isspace()]
    j = ''.join(seg[k] for k in idx_map).find(e)
    if j < 0:
        return None
    return lo + idx_map[j], lo + idx_map[j + len(e) - 1] + 1


QA_SCHEMA = {'type': 'OBJECT', 'properties': {'qa': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
    'question': {'type': 'STRING'}, 'answer': {'type': 'STRING'}, 'evidence': {'type': 'STRING'},
    'type': {'type': 'STRING', 'enum': ['factoid', 'explanation', 'number_date', 'list']}},
    'required': ['question', 'answer', 'evidence', 'type']}}}, 'required': ['qa']}

KB_PROMPT = ('以下是維基百科條目《{title}》的一段文字。請根據這段文字出 {n} 題繁體中文問答，供 RAG 知識庫使用：\n'
             '- 問題要「不看原文也看得懂」，必須寫出主題名稱（不要用「本文」「它」）。\n'
             '- 答案 1–2 句，只能用這段文字的資訊。\n'
             '- evidence 必須逐字複製原文中支持答案的一句話（不可改字、不超過 80 字）。\n'
             '- 題型盡量多樣：factoid／explanation／number_date／list。\n\n原文：\n{text}')

EVAL_PROMPT = ('以下是維基百科條目《{title}》的一段文字。請出 {n} 題「測試用」問題，模擬一般使用者在聊天時真的會怎麼問：\n'
               '- 口語化、換句話說，盡量不要照抄原文用詞（例如原文寫「提出」，可問「是誰想出來的」）。\n'
               '- 問題要寫出主題名稱，不看原文也看得懂；答案必須能只靠這段文字回答。\n'
               '- answer 是 1–2 句標準答案；evidence 逐字複製原文中支持答案的一句話（不可改字、不超過 80 字）。\n\n原文：\n{text}')

DIALOG_SCHEMA = {'type': 'OBJECT', 'properties': {'turns': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
    'user': {'type': 'STRING'}, 'standalone': {'type': 'STRING'}, 'answer': {'type': 'STRING'},
    'evidence': {'type': 'STRING'}}, 'required': ['user', 'standalone', 'answer', 'evidence']}}}, 'required': ['turns']}

DIALOG_PROMPT = ('以下是維基百科條目《{title}》的文字。請寫一段 3 輪的繁體中文多輪對話（只寫使用者的提問），用來測試 RAG 能否理解上下文：\n'
                 '- 第 1 輪：完整問題，寫出主題名稱。\n'
                 '- 第 2 輪：追問原文中「另一個具體細節」（年代、人物、數字、用途、原因、組成…），用代名詞（它／他／這個方法…）'
                 '代替主題名稱或直接省略主詞，所以單獨看會看不懂；不可寫出主題全名。\n'
                 '- 第 3 輪：再追問原文中第三個不同的細節，一樣要靠前文才看得懂。\n'
                 '- 追問要具體，不要寫「然後呢」「跟前面比呢」這種空泛的話；三輪的提問用詞要依原文內容自己寫，彼此不同。\n'
                 '- 每輪都要能只靠下方原文回答。standalone 是補齊上下文後的完整問題（要寫出主題名稱）；answer 是 1–2 句標準答案；'
                 'evidence 逐字複製原文中支持答案的一句話（不可改字、不超過 80 字）。\n\n原文：\n{text}')

# follow-ups the model tends to copy verbatim instead of writing a real question
GENERIC_FOLLOWUPS = ('那它是誰提出的', '跟前面那個比呢', '後來呢', '然後呢', '那之後呢', '跟前面比呢')


def _dialog_ok(turns, title):
    """3 distinct turns; follow-ups are specific (not a copied template) and need the history to be understood."""
    if len(turns) != 3:
        return False
    users = [re.sub(r'[\s？?。！!]', '', t['user']) for t in turns]
    if len(set(users)) < 3:
        return False
    key = re.sub(r'\s', '', title)
    for t, u in zip(turns[1:], users[1:]):
        if len(u) < 5 or any(g in u for g in GENERIC_FOLLOWUPS):
            return False
        if key and key in u:           # names the topic -> not a context-dependent follow-up
            return False
        if re.sub(r'[\s？?。！!]', '', t['standalone']) == u:
            return False
    return True


def _verify(items, doc, lo, hi, extra):
    good = []
    for it in items or []:
        ev = (it.get('evidence') or '').strip().strip('「」"')
        if not it.get('question', it.get('user')) or not it.get('answer') or len(ev) < 6:
            continue
        loc = locate(doc['text'], ev, lo, hi)
        if not loc:
            continue
        it = dict(it, evidence=doc['text'][loc[0]:loc[1]], ev_start=loc[0], ev_end=loc[1], doc_id=doc['doc_id'],
                  title=doc['title'], **extra)
        good.append(it)
    return good


def build(args):
    docs = load_corpus()
    dmap = {d['doc_id']: d for d in docs}
    ps = passages(docs)
    rng = random.Random(10)
    order = ps[:]
    rng.shuffle(order)
    n_eval_p = min(int(args.n_eval * 1.15) + 2, len(order) // 4)
    eval_ps = order[:n_eval_p]
    kb_ps = order[:max(args.kb_passages, n_eval_p)]  # free-tier budget: eval passages + a random sample
    print('passages: %d (eval sampled from %d of them)' % (len(ps), n_eval_p), flush=True)
    snap = llm.usage_snapshot()

    def kb_job(p):
        r = llm.generate(KB_PROMPT.format(title=p['title'], n=3, text=p['text']), schema=QA_SCHEMA)
        return _verify((r['json'] or {}).get('qa'), dmap[p['doc_id']], p['start'], p['end'], {'pid': p['pid']})

    kb = [q for lst in llm.pmap(kb_job, kb_ps, workers=args.workers, desc='KB QA') for q in lst]
    seen, kb_u = set(), []
    for q in kb:
        if _norm(q['question']) not in seen:
            seen.add(_norm(q['question']))
            kb_u.append(q)
    for i, q in enumerate(kb_u):
        q['qid'] = 'KB%05d' % i

    def ev_job(p):
        r = llm.generate(EVAL_PROMPT.format(title=p['title'], n=1, text=p['text']), schema=QA_SCHEMA, temperature=0.7)
        return _verify((r['json'] or {}).get('qa'), dmap[p['doc_id']], p['start'], p['end'], {'pid': p['pid']})[:1]

    single = [q for lst in llm.pmap(ev_job, eval_ps[:args.n_eval], workers=args.workers, desc='eval QA') for q in lst]
    for i, q in enumerate(single):
        q['qid'] = 'E%03d' % i

    # dialogues: two adjacent passages of the same article give the follow-ups something to ask about
    by_doc = {}
    for p in ps:
        by_doc.setdefault(p['doc_id'], []).append(p)
    cands = []
    for did, lst in by_doc.items():
        for a, b in zip(lst, lst[1:]):
            cands.append((a, b))
    rng.shuffle(cands)

    def dlg_job(pair):
        a, b = pair
        d = dmap[a['doc_id']]
        r = llm.generate(DIALOG_PROMPT.format(title=d['title'], text=d['text'][a['start']:b['end']]),
                         schema=DIALOG_SCHEMA, temperature=0.7)
        turns = _verify((r['json'] or {}).get('turns'), d, a['start'], b['end'], {})
        return turns if _dialog_ok(turns, d['title']) else None

    dialogs, seen_u = [], set()
    for t in llm.pmap(dlg_job, cands[:int(args.n_dialog * 2)], workers=args.workers, desc='dialogues'):
        if not t:
            continue
        us = {re.sub(r'\s', '', x['user']) for x in t[1:]}
        if us & seen_u:                 # the same follow-up wording in two dialogues = template copying
            continue
        seen_u |= us
        if len(dialogs) < args.n_dialog:
            dialogs.append({'did': 'D%03d' % len(dialogs), 'doc_id': t[0]['doc_id'], 'title': t[0]['title'], 'turns': t})

    QA_DIR.mkdir(parents=True, exist_ok=True)
    save_jsonl(QA_DIR / 'kb_qa.jsonl', kb_u)
    save_jsonl(QA_DIR / 'eval_single.jsonl', single)
    save_jsonl(QA_DIR / 'eval_dialogues.jsonl', dialogs)
    stats = {'articles': len(docs), 'chars': sum(len(d['text']) for d in docs), 'passages': len(ps),
             'kb_qa': len(kb_u), 'kb_qa_rejected_unverifiable_or_dup': len(kb_ps) * 3 - len(kb_u),
             'eval_single': len(single), 'eval_dialogues': len(dialogs),
             'eval_turns': sum(len(d['turns']) for d in dialogs),
             'types': {t: sum(q['type'] == t for q in kb_u) for t in ('factoid', 'explanation', 'number_date', 'list')},
             'usage': llm.usage_since(snap)}
    save_json(QA_DIR / 'dataset_stats.json', stats)
    print(stats)
    return stats
