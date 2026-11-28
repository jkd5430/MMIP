"""Part 3: RAGAS-style evaluation (Es et al., EACL 2024 demo), re-implemented with Gemini as the judge.

Reference-free (the three metrics of the RAGAS paper):
  faithfulness       statements of the answer that the retrieved context supports / all statements
                     (step 1: LLM splits answer into atomic statements; step 2: LLM verifies each one)
  answer_relevancy   mean cosine(BGE-M3) between the user question and N questions the LLM reverse-generates
                     from the answer; 0 if the answer is non-committal
  context_relevance  sentences of the context the LLM extracts as needed to answer / all context sentences
With ground truth (added in later RAGAS versions):
  context_precision  average precision of the ranked chunks judged useful for the gold answer
  context_recall     gold-answer sentences attributable to the retrieved context
  answer_correctness LLM judge vs gold answer: 1 / 0.5 / 0
Non-LLM:
  hit@k              a retrieved chunk covers >= 50% of the gold evidence span
  citation_hit       a chunk the answer actually cites covers the gold evidence
"""
import re

import numpy as np

from . import embed, llm

J = 'judge'


def _sentences(text):
    return [s.strip() for s in re.split(r'(?<=[。！？!?；;])|\n', text) if len(s.strip()) >= 4]


def _ctx(refs):
    return '\n\n'.join('[%d] %s' % (r['n'], r['text']) for r in refs)


ST_SCHEMA = {'type': 'OBJECT', 'properties': {'statements': {'type': 'ARRAY', 'items': {'type': 'STRING'}}},
             'required': ['statements']}
VERDICT_SCHEMA = {'type': 'OBJECT', 'properties': {'verdicts': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
    'statement': {'type': 'STRING'}, 'supported': {'type': 'BOOLEAN'}}, 'required': ['statement', 'supported']}}},
    'required': ['verdicts']}


def faithfulness(question, answer, refs):
    a = re.sub(r'\[\d+\]', '', answer)
    r1 = llm.generate('把下列回答拆解成彼此獨立、各自可以驗證的事實陳述（每句只含一個事實，補齊代名詞）。'
                      '「參考資料沒有提到」這類拒答句不算事實，不要列出。\n問題：%s\n回答：%s' % (question, a),
                      schema=ST_SCHEMA, role=J)
    sts = [s for s in ((r1['json'] or {}).get('statements') or []) if s.strip()]
    if not sts:
        return None, []
    r2 = llm.generate('判斷每個陳述是否能「直接由」下方內容推論得到（不能用常識補充）。逐一回答 supported=true/false。\n\n內容：\n%s\n\n陳述：\n%s'
                      % (_ctx(refs) or '（無）', '\n'.join('%d. %s' % (i + 1, s) for i, s in enumerate(sts))),
                      schema=VERDICT_SCHEMA, role=J)
    v = (r2['json'] or {}).get('verdicts') or []
    if not v:
        return None, []
    sup = [bool(x.get('supported')) for x in v[:len(sts)]]
    return sum(sup) / len(sup), [{'statement': s, 'supported': b} for s, b in zip(sts, sup)]


FF_SCHEMA = {'type': 'OBJECT', 'properties': {'verdicts': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
    'statement': {'type': 'STRING'}, 'supported': {'type': 'BOOLEAN'}}, 'required': ['statement', 'supported']}}},
    'required': ['verdicts']}


def faithfulness_fast(question, answer, refs):
    """One-call variant (split + verify together) used for the large prompting comparison."""
    a = re.sub(r'\[\d+\]', '', answer)
    r = llm.generate('先把「回答」拆成獨立的事實陳述（拒答句不算），再逐一判斷能否「直接由」內容推論得到（不能用常識補充）。\n'
                     '問題：%s\n回答：%s\n\n內容：\n%s' % (question, a, _ctx(refs) or '（無）'), schema=FF_SCHEMA, role=J)
    v = (r['json'] or {}).get('verdicts') or []
    if not v:
        return None, []
    return sum(bool(x.get('supported')) for x in v) / len(v), v


AR_SCHEMA = {'type': 'OBJECT', 'properties': {'questions': {'type': 'ARRAY', 'items': {'type': 'STRING'}},
                                              'noncommittal': {'type': 'BOOLEAN'}},
             'required': ['questions', 'noncommittal']}


def answer_relevancy(question, answer, n=3):
    r = llm.generate('根據下列回答，寫出 %d 個「這個回答最可能在回答的問題」（繁體中文）。若回答含糊、拒答或說不知道，noncommittal=true。\n回答：%s'
                     % (n, re.sub(r'\[\d+\]', '', answer)), schema=AR_SCHEMA, role=J)
    j = r['json'] or {}
    qs = [q for q in j.get('questions') or [] if q.strip()]
    if not qs:
        return None
    e = embed.get('embed').encode([question] + qs, max_len=128)
    s = float(np.mean(e[1:] @ e[0]))
    return 0.0 if j.get('noncommittal') else s


CR_SCHEMA = {'type': 'OBJECT', 'properties': {'sentences': {'type': 'ARRAY', 'items': {'type': 'STRING'}}},
             'required': ['sentences']}


def context_relevance(question, refs):
    if not refs:
        return None
    total = sum(len(_sentences(r['text'])) for r in refs)
    r = llm.generate('從下方內容中，逐字摘出「回答問題所必需」的句子；沒有相關句子就回傳空陣列。不要改寫。\n問題：%s\n\n內容：\n%s'
                     % (question, _ctx(refs)), schema=CR_SCHEMA, role=J)
    got = [s for s in ((r['json'] or {}).get('sentences') or []) if s.strip()]
    return min(1.0, len(got) / max(total, 1))


CP_SCHEMA = {'type': 'OBJECT', 'properties': {'useful': {'type': 'ARRAY', 'items': {'type': 'BOOLEAN'}}},
             'required': ['useful']}


def context_precision(question, gold, refs):
    if not refs:
        return None
    r = llm.generate('對下方每一段內容（依編號順序），判斷它是否有助於得出標準答案，回傳與段數相同長度的布林陣列。\n問題：%s\n標準答案：%s\n\n內容：\n%s'
                     % (question, gold, _ctx(refs)), schema=CP_SCHEMA, role=J)
    u = [bool(x) for x in ((r['json'] or {}).get('useful') or [])][:len(refs)]
    if not u or not any(u):
        return 0.0
    hits, ap = 0, 0.0
    for i, x in enumerate(u):
        if x:
            hits += 1
            ap += hits / (i + 1)
    return ap / hits


REC_SCHEMA = {'type': 'OBJECT', 'properties': {'attributable': {'type': 'ARRAY', 'items': {'type': 'BOOLEAN'}}},
              'required': ['attributable']}


def context_recall(gold, refs):
    sents = _sentences(gold) or [gold]
    r = llm.generate('標準答案的每一句，是否能在下方內容中找到依據？回傳與句數相同長度的布林陣列。\n\n內容：\n%s\n\n標準答案句子：\n%s'
                     % (_ctx(refs) or '（無）', '\n'.join('%d. %s' % (i + 1, s) for i, s in enumerate(sents))),
                     schema=REC_SCHEMA, role=J)
    a = [bool(x) for x in ((r['json'] or {}).get('attributable') or [])][:len(sents)]
    return sum(a) / len(a) if a else None


AC_SCHEMA = {'type': 'OBJECT', 'properties': {'score': {'type': 'NUMBER', 'enum': [0, 0.5, 1]},
                                              'reason': {'type': 'STRING'}}, 'required': ['score', 'reason']}


def answer_correctness(question, gold, answer):
    r = llm.generate('你是嚴格的閱卷老師。比較「學生回答」與「標準答案」：核心事實完全正確=1；部分正確或缺少關鍵資訊=0.5；錯誤、答非所問或說不知道=0。'
                     '多出的正確補充不扣分，但與標準答案矛盾要扣分。\n問題：%s\n標準答案：%s\n學生回答：%s'
                     % (question, gold, re.sub(r'\[\d+\]', '', answer)), schema=AC_SCHEMA, role=J)
    j = r['json'] or {}
    try:
        return float(j.get('score')), j.get('reason', '')
    except (TypeError, ValueError):
        return None, ''


def covers(ref, gold):
    """Does a retrieved chunk cover >= 50% of the gold evidence span?"""
    if ref['doc_id'] != gold['doc_id']:
        return False
    ov = min(ref['end'], gold['ev_end']) - max(ref['start'], gold['ev_start'])
    return ov >= 0.5 * (gold['ev_end'] - gold['ev_start'])


METRICS_ALL = ('faithfulness', 'answer_relevancy', 'context_relevance', 'context_precision', 'context_recall',
               'answer_correctness')


def evaluate_one(item, out, metrics=METRICS_ALL):
    """item: gold dict(question, answer, doc_id, ev_start, ev_end); out: RAG.answer() result."""
    refs, q, ans = out['references'], out.get('standalone') or item['question'], out['answer']
    res = {'hit': any(covers(r, item) for r in refs),
           'citation_hit': any(r['cited'] and covers(r, item) for r in refs),
           'n_refs': len(refs), 'ctx_chars': sum(len(r['text']) for r in refs)}
    if 'faithfulness' in metrics:
        res['faithfulness'], res['faith_detail'] = faithfulness(q, ans, refs)
    elif 'faithfulness_fast' in metrics:
        res['faithfulness'], res['faith_detail'] = faithfulness_fast(q, ans, refs)
    if 'answer_relevancy' in metrics:
        res['answer_relevancy'] = answer_relevancy(item['question'], ans)
    if 'context_relevance' in metrics:
        res['context_relevance'] = context_relevance(q, refs)
    if 'context_precision' in metrics:
        res['context_precision'] = context_precision(q, item['answer'], refs)
    if 'context_recall' in metrics:
        res['context_recall'] = context_recall(item['answer'], refs)
    if 'answer_correctness' in metrics:
        res['answer_correctness'], res['correctness_reason'] = answer_correctness(item['question'], item['answer'], ans)
    return res


def mean_ci(vals, n_boot=1000, seed=0):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return None, None, None
    rng = np.random.default_rng(seed)
    b = rng.choice(v, (n_boot, len(v))).mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
