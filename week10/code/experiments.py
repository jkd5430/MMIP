"""Experiments for Part 1 (advanced) and Part 3.

tune_retrieval : grid over chunk size x overlap x top-k (pure retrieval, gold standalone queries) with bootstrap
                 stability, then retrieval-mode comparison (chunk / qa / hybrid / +rerank), then end-to-end
                 confirmation of the top configs with an LLM judge.
prompting      : 8 pipelines (query transformation x prompt style x rerank) on single questions + multi-turn
                 dialogues, judged on correctness, faithfulness, retrieval hit, citation hit, latency, cost.
part3          : full RAGAS evaluation of the final system + meta-evaluation (does the judge catch injected
                 hallucinations?).
"""
import random
import time

import numpy as np

from . import embed, llm, rag
from .common import DATA, RESULTS, read_jsonl, save_json
from .ragas_eval import covers, evaluate_one, mean_ci
from .wiki import load_corpus

OUT = RESULTS / 'part1'
OUT3 = RESULTS / 'part3'


def load_eval(n_single=None, n_dialog=None):
    single = read_jsonl(DATA / 'qa' / 'eval_single.jsonl')
    dialogs = read_jsonl(DATA / 'qa' / 'eval_dialogues.jsonl')
    if n_single:
        single = single[:n_single]
    if n_dialog:
        dialogs = dialogs[:n_dialog]
    return single, dialogs


def flat_items(single, dialogs):
    """Every evaluation turn as (item, history-of-gold-turns)."""
    items = [dict(q, kind='single', turn=1) for q in single]
    for d in dialogs:
        for t, turn in enumerate(d['turns']):
            items.append(dict(turn, question=turn['user'], kind='dialog', turn=t + 1, did=d['did']))
    return items


# --------------------------------------------------------------------------------- retrieval grid
SIZES = [128, 256, 384, 512, 768, 1024]
OVERLAP_FRAC = [0.0, 0.125, 0.25, 0.5]
TOPK = [1, 2, 3, 5, 8, 10]


def tune_retrieval(args):
    docs = load_corpus()
    single, dialogs = load_eval()
    items = flat_items(single, dialogs)
    # retrieval grid isolates the retriever: dialogue turns use their gold standalone question
    queries = [it.get('standalone') or it['question'] for it in items]
    qv = embed.get('embed').encode(queries, max_len=256)
    kinds = np.array([it['kind'] for it in items])
    rng = np.random.default_rng(0)
    boots = rng.integers(0, len(items), (500, len(items)))
    rows = []
    for size in SIZES:
        for frac in OVERLAP_FRAC:
            ov = int(size * frac)
            idx = rag.Index(docs, size, ov)
            sims = qv @ idx.vecs.T
            order = np.argsort(-sims, axis=1)[:, :max(TOPK)]
            first = np.full(len(items), np.inf)
            for i, it in enumerate(items):
                for r, cid in enumerate(order[i]):
                    if covers(idx.chunks[cid], it):
                        first[i] = r + 1
                        break
            avg_len = float(np.mean([len(c['text']) for c in idx.chunks]))
            for k in TOPK:
                hit = (first <= k).astype(float)
                mrr = np.where(first <= k, 1.0 / first, 0.0)
                bh = hit[boots].mean(1)
                rows.append({'size': size, 'overlap': ov, 'overlap_frac': frac, 'top_k': k, 'chunks': len(idx.chunks),
                             'hit': hit.mean(), 'mrr': mrr.mean(), 'hit_single': hit[kinds == 'single'].mean(),
                             'hit_dialog': hit[kinds == 'dialog'].mean(), 'hit_boot_std': bh.std(),
                             'hit_p05': np.percentile(bh, 5), 'ctx_chars': avg_len * k})
            print('  size=%4d overlap=%4d chunks=%5d hit@5=%.3f' % (size, ov, len(idx.chunks),
                                                                     [r for r in rows if r['top_k'] == 5][-1]['hit']),
                  flush=True)
    # neighbourhood robustness: average hit of the config and its grid neighbours (same k)
    key = {(r['size'], r['overlap_frac'], r['top_k']): r for r in rows}
    for r in rows:
        si, oi = SIZES.index(r['size']), OVERLAP_FRAC.index(r['overlap_frac'])
        neigh = [key[(SIZES[a], OVERLAP_FRAC[b], r['top_k'])]['hit'] for a in range(max(0, si - 1), min(len(SIZES), si + 2))
                 for b in range(max(0, oi - 1), min(len(OVERLAP_FRAC), oi + 2))]
        r['neighbour_hit'] = float(np.mean(neigh))
        r['neighbour_min'] = float(np.min(neigh))
        # stability score: bootstrap 5th percentile, penalised if neighbours collapse
        r['stability'] = float(min(r['hit_p05'], r['neighbour_min'] + 0.02))
    budget = args.ctx_budget
    cand = [r for r in rows if r['ctx_chars'] <= budget]
    best = max(cand, key=lambda r: (round(r['stability'], 3), r['mrr'], -r['ctx_chars']))
    save_json(OUT / 'retrieval_grid.json', {'n_queries': len(items), 'ctx_budget_chars': budget, 'rows': rows,
                                            'best': best})
    print('best (stability, budget %d chars):' % budget, {k: best[k] for k in ('size', 'overlap', 'top_k', 'hit', 'mrr', 'stability')})

    # ---- retrieval modes at the chosen setting (+ rerank) using the same gold standalone queries
    R = rag.RAG(docs, best['size'], best['overlap'], best['top_k'], mode='chunk')
    modes = {}
    for mode, rr in (('chunk', False), ('qa', False), ('hybrid', False), ('chunk', True), ('hybrid', True)):
        name = mode + ('+rerank' if rr else '')
        t0 = time.time()
        hits, firsts = [], []
        for it, q in zip(items, queries):
            refs = R.retrieve([q], k=best['top_k'], mode=mode, rerank=rr)
            h = [covers(c, it) for c in refs]
            hits.append(any(h))
            firsts.append(1.0 / (h.index(True) + 1) if any(h) else 0.0)
        modes[name] = {'hit': float(np.mean(hits)), 'mrr': float(np.mean(firsts)),
                       'hit_dialog': float(np.mean([h for h, it in zip(hits, items) if it['kind'] == 'dialog'])),
                       'ms_per_query': (time.time() - t0) / len(items) * 1000}
        print('  mode %-15s hit=%.3f mrr=%.3f' % (name, modes[name]['hit'], modes[name]['mrr']), flush=True)
    # near-duplicate check between eval questions and KB questions (honesty for the qa/hybrid modes)
    qa = rag.QAIndex()
    dup = (qv @ qa.vecs.T).max(1) if len(qa.items) else np.zeros(len(items))
    save_json(OUT / 'retrieval_modes.json', {'setting': {k: best[k] for k in ('size', 'overlap', 'top_k')},
                                             'modes': modes, 'eval_vs_kb_max_cos': {
                                                 'mean': float(dup.mean()), 'p90': float(np.percentile(dup, 90)),
                                                 'share_above_0.9': float((dup > 0.9).mean())}})
    best_mode = max(modes, key=lambda m: (round(modes[m]['hit'], 3), modes[m]['mrr']))
    cfg = {'size': best['size'], 'overlap': best['overlap'], 'top_k': best['top_k'],
           'mode': best_mode.split('+')[0], 'rerank': best_mode.endswith('rerank')}
    save_json(OUT / 'retrieval_choice.json', cfg)
    return cfg


def confirm_e2e(args):
    """LLM-judged answer correctness for the 4 most stable configs (validates the retrieval-only choice)."""
    from .common import read_json
    grid = read_json(OUT / 'retrieval_grid.json')
    rows = [r for r in grid['rows'] if r['ctx_chars'] <= grid['ctx_budget_chars']]
    rows.sort(key=lambda r: (-round(r['stability'], 3), -r['mrr']))
    picks, seen = [], set()  # top-3 distinct (size, overlap) settings
    for r in rows:
        if (r['size'], r['overlap']) not in seen:
            picks.append(r)
            seen.add((r['size'], r['overlap']))
        if len(picks) == 3:
            break
    docs = load_corpus()
    single, dialogs = load_eval(args.n_single, args.n_dialog)
    items = flat_items(single, dialogs)
    out = []
    for r in picks:
        R = rag.RAG(docs, r['size'], r['overlap'], r['top_k'], mode='chunk', pipeline='P3_rewrite_grounded')
        res = run_items(R, items, 'P3_rewrite_grounded', metrics=('answer_correctness',), workers=args.workers)
        acc = mean_ci([x['answer_correctness'] for x in res])
        out.append({'size': r['size'], 'overlap': r['overlap'], 'top_k': r['top_k'], 'retrieval_hit': r['hit'],
                    'e2e_hit': float(np.mean([x['hit'] for x in res])), 'answer_correctness': acc[0],
                    'ci95': acc[1:], 'ctx_chars': r['ctx_chars']})
        print('  e2e size=%d ov=%d k=%d correctness=%.3f' % (r['size'], r['overlap'], r['top_k'], acc[0]), flush=True)
    save_json(OUT / 'e2e_confirm.json', out)
    return out


# ------------------------------------------------------------------------------------ running RAG
def run_items(R, items, pipeline, metrics, workers=6, k=None, mode=None):
    """Answer every evaluation turn (dialogue turns see the *gold* previous turns as history) and evaluate."""
    def job(it):
        hist = []
        if it['kind'] == 'dialog':
            d = DIALOGS[it['did']]
            for prev in d['turns'][:it['turn'] - 1]:
                hist += [{'role': 'user', 'content': prev['user']}, {'role': 'assistant', 'content': prev['answer']}]
        out = R.answer(hist, it['question'], pipeline=pipeline, k=k, mode=mode)
        ev = evaluate_one(dict(it, question=it.get('standalone') or it['question']), out, metrics)
        ev.update({'qid': it.get('qid') or '%s-%d' % (it['did'], it['turn']), 'kind': it['kind'], 'turn': it['turn'],
                   'question': it['question'], 'gold': it['answer'], 'answer': out['answer'],
                   'standalone': out['standalone'], 'latency_s': out['latency_s'], 'usage': out['usage'],
                   'refs': [{k2: r[k2] for k2 in ('n', 'title', 'section', 'cited')} for r in out['references']]})
        return ev

    # the reranker / embedder are not thread-safe for the first load; warm them up once
    embed.get('embed')
    if PIPE_RERANK.get(pipeline):
        embed.get('rerank')
    return llm.pmap(job, items, workers=workers, desc=pipeline)


DIALOGS = {}
PIPE_RERANK = {k: v[2] for k, v in rag.PIPELINES.items()}


def _register(dialogs):
    DIALOGS.clear()
    DIALOGS.update({d['did']: d for d in dialogs})


def summarize(res, metrics):
    s = {'n': len(res)}
    for m in ('hit', 'citation_hit') + tuple(x for x in metrics if x != 'faithfulness_fast') +             (('faithfulness',) if 'faithfulness_fast' in metrics else ()):
        vals = [float(x[m]) if isinstance(x.get(m), bool) else x.get(m) for x in res]
        mu, lo, hi = mean_ci(vals)
        s[m] = mu
        s[m + '_ci'] = [lo, hi]
    for kind in ('single', 'dialog'):
        sub = [x for x in res if x['kind'] == kind]
        if sub and 'answer_correctness' in metrics:
            s['correctness_' + kind] = mean_ci([x['answer_correctness'] for x in sub])[0]
    s['latency_s'] = float(np.mean([x['latency_s'] for x in res]))
    s['in_tokens'] = float(np.mean([x['usage']['in_tokens'] for x in res]))
    s['out_tokens'] = float(np.mean([x['usage']['out_tokens'] for x in res]))
    s['llm_calls_per_turn'] = float(np.mean([x['usage']['calls'] + x['usage']['cached'] for x in res]))
    from .common import api_cost_twd
    c = api_cost_twd(s['in_tokens'] * 1000, s['out_tokens'] * 1000)
    s['cost_twd_per_1k_turns'] = c
    return s


def prompting(args):
    from .common import read_json
    choice = read_json(OUT / 'retrieval_choice.json')
    docs = load_corpus()
    single, dialogs = load_eval(args.n_single, args.n_dialog)
    _register(dialogs)
    items = flat_items(single, dialogs)
    R = rag.RAG(docs, choice['size'], choice['overlap'], choice['top_k'], mode=choice['mode'])
    metrics = ('answer_correctness', 'faithfulness_fast')
    table, detail = {}, {}
    for p in args.pipelines.split(','):
        res = run_items(R, items, p, metrics, workers=args.workers)
        table[p] = summarize(res, metrics)
        detail[p] = res
        print('  %-28s correct=%.3f (single %.3f / dialog %.3f) faith=%.3f hit=%.3f' % (
            p, table[p]['answer_correctness'], table[p].get('correctness_single') or 0,
            table[p].get('correctness_dialog') or 0, table[p]['faithfulness'] or 0, table[p]['hit']), flush=True)
    best = max(table, key=lambda p: (round(table[p]['answer_correctness'], 3), table[p]['faithfulness'] or 0,
                                     -table[p]['latency_s']))
    save_json(OUT / 'prompting.json', {'setting': choice, 'n_turns': len(items), 'table': table, 'best': best})
    save_json(OUT / 'prompting_detail.json', detail)
    cfg = dict(choice, pipeline=best)
    if choice.get('rerank') and not rag.PIPELINES[best][2]:
        cfg['note'] = 'retrieval tuning preferred rerank; prompting winner decides the final pipeline'
    save_json(OUT / 'best_config.json', cfg)
    print('best pipeline:', best)
    return table


# ------------------------------------------------------------------------------------------ part 3
def part3(args):
    from .common import read_json
    cfg = read_json(OUT / 'best_config.json')
    docs = load_corpus()
    single, dialogs = load_eval(args.n_single, args.n_dialog)
    _register(load_eval()[1])
    items = flat_items(single, dialogs)
    R = rag.RAG(docs, cfg['size'], cfg['overlap'], cfg['top_k'], mode=cfg['mode'], pipeline=cfg['pipeline'])
    from .ragas_eval import METRICS_ALL
    snap = llm.usage_snapshot()
    res = run_items(R, items, cfg['pipeline'], METRICS_ALL, workers=args.workers)
    summ = summarize(res, METRICS_ALL)
    by_turn = {}
    for t in (1, 2, 3):
        sub = [x for x in res if x['kind'] == 'dialog' and x['turn'] == t]
        if sub:
            by_turn['turn%d' % t] = summarize(sub, METRICS_ALL)
    # baseline for contrast: the naive pipeline under the same RAGAS metrics (first 25 single + 5 dialogues)
    s_b, d_b = load_eval(20, 4)
    base = run_items(R, flat_items(s_b, d_b), 'P1_raw_basic', METRICS_ALL, workers=args.workers)
    summ_base = summarize(base, METRICS_ALL)
    meta = meta_eval(res, R, args)
    save_json(OUT3 / 'ragas_summary.json', {'config': cfg, 'final': summ, 'baseline_P1': summ_base,
                                            'dialog_by_turn': by_turn, 'meta_eval': meta,
                                            'judge_model': llm.model_name('judge'),
                                            'usage': llm.usage_since(snap)})
    save_json(OUT3 / 'ragas_detail.json', {'final': res, 'baseline_P1': base})
    print('RAGAS final:', {k: round(v, 3) for k, v in summ.items() if isinstance(v, float)})
    return summ


def meta_eval(res, R, args, n=25):
    """Judge validity check: plant one false fact in a correct answer and see whether the judge notices.

    The LLM names one sentence and a wrong version of it; we splice it into the full answer ourselves
    (asking for the whole rewritten answer let the model silently drop the other sentences).
    Detected = the faithfulness judge finds more unsupported statements, or the correctness judge scores lower.
    """
    rng = random.Random(3)
    good = [x for x in res if x.get('answer_correctness') == 1 and x.get('faithfulness') is not None]
    rng.shuffle(good)
    good = good[:n]
    schema = {'type': 'OBJECT', 'properties': {'original_sentence': {'type': 'STRING'}, 'wrong_sentence': {'type': 'STRING'}},
              'required': ['original_sentence', 'wrong_sentence']}

    def job(x):
        r = llm.generate('從下列回答中挑出一個含關鍵事實（年份、人名、數字、機構或因果）的句子，逐字抄在 original_sentence；'
                         '再把其中的事實改錯（例如換年份、換人名），其餘字詞與 [編號] 引用不變，放在 wrong_sentence。\n回答：%s'
                         % x['answer'], schema=schema, temperature=0.3)
        j = r['json'] or {}
        o, w = (j.get('original_sentence') or '').strip(), (j.get('wrong_sentence') or '').strip()
        if not o or not w or o == w or o not in x['answer']:
            return ''
        return x['answer'].replace(o, w, 1)

    bads = llm.pmap(job, good, workers=args.workers)
    from .ragas_eval import answer_correctness, faithfulness

    def unsupported(detail):
        return sum(1 for d in detail if not d.get('supported'))

    def fjob(i):
        x, bad = good[i], bads[i]
        if not bad:
            return None
        refs = R.retrieve([x['standalone']], rerank=rag.PIPELINES[R.pipeline][2], rerank_query=x['standalone'])
        refs = [dict(c, n=j + 1) for j, c in enumerate(refs)]
        fg, dg = faithfulness(x['standalone'], x['answer'], refs)
        fb, db = faithfulness(x['standalone'], bad, refs)
        cb = answer_correctness(x['question'], x['gold'], bad)[0] if x.get('gold') else None
        if fg is None or fb is None:
            return None
        return {'f_good': fg, 'f_bad': fb, 'u_good': unsupported(dg), 'u_bad': unsupported(db),
                'c_good': x['answer_correctness'], 'c_bad': cb, 'original': x['answer'], 'corrupted': bad}

    out = [p for p in llm.pmap(fjob, list(range(len(good))), workers=args.workers) if p]
    if not out:
        return {}
    by_f = [p['u_bad'] > p['u_good'] or p['f_bad'] < p['f_good'] for p in out]
    by_c = [p['c_bad'] is not None and p['c_bad'] < p['c_good'] for p in out]
    return {'n': len(out), 'n_corruption_failed': len(good) - len(out),
            'faith_original': float(np.mean([p['f_good'] for p in out])),
            'faith_corrupted': float(np.mean([p['f_bad'] for p in out])),
            'detected_by_faithfulness': float(np.mean(by_f)),
            'detected_by_correctness': float(np.mean(by_c)),
            'detected_by_either': float(np.mean([a or b for a, b in zip(by_f, by_c)])),
            'detected_share': float(np.mean(by_f)),
            'examples': [{'original': p['original'], 'corrupted': p['corrupted']} for p in out[:3]]}
