"""Build results/report.md (+ figures) purely from the JSON files the experiments wrote — no hand-typed numbers.
Also holds the scripted multi-turn demos (rag_demo / video_demo) used as evidence for the basic items."""
import json

import numpy as np

from . import llm
from .common import DATA, RESULTS, read_json, save_json

FIG = RESULTS / 'figures'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    try:
        font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
        plt.rcParams['font.family'] = 'Microsoft JhengHei'
    except Exception:
        pass
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def f3(x, pct=False):
    if x is None:
        return '–'
    return ('%.1f%%' % (100 * x)) if pct else ('%.3f' % x)


def ci(s, k, pct=False):
    c = s.get(k + '_ci') or [None, None]
    if c[0] is None:
        return f3(s.get(k), pct)
    return '%s [%s, %s]' % (f3(s.get(k), pct), f3(c[0], pct), f3(c[1], pct))


# ------------------------------------------------------------------------------------- demos
RAG_DEMO = [
    ['卷積神經網路是什麼？', '它最早是誰提出的？', '那它在影像辨識上有哪些代表性的模型？', '其中 AlexNet 有什麼突破？'],
    ['Transformer 模型是哪一年提出的？', '它的核心機制是什麼？', '後來有哪些語言模型是以它為基礎？'],
    ['磁振造影的原理是什麼？', '跟電腦斷層掃描比起來有什麼優缺點？', '謝謝你！'],
]


def rag_demo(args):
    from .rag import default_rag
    R, cfg = default_rag()
    out = []
    for conv in RAG_DEMO:
        hist, turns = [], []
        for q in conv:
            r = R.answer(hist, q)
            turns.append({'user': q, 'standalone': r['standalone'], 'queries': r['queries'], 'answer': r['answer'],
                          'references': [{k: x[k] for k in ('n', 'title', 'section', 'url', 'cited')} for x in r['references']],
                          'latency_s': r['latency_s']})
            hist += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': r['answer']}]
        out.append(turns)
    save_json(RESULTS / 'part1' / 'demo_dialogue.json', {'config': cfg, 'dialogues': out})
    print('saved', RESULTS / 'part1' / 'demo_dialogue.json')


def video_demo(args):
    from .video_rag import VideoRAG
    V = VideoRAG()
    convs = json.loads(args.video_demo) if getattr(args, 'video_demo', None) else None
    if not convs:  # default: one conversation per video built from its own summary
        convs = []
        for v in V.videos:
            convs.append(['「%s」這支影片在講什麼？' % v['title'], '裡面第一個步驟是什麼？', '那接下來呢？'])
    out = []
    for conv in convs:
        hist, turns = [], []
        for q in conv:
            r = V.answer(hist, q)
            turns.append({'user': q, 'standalone': r['standalone'], 'visual_query': r['visual_query'],
                          'answer': r['answer'], 'videos': r['videos'],
                          'segments': [{k: x[k] for k in ('title', 'start', 'end')} for x in r['references']],
                          'frames': [{k: f[k] for k in ('title', 't')} for f in r['frames']], 'latency_s': r['latency_s']})
            hist += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': r['answer']}]
        out.append(turns)
    save_json(RESULTS / 'part2' / 'demo_dialogue.json', {'videos': [v['name'] for v in V.videos], 'dialogues': out})
    print('saved', RESULTS / 'part2' / 'demo_dialogue.json')


# ------------------------------------------------------------------------------------ figures
def fig_grid(grid):
    plt = _plt()
    rows = grid['rows']
    best = grid['best']
    sizes = sorted({r['size'] for r in rows})
    fracs = sorted({r['overlap_frac'] for r in rows})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    M = np.array([[next(r['hit'] for r in rows if r['size'] == s and r['overlap_frac'] == f and r['top_k'] == best['top_k'])
                   for f in fracs] for s in sizes])
    im = ax[0].imshow(M, cmap='Blues', vmin=M.min() - 0.05, vmax=1)
    ax[0].set_xticks(range(len(fracs)), ['%d%%' % (f * 100) for f in fracs])
    ax[0].set_yticks(range(len(sizes)), sizes)
    ax[0].set_xlabel('Overlap（佔 chunk 比例）')
    ax[0].set_ylabel('Chunk size（字）')
    for i in range(len(sizes)):
        for j in range(len(fracs)):
            ax[0].text(j, i, '%.2f' % M[i, j], ha='center', va='center', fontsize=9,
                       color='white' if M[i, j] > (M.min() + 1) / 2 else 'black')
    ax[0].set_title('Hit@%d（證據被檢索到的比例）' % best['top_k'])
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ks = sorted({r['top_k'] for r in rows})
    for s in sizes:
        f = best['overlap_frac'] if s == best['size'] else 0.25
        ys = [next(r['hit'] for r in rows if r['size'] == s and r['overlap_frac'] == f and r['top_k'] == k) for k in ks]
        ax[1].plot(ks, ys, marker='o', label='size %d' % s, lw=2.5 if s == best['size'] else 1.2)
    ax[1].set_xlabel('Top-K')
    ax[1].set_ylabel('Hit@K')
    ax[1].set_title('Top-K 與命中率（overlap 25%%，最佳 size 用其 overlap）')
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / 'part1_grid.png', dpi=130)
    plt.close(fig)


def fig_bars(table, metrics, labels, path, title):
    plt = _plt()
    names = list(table)
    x = np.arange(len(names))
    w = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.3), 4.2))
    for i, (m, lab) in enumerate(zip(metrics, labels)):
        ax.bar(x + i * w - 0.4 + w / 2, [table[n].get(m) or 0 for n in names], w, label=lab)
    ax.set_xticks(x, [n.replace('_', '\n', 1) for n in names], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=len(metrics))
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------- report
def build(args):
    L = ['# MMIP 第十週作業：RAG／VideoRAG／RAG 評估／GraphRAG — 實驗結果', '',
         '> 本檔由 `python main.py report` 依 `results/` 內的實驗輸出自動產生，數字未經手動修改。', '']
    env = RESULTS / 'environment.json'
    if env.exists():
        e = read_json(env)
        L += ['環境：%s｜GPU %s｜LLM：`%s`（後端 %s）' % (e.get('platform', ''), e.get('gpu', '-'), e.get('gemini_model') or '',
                                                 e.get('llm_backend', '')), '']
    # ---------------------------------------------------------------- part 1
    L += ['## 作業一：多輪對話 RAG', '']
    st = DATA / 'qa' / 'dataset_stats.json'
    if st.exists():
        s = read_json(st)
        L += ['### (5) 自製主題 QA Dataset 與 Embedding 數量', '',
              '| 項目 | 數量 |', '|---|---|',
              '| 維基條目（zh-tw，AI／電腦視覺／醫學影像） | %d 篇，%s 字 |' % (s['articles'], format(s['chars'], ',')),
              '| 段落（passage，約 600 字） | %d |' % s['passages'],
              '| 知識庫 QA（每題附逐字證據與字元位置，程式驗證） | %d |' % s['kb_qa'],
              '| 測試題：單輪 | %d |' % s['eval_single'],
              '| 測試題：多輪對話 | %d 段，共 %d 輪 |' % (s['eval_dialogues'], s['eval_turns']), '']
    ch = RESULTS / 'part1' / 'retrieval_choice.json'
    grid_p = RESULTS / 'part1' / 'retrieval_grid.json'
    if grid_p.exists():
        g = read_json(grid_p)
        b = g['best']
        n_chunk_total = sum(r['chunks'] for r in g['rows'] if r['top_k'] == g['rows'][0]['top_k'])
        kb = read_json(st)['kb_qa'] if st.exists() else 0
        L += ['Embedding 數量：最終設定 %d 個 chunk 向量＋%d 個 QA 問題向量＝**%d**；網格實驗 24 組設定累計 %s 個 chunk 向量。'
              % (b['chunks'], kb, b['chunks'] + kb, format(n_chunk_total, ',')), '']
        fig_grid(g)
        L += ['### (5) 最穩定的 Chunk Size／Overlap／Top-K', '',
              '%d 題（單輪＋多輪各輪，用標準獨立問題）× 6 種 chunk size × 4 種 overlap × 6 種 Top-K。命中＝檢索到的 chunk 涵蓋 ≥50%% 的證據句。'
              '「穩定度」＝bootstrap 500 次 Hit@K 的第 5 百分位數，並以相鄰設定的最低命中率設上限（避免只在單點表現好的設定）；限制每輪檢索文字 ≤ %d 字。'
              % (g['n_queries'], g['ctx_budget_chars']), '',
              '![grid](figures/part1_grid.png)', '',
              '| 排名 | Chunk | Overlap | Top-K | Hit@K | MRR | 單輪 | 多輪 | 穩定度 | 檢索字數 |', '|---|---|---|---|---|---|---|---|---|---|']
        rows = sorted([r for r in g['rows'] if r['ctx_chars'] <= g['ctx_budget_chars']],
                      key=lambda r: (-round(r['stability'], 3), -r['mrr']))[:8]
        for i, r in enumerate(rows):
            L.append('| %d | %d | %d | %d | %s | %s | %s | %s | %s | %d |' % (
                i + 1, r['size'], r['overlap'], r['top_k'], f3(r['hit'], 1), f3(r['mrr']), f3(r['hit_single'], 1),
                f3(r['hit_dialog'], 1), f3(r['stability'], 1), r['ctx_chars']))
        L.append('')
    md = RESULTS / 'part1' / 'retrieval_modes.json'
    if md.exists():
        m = read_json(md)
        L += ['檢索方式比較（chunk %(size)d／overlap %(overlap)d／top-%(top_k)d）：' % m['setting'], '',
              '| 方式 | Hit@K | MRR | 多輪 Hit | 每題毫秒 |', '|---|---|---|---|---|']
        for k, v in m['modes'].items():
            L.append('| %s | %s | %s | %s | %.0f |' % (k, f3(v['hit'], 1), f3(v['mrr']), f3(v['hit_dialog'], 1), v['ms_per_query']))
        d = m['eval_vs_kb_max_cos']
        L += ['', '說明：qa／hybrid 會比對知識庫 QA 的問題向量。測試題與最像的知識庫問題平均 cosine %.3f，>0.9 的比例 %s，'
              '代表測試題大多是換句話說而非重複題。' % (d['mean'], f3(d['share_above_0.9'], 1)), '']
    e2e = RESULTS / 'part1' / 'e2e_confirm.json'
    if e2e.exists():
        L += ['端到端確認（P3 改寫＋grounded prompt，LLM 評審答案正確率）：', '',
              '| Chunk | Overlap | Top-K | 檢索 Hit | 答案正確率 [95% CI] |', '|---|---|---|---|---|']
        for r in read_json(e2e):
            L.append('| %d | %d | %d | %s | %s [%s, %s] |' % (r['size'], r['overlap'], r['top_k'], f3(r['retrieval_hit'], 1),
                                                          f3(r['answer_correctness'], 1), f3(r['ci95'][0], 1), f3(r['ci95'][1], 1)))
        L.append('')
    pp = RESULTS / 'part1' / 'prompting.json'
    if pp.exists():
        p = read_json(pp)
        t = p['table']
        fig_bars(t, ['answer_correctness', 'faithfulness', 'hit', 'citation_hit'], ['答案正確率', 'Faithfulness', '檢索命中', '引用命中'],
                 FIG / 'part1_prompting.png', 'Prompting Technique 比較（%d 輪）' % p['n_turns'])
        L += ['### (5) 最合適的 Prompting Technique', '',
              '同一檢索設定下比較 %d 種組合（查詢轉換 × 生成 prompt × re-ranker），%d 輪（單輪＋多輪）。' % (len(t), p['n_turns']), '',
              '![prompting](figures/part1_prompting.png)', '',
              '| Pipeline | 答案正確率 [95% CI] | 單輪 | 多輪 | Faithfulness | 檢索命中 | 引用命中 | 延遲 (s) | LLM 呼叫/輪 |',
              '|---|---|---|---|---|---|---|---|---|']
        for k, v in t.items():
            L.append('| %s%s | %s | %s | %s | %s | %s | %s | %.1f | %.1f |' % (
                '**%s**' % k if k == p['best'] else k, '', ci(v, 'answer_correctness', 1), f3(v.get('correctness_single'), 1),
                f3(v.get('correctness_dialog'), 1), f3(v.get('faithfulness')), f3(v['hit'], 1), f3(v['citation_hit'], 1),
                v['latency_s'], v['llm_calls_per_turn']))
        L += ['', '最佳：**%s**。' % p['best'], '']
    demo = RESULTS / 'part1' / 'demo_dialogue.json'
    if demo.exists():
        d = read_json(demo)
        L += ['### (10) 多輪對話展示（最終設定：%s）' % json.dumps(d['config'], ensure_ascii=False), '']
        for conv in d['dialogues']:
            for t in conv:
                L.append('- **使用者**：%s　→ 改寫：`%s`' % (t['user'], t['standalone']))
                L.append('  - **助理**：%s' % t['answer'].replace('\n', ' '))
                refs = '；'.join('[%d]%s《%s》%s' % (r['n'], '✓' if r['cited'] else '', r['title'], r['section']) for r in t['references'])
                L.append('  - Reference：%s' % (refs or '（不需檢索）'))
            L.append('')
    # ---------------------------------------------------------------- part 2
    vc = DATA / 'video_index' / 'corpus.json'
    L += ['## 作業二：多輪對話 VideoRAG', '']
    if vc.exists():
        c = read_json(vc)
        L += ['| 影片 | 類型 | 長度 (s) | 語音 |', '|---|---|---|---|']
        for v in c['videos']:
            L.append('| %s | %s | %.0f | %s |' % (v['name'], '有說話' if v['kind'] == 'talking' else '無說話操作', v['duration'],
                                                '有（Whisper）' if v['has_speech'] else '無（畫面描述＋OCR 補文字）'))
        if 'videos_demo' in c.get('root', ''):
            L += ['', '> ⚠️ 目前索引的是程式合成的測試影片，只用來驗證流程；正式繳交前請換成自己錄的影片後重跑。']
        L.append('')
    vd = RESULTS / 'part2' / 'demo_dialogue.json'
    if vd.exists():
        for conv in read_json(vd)['dialogues']:
            for t in conv:
                L.append('- **使用者**：%s　→ `%s`（CLIP：%s）' % (t['user'], t['standalone'], t['visual_query']))
                L.append('  - **助理**：%s' % t['answer'].replace('\n', ' '))
                L.append('  - 片段：%s｜影格：%s' % ('、'.join('%s %d–%ds' % (s['title'], s['start'], s['end']) for s in t['segments']),
                                                 '、'.join('%ds' % f['t'] for f in t['frames'])))
            L.append('')
    # ---------------------------------------------------------------- part 3
    rs = RESULTS / 'part3' / 'ragas_summary.json'
    L += ['## 作業三：評估 RAG 系統', '']
    if rs.exists():
        r = read_json(rs)
        mets = ['faithfulness', 'answer_relevancy', 'context_relevance', 'context_precision', 'context_recall', 'answer_correctness',
                'hit', 'citation_hit']
        names = {'faithfulness': 'Faithfulness', 'answer_relevancy': 'Answer relevancy', 'context_relevance': 'Context relevance',
                 'context_precision': 'Context precision', 'context_recall': 'Context recall',
                 'answer_correctness': 'Answer correctness', 'hit': '檢索 Hit@K（非 LLM）', 'citation_hit': '引用命中（非 LLM）'}
        L += ['### (10) RAGAS 評估作業一的系統', '',
              '自行實作 RAGAS 論文的三個無參考指標（faithfulness、answer relevancy、context relevance）與三個需標準答案的指標，評審模型 `%s`。'
              % r['judge_model'], '',
              '| 指標 | 最終系統（%s，%d 輪）[95%% CI] | 基準 P1（%d 輪） |' % (r['config']['pipeline'], r['final']['n'], r['baseline_P1']['n']),
              '|---|---|---|']
        for m in mets:
            L.append('| %s | %s | %s |' % (names[m], ci(r['final'], m), f3(r['baseline_P1'].get(m))))
        if r.get('dialog_by_turn'):
            L += ['', '多輪對話逐輪：', '', '| 輪次 | 答案正確率 | Faithfulness | Context recall |', '|---|---|---|---|']
            for k, v in r['dialog_by_turn'].items():
                L.append('| %s | %s | %s | %s |' % (k, f3(v.get('answer_correctness')), f3(v.get('faithfulness')), f3(v.get('context_recall'))))
        me = r.get('meta_eval') or {}
        if me:
            L += ['', '評審有效性檢查（meta-evaluation）：把 %d 個正確答案中的一個關鍵事實改錯，faithfulness 由 %.3f 降到 %.3f，'
                  '%s 的竄改被偵測到（分數下降）。' % (me['n'], me['faith_original'], me['faith_corrupted'], f3(me['detected_share'], 1))]
            if 'detected_by_either' in me:
                L.append('偵測率：faithfulness 評審（不支持的陳述變多）%s、correctness 評審（對照標準答案）%s、任一者 %s。'
                         % (f3(me['detected_by_faithfulness'], 1), f3(me['detected_by_correctness'], 1), f3(me['detected_by_either'], 1)))
        L.append('')
    ve = RESULTS / 'part3_video' / 'video_eval.json'
    if ve.exists():
        v = read_json(ve)
        t = v['table']
        L += ['### (10) 延伸評估到 VideoRAG', '', 'benchmark：`%s`（%d 題，%d 支影片）。' % (v['benchmark'], v['n'], v['videos']), '',
              '| 變體 | 影片 R@1 | 片段命中 | 時間 IoU | 影格 precision | 影格 recall | 答案正確率 | 多模態 faithfulness | Answer relevancy |',
              '|---|---|---|---|---|---|---|---|---|']
        for k, s in t.items():
            L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                k, f3(s['video_r1'], 1), f3(s['segment_hit'], 1), f3(s['temporal_iou']), f3(s['frame_precision'], 1),
                f3(s['frame_recall'], 1), f3(s['answer_correctness'], 1), f3(s['mm_faithfulness']), f3(s['answer_relevancy'])))
        if 'draft' in v['benchmark']:
            L += ['', '> ⚠️ 使用的是自動草擬、尚未人工確認的 benchmark。']
        vd = RESULTS / 'part3_video' / 'video_eval_detail.json'
        if vd.exists() and not v['benchmark'].startswith('benchmark_draft'):
            det = read_json(vd)
            bench = {q['id']: q for q in read_json(DATA / 'video_qa' / v['benchmark'])}
            names = sorted({q['video'] for q in bench.values()})
            L += ['', '各影片答案正確率（有說話＝語音＋畫面；無說話＝只有畫面）：', '',
                  '| 變體 | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
            for k, rows in det.items():
                cells = []
                for nm in names:
                    sub = [r['answer_correctness'] or 0 for r in rows if bench.get(r['id'], {}).get('video') == nm]
                    cells.append('%s（%d 題）' % (f3(sum(sub) / len(sub), 1), len(sub)) if sub else '–')
                L.append('| %s | %s |' % (k, ' | '.join(cells)))
        L.append('')
    # ---------------------------------------------------------------- part 4
    gs = RESULTS / 'part4' / 'graph_stats.json'
    L += ['## 作業四：GraphRAG（論文：VideoRAG, Jeong et al., Findings of ACL 2025）', '']
    if gs.exists():
        s = read_json(gs)
        L += ['### (5) 論文 Graph 化', '',
              '%d 個文字段落 → %d 個實體、%d 條關係（%d 條邊）、%d 個 Louvain 社群；gleaning 補抽 %d 項。' % (
                  s['text_units'], s['entities'], s['relations'], s['edges'], s['communities'], s['gleaned_items']), '',
              '實體類型：' + '、'.join('%s %d' % (k, v) for k, v in s['entity_types'].items() if v), '',
              '連結最多的實體：' + '、'.join(s['top_entities']), '', '![graph](../data/graph/graph_overview.png)', '',
              'Neo4j 匯入腳本：`data/graph/neo4j_import.cypher`。', '']
    b = DATA / 'paper' / 'benchmark.json'
    if b.exists():
        bb = read_json(b)
        L += ['### (5) Benchmark', '', '%d 題人工撰寫問答（local 事實 %d、relational 關聯 %d、global 綜觀 %d），每題標註頁碼，見 `data/paper/benchmark.json`。' % (
            len(bb), sum(x['type'] == 'local' for x in bb), sum(x['type'] == 'relational' for x in bb), sum(x['type'] == 'global' for x in bb)), '']
    gp = RESULTS / 'part4' / 'graph_eval.json'
    if gp.exists():
        g = read_json(gp)
        t = g['table']
        fig_bars(t, ['correctness_local', 'correctness_relational', 'correctness_global', 'faithfulness'],
                 ['local 正確率', 'relational 正確率', 'global 正確率', 'Faithfulness'], FIG / 'part4_eval.png', 'GraphRAG Benchmark')
        L += ['### (10) GraphRAG 表現', '', '![eval](figures/part4_eval.png)', '',
              '| 系統 | 正確率 [95% CI] | local | relational | global | Faithfulness | 延遲 (s) | 輸入 tokens |', '|---|---|---|---|---|---|---|---|']
        for k, s in t.items():
            L.append('| %s | %s | %s | %s | %s | %s | %.1f | %.0f |' % (
                k, ci(s, 'correctness', 1), f3(s['correctness_local'], 1), f3(s['correctness_relational'], 1),
                f3(s['correctness_global'], 1), f3(s.get('faithfulness')), s['latency_s'], s['in_tokens']))
        if 'graph_auto' in t:
            L += ['', 'auto 路由把 %d／%d 題判為 global。' % (t['graph_auto'].get('routed_global', 0), g['n'])]
        L.append('')
    (RESULTS / 'report.md').write_text('\n'.join(L), encoding='utf-8')
    print('report ->', RESULTS / 'report.md')
