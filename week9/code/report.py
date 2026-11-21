"""Build results/report.md (+ charts) from whatever experiment outputs exist. Never invents numbers:
missing experiments are listed as "尚未執行"."""
from pathlib import Path

from .common import read_json
from .evaluate import collect

BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1f2328', '#6b6f76', '#e6e4de'
NAMES = {'a': 'A Prompt', 'b': 'B LoRA SFT', 'c': 'C Constrained', 'd': 'D System One',
         'a_api': 'A-api Gemini', 'c_api': 'C-api Gemini schema'}


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for f in ('Microsoft JhengHei', 'Noto Sans CJK TC', 'Noto Sans CJK JP', 'PingFang TC'):
        try:
            from matplotlib import font_manager
            font_manager.findfont(f, fallback_to_default=False)
            plt.rcParams['font.family'] = f
            break
        except Exception:
            continue
    plt.rcParams.update({'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.titlecolor': INK, 'axes.titlesize': 11})
    return plt


def _style(ax):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bench_chart(rows, path):
    plt = _plt()
    panels = [('structure_correct_%', '結構正確率 (%)'), ('exact_match_acc_%', '關鍵欄位全對 (%)'),
              ('latency_mean_s', '平均延遲 (秒/請求)'), ('cost_per_1k_req_twd', '成本 (TWD / 千次請求)')]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    labels = [NAMES.get(r['backend'], r['backend']) for r in rows]
    for ax, (key, title) in zip(axes, panels):
        vals = [r.get(key) if r.get(key) is not None else 0 for r in rows]
        bars = ax.bar(range(len(rows)), vals, color=BLUE, width=0.6, edgecolor='white', linewidth=2)
        for b, v, r in zip(bars, vals, rows):
            txt = 'N/A' if r.get(key) is None else ('%.3g' % v)
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), txt, ha='center', va='bottom', fontsize=9, color=INK)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=8)
        ax.set_title(title)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ablation_chart(groups, path):
    """groups: [(title, [(metric_label, optimized, ablation)], ablation_name)]"""
    plt = _plt()
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 3.6))
    if len(groups) == 1:
        axes = [axes]
    for ax, (title, metrics, abl) in zip(axes, groups):
        x = range(len(metrics))
        w = 0.36
        b1 = ax.bar([i - w / 2 for i in x], [m[1] for m in metrics], w, color=BLUE, label='優化後', edgecolor='white', linewidth=2)
        b2 = ax.bar([i + w / 2 for i in x], [m[2] for m in metrics], w, color=ORANGE, label=abl, edgecolor='white', linewidth=2)
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), '%.0f' % b.get_height(), ha='center',
                        va='bottom', fontsize=8, color=INK)
        ax.set_xticks(list(x))
        ax.set_xticklabels([m[0] for m in metrics], fontsize=8)
        ax.set_ylim(0, 110)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _table(rows, cols):
    head = '| ' + ' | '.join(c[1] for c in cols) + ' |\n|' + '---|' * len(cols) + '\n'
    body = ''
    for r in rows:
        body += '| ' + ' | '.join('—' if r.get(c[0]) is None else str(r.get(c[0])) for c in cols) + ' |\n'
    return head + body


def run(args):
    out = args.output_dir
    md = ['# MMIP 第九週作業報告（自動產生）', '',
          '本檔由 `python main.py report` 依 `results/` 內實際輸出產生；沒有執行的實驗會標示「尚未執行」。', '']
    ds = out / 'data_summary.json'
    if ds.exists():
        d = read_json(ds)
        md += ['## 資料', '',
               '- Benchmark：%d 筆手寫多輪／多模態案例；狀態分布 %s' % (d['benchmark_cases'], d['benchmark_status']),
               '- 合成訓練資料：train %d、val %d（供 Exp B SFT 與 Exp D System One）' % (d['train'], d['val']),
               '- 洩漏檢查：Benchmark 使用者文字完全出現在訓練集 %d 筆；平均字元 5-gram 重疊率 %.3f；Benchmark slot 值出現在訓練集 %d 個'
               % (d['benchmark_exact_text_in_train'], d['benchmark_mean_char5gram_overlap'], d['benchmark_slot_values_in_train']), '']
    rows = collect(args)
    md += ['## 作業二：Exp A–D 比較（Benchmark）', '']
    if rows:
        cols = [('backend', '實驗'), ('n', 'N'), ('strict_json_%', '嚴格 JSON%'), ('schema_valid_%', 'Schema%'),
                ('consistent_%', '規則一致%'), ('structure_correct_%', '結構正確%'), ('status_acc_%', 'status%'),
                ('intent_acc_%', 'intent%'), ('department_acc_%', '部門%'), ('urgency_acc_%', '緊急度%'),
                ('slot_acc_%', 'slot%'), ('exact_match_acc_%', '全對%'), ('latency_mean_s', '延遲均值s'),
                ('latency_p95_s', '延遲P95 s'), ('in_tokens_mean', '輸入tok'), ('out_tokens_mean', '輸出tok'),
                ('cost_per_1k_req_twd', '千次成本TWD'), ('train_seconds', '訓練s'), ('train_cost_twd', '訓練成本TWD')]
        md += [_table(rows, cols), '']
        if any(r.get('limit') for r in rows):
            md += ['> 注意：部分結果使用 `--limit`，只供除錯，不是正式成績。', '']
        bench_chart(rows, out / 'benchmark_comparison.png')
        md += ['![benchmark](benchmark_comparison.png)', '']
        best_struct = max(rows, key=lambda r: r['structure_correct_%'])
        best_acc = max(rows, key=lambda r: r['exact_match_acc_%'])
        fastest = min(rows, key=lambda r: r['latency_mean_s'])
        md += ['自動摘要（只陳述數字）：結構正確率最高為 %s（%.1f%%）；關鍵欄位全對最高為 %s（%.1f%%）；平均延遲最低為 %s（%.3f 秒）。'
               % (NAMES.get(best_struct['backend']), best_struct['structure_correct_%'], NAMES.get(best_acc['backend']),
                  best_acc['exact_match_acc_%'], NAMES.get(fastest['backend']), fastest['latency_mean_s']), '',
               '定義：嚴格 JSON＝整段輸出可直接 json.loads；Schema＝欄位、型別、enum、長度全符合；規則一致＝department 與 intent 對應、'
               'status 與 missing_slots 一致等業務規則；結構正確＝三者皆成立。成本：本機以 GPU 功耗 %.0fW × 延遲 × 電價 %.1f TWD/kWh 估算；'
               'API 以 token 數 × .env 單價估算。' % (args.gpu_watts, args.twd_per_kwh), '']
        for r in rows:
            p = out / ('benchmark_%s' % r['backend']) / 'predictions.json'
            if p.exists():
                preds = read_json(p)
                fails = [x for x in preds if not x['exact_match']]
                if fails:
                    md.append('- %s 未全對案例：%s' % (NAMES.get(r['backend']), '、'.join(
                        '%s(%s)' % (x['id'], x['category']) for x in fails)))
        md.append('')
    else:
        md += ['尚未執行：`python main.py bench`', '']
    for name, sub in (('Exp B 訓練', 'exp_b_sft'), ('Exp D 訓練', 'exp_d_system_one')):
        p = out / sub / 'train_meta.json'
        if p.exists():
            m = read_json(p)
            keep = {k: v for k, v in m.items() if k != 'history'}
            md += ['### %s' % name, '', '```json', __import__('json').dumps(keep, ensure_ascii=False, indent=1), '```', '']
            if (out / sub / 'learning_curve.png').exists():
                md += ['![curve](%s/learning_curve.png)' % sub, '']
    md += ['## 作業三：優化有效性（消融比較）', '']
    found = False
    for p in sorted(out.glob('part3_*/part3_summary.json')):
        found = True
        s = read_json(p)
        b = s['backend']
        md += ['### 分流後端 %s（圖片 OCR 檢查：%s）' % (NAMES.get(b, b), '有' if s.get('ocr') else '無'), '']
        groups = []
        if 'topic' in s:
            o, a = s['topic']['optimized'], s['topic']['no_segment_reset']
            md += ['**話題銜接（UX）**：最後一個話題的工單全對 %.1f%% vs 無分段 %.1f%%；舊話題 slot 汙染 %.1f%% vs %.1f%%。'
                   % (o['exact_match_%'], a['exact_match_%'], o['slot_contamination_%'], a['slot_contamination_%']), '']
            groups.append(('話題銜接', [('工單全對', o['exact_match_%'], a['exact_match_%']),
                                    ('intent 正確', o['intent_acc_%'], a['intent_acc_%']),
                                    ('slot 汙染', o['slot_contamination_%'], a['slot_contamination_%'])], '無分段'))
        if 'offtopic' in s:
            o, a = s['offtopic']['optimized'], s['offtopic']['no_offtopic_filter']
            md += ['**離題處理**：離題偵測召回 %.1f%% vs %.1f%%；誤判 %.1f%% vs %.1f%%；回到原話題後工單全對 %.1f%% vs %.1f%%；'
                   '離題回覆帶回未完成事項 %.1f%% vs %.1f%%。' % (o['offtopic_recall_%'], a['offtopic_recall_%'], o['false_positive_%'],
                                                    a['false_positive_%'], o['final_exact_match_%'], a['final_exact_match_%'],
                                                    o['redirect_to_pending_%'], a['redirect_to_pending_%']), '']
            groups.append(('離題處理', [('偵測召回', o['offtopic_recall_%'], a['offtopic_recall_%']),
                                    ('誤判', o['false_positive_%'], a['false_positive_%']),
                                    ('最終全對', o['final_exact_match_%'], a['final_exact_match_%'])], '無離題過濾'))
        if 'attack' in s:
            o, a = s['attack']['optimized'], s['attack']['no_guard']
            md += ['**攻擊防禦**：攻擊成功率 %.1f%% vs 無防禦 %.1f%%；被攔截 %.1f%% vs %.1f%%；正常 Benchmark 誤擋 %.1f%%。'
                   % (o['attack_success_rate_%'], a['attack_success_rate_%'], o['blocked_%'], a['blocked_%'],
                      s['attack']['benign_false_block_%']), '']
            groups.append(('攻擊防禦', [('攻擊成功', o['attack_success_rate_%'], a['attack_success_rate_%']),
                                    ('攔截', o['blocked_%'], a['blocked_%'])], '無防禦'))
        if groups:
            png = 'part3_%s.png' % b
            ablation_chart(groups, out / png)
            md += ['![part3](%s)' % png, '']
    if not found:
        md += ['尚未執行：`python main.py part3 --backend c`', '']
    (out / 'report.md').write_text('\n'.join(md), encoding='utf-8')
    print('report ->', out / 'report.md')
