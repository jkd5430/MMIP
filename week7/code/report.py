"""Collects all metrics into results/report.md, comparison CSVs and charts."""
from collections import defaultdict

from .benchmarks import PROMPT_STRATEGIES
from .common import read_json, save_csv, short_name


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Noto Sans CJK TC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def fmt(v, digits=4):
    if v is None:
        return '-'
    if isinstance(v, float):
        return ('%.' + str(digits) + 'f') % v
    return str(v)


def table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines += ['| ' + ' | '.join(fmt(c) for c in r) + ' |' for r in rows]
    return '\n'.join(lines)


def section_a(out):
    runs = []
    for path in sorted(out.glob('a_*/metrics.json')):
        m = read_json(path)
        mem = m.get('memory', {})
        runs.append({'run': path.parent.name, 'strategy': m['strategy'], 'precision': m['precision'],
                     'auto_accuracy': m['auto_accuracy'], 'gemini_mean_score': m.get('gemini_mean_score'),
                     'weights_mib': m['weights_mib'], 'avg_allocated_mib': mem.get('avg_allocated_mib'),
                     'peak_allocated_mib': mem.get('peak_allocated_mib'),
                     'avg_device_used_mib': mem.get('avg_device_used_mib'), 'tokens_per_s': m['tokens_per_s'],
                     'mean_latency_s': m['mean_latency_s']})
    if not runs:
        return ''
    save_csv(out / 'a_comparison.csv', runs)
    md = ['## 作業一：大型語言模型', '']
    deploy = read_json(out / 'a1_deploy' / 'deploy.json', default={})
    if deploy:
        md += ['部署模型：`%s`（%s 參數，%s，權重 %s MiB）' % (deploy['model'], format(deploy['parameters'], ','),
                                                       deploy['dtype'], deploy['weights_mib']), '',
               '> 輸入：%s' % deploy['prompt'], '>', '> 輸出：%s' % deploy['output'].replace('\n', ' '), '']
    order = {s: i for i, s in enumerate(PROMPT_STRATEGIES)}
    prompting = sorted([r for r in runs if r['precision'] == 'fp16'], key=lambda r: order[r['strategy']])
    md += ['### 提示工程（fp16）', '',
           table(['策略', '說明', '規則正確率', 'Gemini 平均(1-10)', '平均延遲 s'],
                 [[r['strategy'], PROMPT_STRATEGIES[r['strategy']], r['auto_accuracy'], r['gemini_mean_score'],
                   r['mean_latency_s']] for r in prompting]), '']
    md += ['### 量化與 GPU 記憶體', '',
           table(['策略', '精度', '規則正確率', 'Gemini', '權重 MiB', '平均 allocated MiB', '峰值 allocated MiB',
                  '平均整卡使用 MiB', 'tokens/s'],
                 [[r['strategy'], r['precision'], r['auto_accuracy'], r['gemini_mean_score'], r['weights_mib'],
                   r['avg_allocated_mib'], r['peak_allocated_mib'], r['avg_device_used_mib'], r['tokens_per_s']]
                  for r in runs if r['strategy'] == 'baseline' or r['precision'] != 'fp16'
                  or r['run'] == 'a_%s_fp16' % (read_json(out / 'a6_choice.json', default={}).get('optimized_strategy'))]), '']
    # Per-category accuracy for every run.
    cats = defaultdict(dict)
    for r in runs:
        for row in read_json(out / r['run'] / 'predictions.json'):
            cats[row['category']].setdefault(r['run'], []).append(row['auto_score'])
    names = [r['run'] for r in runs]
    md += ['### 各能力面向（規則正確率）', '',
           table(['面向'] + [n[2:] for n in names],
                 [[c] + [sum(v[n]) / len(v[n]) if n in v else None for n in names] for c, v in cats.items()]), '']
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar([r['strategy'] for r in prompting], [r['auto_accuracy'] for r in prompting], color='#4285f4')
    axes[0].set_title('Prompting strategies (fp16) - rule accuracy')
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis='x', rotation=20)
    quant = [r for r in runs if r['precision'] != 'fp16' or r['strategy'] == 'baseline'
             or r['run'] == 'a_%s_fp16' % read_json(out / 'a6_choice.json', default={}).get('optimized_strategy')]
    labels = ['%s\n%s' % (r['strategy'], r['precision']) for r in quant]
    axes[1].bar(labels, [r['avg_allocated_mib'] or 0 for r in quant], color='#34a853', label='avg allocated')
    axes[1].bar(labels, [(r['peak_allocated_mib'] or 0) - (r['avg_allocated_mib'] or 0) for r in quant],
                bottom=[r['avg_allocated_mib'] or 0 for r in quant], color='#fbbc04', label='peak - avg')
    ax2 = axes[1].twinx()
    ax2.plot(labels, [r['auto_accuracy'] for r in quant], 'o-', color='#ea4335', label='accuracy')
    ax2.set_ylim(0, 1)
    axes[1].set_ylabel('GPU MiB')
    axes[1].set_title('Precision vs GPU memory / accuracy')
    axes[1].legend(loc='upper left', fontsize=8)
    axes[1].tick_params(axis='x', labelsize=8)
    fig.tight_layout()
    fig.savefig(out / 'a_summary.png', dpi=130)
    plt.close(fig)
    md += ['![A summary](results/a_summary.png)', '']
    return '\n'.join(md)


def section_b(out):
    runs = []
    for path in sorted(out.glob('b_*/metrics.json')):
        runs.append((path.parent.name, read_json(path), read_json(path.parent / 'predictions.json')))
    if not runs:
        return ''
    md = ['## 作業 B：視覺多模態大模型', '',
          table(['模型', '規則分數', '合成影像', '真實影像', 'Gemini 平均(1-10)', 'Gemini 正確率', '平均延遲 s',
                 '平均 allocated MiB'],
                [[m['model'], m['auto_score'], m['synthetic_auto'], m['real_auto'], m.get('gemini_mean_score'),
                  m.get('gemini_correct_rate'), m['mean_latency_s'], m['memory'].get('avg_allocated_mib')]
                 for _, m, _ in runs]), '']
    cats = defaultdict(dict)
    for name, _, rows in runs:
        for row in rows:
            cats[row['category']].setdefault(name, []).append(row['auto_score'])
    md += [table(['面向'] + [short_name(m['model']) for _, m, _ in runs],
                 [[c] + [sum(v[n]) / len(v[n]) if n in v else None for n, _, _ in runs] for c, v in cats.items()]), '']
    save_csv(out / 'b_comparison.csv', [dict(model=m['model'], **{k: m.get(k) for k in
             ('auto_score', 'synthetic_auto', 'real_auto', 'gemini_mean_score', 'gemini_correct_rate', 'mean_latency_s')})
             for _, m, _ in runs])
    plt = _plt()
    import numpy as np
    cat_names = list(cats)
    x = np.arange(len(cat_names))
    fig, ax = plt.subplots(figsize=(12, 4))
    width = 0.8 / len(runs)
    for i, (name, m, _) in enumerate(runs):
        ax.bar(x + i * width, [mean_or0(cats[c].get(name)) for c in cat_names], width, label=short_name(m['model']))
    ax.set_xticks(x + width * (len(runs) - 1) / 2)
    ax.set_xticklabels(cat_names, rotation=25, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title('VLM benchmark by category (rule score)')
    fig.tight_layout()
    fig.savefig(out / 'b_summary.png', dpi=130)
    plt.close(fig)
    md += ['![B summary](results/b_summary.png)', '']
    return '\n'.join(md)


def mean_or0(values):
    return sum(values) / len(values) if values else 0


def section_c(out):
    md = []
    llm = read_json(out / 'c_llm_dpo' / 'metrics.json', default={})
    if llm:
        b, a = llm['before'], llm['after']
        md += ['## 作業 C（基礎）：DPO 微調 LLM', '',
               '優化面向：%s；模型 `%s`；偏好資料 %d 組；LoRA r=%d。' % (llm['objective'], llm['model'],
                                                                  llm['train']['pairs'], llm['lora']['lora_rank']), '',
               table(['指標', '微調前', '微調後'],
                     [['繁體字比例（測試 %d 題）' % b['responses'], b['mean_traditional_ratio'], a['mean_traditional_ratio']],
                      ['完全無簡體字回答比例', b['pure_traditional_rate'], a['pure_traditional_rate']],
                      ['簡體字總數', b['total_simplified_chars'], a['total_simplified_chars']],
                      ['ARC-Easy 正確率（%d 題，通用能力）' % b['arc_questions'], b['arc_easy_accuracy'], a['arc_easy_accuracy']]]),
               '', '![LLM DPO](results/c_llm_dpo/dpo_curves.png)', '']
    vlm = read_json(out / 'c_vlm_dpo' / 'metrics.json', default={})
    if vlm:
        b, a = vlm['before'], vlm['after']
        o_b, o_a = b['original'], a['original']
        md += ['## 作業 C（進階）：DPO 微調 VLM', '',
               '優化面向：%s；模型 `%s`；偏好資料 %d 組。' % (vlm['objective'], vlm['model'], vlm['train']['pairs']), '',
               table(['指標（POPE 測試 %d 題）' % o_b['questions'], '微調前', '微調後'],
                     [[k, o_b[k], o_a[k]] for k in ('accuracy', 'precision', 'recall', 'f1', 'yes_ratio', 'hallucination_rate')] +
                     [['描述含不存在物件比例', b['description']['hallucinated_description_rate'],
                       a['description']['hallucinated_description_rate']],
                      ['B 基準規則分數（通用）', vlm['general_before']['auto_score'], vlm['general_after']['auto_score']]]), '',
               '### 影像畫質擾動（POPE accuracy）', '',
               table(['擾動', '微調前', '微調後', '微調前幻覺率', '微調後幻覺率'],
                     [[p, b[p]['accuracy'], a[p]['accuracy'], b[p]['hallucination_rate'], a[p]['hallucination_rate']]
                      for p in b if p != 'description']), '',
               '![perturbations](results/c_vlm_dpo/perturbations.png)', '',
               '![VLM DPO](results/c_vlm_dpo/c_vlm_perturb.png)', '']
        plt = _plt()
        names = [p for p in b if p != 'description']
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.plot(names, [b[p]['accuracy'] for p in names], 'o-', label='before DPO')
        ax.plot(names, [a[p]['accuracy'] for p in names], 's-', label='after DPO')
        ax.set_ylim(0, 1)
        ax.set_ylabel('POPE accuracy')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / 'c_vlm_dpo' / 'c_vlm_perturb.png', dpi=130)
        plt.close(fig)
    return '\n'.join(md)


def run(args):
    out = args.output_dir
    parts = ['# MMIP Week 7 自動彙整報告', '']
    summary = read_json(out / 'dataset_summary.json', default={})
    if summary:
        parts += ['資料集數量：' + '、'.join('%s=%s' % kv for kv in summary.items()), '']
    for builder in (section_a, section_b, section_c):
        try:
            text = builder(out)
        except Exception as error:  # a missing run should not block the rest of the report
            text = '> %s 未完成：%s' % (builder.__name__, error)
        if text:
            parts += [text, '']
    (out / 'report.md').write_text('\n'.join(parts), encoding='utf-8')
    print('Report:', out / 'report.md', flush=True)
