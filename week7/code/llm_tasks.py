"""Assignment A: open-source LLM deployment, custom benchmark, prompting, quantization, GPU memory."""
import time

import torch

from .benchmarks import LLM_BENCHMARK, PROMPT_STRATEGIES, auto_score, build_messages
from .common import (GPUMonitor, chat_generate, free_memory, load_llm, mean, read_json, save_csv,
                     save_json, weights_mib)


def run_benchmark(args, tokenizer, model, strategy, precision, out_dir, limit=None):
    items = LLM_BENCHMARK[:limit] if limit else LLM_BENCHMARK
    rows = []
    monitor = GPUMonitor(args.device)
    start = time.perf_counter()
    with monitor:
        for item in items:
            messages = build_messages(item, strategy)
            max_new = args.max_new_tokens * 2 if strategy == 'cot' else args.max_new_tokens
            output, n_tokens, latency = chat_generate(tokenizer, model, messages, max_new)
            score = auto_score(item['check'], output)
            rows.append({'id': item['id'], 'category': item['category'], 'strategy': strategy,
                         'precision': precision, 'prompt': item['prompt'], 'reference': item['reference'],
                         'output': output, 'auto_score': score, 'new_tokens': n_tokens,
                         'latency_s': round(latency, 3)})
            print('  %s %-10s auto=%.0f %5.1fs | %s' % (item['id'], item['category'], score, latency,
                                                      output[:60].replace('\n', ' ')), flush=True)
    elapsed = time.perf_counter() - start
    total_tokens = sum(r['new_tokens'] for r in rows)
    metrics = {'model': args.llm, 'strategy': strategy, 'strategy_desc': PROMPT_STRATEGIES[strategy],
               'precision': precision, 'items': len(rows),
               'auto_accuracy': round(mean([r['auto_score'] for r in rows]), 4),
               'total_new_tokens': total_tokens, 'tokens_per_s': round(total_tokens / elapsed, 2),
               'mean_latency_s': round(mean([r['latency_s'] for r in rows]), 3),
               'weights_mib': weights_mib(model), 'memory': monitor.summary()}
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / 'predictions.json', rows)
    save_json(out_dir / 'metrics.json', metrics)
    save_csv(out_dir / 'predictions.csv', [{k: v for k, v in r.items() if k != 'prompt'} for r in rows])
    print('  => auto_accuracy=%.3f, avg_alloc=%s MiB' % (metrics['auto_accuracy'],
                                                       metrics['memory'].get('avg_allocated_mib')), flush=True)
    return metrics


def deploy(args):
    """A-1: deploy and run an open-source LLM."""
    tokenizer, model = load_llm(args.llm, 'fp16', args.device)
    messages = [{'role': 'user', 'content': '請用兩句話自我介紹，並說明你可以協助哪些事情。'}]
    output, n, latency = chat_generate(tokenizer, model, messages, 128)
    info = {'model': args.llm, 'parameters': sum(p.numel() for p in model.parameters()),
            'dtype': str(next(model.parameters()).dtype), 'device': str(args.device),
            'weights_mib': weights_mib(model), 'prompt': messages[0]['content'], 'output': output,
            'new_tokens': n, 'latency_s': round(latency, 3)}
    if args.device.type == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(0)
    save_json(args.output_dir / 'a1_deploy' / 'deploy.json', info)
    print(output, flush=True)
    free_memory(model)


def run_dir(args, strategy, precision):
    return args.output_dir / ('a_%s_%s' % (strategy, precision))


def benchmark(args, strategies, precision):
    tokenizer, model = load_llm(args.llm, precision, args.device)
    results = []
    for strategy in strategies:
        print('\n--- strategy=%s precision=%s ---' % (strategy, precision), flush=True)
        results.append(run_benchmark(args, tokenizer, model, strategy, precision,
                                     run_dir(args, strategy, precision), args.limit))
    free_memory(model)
    return results


def best_strategy(args):
    """Highest rule-based accuracy among prompting strategies (Gemini score breaks ties when available)."""
    best = None
    for strategy in PROMPT_STRATEGIES:
        if strategy == 'baseline':
            continue
        metrics = read_json(run_dir(args, strategy, 'fp16') / 'metrics.json', default={})
        if not metrics:
            continue
        key = (metrics['auto_accuracy'], metrics.get('gemini_mean_score') or 0)
        if best is None or key > best[0]:
            best = (key, strategy)
    if best is None:
        raise RuntimeError('先執行 a3（提示工程）再執行 a6')
    return best[1]


def run(args, task):
    if task == 'a1':
        deploy(args)
    elif task == 'a2':
        # A-2 benchmark with the default prompt at default precision; A-5 memory comes from the same run.
        benchmark(args, ['baseline'], 'fp16')
    elif task == 'a3':
        benchmark(args, [s for s in PROMPT_STRATEGIES if s != 'baseline'], 'fp16')
    elif task == 'a4':
        for precision in ('int8', 'nf4'):
            benchmark(args, ['baseline'], precision)
    elif task == 'a6':
        strategy = best_strategy(args)
        print('Optimized prompt =', strategy, flush=True)
        for precision in ('int8', 'nf4'):
            benchmark(args, [strategy], precision)
        save_json(args.output_dir / 'a6_choice.json', {'optimized_strategy': strategy,
                                                        'rule': 'max auto_accuracy on fp16 (tie: Gemini mean)'})
    else:
        raise ValueError(task)
