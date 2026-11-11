"""Assignment B: deploy two open-source VLMs and compare them on the same 20-item visual benchmark."""
import time

from PIL import Image

from .benchmarks import auto_score
from .common import (DATA, GPUMonitor, free_memory, load_vlm, mean, read_json, save_csv, save_json,
                     short_name, vlm_generate, weights_mib)


def evaluate(args, processor, model, model_name, out_dir, limit=None, tag=None):
    items = read_json(DATA / 'vlm_benchmark.json')
    if limit:
        items = items[:limit]
    rows = []
    monitor = GPUMonitor(args.device)
    start = time.perf_counter()
    with monitor:
        for item in items:
            image = Image.open(DATA / 'vlm_benchmark' / item['image']).convert('RGB')
            output, n_tokens, latency = vlm_generate(processor, model, image, item['question'], args.vlm_max_new_tokens)
            score = auto_score(item['check'], output)
            rows.append({'id': item['id'], 'category': item['category'], 'source': item['source'],
                         'image': item['image'], 'question': item['question'], 'reference': item['reference'],
                         'output': output, 'auto_score': score, 'new_tokens': n_tokens,
                         'latency_s': round(latency, 3)})
            print('  %s %-12s auto=%.1f | %s' % (item['id'], item['category'], score,
                                                output[:70].replace('\n', ' ')), flush=True)
    elapsed = time.perf_counter() - start
    metrics = {'model': model_name, 'tag': tag, 'items': len(rows),
               'auto_score': round(mean([r['auto_score'] for r in rows]), 4),
               'synthetic_auto': round(mean([r['auto_score'] for r in rows if r['source'] == 'synthetic']) or 0, 4),
               'real_auto': round(mean([r['auto_score'] for r in rows if r['source'] != 'synthetic']) or 0, 4),
               'mean_latency_s': round(mean([r['latency_s'] for r in rows]), 3),
               'elapsed_s': round(elapsed, 2), 'weights_mib': weights_mib(model), 'memory': monitor.summary()}
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / 'predictions.json', rows)
    save_json(out_dir / 'metrics.json', metrics)
    save_csv(out_dir / 'predictions.csv', rows)
    print('  => %s auto=%.3f' % (model_name, metrics['auto_score']), flush=True)
    return metrics


def run(args):
    for name in args.vlms:
        print('\n--- VLM %s ---' % name, flush=True)
        processor, model = load_vlm(name, args.device, args.vlm_dtype)
        deploy_out, n, latency = vlm_generate(processor, model,
                                              Image.open(DATA / 'vlm_benchmark' / 'B03.png').convert('RGB'),
                                              'Describe this image.', 64)
        out_dir = args.output_dir / ('b_' + short_name(name))
        save_json(out_dir / 'deploy.json', {'model': name, 'parameters': sum(p.numel() for p in model.parameters()),
                                            'dtype': str(next(model.parameters()).dtype), 'sample_output': deploy_out,
                                            'latency_s': round(latency, 3)})
        evaluate(args, processor, model, name, out_dir, args.limit)
        free_memory(model)
