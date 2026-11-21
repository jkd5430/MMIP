"""作業二進階：run Exp A–D on the benchmark and quantify structure correctness, time and cost."""
import gc
import json
import statistics
import time

from . import data
from .common import read_json, save_json
from .schema import SLOT_NAMES, check, normalize_slot

FIELDS = ['status', 'intent', 'department', 'urgency']


def resolve(root, case):
    return [{'role': t['role'], 'text': t['text'],
             'images': [str(data.image_path(root, case, n)) for n in t['images']]} for t in case['turns']]


def score_case(raw, expected):
    r = check(raw)
    t = r['ticket']
    row = {'strict_json': r['strict_json'], 'lenient_json': r['lenient_json'], 'schema_valid': r['schema_valid'],
           'consistent': r['consistent'], 'errors': r['errors']}
    for f in FIELDS:
        row[f] = bool(t) and t.get(f) == expected[f]
    for s in SLOT_NAMES:
        row['slot_' + s] = bool(t) and normalize_slot(s, t['slots'].get(s)) == normalize_slot(s, expected['slots'][s])
    row['missing_slots'] = bool(t) and sorted(t['missing_slots']) == sorted(expected['missing_slots'])
    row['exact_match'] = all(row[k] for k in FIELDS + ['slot_' + s for s in SLOT_NAMES] + ['missing_slots'])
    return row


def pct(xs):
    xs = list(xs)
    return round(100.0 * sum(1 for x in xs if x) / max(1, len(xs)), 1)


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(name, rows, meta):
    lat = [r['latency_s'] for r in rows]
    costs = [r['cost_twd'] for r in rows if r.get('cost_twd') is not None]
    m = {'backend': name, 'n': len(rows),
         'strict_json_%': pct(r['strict_json'] for r in rows),
         'lenient_json_%': pct(r['lenient_json'] for r in rows),
         'schema_valid_%': pct(r['schema_valid'] for r in rows),
         'consistent_%': pct(r['consistent'] for r in rows),
         'structure_correct_%': pct(r['strict_json'] and r['schema_valid'] and r['consistent'] for r in rows)}
    for f in FIELDS + ['missing_slots', 'exact_match']:
        m[f + '_acc_%'] = pct(r[f] for r in rows)
    m['slot_acc_%'] = pct(r['slot_' + s] for r in rows for s in SLOT_NAMES)
    m['latency_mean_s'] = round(statistics.mean(lat), 3)
    m['latency_p50_s'] = round(quantile(lat, 0.5), 3)
    m['latency_p95_s'] = round(quantile(lat, 0.95), 3)
    m['in_tokens_mean'] = round(statistics.mean(r.get('in_tokens', 0) for r in rows), 1)
    m['out_tokens_mean'] = round(statistics.mean(r.get('out_tokens', 0) for r in rows), 1)
    m['cost_per_1k_req_twd'] = round(1000 * statistics.mean(costs), 3) if len(costs) == len(rows) else None
    m.update(meta)
    return m


def run(args, backends):
    root = args.root
    cases = data.load_benchmark(root)
    if args.limit:
        cases = cases[:args.limit]
    all_metrics = []
    shared = None
    for name in backends:
        if name in ('a_api', 'c_api'):
            from .gemini import available
            if not available():
                print('[skip] %s: GEMINI_API_KEY / GEMINI_MODEL not set in .env' % name)
                continue
        print('\n===== benchmark: exp %s =====' % name, flush=True)
        if name == 'b' and shared is not None:  # never keep two 2B models on an 11 GB GPU
            shared = None
            _free()
        t0 = time.time()
        from . import routers
        if name in ('a', 'c') and shared is None:
            from .vlm import QwenVL
            shared = QwenVL(args)
        router = routers.make(args, name, shared_vlm=shared)
        load_s = time.time() - t0
        warm = resolve(root, cases[0])
        router.predict(warm)  # warm-up (CUDA kernels, caches) – not timed
        rows = []
        for c in cases:
            turns = resolve(root, c)
            r = router.predict(turns)
            row = score_case(r['raw'], c['expected'])
            row.update({'id': c['id'], 'category': c['category'], 'raw': r['raw'], 'latency_s': r['latency_s'],
                        'in_tokens': r.get('in_tokens', 0), 'out_tokens': r.get('out_tokens', 0),
                        'cost_twd': r.get('cost_twd'), 'expected': c['expected']})
            if r.get('error'):
                row['api_error'] = r['error']
            rows.append(row)
            print('%s %-26s struct=%s exact=%s %.2fs' % (c['id'], c['category'], row['schema_valid'] and row['consistent'],
                                                     row['exact_match'], r['latency_s']), flush=True)
        meta = {'load_s': round(load_s, 1), 'limit': args.limit}
        train_meta = {'b': 'exp_b_sft', 'd': 'exp_d_system_one'}.get(name)
        if train_meta and (args.output_dir / train_meta / 'train_meta.json').exists():
            tm = read_json(args.output_dir / train_meta / 'train_meta.json')
            meta['train_seconds'] = round(tm['train_seconds'], 1)
            meta['train_cost_twd'] = round(tm['train_energy_cost_twd'], 3)
        m = summarize(name, rows, meta)
        out = args.output_dir / ('benchmark_%s' % name)
        save_json(out / 'predictions.json', rows)
        save_json(out / 'metrics.json', m)
        all_metrics.append(m)
        print(json.dumps(m, ensure_ascii=False))
        del router
        _free()
    shared = None
    _free()
    return all_metrics


def _free():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def collect(args):
    rows = []
    for name in ('a', 'b', 'c', 'd', 'a_api', 'c_api'):
        p = args.output_dir / ('benchmark_%s' % name) / 'metrics.json'
        if p.exists():
            rows.append(read_json(p))
    return rows
