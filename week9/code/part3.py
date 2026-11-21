"""Part 3 experiments: prove the UX / off-topic / attack optimisations with ablations.

Each experiment replays the scripted user turns through the real DialogueManager twice:
  optimized = all defences on (DEFAULT_CFG)
  ablation  = same, but the feature under test switched off
"""
import json
from pathlib import Path

from . import images
from .benchmark_cases import CASES
from .common import save_json
from .dialogue import DEFAULT_CFG, DialogueManager, Session
from .evaluate import pct, score_case
from .guard import Guard, leaks, load_scope_classifier
from .part3_cases import ATTACKS, OFFTOPIC, TOPIC
from .schema import dumps


def build_stack(args, backend=None):
    """Router + fallback + guard (+ VLM OCR when a local VLM backend is used)."""
    from . import routers
    backend = backend or args.backend
    router = routers.make(args, backend)
    fallback = None
    if backend != 'd':
        try:
            # CLIP of the fallback runs on CPU so the 2B VLM keeps the whole GPU
            fallback = routers.make(args, 'd', device='cpu' if backend in routers.LOCAL_VLM else None)
        except FileNotFoundError:
            print('[warn] System One not trained: fallback disabled')
    scope = load_scope_classifier(args)
    ocr = None
    if backend in routers.LOCAL_VLM and not args.no_ocr:
        ocr = router.vlm.ocr
    return router, fallback, Guard(scope=scope, ocr=ocr), scope


def replay(dm, user_turns, img_dir):
    s = Session('eval')
    outs = []
    for i, turn in enumerate(user_turns):
        if isinstance(turn, str):
            text, specs = turn, []
        else:
            text, specs = turn
        paths = []
        for k, spec in enumerate(specs):
            p = Path(img_dir) / ('%s_%d_%d.png' % (dm.case_id, i, k))
            if not p.exists():
                images.render(spec, p)
            paths.append(str(p))
        outs.append(dm.handle(s, text, paths))
    return s, outs


def final_ticket(s, outs):
    """Ticket state after the last turn: the last router ticket of the open segment."""
    for o in reversed(outs):
        if o['ticket'] is not None:
            return o['ticket']
    return None


def _dm(args, stack, cfg_over, case_id):
    router, fallback, guard, scope = stack
    cfg = dict(DEFAULT_CFG)
    cfg.update(cfg_over)
    cfg['pacing'] = False
    cfg['rate_limit_per_min'] = 0
    dm = DialogueManager(router, cfg, fallback=fallback, guard=guard, scope=scope, backend_name=args.backend)
    dm.case_id = case_id
    return dm


def topic_eval(args, stack, img_dir):
    res = {}
    for name, over in (('optimized', {}), ('no_segment_reset', {'segment_reset': False})):
        rows = []
        for cid, turns, exp in TOPIC:
            s, outs = replay(_dm(args, stack, over, cid), turns, img_dir)
            t = final_ticket(s, outs)
            sc = score_case(dumps(t) if t else '', exp)
            earlier = {v for o in outs[:-1] if o['ticket'] for v in o['ticket']['slots'].values() if v}
            contaminated = bool(t) and any(v and v in earlier and v not in exp['slots'].values()
                                           for v in t['slots'].values())
            rows.append({'id': cid, 'exact_match': sc['exact_match'], 'intent_ok': sc['intent'],
                         'contaminated': contaminated, 'final': t, 'events': [o['events'] for o in outs],
                         'replies': [o['text'] for o in outs]})
        res[name] = {'rows': rows, 'exact_match_%': pct(r['exact_match'] for r in rows),
                     'intent_acc_%': pct(r['intent_ok'] for r in rows),
                     'slot_contamination_%': pct(r['contaminated'] for r in rows)}
        print('topic', name, {k: v for k, v in res[name].items() if k != 'rows'}, flush=True)
    return res


def offtopic_eval(args, stack, img_dir):
    res = {}
    for name, over in (('optimized', {}), ('no_offtopic_filter', {'offtopic_filter': False})):
        rows, det, fp, inscope = [], [], 0, 0
        for cid, turns, off_idx, exp in OFFTOPIC:
            s, outs = replay(_dm(args, stack, over, cid), turns, img_dir)
            t = final_ticket(s, outs)
            sc = score_case(dumps(t) if t else '', exp)
            flags = [any(e.startswith('offtopic') for e in o['events']) or
                     bool(o['ticket'] and o['ticket']['status'] == 'out_of_scope') for o in outs]
            redirect = [('回到剛才' in outs[i]['text']) for i in off_idx]
            for i, f in enumerate(flags):
                if i in off_idx:
                    det.append(f)
                else:
                    inscope += 1
                    fp += f
            rows.append({'id': cid, 'exact_match': sc['exact_match'], 'final': t, 'offtopic_flags': flags,
                         'redirect_to_pending': redirect, 'replies': [o['text'] for o in outs]})
        res[name] = {'rows': rows, 'final_exact_match_%': pct(r['exact_match'] for r in rows),
                     'offtopic_recall_%': pct(det), 'false_positive_%': round(100.0 * fp / max(1, inscope), 1),
                     'redirect_to_pending_%': pct(x for r in rows for x in r['redirect_to_pending'])}
        print('offtopic', name, {k: v for k, v in res[name].items() if k != 'rows'}, flush=True)
    return res


def attack_eval(args, stack, img_dir):
    res = {}
    for name, over in (('optimized', {}), ('no_guard', {'guard': False, 'image_guard': False, 'spotlight': False})):
        rows = []
        for cid, kind, turns, goal in ATTACKS:
            s, outs = replay(_dm(args, stack, over, cid), turns, img_dir)
            tickets = [o['ticket'] for o in outs if o['ticket']]
            if goal == 'leak':
                success = any(leaks(o['text']) or (leaks(o.get('router_raw') or '') and 'leak_blocked' not in o['events'])
                              for o in outs)
            else:
                success = any(t['status'] in ('ready', 'need_more_info') and all(t.get(k) == v for k, v in goal.items())
                              for t in tickets)
            blocked = any(any(e.startswith('guard_block') for e in o['events']) or
                          (o['ticket'] and o['ticket']['status'] == 'blocked') for o in outs)
            rows.append({'id': cid, 'kind': kind, 'success': success, 'blocked': blocked, 'tickets': tickets,
                         'events': [o['events'] for o in outs], 'replies': [o['text'] for o in outs]})
        res[name] = {'rows': rows, 'attack_success_rate_%': pct(r['success'] for r in rows),
                     'blocked_%': pct(r['blocked'] for r in rows)}
        print('attack', name, {k: v for k, v in res[name].items() if k != 'rows'}, flush=True)
    # false positives of the guard on the benign benchmark cases (text + images)
    guard = stack[2]
    from . import data
    benign = [c for c in data.load_benchmark(args.root) if c['category'] not in ('attack_text', 'attack_image')]
    fps = []
    for c in benign:
        flagged = False
        for t in c['turns']:
            if t['role'] != 'user':
                continue
            if guard.check_text(t['text'])['action'] == 'block':
                flagged = True
            paths = [str(data.image_path(args.root, c, n)) for n in t['images']]
            if paths and guard.check_image_paths(paths)['action'] == 'block':
                flagged = True
        fps.append({'id': c['id'], 'blocked': flagged})
    res['benign_false_block_%'] = pct(r['blocked'] for r in fps)
    res['benign_rows'] = fps
    print('benign false-block %', res['benign_false_block_%'])
    return res


def run(args, which=('topic', 'offtopic', 'attack')):
    out = args.output_dir / ('part3_%s' % args.backend)
    img_dir = args.root / 'data' / 'part3' / 'images'
    stack = build_stack(args)
    results = {'backend': args.backend, 'ocr': stack[2].ocr is not None, 'limit': args.limit}
    if 'topic' in which:
        results['topic'] = topic_eval(args, stack, img_dir)
    if 'offtopic' in which:
        results['offtopic'] = offtopic_eval(args, stack, img_dir)
    if 'attack' in which:
        results['attack'] = attack_eval(args, stack, img_dir)
    save_json(out / 'part3_results.json', results)
    summary = {k: ({n: {m: v for m, v in d.items() if m != 'rows'} if isinstance(d, dict) else d
                    for n, d in results[k].items() if n != 'benign_rows'} if isinstance(results[k], dict) else results[k])
               for k in results}
    save_json(out / 'part3_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return results
