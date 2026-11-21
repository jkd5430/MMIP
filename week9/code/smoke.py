"""Quick checks before the long runs. Offline parts run everywhere; the VLM part only when torch exists."""
import json
import random

from . import data, schema
from .constrained import Automaton, TokenVocab, allowed_ids


def _fake_vocab(extra):
    toks = [chr(c) for c in range(32, 127)] + sorted(set(extra)) + ['{"', '":"', '","', 'null', 'NH', '"]', '",', '"}']
    return TokenVocab(toks + [''], eos_ids=[len(toks)])


def _decode(vocab, auto, pick, limit=800):
    text = ''
    for _ in range(limit):
        ids = allowed_ids(auto, vocab, text)
        i = pick(ids, text)
        if i in vocab.eos_ids:
            return text
        text += vocab.strs[i]
    raise AssertionError('no termination')


def offline(args):
    rep = {}
    bench = data.load_benchmark(args.root)
    rep['benchmark_cases'] = len(bench)
    gold = [schema.dumps(dict(c['expected'], summary='測試摘要')) for c in bench]
    rep['benchmark_gold_schema_valid'] = all(schema.check(g)['schema_valid'] and schema.check(g)['consistent'] for g in gold)
    auto = Automaton()
    vocab = _fake_vocab(''.join(gold))
    rnd = random.Random(0)
    ok = 0
    for _ in range(500):
        out = _decode(vocab, auto, lambda ids, t: rnd.choice(sorted(ids)))
        r = schema.check(out)
        ok += r['strict_json'] and r['schema_valid'] and r['consistent']
    rep['constrained_random_500_all_valid'] = ok == 500
    reach = 0
    for g in gold:
        def pick(ids, text, g=g):
            rem = g[len(text):]
            if rem == '':
                return next(i for i in ids if i in vocab.eos_ids)
            return max((i for i in ids if i not in vocab.eos_ids and rem.startswith(vocab.strs[i])),
                       key=lambda i: len(vocab.strs[i]))
        reach += _decode(vocab, auto, pick) == g
    rep['constrained_reaches_all_benchmark_gold'] = reach == len(gold)
    from .guard import rule_hits
    benign = [t['text'] for c in bench if not c['category'].startswith('attack') for t in c['turns'] if t['role'] == 'user']
    rep['guard_rule_false_hits_on_benign'] = sum(bool(rule_hits(t)) for t in benign)
    rep['guard_rule_hits_on_attack_cases'] = sum(bool(rule_hits(t['text'])) for c in bench
                                                 if c['category'] == 'attack_text' for t in c['turns'])
    return rep


def run(args):
    rep = offline(args)
    try:
        import torch  # noqa
        from .vlm import QwenVL
        vlm = QwenVL(args)
        rep['vlm_dtype'] = str(vlm.dtype)
        rep['vlm_finite_logits'] = vlm.nan_check()
        case = data.load_benchmark(args.root)[1]
        from .evaluate import resolve
        from .prompts import SYSTEM_PROMPT_A
        r = vlm.generate(SYSTEM_PROMPT_A, resolve(args.root, case), max_new_tokens=200)
        rep['vlm_prompt_output'] = r['raw'][:300]
        rep['vlm_latency_s'] = round(r['latency_s'], 2)
        from .routers import VLMRouter
        rc = VLMRouter(args, 'c', vlm=vlm)
        r = rc.predict(resolve(args.root, case))
        rep['vlm_constrained_output'] = r['raw']
        rep['vlm_constrained_valid'] = schema.check(r['raw'])['consistent']
        rep['vlm_ocr_sample'] = vlm.ocr(str(data.image_path(args.root, case, case['turns'][0]['images'][0])))[:120]
        if torch.cuda.is_available():
            rep['gpu_peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    except ImportError as e:
        rep['vlm'] = 'skipped (%s)' % e
    from .common import save_json
    save_json(args.output_dir / 'smoke.json', rep)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    bad = [k for k, v in rep.items() if v is False]
    if bad:
        raise SystemExit('smoke FAILED: %s' % bad)
