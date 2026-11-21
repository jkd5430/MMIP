"""Offline tests for the constrained-decoding automaton (no torch needed)."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code.constrained import Automaton, TokenVocab, allowed_ids
from code import schema, data

def fake_vocab(extra=''):
    toks = [chr(c) for c in range(32, 127)]
    toks += ['{"', '":"', '","', '"status', 'ready', 'need', '_more', '_info', 'repair', '_error', '_code',
             'billing', 'null', 'NH', '2026', 'AC', '-', '冷氣', '故障', '代碼', '報修', '，', '型號', '訂單',
             '"]', '",', '":', 'tion', ' the', '\n', '\\n', '"}', '�', '退款', '摘要', 'E4']
    toks += sorted(set(extra))
    toks += list('漏水冰箱洗衣機付款失敗發票安裝預約產品諮詢客訴需求未明非服務範圍')
    return TokenVocab(toks + [''], eos_ids=[len(toks)])

def run(policy, vocab, auto, max_steps=600):
    text = ''
    for _ in range(max_steps):
        ids = allowed_ids(auto, vocab, text)
        assert ids, 'dead end at %r' % text
        i = policy(ids, text)
        if i in vocab.eos_ids:
            return text
        text += vocab.strs[i]
    raise AssertionError('no termination: %r' % text)

def test_random(n=3000):
    vocab, auto = fake_vocab(), Automaton()
    rnd = random.Random(0)
    bad_consistency = 0
    from collections import Counter
    errs = Counter()
    for _ in range(n):
        out = run(lambda ids, t: rnd.choice(sorted(ids)), vocab, auto)
        r = schema.check(out)
        assert r['strict_json'] and r['schema_valid'], (out, r['errors'])
        if not r['consistent']:
            bad_consistency += 1
            errs.update(r['errors'])
    print(errs.most_common())
    return bad_consistency

def test_reach_targets(root):
    rows = data.load_split(root, 'train')
    vocab, auto = fake_vocab(''.join(r['target'] for r in rows)), Automaton()
    for s in rows:
        target = s['target']
        def pol(ids, text):
            rem = target[len(text):]
            best = None
            for i in ids:
                st = vocab.strs[i]
                if i in vocab.eos_ids:
                    if rem == '':
                        return i
                    continue
                if rem.startswith(st) and (best is None or len(st) > len(vocab.strs[best])):
                    best = i
            assert best is not None, 'gold not reachable: %r | at %r' % (target, text)
            return best
        out = run(pol, vocab, auto)
        assert out == target, (out, target)
    return len(rows)

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    bad = test_random()
    print('random 3000 decodes: all strict JSON + schema-valid; business-rule inconsistent:', bad)
    print('gold training targets reachable:', test_reach_targets(root))
