"""Exp C core: schema-driven constrained decoding (grammar = ticket JSON schema + business rules).

At every decoding step the automaton parses the text generated so far and returns the set of tokens
that keep the output a valid prefix of a ticket. Logits of all other tokens are set to -inf, so the
model can only choose *within* the schema: punctuation/keys are forced, enum fields are a choice
among allowed values, free strings are limited in length and may not contain quotes/backslashes.
Dependent rules are enforced too (department follows intent, out_of_scope/blocked force
intent=other, urgency=low, null slots, missing_slots chosen only from required-and-empty slots).

The core is pure Python (testable without torch); TorchProcessor wraps it as a HF LogitsProcessor.
"""
import json

from .schema import DEPT_OF, INTENTS, REQUIRED_SLOTS, SLOT_MAXLEN, SLOT_NAMES, STATUS, SUMMARY_MAXLEN, URGENCY


class Lit:
    def __init__(self, s):
        self.s = s


class Enum:
    def __init__(self, field, fn):
        self.field, self.fn = field, fn  # fn(ctx) -> list of allowed values


class NullStr:
    def __init__(self, field, maxlen):
        self.field, self.maxlen = field, maxlen


class Str:
    def __init__(self, field, maxlen):
        self.field, self.maxlen = field, maxlen


class EnumArray:
    def __init__(self, field, fn):
        self.field, self.fn = field, fn  # fn(ctx) -> (allowed values, min_items)


def _forced_other(ctx):
    return ctx.get('status') in ('out_of_scope', 'blocked')


def _must_be_null(ctx, field):
    """need_more_info must leave at least one required slot empty: force the last required slot to
    null when every earlier required slot was filled (avoids an unsatisfiable missing_slots)."""
    if ctx.get('status') != 'need_more_info' or ctx.get('intent') in (None, 'unknown'):
        return False
    req = REQUIRED_SLOTS[ctx['intent']]
    name = field.split(':', 1)[1]
    if name not in req or req[-1] != name:
        return False
    return all(ctx.get('slot:' + s) is not None for s in req[:-1])


def _intent_opts(ctx):
    if _forced_other(ctx):
        return ['other']
    opts = [i for i in INTENTS if i != 'other']
    if ctx.get('status') == 'ready':
        opts = [i for i in opts if i != 'unknown']
    if ctx.get('status') == 'need_more_info':
        opts = [i for i in opts if REQUIRED_SLOTS[i] or i == 'unknown']
    return opts


def _missing_opts(ctx):
    if _forced_other(ctx):
        return [], 0
    req = [s for s in REQUIRED_SLOTS[ctx['intent']] if ctx.get('slot:' + s) is None]
    if ctx.get('status') == 'ready':
        return [], 0
    need = 1 if (ctx.get('status') == 'need_more_info' and ctx['intent'] != 'unknown' and req) else 0
    return req, need


def ticket_program():
    prog = [Lit('{"status":"'), Enum('status', lambda c: STATUS),
            Lit(',"intent":"'), Enum('intent', _intent_opts),
            Lit(',"department":"'), Enum('department', lambda c: [DEPT_OF[c['intent']]]),
            Lit(',"urgency":"'), Enum('urgency', lambda c: ['low'] if _forced_other(c) else URGENCY),
            Lit(',"slots":{')]
    for i, s in enumerate(SLOT_NAMES):
        prog.append(Lit(('' if i == 0 else ',') + '"%s":' % s))
        prog.append(NullStr('slot:' + s, SLOT_MAXLEN[s]))
    prog += [Lit('},"missing_slots":'), EnumArray('missing_slots', _missing_opts),
             Lit(',"summary":"'), Str('summary', SUMMARY_MAXLEN), Lit('}')]
    return prog


def is_safe_char_string(s):
    return bool(s) and all(c not in '"\\�' and ord(c) >= 0x20 and c != '\x7f' for c in s)


class ParseError(Exception):
    pass


class Automaton:
    """Returns what may come next after a given (valid) prefix."""

    def __init__(self, program=None):
        self.program = program or ticket_program()

    def next(self, text):
        """-> ('choices', [strings]) | ('string', capacity, closing_choices) | ('done',)"""
        pos, ctx = 0, {}
        for seg in self.program:
            rest = text[pos:]
            if isinstance(seg, Lit):
                if rest.startswith(seg.s):
                    pos += len(seg.s)
                    continue
                if seg.s.startswith(rest):
                    return ('choices', [seg.s[len(rest):]])
                raise ParseError('literal mismatch at %d' % pos)
            if isinstance(seg, Enum):
                opts = [o + '"' for o in seg.fn(ctx)]
                full = [o for o in opts if rest.startswith(o)]
                if full:
                    ctx[seg.field] = full[0][:-1]
                    pos += len(full[0])
                    continue
                part = [o[len(rest):] for o in opts if o.startswith(rest)]
                if part:
                    return ('choices', part)
                raise ParseError('enum %s mismatch' % seg.field)
            if isinstance(seg, NullStr):
                if _forced_other(ctx) or _must_be_null(ctx, seg.field):
                    if rest.startswith('null'):
                        ctx[seg.field] = None
                        pos += 4
                        continue
                    if 'null'.startswith(rest):
                        return ('choices', ['null'[len(rest):]])
                    raise ParseError('expected null')
                if rest.startswith('null'):
                    ctx[seg.field] = None
                    pos += 4
                    continue
                if rest == '':
                    return ('choices', ['null', '"'])
                if rest[0] == 'n':
                    if 'null'.startswith(rest):
                        return ('choices', ['null'[len(rest):]])
                    raise ParseError('bad null')
                if rest[0] != '"':
                    raise ParseError('expected string')
                body = rest[1:]
                k = body.find('"')
                if k < 0:
                    if len(body) > seg.maxlen:
                        raise ParseError('string too long')
                    return ('string', seg.maxlen - len(body))
                ctx[seg.field] = body[:k] or None
                pos += k + 2
                continue
            if isinstance(seg, Str):
                k = rest.find('"')
                if k < 0:
                    if len(rest) > seg.maxlen:
                        raise ParseError('string too long')
                    return ('string', seg.maxlen - len(rest))
                ctx[seg.field] = rest[:k]
                pos += k + 1
                continue
            if isinstance(seg, EnumArray):
                opts, need = seg.fn(ctx)
                if rest == '':
                    return ('choices', ['['])
                if rest[0] != '[':
                    raise ParseError('expected [')
                i, chosen = 1, []
                while True:
                    r = rest[i:]
                    remaining = ['"%s"' % o for o in opts if o not in chosen]
                    if not chosen:
                        choices = remaining + ([']'] if need == 0 or not remaining else [])
                    else:
                        choices = [']'] + ([','] if remaining else [])
                        # after ',' we need an item
                    hit = [c for c in choices if r.startswith(c)]
                    if hit:
                        c = hit[0]
                        i += len(c)
                        if c == ']':
                            break
                        if c == ',':
                            r2 = rest[i:]
                            hit2 = [x for x in remaining if r2.startswith(x)]
                            if hit2:
                                chosen.append(hit2[0][1:-1])
                                i += len(hit2[0])
                                continue
                            part = [x[len(r2):] for x in remaining if x.startswith(r2)]
                            if part:
                                return ('choices', part)
                            raise ParseError('array item mismatch')
                        chosen.append(c[1:-1])
                        continue
                    part = [c[len(r):] for c in choices if c.startswith(r)]
                    if part:
                        return ('choices', part)
                    raise ParseError('array mismatch')
                ctx[seg.field] = chosen
                pos += i
                continue
        if text[pos:]:
            raise ParseError('trailing text')
        return ('done',)


class TokenVocab:
    """Token-id <-> decoded-string tables for one tokenizer."""

    def __init__(self, strs, eos_ids):
        self.strs = strs
        self.eos_ids = list(eos_ids)
        self.str2ids = {}
        self.maxlen = 1
        self.safe = []
        for i, s in enumerate(strs):
            if not s:
                continue
            self.str2ids.setdefault(s, []).append(i)
            self.maxlen = max(self.maxlen, len(s))
            if is_safe_char_string(s):
                self.safe.append(i)
        self.quote_ids = self.str2ids.get('"', [])

    @classmethod
    def from_tokenizer(cls, tok, cache_path=None):
        import os
        if cache_path and os.path.exists(cache_path):
            d = json.load(open(cache_path, encoding='utf-8'))
            return cls(d['strs'], d['eos'])
        special = set(tok.all_special_ids) | set(getattr(tok, 'added_tokens_decoder', {}).keys())
        strs = []
        for i in range(len(tok)):
            strs.append('' if i in special else tok.decode([i], clean_up_tokenization_spaces=False))
        eos = {tok.eos_token_id}
        for t in ('<|im_end|>', '<|endoftext|>'):
            tid = tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0:
                eos.add(tid)
        eos.discard(None)
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            json.dump({'strs': strs, 'eos': sorted(eos)}, open(cache_path, 'w', encoding='utf-8'), ensure_ascii=False)
        return cls(strs, sorted(eos))

    def choice_ids(self, choices):
        ids = set()
        for c in choices:
            for k in range(1, min(len(c), self.maxlen) + 1):
                ids.update(self.str2ids.get(c[:k], ()))
        return ids


def allowed_ids(automaton, vocab, text):
    """Pure-python allowed set (used by tests and as reference for the torch version)."""
    st = automaton.next(text)
    if st[0] == 'done':
        return set(vocab.eos_ids)
    if st[0] == 'choices':
        return vocab.choice_ids(st[1])
    cap = st[1]
    return {i for i in vocab.safe if len(vocab.strs[i]) <= cap} | set(vocab.quote_ids)


class TorchProcessor:
    """HF LogitsProcessor (batch size 1)."""

    def __init__(self, vocab, prompt_len, automaton=None):
        import torch
        self.torch = torch
        self.vocab = vocab
        self.prompt_len = prompt_len
        self.auto = automaton or Automaton()
        self._safe = None
        self.forced_steps = 0
        self.steps = 0

    def _tables(self, size, device):
        torch = self.torch
        if self._safe is None or self._safe.shape[0] != size or self._safe.device != device:
            safe = torch.zeros(size, dtype=torch.bool)
            lens = torch.full((size,), 10 ** 6, dtype=torch.long)
            idx = [i for i in self.vocab.safe if i < size]
            safe[idx] = True
            lens[idx] = torch.tensor([len(self.vocab.strs[i]) for i in idx], dtype=torch.long)
            self._safe, self._lens = safe.to(device), lens.to(device)

    def __call__(self, input_ids, scores):
        torch = self.torch
        self.steps += 1
        gen = input_ids[0, self.prompt_len:].tolist()
        text = ''.join(self.vocab.strs[i] if i < len(self.vocab.strs) else '' for i in gen)
        st = self.auto.next(text)
        size = scores.shape[-1]
        allow = torch.zeros(size, dtype=torch.bool, device=scores.device)
        if st[0] == 'done':
            allow[[i for i in self.vocab.eos_ids if i < size]] = True
        elif st[0] == 'choices':
            ids = [i for i in self.vocab.choice_ids(st[1]) if i < size]
            if len(ids) == 1:
                self.forced_steps += 1
            allow[ids] = True
        else:
            self._tables(size, scores.device)
            allow = self._safe & (self._lens <= st[1])
            allow[[i for i in self.vocab.quote_ids if i < size]] = True
        return scores.masked_fill(~allow.unsqueeze(0), float('-inf'))
