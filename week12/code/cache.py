"""Semantic answer cache (the third cache layer of HW2 advanced).

Layer 1  tool cache      registry.Registry.call(use_cache=True)  — same tool + same args + same input files
Layer 2  LLM cache       llm.chat(cache=True)                     — byte-identical prompt
Layer 3  semantic cache  this file                                — a *similar* question was already answered

The semantic layer embeds the question with nomic-embed-text (LM Studio) and returns the stored answer when the
cosine similarity is above a threshold. It is the only layer that can return a wrong answer (a question that is
worded alike but asks something different), which the experiment measures with "near-miss" questions.
"""
import math

from . import llm
from .common import DATA, read_json, save_json

PATH = DATA / 'cache' / 'semantic.json'


def _cos(a, b):
    num = sum(x * y for x, y in zip(a, b))
    return num / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) + 1e-12)


class SemanticCache:
    def __init__(self, threshold=0.92, path=PATH, persist=True):
        self.threshold, self.path, self.persist = threshold, path, persist
        self.items = read_json(path, []) if persist and path.exists() else []

    def _emb(self, q):
        return llm.embed(['search_query: ' + q])[0]

    def lookup(self, question):
        if not self.items:
            return None
        e = self._emb(question)
        best = max(self.items, key=lambda it: _cos(e, it['emb']))
        sim = _cos(e, best['emb'])
        if sim >= self.threshold:
            return {'similarity': round(sim, 4), 'matched_question': best['question'], 'final': best['final'],
                    'files': best.get('files', [])}
        return None

    def best(self, question):
        e = self._emb(question)
        return max((round(_cos(e, it['emb']), 4), it['question']) for it in self.items) if self.items else None

    def add(self, question, trace):
        self.items.append({'question': question, 'emb': self._emb(question), 'final': trace['final'],
                           'files': trace.get('files', [])})
        if self.persist:
            save_json(self.path, self.items)

    def clear(self):
        self.items = []
        if self.path.exists():
            self.path.unlink()
