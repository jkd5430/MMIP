"""Local models (loaded once, lazily): BGE-M3 dense embedder, BGE re-ranker, CLIP.

All models are read from data/models/<name> (downloaded by `python main.py download`).
"""
import threading

import numpy as np

from .common import DATA

MODELS = DATA / 'models'
_lock = threading.Lock()
_infer_lock = threading.RLock()   # HF fast tokenizers are not thread-safe ("Already borrowed")


def _serial(fn):
    def wrap(*a, **kw):
        with _infer_lock:
            return fn(*a, **kw)
    wrap.__name__ = fn.__name__
    return wrap


_cache = {}


def pick_device(need_gb):
    """The local LLM (LM Studio) shares the 11 GB GPU; put a model on CPU when free memory is too small.
    EMBED_DEVICE=cuda|cpu overrides."""
    import os
    forced = os.environ.get('EMBED_DEVICE')
    if forced:
        return forced
    import torch
    if not torch.cuda.is_available():
        return 'cpu'
    free, _ = torch.cuda.mem_get_info()
    return 'cuda' if free / 2 ** 30 > need_gb else 'cpu'


def _path(name):
    p = MODELS / name
    if not (p / 'config.json').exists():
        raise FileNotFoundError('找不到模型 %s，請先執行 python main.py download' % p)
    return str(p)


class Embedder:
    """BAAI/bge-m3 dense vectors (CLS pooling, L2-normalised). Supports Traditional Chinese well."""

    def __init__(self, name='bge-m3', max_len=512):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.dev = pick_device(1.6)
        self.tok = AutoTokenizer.from_pretrained(_path(name))
        self.model = AutoModel.from_pretrained(_path(name)).eval().to(self.dev)
        if self.dev == 'cuda':
            self.model.half()
        self.max_len = max_len

    @_serial
    def encode(self, texts, batch_size=16, max_len=None):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        # sort by length for speed, restore order afterwards
        order = np.argsort([-len(t) for t in texts])
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = [texts[j] for j in order[i:i + batch_size]]
                enc = self.tok(batch, padding=True, truncation=True, max_length=max_len or self.max_len,
                               return_tensors='pt').to(self.dev)
                h = self.model(**enc).last_hidden_state[:, 0].float()
                out.append(self.torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
        vecs = np.concatenate(out) if out else np.zeros((0, 1024), np.float32)
        res = np.empty_like(vecs)
        res[order] = vecs
        return res.astype(np.float32)


class Reranker:
    """BAAI/bge-reranker-v2-m3 cross-encoder: score(query, passage) -> relevance logit."""

    def __init__(self, name='bge-reranker-v2-m3'):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.dev = pick_device(1.6)
        self.tok = AutoTokenizer.from_pretrained(_path(name))
        self.model = AutoModelForSequenceClassification.from_pretrained(_path(name)).eval().to(self.dev)
        if self.dev == 'cuda':
            self.model.half()

    @_serial
    def score(self, query, passages, batch_size=16):
        scores = []
        with self.torch.no_grad():
            for i in range(0, len(passages), batch_size):
                pairs = [[query, p] for p in passages[i:i + batch_size]]
                enc = self.tok(pairs, padding=True, truncation=True, max_length=512, return_tensors='pt').to(self.dev)
                scores.extend(self.model(**enc).logits.view(-1).float().cpu().tolist())
        return scores


class Clip:
    """openai/clip-vit-base-patch32 for frames (image side) and English visual queries (text side)."""

    def __init__(self, name='clip-vit-base-patch32'):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.dev = pick_device(0.8)
        self.proc = CLIPProcessor.from_pretrained(_path(name))
        self.model = CLIPModel.from_pretrained(_path(name)).eval().to(self.dev)

    @_serial
    def images(self, imgs, batch_size=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                x = self.proc(images=imgs[i:i + batch_size], return_tensors='pt').to(self.dev)
                f = self.model.get_image_features(**x)
                out.append(self.torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 512), np.float32)

    @_serial
    def texts(self, texts):
        with self.torch.no_grad():
            x = self.proc(text=texts, return_tensors='pt', padding=True, truncation=True, max_length=77).to(self.dev)
            f = self.model.get_text_features(**x)
            return self.torch.nn.functional.normalize(f, dim=-1).cpu().numpy().astype(np.float32)


def get(kind):
    """Singletons shared by experiments and the web server."""
    with _lock:
        if kind not in _cache:
            _cache[kind] = {'embed': Embedder, 'rerank': Reranker, 'clip': Clip}[kind]()
        return _cache[kind]
