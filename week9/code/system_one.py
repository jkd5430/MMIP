"""Exp D: "System One" router – fast shallow classifiers instead of a generative model.

text  : character 1–3-gram TF-IDF of the user turns (works for Chinese without a tokenizer)
image : CLIP ViT-B/32 image embedding (mean over the images in the segment); `simple` = colour
        histogram + thumbnail fallback when torch/CLIP is unavailable
heads : LogisticRegression for route (intent / out_of_scope / blocked) and urgency
slots : regular expressions over the user text (last mention wins, so corrections are honoured)
The ticket is then assembled by schema.finalize(), so the JSON is valid by construction.
"""
import pickle
import time
from pathlib import Path

import numpy as np

from . import data
from . import images as imgs
from .common import energy_cost_twd, save_json
from .schema import SLOT_NAMES, SLOT_PATTERNS, dumps, finalize, template_summary


class ImageEncoder:
    def __init__(self, kind='clip', device='auto', model_name='openai/clip-vit-base-patch32'):
        self.kind = kind
        if kind == 'clip':
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
                self.torch = torch
                self.device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
                self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
                self.proc = CLIPProcessor.from_pretrained(model_name)
                self.dim = self.model.config.projection_dim
            except Exception as e:  # torch / weights missing -> documented fallback
                print('[system_one] CLIP unavailable (%s: %s); using simple image features' % (type(e).__name__, e))
                self.kind = 'simple'
        if self.kind == 'simple':
            self.dim = 64 + 192 + 1

    def encode(self, paths):
        if not paths:
            return np.zeros(self.dim + 1, dtype=np.float32)
        if self.kind == 'clip':
            pil = [imgs.load(p) for p in paths]
            with self.torch.no_grad():
                x = self.proc(images=pil, return_tensors='pt').to(self.device)
                f = self.model.get_image_features(**x)
                f = f / f.norm(dim=-1, keepdim=True)
            v = f.mean(0).cpu().numpy().astype(np.float32)
        else:
            vs = []
            for p in paths:
                im = imgs.load(p).resize((64, 48))
                a = np.asarray(im, dtype=np.float32) / 255.0
                q = np.clip((a * 4).astype(int), 0, 3)
                hist = np.bincount((q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]).ravel(), minlength=64) / (64 * 48)
                g = np.asarray(im.convert('L').resize((16, 12)), dtype=np.float32).ravel() / 255.0
                edges = np.abs(np.diff(a.mean(-1), axis=1)).mean()
                vs.append(np.concatenate([hist, g, [edges]]))
            v = np.mean(vs, 0).astype(np.float32)
        return np.concatenate([v, [1.0]]).astype(np.float32)  # last dim = "has image" flag


def user_text(turns):
    return '\n'.join(t['text'] for t in turns if t['role'] == 'user' and t.get('text'))


def extract_slots(turns):
    slots = {s: None for s in SLOT_NAMES}
    for t in turns:
        if t['role'] != 'user':
            continue
        for s in SLOT_NAMES:
            found = SLOT_PATTERNS[s].findall(t.get('text') or '')
            if found:
                slots[s] = found[-1].upper()
    return slots


def route_label(ticket):
    return ticket['status'] if ticket['status'] in ('out_of_scope', 'blocked') else ticket['intent']


class SystemOne:
    def __init__(self, image_kind='clip', device='auto'):
        self.image_kind = image_kind
        self.device = device
        self.enc = None

    def _ensure_encoder(self):
        if self.enc is None:
            self.enc = ImageEncoder(self.image_kind, self.device)

    def features(self, turns_list):
        from scipy.sparse import csr_matrix, hstack
        self._ensure_encoder()
        X_t = self.tfidf.transform([user_text(t) for t in turns_list])
        X_i = np.stack([self.enc.encode([p for t in turns for p in t.get('images', [])]) for turns in turns_list])
        return hstack([X_t, csr_matrix(X_i * self.img_weight)]).tocsr()

    def fit(self, turns_list, tickets, img_weight=1.0):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self._ensure_encoder()
        self.img_weight = img_weight
        self.tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), sublinear_tf=True, min_df=1)
        self.tfidf.fit([user_text(t) for t in turns_list])
        X = self.features(turns_list)
        self.route = LogisticRegression(max_iter=4000, C=8.0, class_weight='balanced')
        self.route.fit(X, [route_label(t) for t in tickets])
        self.urg = LogisticRegression(max_iter=4000, C=8.0, class_weight='balanced')
        self.urg.fit(X, [t['urgency'] for t in tickets])
        self.image_kind = self.enc.kind
        return self

    def predict(self, turns):
        t0 = time.perf_counter()
        X = self.features([turns])
        route = self.route.predict(X)[0]
        proba = float(self.route.predict_proba(X).max())
        urg = self.urg.predict(X)[0]
        if route in ('out_of_scope', 'blocked'):
            t = finalize('other', 'low', {}, status=route)
        else:
            t = finalize(route, urg, extract_slots(turns))
        t['summary'] = template_summary(t)
        return {'raw': dumps(t), 'latency_s': time.perf_counter() - t0, 'in_tokens': 0, 'out_tokens': 0,
                'confidence': proba}

    def save(self, path):
        enc, self.enc = self.enc, None
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        self.enc = enc

    @staticmethod
    def load(path, device='auto'):
        with open(path, 'rb') as f:
            m = pickle.load(f)
        m.device = device
        m.enc = None
        return m


def resolve_turns(root, sample):
    return [{'role': t['role'], 'text': t['text'],
             'images': [str(data.image_path(root, sample, n)) for n in t['images']]} for t in sample['turns']]


def train(args):
    root = args.root
    out_dir = args.output_dir / 'exp_d_system_one'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = data.load_split(root, 'train')
    val = data.load_split(root, 'val')
    if args.limit:
        rows, val = rows[:args.limit], val[:max(4, args.limit // 4)]
    t0 = time.time()
    model = SystemOne(args.image_encoder, args.device)
    model.fit([resolve_turns(root, r) for r in rows], [r['ticket'] for r in rows])
    train_s = time.time() - t0
    correct = 0
    for r in val:
        pred = model.predict(resolve_turns(root, r))
        import json
        correct += route_label(json.loads(pred['raw'])) == route_label(r['ticket'])
    model.save(out_dir / 'system_one.pkl')
    meta = {'image_encoder': model.image_kind, 'train_samples': len(rows), 'train_seconds': train_s,
            'val_route_accuracy': correct / max(1, len(val)),
            'train_energy_cost_twd': energy_cost_twd(args, train_s), 'limit': args.limit}
    save_json(out_dir / 'train_meta.json', meta)
    print(meta)
    # scope classifier for the chatbot (single utterance: in_scope / out_of_scope / blocked)
    from .guard import train_scope_classifier
    train_scope_classifier(args, rows)
    return meta
