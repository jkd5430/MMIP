"""Shared helpers: paths, JSON IO, .env, unicode-safe image IO, Traditional-Chinese conversion."""
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
OUT = RESULTS / 'outputs'          # every image / audio file a tool produces
WEEK10 = ROOT.parent / 'week10'    # reuse the Whisper model downloaded in week 10


def load_env(root=ROOT):
    """Read week12/.env; fall back to week10/.env for the Gemini key so it is not copied around."""
    for p in (Path(root) / '.env', WEEK10 / '.env'):
        if not p.exists():
            continue
        for line in p.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding='utf-8')


def read_json(path, default=None):
    path = Path(path)
    if not path.exists() and default is not None:
        return default
    return json.loads(path.read_text(encoding='utf-8'))


def rel(p):
    """Path relative to week12/ with forward slashes (what the LLM and the report see)."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def resolve(p):
    """Accept paths relative to week12/, to data/ or absolute."""
    p = Path(str(p).strip().strip('"').strip("'"))
    if p.is_absolute():
        return p
    for base in (ROOT, DATA, OUT):
        if (base / p).exists():
            return base / p
    return ROOT / p


# OpenCV cannot open non-ASCII paths on Windows (this folder name is Chinese), so go through numpy buffers.
def imread(path, flags=None):
    import cv2
    import numpy as np
    p = resolve(path)
    if not p.exists():
        # a precise error lets the ReAct agent fix its own path on the next step
        name = Path(str(path)).name
        cands = [rel(x) for base in (DATA, OUT) for x in base.rglob(name)][:3] if name else []
        hint = '；你要的可能是：%s' % '、'.join(cands) if cands else '；請使用工具回傳的 path'
        raise FileNotFoundError('找不到影像 %s%s' % (path, hint))
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR if flags is None else flags)
    if img is None:
        raise ValueError('無法讀取影像：%s' % path)
    return img


def imwrite(path, img, quality=90):
    import cv2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or '.jpg'
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in ('.jpg', '.jpeg') else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError('無法寫出影像：%s' % path)
    buf.tofile(str(path))
    return path


_cc = None


def to_tw(text):
    """Simplified -> Traditional (Taiwan): Whisper and some APIs return simplified Chinese."""
    global _cc
    if _cc is None:
        try:
            import opencc
            _cc = opencc.OpenCC('s2twp')
        except Exception:
            _cc = False
    return _cc.convert(text) if _cc else text


def environment():
    info = {'python': sys.version, 'platform': platform.platform()}
    for mod in ('torch', 'transformers', 'numpy', 'cv2', 'PIL', 'imageio_ffmpeg', 'opencc'):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, '__version__', 'ok')
        except Exception as e:
            info[mod] = 'missing (%s)' % type(e).__name__
    try:
        import torch
        info['cuda'] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info['gpu'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    from . import llm
    info['models'] = {k: llm.describe(k) for k in llm.MODELS}
    return info


_ssl = None


def ssl_context():
    """The Windows certificate store has an entry Python 3.8 cannot parse (ASN1 NOT_ENOUGH_DATA): use certifi."""
    global _ssl
    if _ssl is None:
        import ssl
        try:
            import certifi
            _ssl = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            _ssl = ssl.create_default_context()
    return _ssl


def urlopen(req, timeout=30):
    import urllib.request
    return urllib.request.urlopen(req, timeout=timeout, context=ssl_context())
