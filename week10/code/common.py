"""Shared helpers: paths, JSON IO, .env, cost model, Traditional-Chinese conversion."""
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'


def load_env(root=ROOT):
    p = Path(root) / '.env'
    if not p.exists():
        return
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def setup_hf(hf_home=None):
    os.environ.setdefault('HF_HOME', str(hf_home or (DATA / 'huggingface')))
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def envf(name, default=None):
    v = os.environ.get(name)
    try:
        return float(v) if v not in (None, '') else default
    except ValueError:
        return default


def api_cost_twd(in_tokens, out_tokens):
    if (os.environ.get('LLM_BACKEND') or 'local').lower() == 'local':
        return 0.0
    pin, pout = envf('GEMINI_USD_PER_M_INPUT'), envf('GEMINI_USD_PER_M_OUTPUT')
    if pin is None or pout is None:
        return None
    return (in_tokens * pin + out_tokens * pout) / 1e6 * envf('USD_TWD', 32.0)


_cc = None


def to_tw(text):
    """Simplified -> Traditional (Taiwan). Whisper and some wiki variants return simplified text."""
    global _cc
    if _cc is None:
        try:
            import opencc
            _cc = opencc.OpenCC('s2twp')
        except Exception:
            _cc = False
    return _cc.convert(text) if _cc else text


def device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def environment():
    info = {'python': sys.version, 'platform': platform.platform(), 'root': str(ROOT)}
    for mod in ('torch', 'transformers', 'numpy', 'sklearn', 'networkx', 'cv2', 'fitz', 'imageio_ffmpeg'):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, '__version__', getattr(m, 'VersionBind', 'ok'))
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
    info['gemini'] = llm.available()
    info['llm_backend'] = llm.backend()
    info['gemini_model'] = llm.model_name()
    return info
