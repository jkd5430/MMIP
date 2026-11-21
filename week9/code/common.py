"""Shared helpers: paths, JSON IO, .env, cost model."""
import json
import os
import platform
import sys
from pathlib import Path


def load_env(root):
    p = Path(root) / '.env'
    if not p.exists():
        return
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


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def envf(name, default=None):
    v = os.environ.get(name)
    try:
        return float(v) if v not in (None, '') else default
    except ValueError:
        return default


def energy_cost_twd(args, seconds):
    """Local GPU cost = board power x time x electricity price (assumptions are configurable)."""
    return args.gpu_watts / 1000.0 * seconds / 3600.0 * args.twd_per_kwh


def api_cost_twd(in_tokens, out_tokens):
    pin, pout = envf('GEMINI_USD_PER_M_INPUT'), envf('GEMINI_USD_PER_M_OUTPUT')
    if pin is None or pout is None:
        return None
    return (in_tokens * pin + out_tokens * pout) / 1e6 * envf('USD_TWD', 32.0)


def environment(args):
    info = {'python': sys.version, 'platform': platform.platform(), 'root': str(args.root)}
    for mod in ('torch', 'transformers', 'peft', 'accelerate', 'sklearn', 'numpy', 'PIL'):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, '__version__', 'ok')
        except Exception as e:
            info[mod] = 'missing (%s)' % type(e).__name__
    try:
        import torch
        info['cuda'] = torch.cuda.is_available()
        if info['cuda']:
            info['gpu'] = torch.cuda.get_device_name(0)
            info['capability'] = torch.cuda.get_device_capability(0)
            info['gpu_mem_gb'] = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    except Exception:
        pass
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return info
