"""Optional API variants: Exp A-api (prompt only) and Exp C-api (provider-side constrained decoding
via responseSchema). Needs GEMINI_API_KEY / GEMINI_MODEL in .env; skipped automatically otherwise."""
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

from . import images as imgs
from .prompts import transcript_items
from .schema import DEPARTMENTS, INTENTS, KEY_ORDER, SLOT_NAMES, STATUS, URGENCY

URL = 'https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'


def _ssl_context():
    """Python 3.8 on Windows can crash in load_default_certs() when the Windows certificate store holds a
    malformed certificate (ssl.SSLError ASN1 NOT_ENOUGH_DATA). Prefer certifi's CA bundle when available."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

RESPONSE_SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'status': {'type': 'STRING', 'enum': STATUS},
        'intent': {'type': 'STRING', 'enum': INTENTS},
        'department': {'type': 'STRING', 'enum': DEPARTMENTS},
        'urgency': {'type': 'STRING', 'enum': URGENCY},
        'slots': {'type': 'OBJECT', 'properties': {s: {'type': 'STRING', 'nullable': True} for s in SLOT_NAMES},
                  'required': SLOT_NAMES, 'propertyOrdering': SLOT_NAMES},
        'missing_slots': {'type': 'ARRAY', 'items': {'type': 'STRING', 'enum': SLOT_NAMES}},
        'summary': {'type': 'STRING'},
    },
    'required': KEY_ORDER, 'propertyOrdering': KEY_ORDER,
}


def available():
    return bool(os.environ.get('GEMINI_API_KEY')) and bool(os.environ.get('GEMINI_MODEL')) \
        and 'replace_with' not in os.environ.get('GEMINI_API_KEY', '')


class GeminiRouter:
    def __init__(self, system, constrained, max_images=4, timeout=60):
        self.key = os.environ['GEMINI_API_KEY']
        self.model = os.environ['GEMINI_MODEL']
        self.system, self.constrained, self.max_images, self.timeout = system, constrained, max_images, timeout
        self.ctx = _ssl_context()

    def predict(self, turns, spotlight=False):
        parts = []
        for kind, v in transcript_items(turns, spotlight=spotlight, max_images=self.max_images):
            if kind == 'text':
                parts.append({'text': v})
            else:
                buf = io.BytesIO()
                imgs.load(v).save(buf, format='PNG')
                parts.append({'inline_data': {'mime_type': 'image/png', 'data': base64.b64encode(buf.getvalue()).decode()}})
        cfg = {'temperature': 0}
        if self.constrained:
            cfg.update({'responseMimeType': 'application/json', 'responseSchema': RESPONSE_SCHEMA})
        body = {'systemInstruction': {'parts': [{'text': self.system}]},
                'contents': [{'role': 'user', 'parts': parts}], 'generationConfig': cfg}
        req = urllib.request.Request(URL % self.model, data=json.dumps(body).encode('utf-8'),
                                     headers={'Content-Type': 'application/json', 'x-goog-api-key': self.key})
        t0 = time.perf_counter()
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout, context=self.ctx) as r:
                    resp = json.loads(r.read().decode('utf-8'))
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503) and attempt < 2:
                    time.sleep(2 ** attempt * 3)
                    continue
                return {'raw': '', 'latency_s': time.perf_counter() - t0, 'in_tokens': 0, 'out_tokens': 0,
                        'error': 'HTTP %d %s' % (e.code, e.read()[:300])}
        lat = time.perf_counter() - t0
        try:
            text = ''.join(p.get('text', '') for p in resp['candidates'][0]['content']['parts'])
        except (KeyError, IndexError):
            text = ''
        u = resp.get('usageMetadata', {})
        return {'raw': text, 'latency_s': lat, 'in_tokens': u.get('promptTokenCount', 0),
                'out_tokens': u.get('candidatesTokenCount', 0) + u.get('thoughtsTokenCount', 0)}
