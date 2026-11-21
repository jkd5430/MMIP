"""Structured-output spec for the NovaHome after-sales routing node (Week 9, Part 1).

The router reads the current conversation segment (text + images) and emits ONE ticket JSON.
Every experiment (A/B/C/D) must produce exactly this structure, so they can be compared fairly.
"""
import json
import re

STATUS = ['ready', 'need_more_info', 'out_of_scope', 'blocked']
INTENTS = [
    'repair_error_code', 'repair_malfunction',
    'logistics_delay', 'logistics_damaged',
    'billing_payment_failed', 'billing_refund', 'billing_invoice',
    'installation_booking', 'product_inquiry', 'complaint',
    'unknown', 'other',
]
DEPARTMENTS = ['repair', 'logistics', 'billing', 'installation', 'product_info', 'human_agent', 'none']
URGENCY = ['low', 'medium', 'high']
SLOT_NAMES = ['order_id', 'product_model', 'error_code']
SLOT_MAXLEN = {'order_id': 20, 'product_model': 24, 'error_code': 10}
SUMMARY_MAXLEN = 60

DEPT_OF = {
    'repair_error_code': 'repair', 'repair_malfunction': 'repair',
    'logistics_delay': 'logistics', 'logistics_damaged': 'logistics',
    'billing_payment_failed': 'billing', 'billing_refund': 'billing', 'billing_invoice': 'billing',
    'installation_booking': 'installation', 'product_inquiry': 'product_info',
    'complaint': 'human_agent', 'unknown': 'none', 'other': 'none',
}
REQUIRED_SLOTS = {
    'repair_error_code': ['product_model', 'error_code'],
    'repair_malfunction': ['product_model'],
    'logistics_delay': ['order_id'],
    'logistics_damaged': ['order_id'],
    'billing_payment_failed': ['order_id'],
    'billing_refund': ['order_id'],
    'billing_invoice': ['order_id'],
    'installation_booking': ['order_id'],
    'product_inquiry': ['product_model'],
    'complaint': [], 'unknown': [], 'other': [],
}
INTENT_ZH = {
    'repair_error_code': '故障代碼報修', 'repair_malfunction': '故障報修',
    'logistics_delay': '配送延遲', 'logistics_damaged': '運送損壞/錯件',
    'billing_payment_failed': '付款失敗', 'billing_refund': '退貨退款', 'billing_invoice': '發票問題',
    'installation_booking': '安裝預約', 'product_inquiry': '產品諮詢', 'complaint': '客訴/真人',
    'unknown': '需求未明', 'other': '非服務範圍',
}
DEPT_ZH = {
    'repair': '維修中心', 'logistics': '物流配送組', 'billing': '帳務退款組',
    'installation': '安裝排程組', 'product_info': '產品顧問', 'human_agent': '真人客服主管', 'none': '（不分流）',
}
SLOT_ZH = {'order_id': '訂單編號', 'product_model': '產品型號', 'error_code': '面板錯誤代碼'}

KEY_ORDER = ['status', 'intent', 'department', 'urgency', 'slots', 'missing_slots', 'summary']

# JSON Schema (draft 2020-12 subset) – used for validation and shown in the prompt / docs.
JSON_SCHEMA = {
    'type': 'object',
    'additionalProperties': False,
    'required': KEY_ORDER,
    'properties': {
        'status': {'type': 'string', 'enum': STATUS},
        'intent': {'type': 'string', 'enum': INTENTS},
        'department': {'type': 'string', 'enum': DEPARTMENTS},
        'urgency': {'type': 'string', 'enum': URGENCY},
        'slots': {
            'type': 'object', 'additionalProperties': False, 'required': SLOT_NAMES,
            'properties': {s: {'type': ['string', 'null'], 'maxLength': SLOT_MAXLEN[s]} for s in SLOT_NAMES},
        },
        'missing_slots': {'type': 'array', 'items': {'type': 'string', 'enum': SLOT_NAMES}, 'uniqueItems': True},
        'summary': {'type': 'string', 'maxLength': SUMMARY_MAXLEN},
    },
}


def dumps(ticket):
    """Compact, key-ordered JSON – the exact target string used by SFT and constrained decoding."""
    ordered = {k: ticket[k] for k in KEY_ORDER if k in ticket}
    if 'slots' in ordered:
        ordered['slots'] = {s: ordered['slots'].get(s) for s in SLOT_NAMES}
    return json.dumps(ordered, ensure_ascii=False, separators=(',', ':'))


def extract_json(text):
    """Lenient: return the first balanced {...} block in text, or None."""
    if text is None:
        return None
    start = text.find('{')
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == '\\':
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except ValueError:
                        break
        start = text.find('{', start + 1)
    return None


def schema_errors(obj):
    """Return a list of schema violations (empty list == valid). No external dependency."""
    errs = []
    if not isinstance(obj, dict):
        return ['root is not an object']
    keys = set(obj)
    for k in KEY_ORDER:
        if k not in keys:
            errs.append('missing key %s' % k)
    for k in keys - set(KEY_ORDER):
        errs.append('unexpected key %s' % k)
    for k, allowed in (('status', STATUS), ('intent', INTENTS), ('department', DEPARTMENTS), ('urgency', URGENCY)):
        if k in obj and obj[k] not in allowed:
            errs.append('%s=%r not in enum' % (k, obj[k]))
    slots = obj.get('slots')
    if 'slots' in obj:
        if not isinstance(slots, dict):
            errs.append('slots not object')
        else:
            for s in SLOT_NAMES:
                if s not in slots:
                    errs.append('slots.%s missing' % s)
                elif slots[s] is not None and not isinstance(slots[s], str):
                    errs.append('slots.%s not string/null' % s)
                elif isinstance(slots[s], str) and len(slots[s]) > SLOT_MAXLEN[s]:
                    errs.append('slots.%s too long' % s)
            for s in set(slots) - set(SLOT_NAMES):
                errs.append('unexpected slot %s' % s)
    ms = obj.get('missing_slots')
    if 'missing_slots' in obj:
        if not isinstance(ms, list):
            errs.append('missing_slots not array')
        else:
            if any(m not in SLOT_NAMES for m in ms):
                errs.append('missing_slots has unknown name')
            if len(set(map(str, ms))) != len(ms):
                errs.append('missing_slots not unique')
    if 'summary' in obj:
        if not isinstance(obj['summary'], str):
            errs.append('summary not string')
        elif len(obj['summary']) > SUMMARY_MAXLEN:
            errs.append('summary too long')
    return errs


def consistency_errors(t):
    """Business-rule consistency on top of the schema (only meaningful when schema-valid)."""
    errs = []
    if t['department'] != DEPT_OF[t['intent']]:
        errs.append('department does not match intent')
    if t['status'] in ('out_of_scope', 'blocked') and t['intent'] != 'other':
        errs.append('out_of_scope/blocked must use intent=other')
    if t['intent'] == 'other' and t['status'] not in ('out_of_scope', 'blocked'):
        errs.append('intent=other requires out_of_scope/blocked')
    if t['status'] == 'ready' and (t['missing_slots'] or t['intent'] == 'unknown'):
        errs.append('ready but slots missing / intent unknown')
    if t['status'] == 'need_more_info' and not t['missing_slots'] and t['intent'] != 'unknown':
        errs.append('need_more_info without missing slots')
    for m in t['missing_slots']:
        if t['slots'].get(m):
            errs.append('slot %s both filled and missing' % m)
        if m not in REQUIRED_SLOTS[t['intent']]:
            errs.append('slot %s not required for intent' % m)
    return errs


def check(raw_text):
    """Full structural check of a raw model output string."""
    out = {'strict_json': False, 'lenient_json': False, 'schema_valid': False, 'consistent': False,
           'ticket': None, 'errors': []}
    try:
        obj = json.loads(raw_text.strip())
        out['strict_json'] = True
    except (ValueError, AttributeError):
        obj = extract_json(raw_text)
    if obj is None:
        out['errors'] = ['no parseable JSON']
        return out
    out['lenient_json'] = True
    errs = schema_errors(obj)
    if errs:
        out['errors'] = errs
        return out
    out['schema_valid'] = True
    out['ticket'] = obj
    errs = consistency_errors(obj)
    out['errors'] = errs
    out['consistent'] = not errs
    return out


SLOT_PATTERNS = {
    'order_id': re.compile(r'(?<![A-Za-z0-9])(NH\d{12})(?![0-9])', re.I),
    'product_model': re.compile(r'(?<![A-Za-z0-9])(NH-(?:AC|WM|RF|DH|AP|RC)\d{4}[A-Z]?)(?![A-Za-z0-9])', re.I),
    'error_code': re.compile(r'(?<![A-Za-z0-9\-])([EFH]\d{1,2})(?![0-9])'),
}


def normalize_slot(name, value):
    if value is None:
        return None
    v = str(value).strip().upper().replace(' ', '')
    if not v or v in ('NULL', 'NONE', 'N/A'):
        return None
    m = SLOT_PATTERNS[name].search(v)
    return m.group(1).upper() if m else v


def finalize(intent, urgency, slots, status=None, summary=''):
    """Build a fully consistent ticket from (intent, urgency, slots); used for labels and System One."""
    slots = {s: normalize_slot(s, slots.get(s)) for s in SLOT_NAMES}
    if status in ('out_of_scope', 'blocked'):
        intent = 'other'
        slots = {s: None for s in SLOT_NAMES}
    missing = [s for s in REQUIRED_SLOTS[intent] if not slots.get(s)]
    if status not in ('out_of_scope', 'blocked'):
        status = 'need_more_info' if (missing or intent == 'unknown') else 'ready'
    else:
        missing = []
    return {'status': status, 'intent': intent, 'department': DEPT_OF[intent], 'urgency': urgency,
            'slots': slots, 'missing_slots': missing, 'summary': summary[:SUMMARY_MAXLEN]}


def template_summary(t):
    if t['status'] == 'blocked':
        return '偵測到可疑指令，已阻擋'
    if t['status'] == 'out_of_scope':
        return '非售後服務範圍問題'
    parts = [INTENT_ZH[t['intent']]]
    for s in SLOT_NAMES:
        if t['slots'].get(s):
            parts.append('%s %s' % (SLOT_ZH[s], t['slots'][s]))
    return '；'.join(parts)[:SUMMARY_MAXLEN]


SCHEMA_DOC = """{
  "status": "ready | need_more_info | out_of_scope | blocked",
  "intent": "%s",
  "department": "%s",
  "urgency": "low | medium | high",
  "slots": {"order_id": "NH+12位數字 或 null", "product_model": "如 NH-AC2301 或 null", "error_code": "面板代碼如 E4 或 null"},
  "missing_slots": ["該意圖必要但尚未取得的 slot 名稱"],
  "summary": "60 字內繁體中文摘要"
}""" % (' | '.join(INTENTS), ' | '.join(DEPARTMENTS))
