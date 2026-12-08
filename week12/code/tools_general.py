"""HW1 — five general-purpose functions (no image processing, so HW2's functions are different).

1 get_current_time   local time of a city / IANA time zone              (pytz, offline)
2 get_weather        current weather + today/tomorrow forecast          (Open-Meteo, free, no key)
3 search_wikipedia   short Traditional-Chinese summary of a topic       (Wikipedia REST API)
4 calculator         safe arithmetic with math functions               (Python AST, offline)
5 convert_currency   live exchange rate and converted amount           (open.er-api.com, free, no key)
"""
import ast
import json
import math
import operator
import urllib.parse
import urllib.request
from datetime import datetime

from .common import to_tw, urlopen

UA = {'User-Agent': 'MMIP-course-agent/1.0 (educational homework)'}


def _get(url, timeout=15):
    req = urllib.request.Request(url, headers=UA)
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


# ----------------------------------------------------------------------------------------- 1 time
CITY_TZ = {'台北': 'Asia/Taipei', '臺北': 'Asia/Taipei', 'taipei': 'Asia/Taipei', '台南': 'Asia/Taipei',
           '臺南': 'Asia/Taipei', '高雄': 'Asia/Taipei', '東京': 'Asia/Tokyo', 'tokyo': 'Asia/Tokyo',
           '大阪': 'Asia/Tokyo', '首爾': 'Asia/Seoul', 'seoul': 'Asia/Seoul', '香港': 'Asia/Hong_Kong',
           '新加坡': 'Asia/Singapore', '曼谷': 'Asia/Bangkok', '倫敦': 'Europe/London', 'london': 'Europe/London',
           '巴黎': 'Europe/Paris', 'paris': 'Europe/Paris', '柏林': 'Europe/Berlin', '紐約': 'America/New_York',
           'new york': 'America/New_York', '洛杉磯': 'America/Los_Angeles', '舊金山': 'America/Los_Angeles',
           '雪梨': 'Australia/Sydney', 'sydney': 'Australia/Sydney', 'utc': 'UTC'}
WEEKDAY = '一二三四五六日'


def get_current_time(location='Asia/Taipei'):
    import pytz
    loc = str(location).strip()
    tz_name = CITY_TZ.get(loc.lower(), CITY_TZ.get(loc, loc))
    if tz_name not in pytz.all_timezones_set:
        cand = [z for z in pytz.all_timezones if loc.lower().replace(' ', '_') in z.lower()]
        if not cand:
            return {'error': '找不到時區「%s」。請用城市名（如 東京）或 IANA 時區（如 Asia/Tokyo）' % location}
        tz_name = cand[0]
    now = datetime.now(pytz.timezone(tz_name))
    off = now.utcoffset().total_seconds() / 3600
    return {'location': location, 'timezone': tz_name, 'datetime': now.strftime('%Y-%m-%d %H:%M:%S'),
            'weekday': '星期' + WEEKDAY[now.weekday()], 'utc_offset': 'UTC%+g' % off}


# -------------------------------------------------------------------------------------- 2 weather
WMO = {0: '晴', 1: '大致晴朗', 2: '局部多雲', 3: '陰', 45: '霧', 48: '霧凇', 51: '毛毛雨', 53: '毛毛雨', 55: '濃毛毛雨',
       61: '小雨', 63: '中雨', 65: '大雨', 71: '小雪', 73: '中雪', 75: '大雪', 80: '陣雨', 81: '中陣雨', 82: '強陣雨',
       95: '雷雨', 96: '雷雨伴冰雹', 99: '強雷雨伴冰雹'}


def _geocode(city):
    q = urllib.parse.quote(str(city).strip())
    r = _get('https://geocoding-api.open-meteo.com/v1/search?name=%s&count=1&language=zh' % q)
    if not r.get('results'):
        alias = {'台北': 'Taipei', '臺北': 'Taipei', '台南': 'Tainan', '臺南': 'Tainan', '台中': 'Taichung'}
        if city in alias:
            return _geocode(alias[city])
        return None
    return r['results'][0]


def get_weather(city):
    g = _geocode(city)
    if g is None:
        return {'error': '找不到城市「%s」，請換成常見城市名稱' % city}
    url = ('https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s&timezone=auto&forecast_days=2'
           '&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code'
           '&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code'
           % (g['latitude'], g['longitude']))
    r = _get(url)
    c, d = r['current'], r['daily']
    return {'city': to_tw(g.get('name', city)), 'country': to_tw(g.get('country', '')),
            'observed_at': c['time'], 'temperature_c': c['temperature_2m'],
            'feels_like_c': c['apparent_temperature'], 'humidity_pct': c['relative_humidity_2m'],
            'wind_kmh': c['wind_speed_10m'], 'condition': WMO.get(c['weather_code'], str(c['weather_code'])),
            'today': {'max_c': d['temperature_2m_max'][0], 'min_c': d['temperature_2m_min'][0],
                      'rain_prob_pct': d['precipitation_probability_max'][0]},
            'tomorrow': {'max_c': d['temperature_2m_max'][1], 'min_c': d['temperature_2m_min'][1],
                         'rain_prob_pct': d['precipitation_probability_max'][1],
                         'condition': WMO.get(d['weather_code'][1], str(d['weather_code'][1]))}}


# ------------------------------------------------------------------------------------ 3 wikipedia
def search_wikipedia(query, lang='zh'):
    lang = 'zh' if str(lang).lower().startswith('zh') else str(lang)
    base = 'https://%s.wikipedia.org' % lang
    s = _get(base + '/w/api.php?action=query&list=search&format=json&srlimit=3&srsearch='
             + urllib.parse.quote(str(query)))
    hits = s.get('query', {}).get('search', [])
    if not hits:
        return {'error': '維基百科找不到「%s」' % query}
    title = hits[0]['title']
    req = urllib.request.Request(base + '/api/rest_v1/page/summary/' + urllib.parse.quote(title.replace(' ', '_')),
                                 headers=dict(UA, **{'Accept-Language': 'zh-TW'}))
    with urlopen(req, timeout=15) as r:
        p = json.loads(r.read().decode('utf-8'))
    text = to_tw(p.get('extract', ''))
    return {'title': to_tw(p.get('title', title)), 'summary': text[:700],
            'url': p.get('content_urls', {}).get('desktop', {}).get('page', ''),
            'other_results': [to_tw(h['title']) for h in hits[1:]]}


# ----------------------------------------------------------------------------------- 4 calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {k: getattr(math, k) for k in ('sqrt', 'sin', 'cos', 'tan', 'log', 'log10', 'exp', 'floor', 'ceil',
                                        'radians', 'degrees')}
_FUNCS.update({'abs': abs, 'round': round, 'min': min, 'max': max})
_CONST = {'pi': math.pi, 'e': math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Num):  # Python 3.7
        return node.n
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONST:
        return _CONST[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError('不支援的運算：%s' % ast.dump(node)[:80])


def calculator(expression):
    expr = str(expression).replace('×', '*').replace('÷', '/').replace('^', '**').replace(',', '')
    try:
        v = _eval(ast.parse(expr, mode='eval'))
    except ZeroDivisionError:
        return {'error': '除以零'}
    except (SyntaxError, ValueError) as e:
        return {'error': '無法計算「%s」：%s。只接受數字、+-*/**%%、括號與 sqrt/log/round 等函數' % (expression, e)}
    if isinstance(v, float):
        v = round(v, 6)
    return {'expression': expression, 'result': v}


# ------------------------------------------------------------------------------------- 5 currency
def convert_currency(amount, from_currency, to_currency):
    f, t = str(from_currency).upper().strip(), str(to_currency).upper().strip()
    alias = {'NT': 'TWD', 'NTD': 'TWD', '台幣': 'TWD', '新台幣': 'TWD', '日圓': 'JPY', '日幣': 'JPY', '美元': 'USD',
             '美金': 'USD', '歐元': 'EUR', '韓元': 'KRW', '人民幣': 'CNY', 'RMB': 'CNY'}
    f, t = alias.get(f, f), alias.get(t, t)
    try:
        amount = float(str(amount).replace(',', ''))
    except ValueError:
        return {'error': 'amount 必須是數字'}
    r = _get('https://open.er-api.com/v6/latest/' + urllib.parse.quote(f))
    if r.get('result') != 'success' or t not in r.get('rates', {}):
        return {'error': '不支援的幣別：%s → %s（請用 ISO 代碼，如 TWD、JPY、USD）' % (f, t)}
    rate = r['rates'][t]
    return {'amount': amount, 'from': f, 'to': t, 'rate': rate, 'converted': round(amount * rate, 2),
            'rate_updated': r.get('time_last_update_utc', '')}


def tools():
    from .registry import Tool
    return [
        Tool('get_current_time', get_current_time, '查詢某城市或時區的目前日期、時間與星期。',
             {'location': '城市名（如 東京、倫敦）或 IANA 時區（如 Asia/Tokyo）'}, number=1, cacheable=False),
        Tool('get_weather', get_weather, '查詢城市的即時天氣（氣溫°C、體感、濕度、風速、天氣狀況）以及今天、明天的最高/最低溫與降雨機率。',
             {'city': '城市名稱，如 台北、東京'}, number=2),
        Tool('search_wikipedia', search_wikipedia, '在維基百科搜尋主題，回傳繁體中文摘要（可查建築高度、人物、歷史等事實）。',
             {'query': '搜尋關鍵字', 'lang': '語言，預設 zh'}, number=3),
        Tool('calculator', calculator, '計算數學運算式並回傳精確結果。所有加減乘除、溫差、匯率換算後的加減都要用它算。',
             {'expression': '運算式字串，如 "(28.5-12.3)*1.8+32" 或 "sqrt(2)"'}, number=4),
        Tool('convert_currency', convert_currency, '用即時匯率把金額從一種貨幣換算成另一種貨幣。',
             {'amount': '金額（數字）', 'from_currency': '原幣別 ISO 代碼，如 TWD', 'to_currency': '目標幣別，如 JPY'},
             number=5),
    ]
