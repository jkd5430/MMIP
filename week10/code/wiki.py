"""Part 1 corpus: Traditional-Chinese Wikipedia articles on AI / computer vision / medical imaging.

Uses the MediaWiki API (prop=extracts, plain text, variant=zh-tw). Each article is split into sections
and paragraphs; every paragraph keeps (title, section, char offset, url) so answers can cite a Reference.
Text is CC BY-SA 4.0 (Wikipedia contributors) — keep the attribution in the report.
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from .common import DATA, save_json, to_tw

TITLES = [
    # AI / ML 基礎
    '人工智慧', '人工智慧史', '機器學習', '深度學習', '人工神經網路', '感知器', '多層感知器', '反向傳播算法',
    '梯度下降法', '隨機梯度下降法', '過適', '激活函數', '線性整流函數', 'Softmax函數', '交叉熵', '監督式學習',
    '無監督學習', '半監督學習', '強化學習', '遷移學習', '支援向量機', '決策樹學習', '隨機森林', 'K-平均演算法',
    '主成分分析', '自編碼器', '變分自編碼器', '生成對抗網路', '擴散模型',
    # 序列與語言
    '循環神經網路', '長短期記憶', '門控循環單元', 'Transformer模型', '注意力機制', '自然語言處理', '詞嵌入',
    'Word2vec', 'BERT', 'GPT-3', 'GPT-4', 'ChatGPT', '大型語言模型', '生成式人工智慧', '提示工程', '檢索增強生成',
    '知識圖譜', '圖神經網路', '語音識別', '語音合成',
    # 電腦視覺
    '電腦視覺', '數位影像處理', '圖像分割', '目標檢測', '人臉識別系統', '光學字元辨識', '邊緣檢測',
    '尺度不變特徵轉換', '霍夫變換', '卷積神經網路', 'AlexNet', 'ImageNet', 'LeNet', '殘差神經網路',
    '影像辨識', '自動駕駛汽車', 'Stable Diffusion', 'DALL-E', 'Midjourney',
    # 醫學影像
    '醫學影像', '電腦斷層掃描', '磁振造影', '正子斷層掃描', '醫學超聲檢查', 'X射線', '乳房X光攝影',
    '數位醫學影像傳輸協定',
    # 人物、組織、硬體與工具
    '圖靈測試', 'AlphaGo', '傑弗里·辛頓', '楊立昆', '約書亞·本希奧', '李飛飛', '吳恩達', '艾倫·圖靈',
    'OpenAI', 'DeepMind', '輝達', '圖形處理器', 'CUDA', '張量處理單元', 'TensorFlow', 'PyTorch', 'Hugging Face',
]
SKIP_SECTIONS = ('參見', '參考', '外部連結', '外部鏈接', '註釋', '注釋', '延伸閱讀', '參考文獻', '參考資料', '腳註', '相關條目',
                 '來源', '書目')
API = 'https://zh.wikipedia.org/w/api.php'
UA = {'User-Agent': 'MMIP-course-homework/1.0 (educational RAG exercise)'}


def _get(params):
    url = API + '?' + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    from .llm import _ssl_context
    with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as r:
        return json.loads(r.read().decode('utf-8'))


def fetch_article(title):
    """Cached per title (data/corpus/raw); retries politely on HTTP 429."""
    import hashlib
    from .common import read_json
    cp = DATA / 'corpus' / 'raw' / (hashlib.md5(title.encode('utf-8')).hexdigest() + '.json')
    if cp.exists():
        return read_json(cp) or None
    for attempt in range(6):
        try:
            a = _fetch_article(title)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            wait = max(int(e.headers.get('Retry-After') or 0), 30 * (attempt + 1))
            print('  429, wait %ds' % wait, flush=True)
            time.sleep(wait)
    save_json(cp, a or {})
    return a


def _fetch_article(title):
    d = _get({'action': 'query', 'prop': 'extracts|info', 'explaintext': 1, 'exsectionformat': 'wiki',
              'titles': title, 'redirects': 1, 'converttitles': 1, 'variant': 'zh-tw', 'inprop': 'url', 'format': 'json',
              'formatversion': 2})
    pages = d.get('query', {}).get('pages', [])
    if not pages or pages[0].get('missing'):
        return None
    p = pages[0]
    return {'title': to_tw(p['title']), 'url': p.get('fullurl', ''), 'pageid': p.get('pageid'),
            'text': to_tw(p.get('extract', ''))}


def sections(article):
    """Split plain-text extract into [(section, paragraph_text)] dropping reference-like sections."""
    out, cur, skip = [], '導言', False
    for line in article['text'].split('\n'):
        line = line.strip()
        m = re.match(r'^(=+)\s*(.+?)\s*=+$', line)
        if m:
            level, name = len(m.group(1)), m.group(2)
            if level == 2:
                skip = any(s in name for s in SKIP_SECTIONS)
                cur = name
            elif not skip:
                cur = cur.split(' > ')[0] + ' > ' + name
            continue
        if skip or len(line) < 15:
            continue
        out.append((cur, line))
    return out


def build_corpus(args):
    out_path = DATA / 'corpus' / 'wiki_articles.json'
    docs = []
    for t in TITLES:
        try:
            a = fetch_article(t)
        except Exception as e:
            print('  fetch failed', t, e)
            a = None
        time.sleep(3.0)
        if not a or len(a['text']) < 800:
            print('  skip', t, '(missing or too short)')
            continue
        if any(d['pageid'] == a['pageid'] for d in docs):
            continue
        paras = sections(a)
        # Re-assemble clean text with offsets so chunkers and evidence spans share one coordinate system.
        text, spans = '', []
        for sec, p in paras:
            spans.append({'section': sec, 'start': len(text), 'end': len(text) + len(p)})
            text += p + '\n'
        docs.append({'doc_id': 'W%03d' % len(docs), 'title': a['title'], 'url': a['url'], 'text': text,
                     'paragraphs': spans, 'pageid': a['pageid']})
        print('  %-14s %6d chars %3d paragraphs' % (a['title'], len(text), len(spans)), flush=True)
    save_json(out_path, {'source': 'zh.wikipedia.org (variant zh-tw), CC BY-SA 4.0',
                         'fetched': time.strftime('%Y-%m-%d'), 'docs': docs})
    n = sum(len(d['text']) for d in docs)
    print('corpus: %d articles, %d chars -> %s' % (len(docs), n, out_path))
    return docs


def load_corpus():
    from .common import read_json
    return read_json(DATA / 'corpus' / 'wiki_articles.json')['docs']
