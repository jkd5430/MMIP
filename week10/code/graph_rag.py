"""Part 4: GraphRAG over one AI paper (VideoRAG, Jeong et al., Findings of ACL 2025, arXiv 2501.05874).

Build (python main.py graph_build)
  1. PDF -> text (references section removed) -> text units (~1200 chars, 150 overlap, page numbers kept)
  2. LLM entity + relation extraction per text unit (typed schema) + one "gleaning" pass for missed items
     (as in Microsoft GraphRAG, Edge et al. 2024)
  3. entity resolution (normalised names / aliases), description merging, relation weights
  4. graph in networkx; Louvain communities; an LLM-written report per community
  5. exports: graph.json, Neo4j Cypher script, PNG overview, interactive HTML (web UI)
Query
  local   entities matched to the question (embedding + name match) -> 1-hop neighbourhood -> entity
          descriptions + relations + their source text units + community reports -> answer
  global  map: every community report answers the question with scored key points; reduce: merge the top
          points into one answer (good for "summarise / main contributions / 5W1H")
  auto    an LLM router picks local or global per question
Evaluation (python main.py graph_eval): 32 hand-written QA (data/paper/benchmark.json) — No-RAG, naive chunk
RAG, GraphRAG local / global / auto; LLM-judge correctness, faithfulness, latency, tokens.
"""
import re
import time

import numpy as np

from . import embed, llm
from .common import DATA, RESULTS, read_json, save_json

PDIR = DATA / 'paper'
GDIR = DATA / 'graph'
OUT = RESULTS / 'part4'

ENTITY_TYPES = ['Method', 'Model', 'Baseline', 'Dataset', 'Metric', 'Component', 'Task', 'Concept', 'Finding',
                'Setting', 'Organization', 'Person']


# ------------------------------------------------------------------------------------------- text
def paper_units(pdf, size=1200, overlap=150):
    import fitz
    doc = fitz.open(str(pdf))
    pages = [p.get_text() for p in doc]
    text, starts = '', []
    for i, t in enumerate(pages):
        starts.append((len(text), i + 1))
        text += t + '\n'
    # drop the bibliography (between "References" and the appendix) — it would flood the graph with authors
    a = text.find('\nReferences\n')
    b = text.find('Additional Implementation Details')
    if a > 0 and b > a:
        b = text.rfind('\nA\n', a, b) if text.rfind('\nA\n', a, b) > 0 else b
        text_clean = text[:a] + '\n' + text[b:]
        cut = (a, b)
    else:
        text_clean, cut = text, None
    text_clean = re.sub(r'-\n(?=[a-z])', '', text_clean)          # de-hyphenate line breaks
    text_clean = re.sub(r'(?<![.\n])\n(?!\n)', ' ', text_clean)    # join wrapped lines

    def page_of(pos_in_clean):
        pos = pos_in_clean
        if cut and pos >= cut[0]:
            pos += cut[1] - cut[0]
        return max(p for s, p in starts if s <= pos * 1.0 + 1) if starts else 1

    units, s = [], 0
    while s < len(text_clean):
        e = min(len(text_clean), s + size)
        if e < len(text_clean):
            k = text_clean.rfind('. ', s + size // 2, e + 100)
            e = k + 1 if k > 0 else e
        units.append({'uid': 'T%02d' % len(units), 'text': text_clean[s:e].strip(), 'page': page_of(s)})
        if e >= len(text_clean):
            break
        s = e - overlap
    return units


# ------------------------------------------------------------------------------------- extraction
EXTRACT_SCHEMA = {'type': 'OBJECT', 'properties': {
    'entities': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
        'name': {'type': 'STRING'}, 'type': {'type': 'STRING', 'enum': ENTITY_TYPES},
        'description': {'type': 'STRING'}}, 'required': ['name', 'type', 'description']}},
    'relations': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
        'source': {'type': 'STRING'}, 'target': {'type': 'STRING'}, 'relation': {'type': 'STRING'},
        'description': {'type': 'STRING'}, 'strength': {'type': 'INTEGER'}},
        'required': ['source', 'target', 'relation', 'description', 'strength']}}},
    'required': ['entities', 'relations']}

EXTRACT_SYS = (
    '你是知識圖譜抽取器，處理 AI 論文 "VideoRAG: Retrieval-Augmented Generation over Video Corpus"。\n'
    '從給定段落抽出實體與關係：\n'
    '- 實體 name 用論文中的英文原名（例如 VideoRAG-VT、InternVideo2、ROUGE-L、k-means++、WikiHowQA），同一事物用同一名稱；'
    'type 從固定類別選；description 用繁體中文寫 1–2 句，包含段落中的具體數字與設定。\n'
    '- 關係 source/target 必須是本次抽出的實體名稱；relation 用簡短英文動詞片語（uses, outperforms, evaluated_on, '
    'part_of, trained_with, measured_by, proposed_by, improves, compared_with, has_setting...）；description 用繁體中文說明，'
    '盡量保留數值（如「R@1 從 0.054 提升到 0.079」）；strength 1–10 表示關係重要程度。\n'
    '- 實驗數字（表格分數、超參數、人數）請做成 Finding 或 Setting 實體，或寫進關係描述，不要遺漏。')

GLEAN_PROMPT = '上一輪可能漏掉一些實體與關係（特別是數字、設定、比較結果）。請只補充「新的」實體與關係，沿用同樣格式；沒有就回傳空陣列。'


LOCAL_CTX_TOKENS = 4200


def est_tokens(text):
    """Rough token count: ~1 token per CJK character, ~4 characters per token otherwise."""
    cjk = sum(1 for ch in text if '\u3400' <= ch <= '\u9fff' or '\uff00' <= ch <= '\uffef')
    return cjk + (len(text) - cjk) // 4 + 1


def norm_name(n):
    n = n.strip().strip('"\'').replace('–', '-').replace('—', '-')
    k = re.sub(r'[\s_\-()（）.,:]', '', n.lower())
    k = k.replace('videoragvt', 'videoragvt').replace('naïve', 'naive')
    return k


def _as_extraction(j):
    """The local LLM occasionally returns a bare list (of entities, or of {entities, relations} objects)."""
    if isinstance(j, dict):
        return j
    out = {'entities': [], 'relations': []}
    for x in j if isinstance(j, list) else []:
        if not isinstance(x, dict):
            continue
        if 'entities' in x or 'relations' in x:
            out['entities'] += x.get('entities') or []
            out['relations'] += x.get('relations') or []
        elif 'source' in x and 'target' in x:
            out['relations'].append(x)
        elif 'name' in x:
            out['entities'].append(x)
    return out


def extract(units, workers=6):
    def job(u):
        msg = '段落（第 %d 頁）：\n%s' % (u['page'], u['text'])
        r1 = llm.generate(msg, system=EXTRACT_SYS, schema=EXTRACT_SCHEMA, role='strong')
        j1 = _as_extraction(r1['json'])
        conv = [{'role': 'user', 'parts': [{'text': msg}]}, {'role': 'model', 'parts': [{'text': r1['text'] or '{}'}]},
                {'role': 'user', 'parts': [{'text': GLEAN_PROMPT}]}]
        r2 = llm.generate(conv, system=EXTRACT_SYS, schema=EXTRACT_SCHEMA, role='strong')
        j2 = _as_extraction(r2['json'])
        return {'uid': u['uid'], 'entities': (j1.get('entities') or []) + (j2.get('entities') or []),
                'relations': (j1.get('relations') or []) + (j2.get('relations') or []),
                'gleaned': len(j2.get('entities') or []) + len(j2.get('relations') or [])}

    return llm.pmap(job, units, workers=workers, desc='extract')


def resolve(raw):
    ents, rels = {}, {}
    for r in raw:
        for e in r['entities']:
            k = norm_name(e['name'])
            if not k:
                continue
            x = ents.setdefault(k, {'name': e['name'].strip(), 'types': {}, 'descriptions': [], 'units': set()})
            x['types'][e['type']] = x['types'].get(e['type'], 0) + 1
            if e['description'] not in x['descriptions']:
                x['descriptions'].append(e['description'])
            x['units'].add(r['uid'])
            if len(e['name']) < len(x['name']) and not e['name'].isupper():
                pass
        for rel in r['relations']:
            a, b = norm_name(rel['source']), norm_name(rel['target'])
            if not a or not b or a == b:
                continue
            for k, nm in ((a, rel['source']), (b, rel['target'])):
                if k not in ents:  # relation mentions an entity the extractor did not list
                    ents[k] = {'name': nm.strip(), 'types': {'Concept': 1}, 'descriptions': [], 'units': set()}
                ents[k]['units'].add(r['uid'])
            key = (a, b, rel['relation'].strip().lower())
            y = rels.setdefault(key, {'source': a, 'target': b, 'relation': rel['relation'].strip(),
                                      'descriptions': [], 'weight': 0, 'units': set()})
            if rel['description'] not in y['descriptions']:
                y['descriptions'].append(rel['description'])
            y['weight'] += max(1, min(10, int(rel.get('strength') or 5)))
            y['units'].add(r['uid'])
    return ents, rels


SUM_SCHEMA = {'type': 'OBJECT', 'properties': {'description': {'type': 'STRING'}}, 'required': ['description']}


def merge_descriptions(ents, workers=6):
    many = [k for k, e in ents.items() if len(e['descriptions']) >= 3]

    def job(k):
        e = ents[k]
        r = llm.generate('把下列關於「%s」的多段描述整合成一段完整、不重複的繁體中文描述（保留所有數字與設定，最多 4 句）：\n%s'
                         % (e['name'], '\n'.join('- ' + d for d in e['descriptions'])), schema=SUM_SCHEMA)
        return (r['json'] or {}).get('description')

    for k, d in zip(many, llm.pmap(job, many, workers=workers, desc='merge')):
        if d:
            ents[k]['summary'] = d
    for e in ents.values():
        e.setdefault('summary', ' '.join(e['descriptions'][:2]))
        e['type'] = max(e['types'], key=e['types'].get)


REPORT_SCHEMA = {'type': 'OBJECT', 'properties': {
    'title': {'type': 'STRING'}, 'summary': {'type': 'STRING'},
    'findings': {'type': 'ARRAY', 'items': {'type': 'STRING'}}, 'importance': {'type': 'INTEGER'}},
    'required': ['title', 'summary', 'findings', 'importance']}


def build(args):
    import networkx as nx
    snap = llm.usage_snapshot()
    t0 = time.time()
    units = paper_units(args.paper)
    print('text units:', len(units), flush=True)
    raw = extract(units, args.workers)
    ents, rels = resolve(raw)
    merge_descriptions(ents, args.workers)
    G = nx.Graph()
    for k, e in ents.items():
        G.add_node(k, name=e['name'], type=e['type'], description=e['summary'], units=sorted(e['units']))
    for (a, b, _), r in rels.items():
        if G.has_edge(a, b):
            G[a][b]['weight'] += r['weight']
            G[a][b]['rels'].append(r)
        else:
            G.add_edge(a, b, weight=r['weight'], rels=[r])
    comms = nx.community.louvain_communities(G, weight='weight', resolution=1.0, seed=0)
    comms = sorted([sorted(c) for c in comms if len(c) >= 2], key=len, reverse=True)
    for i, c in enumerate(comms):
        for n in c:
            G.nodes[n]['community'] = i

    def report_job(i):
        c = comms[i]
        sub = G.subgraph(c)
        # large communities overflow the local model's 8k context: keep the most central entities / strongest
        # relations, shorten merged descriptions, and cap the whole prompt
        lines = ['實體：'] + ['- %s（%s）：%s' % (G.nodes[n]['name'], G.nodes[n]['type'], G.nodes[n]['description'][:160])
                            for n in sorted(c, key=lambda n: -G.degree(n, weight='weight'))[:30]]
        rels = sorted(((r, d.get('weight', 1)) for a, b, d in sub.edges(data=True) for r in d['rels']), key=lambda x: -x[1])
        lines += ['關係：'] + ['- %s -[%s]-> %s：%s' % (G.nodes[r['source']]['name'], r['relation'], G.nodes[r['target']]['name'],
                                                      (r['descriptions'][0] if r['descriptions'] else '')[:120])
                             for r, _ in rels[:40]]
        body = '\n'.join(lines)[:7000]
        r = llm.generate('以下是論文知識圖譜中的一個社群（community）。請寫一份繁體中文社群報告：title（10 字內）、summary（3–4 句）、'
                         'findings（3–6 條具體發現，保留數字）、importance（1–10，此社群對理解論文的重要性）。\n\n' + body,
                         schema=REPORT_SCHEMA, role='strong')
        return dict(r['json'] or {}, community=i, size=len(c), members=[G.nodes[n]['name'] for n in c])

    reports = llm.pmap(report_job, list(range(len(comms))), workers=args.workers, desc='reports')
    # embeddings for local search
    E = embed.get('embed')
    nodes = list(G.nodes)
    nvec = E.encode(['%s：%s' % (G.nodes[n]['name'], G.nodes[n]['description']) for n in nodes], max_len=256)
    uvec = E.encode([u['text'] for u in units], max_len=512)
    rvec = E.encode(['%s\n%s\n%s' % (r.get('title', ''), r.get('summary', ''), '\n'.join(r.get('findings', [])))
                     for r in reports], max_len=512)
    GDIR.mkdir(parents=True, exist_ok=True)
    np.savez(GDIR / 'vectors.npz', nodes=nvec, units=uvec, reports=rvec)
    data = {'paper': str(args.paper), 'units': units, 'nodes': [dict(G.nodes[n], key=n) for n in nodes],
            'edges': [{'a': a, 'b': b, 'weight': d['weight'],
                       'rels': [dict(r, units=sorted(r['units'])) for r in d['rels']]} for a, b, d in G.edges(data=True)],
            'communities': reports, 'node_order': nodes}
    save_json(GDIR / 'graph.json', data)
    export_cypher(data, GDIR / 'neo4j_import.cypher')
    export_png(G, comms, GDIR / 'graph_overview.png')
    stats = {'text_units': len(units), 'entities': G.number_of_nodes(), 'relations': sum(len(d['rels']) for *_, d in G.edges(data=True)),
             'edges': G.number_of_edges(), 'communities': len(comms),
             'gleaned_items': sum(r['gleaned'] for r in raw),
             'entity_types': {t: sum(1 for n in nodes if G.nodes[n]['type'] == t) for t in ENTITY_TYPES},
             'top_entities': [G.nodes[n]['name'] for n in sorted(nodes, key=lambda n: -G.degree(n))[:15]],
             'build_s': time.time() - t0, 'usage': llm.usage_since(snap)}
    save_json(OUT / 'graph_stats.json', stats)
    print(stats)


def export_cypher(data, path):
    def q(s):
        return (s or '').replace('\\', '\\\\').replace("'", "\\'")
    lines = ['// Neo4j import script generated by week10 GraphRAG (run in Neo4j Browser)', 'MATCH (n) DETACH DELETE n;']
    for n in data['nodes']:
        lines.append("CREATE (:Entity {key:'%s', name:'%s', type:'%s', community:%d, description:'%s'});"
                     % (q(n['key']), q(n['name']), n['type'], n.get('community', -1), q(n['description'])))
    lines.append('CREATE INDEX entity_key IF NOT EXISTS FOR (n:Entity) ON (n.key);')
    for e in data['edges']:
        for r in e['rels']:
            rel = re.sub(r'[^A-Za-z0-9_]', '_', r['relation'].upper()) or 'RELATED_TO'
            lines.append("MATCH (a:Entity {key:'%s'}), (b:Entity {key:'%s'}) CREATE (a)-[:%s {weight:%d, description:'%s'}]->(b);"
                         % (q(r['source']), q(r['target']), rel, r['weight'], q('；'.join(r['descriptions'][:2]))))
    path.write_text('\n'.join(lines), encoding='utf-8')


def export_png(G, comms, path, top=70):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import networkx as nx
    from matplotlib import font_manager
    try:
        font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
        plt.rcParams['font.family'] = 'Microsoft JhengHei'
    except Exception:
        pass
    keep = sorted(G.nodes, key=lambda n: -G.degree(n, weight='weight'))[:top]
    H = G.subgraph(keep)
    pos = nx.spring_layout(H, k=0.9, seed=1, weight='weight')
    cmap = plt.get_cmap('tab20')
    colors = [cmap(G.nodes[n].get('community', 19) % 20) for n in H.nodes]
    sizes = [80 + 25 * G.degree(n) for n in H.nodes]
    plt.figure(figsize=(16, 11))
    nx.draw_networkx_edges(H, pos, alpha=0.25, width=[0.3 + 0.08 * H[a][b]['weight'] for a, b in H.edges])
    nx.draw_networkx_nodes(H, pos, node_color=colors, node_size=sizes, alpha=0.9)
    nx.draw_networkx_labels(H, pos, {n: G.nodes[n]['name'][:22] for n in H.nodes}, font_size=8)
    plt.title('VideoRAG 論文知識圖譜（前 %d 個高連結實體，顏色＝Louvain 社群）' % top)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


# ------------------------------------------------------------------------------------------ query
class GraphRAG:
    def __init__(self):
        d = read_json(GDIR / 'graph.json')
        v = np.load(GDIR / 'vectors.npz')
        self.units = {u['uid']: u for u in d['units']}
        self.unit_list = d['units']
        self.nodes = {n['key']: n for n in d['nodes']}
        self.order = d['node_order']
        self.adj = {}
        for e in d['edges']:
            self.adj.setdefault(e['a'], []).append(e)
            self.adj.setdefault(e['b'], []).append(e)
        self.reports = d['communities']
        self.nvec, self.uvec, self.rvec = v['nodes'], v['units'], v['reports']
        self.data = d

    def _q(self, q):
        return embed.get('embed').encode([q], max_len=256)[0]

    # ---- local search
    def local_context(self, q, k_ent=8, k_nei=12, k_units=4):
        qv = self._q(q)
        s = self.nvec @ qv
        seeds = [self.order[i] for i in np.argsort(-s)[:k_ent]]
        ql = norm_name(q)
        for key, n in self.nodes.items():   # exact name mentions always become seeds
            if len(key) >= 4 and key in ql and key not in seeds:
                seeds.append(key)
        # Chinese questions vs. English entity names make entity-vector seeding weak, so also seed from the
        # text units closest to the question: their best-matching entities join the seed set
        usim = {u['uid']: float(self.uvec[i] @ qv) for i, u in enumerate(self.unit_list)}
        top_units = sorted(usim, key=lambda u: -usim[u])[:2]
        rank = {self.order[i]: float(s[i]) for i in range(len(self.order))}
        for u in top_units:
            in_u = [k for k, n in self.nodes.items() if u in n['units'] and k not in seeds]
            seeds += sorted(in_u, key=lambda k: -rank.get(k, 0))[:3]
        rels, neigh = [], {}
        for sd in seeds:
            for e in sorted(self.adj.get(sd, []), key=lambda e: -e['weight'])[:k_nei]:
                other = e['b'] if e['a'] == sd else e['a']
                neigh[other] = neigh.get(other, 0) + e['weight']
                for r in e['rels']:
                    if r not in rels:
                        rels.append(r)
        rels = sorted(rels, key=lambda r: -r['weight'])[:40]
        ents = seeds + [n for n, _ in sorted(neigh.items(), key=lambda x: -x[1]) if n not in seeds][:10]
        # text units: the 2 most similar to the question first, then those mentioning the most seed entities
        cnt = {}
        for sd in seeds:
            for u in self.nodes[sd]['units']:
                cnt[u] = cnt.get(u, 0) + 1
        units = list(top_units) + [u for u in sorted(cnt, key=lambda u: (-cnt[u], -usim[u])) if u not in top_units]
        units = units[:k_units]
        comms = sorted({self.nodes[sd].get('community', -1) for sd in seeds if self.nodes[sd].get('community', -1) >= 0})
        reps = [r for r in self.reports if r['community'] in comms][:3]
        # the local model has an 8k window: shorten merged descriptions and fill sections within a token budget
        ent_l = ['[E%d] %s（%s）：%s' % (i + 1, self.nodes[n]['name'], self.nodes[n]['type'], self.nodes[n]['description'][:150])
                 for i, n in enumerate(ents)]
        rel_l = ['[R%d] %s -[%s]-> %s：%s' % (i + 1, self.nodes[r['source']]['name'], r['relation'], self.nodes[r['target']]['name'],
                                             (r['descriptions'][0] if r['descriptions'] else '')[:110]) for i, r in enumerate(rels)]
        rep_l = ['[C%d] %s：%s' % (r['community'], r.get('title', ''), r.get('summary', '')) for r in reps]
        unit_l = ['[%s 第%d頁] %s' % (u, self.units[u]['page'], self.units[u]['text']) for u in units]
        ctx, budget = [], LOCAL_CTX_TOKENS
        for head, lst, share in (('## 原文段落', unit_l, 0.40), ('## 實體', ent_l, 0.25), ('## 關係', rel_l, 0.22),
                                 ('## 社群摘要', rep_l, 0.13)):
            ctx.append(head)
            used = 0
            for line in lst:
                t = est_tokens(line)
                if used + t > share * budget:
                    break
                ctx.append(line)
                used += t
        return '\n'.join(ctx), {'entities': [self.nodes[n]['name'] for n in ents], 'seeds': [self.nodes[n]['name'] for n in seeds],
                                'units': units, 'communities': comms, 'relations': len(rels)}

    # ---- global search (map-reduce over community reports)
    MAP_SCHEMA = {'type': 'OBJECT', 'properties': {'points': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
        'point': {'type': 'STRING'}, 'community': {'type': 'INTEGER'}, 'score': {'type': 'INTEGER'}},
        'required': ['point', 'community', 'score']}}}, 'required': ['points']}

    def global_context(self, q, workers=6, group=5):
        """Map step batches ~5 community reports per call (free-tier friendly); reduce = final generation."""
        groups = [self.reports[i:i + group] for i in range(0, len(self.reports), group)]

        def mjob(rs):
            body = '\n\n'.join('社群報告 C%d：%s\n%s\n%s' % (r['community'], r.get('title', ''), r.get('summary', ''),
                                                       '\n'.join('- ' + f for f in r.get('findings', []))) for r in rs)
            x = llm.generate('根據下列社群報告，列出能幫助回答問題的重點（繁體中文，每點一句，保留數字），每點標明來源社群編號 community，'
                             '並給 0–100 的有用程度分數；與問題無關就不要列。\n問題：%s\n\n%s' % (q, body), schema=self.MAP_SCHEMA)
            return [p for p in ((x['json'] or {}).get('points') or []) if p.get('score', 0) > 0]

        pts = [p for lst in llm.pmap(mjob, groups, workers=workers) for p in lst]
        pts.sort(key=lambda p: -p['score'])
        top = pts[:25]
        ctx = '## 各社群整理出的重點（依有用程度排序）\n' + '\n'.join(
            '[C%s] (%d) %s' % (p.get('community', '?'), p['score'], p['point']) for p in top)
        return ctx, {'map_points': len(pts), 'used_points': len(top), 'map_calls': len(groups),
                     'communities': sorted({p.get('community', -1) for p in top})}

    ROUTE_SCHEMA = {'type': 'OBJECT', 'properties': {'mode': {'type': 'STRING', 'enum': ['local', 'global']}},
                    'required': ['mode']}

    def route(self, q):
        r = llm.generate('判斷這個關於論文的問題該用哪種檢索：local＝問特定實體、數字、設定、兩者比較；global＝要整篇論文的摘要、主旨、貢獻、限制、'
                         '5W1H 等需要綜觀全文的問題。\n問題：%s' % q, schema=self.ROUTE_SCHEMA)
        return (r['json'] or {}).get('mode', 'local')

    GEN_SYS = ('你是論文問答助理，只根據提供的知識圖譜內容（實體、關係、社群摘要、原文段落）回答關於 VideoRAG 論文的問題。'
               '用繁體中文，先給直接答案，保留具體數字；在句尾用 [E#]/[R#]/[C#]/[T##] 標註依據；內容不足時說明資料中沒有。')

    @llm.tracked
    def answer(self, history, q, mode='auto', cache=True):
        t0 = time.perf_counter()
        snap = llm.usage_snapshot()
        standalone = q
        if history:
            from .rag import rewrite
            standalone = rewrite(history, q)['standalone']
        m = self.route(standalone) if mode == 'auto' else mode
        ctx, info = self.local_context(standalone) if m == 'local' else self.global_context(standalone)
        contents = [{'role': 'user' if h['role'] == 'user' else 'model', 'parts': [{'text': h['content']}]} for h in history[-6:]]
        contents.append({'role': 'user', 'parts': [{'text': '知識圖譜內容：\n%s\n\n問題：%s' % (ctx, standalone)}]})
        r = llm.generate(contents, system=self.GEN_SYS, cache=cache)
        return {'answer': r['text'].strip(), 'mode': m, 'standalone': standalone, 'context': ctx, 'info': info,
                'latency_s': time.perf_counter() - t0, 'usage': llm.usage_since(snap)}

    # ---- baselines
    @llm.tracked
    def naive_rag(self, q, k=5):
        t0 = time.perf_counter()
        snap = llm.usage_snapshot()
        qv = self._q(q)
        top = np.argsort(-(self.uvec @ qv))[:k]
        ctx = '\n\n'.join('[%s 第%d頁] %s' % (self.unit_list[i]['uid'], self.unit_list[i]['page'], self.unit_list[i]['text'])
                          for i in top)
        r = llm.generate('論文段落：\n%s\n\n問題：%s' % (ctx, q),
                         system='你是論文問答助理，只根據提供的論文段落回答 VideoRAG 論文的問題。繁體中文，保留數字，標註 [T##]；不足時說明。')
        return {'answer': r['text'].strip(), 'mode': 'naive', 'context': ctx, 'latency_s': time.perf_counter() - t0,
                'usage': llm.usage_since(snap)}

    @llm.tracked
    def no_rag(self, q):
        t0 = time.perf_counter()
        snap = llm.usage_snapshot()
        r = llm.generate('問題（關於 2025 年 Jeong 等人的論文 "VideoRAG: Retrieval-Augmented Generation over Video Corpus"）：%s\n'
                         '請用繁體中文回答；不確定就說不確定。' % q)
        return {'answer': r['text'].strip(), 'mode': 'none', 'context': '', 'latency_s': time.perf_counter() - t0,
                'usage': llm.usage_since(snap)}


def evaluate(args):
    from .ragas_eval import answer_correctness, mean_ci
    bench = read_json(PDIR / 'benchmark.json')
    G = GraphRAG()
    systems = {
        'no_rag': lambda q: G.no_rag(q),
        'naive_rag': lambda q: G.naive_rag(q),
        'graph_local': lambda q: G.answer([], q, 'local'),
        'graph_global': lambda q: G.answer([], q, 'global'),
    }
    FA_SCHEMA = {'type': 'OBJECT', 'properties': {'supported_ratio': {'type': 'NUMBER'}}, 'required': ['supported_ratio']}

    def faith(ans, ctx):
        if not ctx:
            return None
        r = llm.generate('估計下列回答中，有多少比例的事實陳述能由「內容」直接支持（0–1）。\n內容：\n%s\n\n回答：%s' % (ctx[:20000], ans),
                         schema=FA_SCHEMA, role='judge')
        try:
            return max(0.0, min(1.0, float((r['json'] or {}).get('supported_ratio'))))
        except (TypeError, ValueError):
            return None

    table, detail = {}, {}
    snap = llm.usage_snapshot()
    embed.get('embed')
    for name, fn in systems.items():
        def job(b):
            out = fn(b['question'])
            sc, why = answer_correctness(b['question'], b['answer'], out['answer'])
            return {'id': b['id'], 'type': b['type'], 'question': b['question'], 'gold': b['answer'],
                    'answer': out['answer'], 'mode': out.get('mode'), 'correctness': sc, 'reason': why,
                    'faithfulness': faith(out['answer'], out.get('context', '')), 'latency_s': out['latency_s'],
                    'in_tokens': out['usage']['in_tokens'], 'out_tokens': out['usage']['out_tokens']}

        res = llm.pmap(job, bench, workers=min(args.workers, 4), desc=name)
        s = {'n': len(res)}
        for m in ('correctness', 'faithfulness', 'latency_s', 'in_tokens'):
            mu, lo, hi = mean_ci([x[m] for x in res])
            s[m], s[m + '_ci'] = mu, [lo, hi]
        for t in ('local', 'relational', 'global'):
            sub = [x['correctness'] for x in res if x['type'] == t]
            s['correctness_' + t] = mean_ci(sub)[0] if sub else None
        table[name], detail[name] = s, res
        print('  %-12s correct=%.3f (local %.2f / relational %.2f / global %.2f) faith=%s' % (
            name, s['correctness'], s['correctness_local'] or 0, s['correctness_relational'] or 0,
            s['correctness_global'] or 0, s['faithfulness'] and round(s['faithfulness'], 3)), flush=True)
    # auto = the router picks local or global per question; reuse those answers (no extra generation)
    routes = llm.pmap(lambda b: G.route(b['question']), bench, workers=min(args.workers, 4))
    res = [dict(detail['graph_%s' % m][i], mode=m) for i, m in enumerate(routes)]
    s = {'n': len(res), 'routed_global': sum(m == 'global' for m in routes)}
    for m in ('correctness', 'faithfulness', 'latency_s', 'in_tokens'):
        mu, lo, hi = mean_ci([x[m] for x in res])
        s[m], s[m + '_ci'] = mu, [lo, hi]
    for t in ('local', 'relational', 'global'):
        sub = [x['correctness'] for x in res if x['type'] == t]
        s['correctness_' + t] = mean_ci(sub)[0] if sub else None
    table['graph_auto'], detail['graph_auto'] = s, res
    print('  graph_auto   correct=%.3f routed_global=%d' % (s['correctness'], s['routed_global']), flush=True)
    save_json(OUT / 'graph_eval.json', {'n': len(bench), 'table': table, 'usage': llm.usage_since(snap)})
    save_json(OUT / 'graph_eval_detail.json', detail)
