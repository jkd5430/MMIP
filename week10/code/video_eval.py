"""Part 3 (advanced): evaluating VideoRAG by extending RAGAS to video.

Benchmark: data/video_qa/benchmark.json (draft with `python main.py video_qa_draft`, then check/edit by hand)
  [{"id", "video": file name, "question", "answer", "start", "end",            # gold time span (seconds)
    "modality": "speech" | "visual" | "both", "history": [{"role","content"}...] (optional, multi-turn)}]

Metrics (video-specific extensions in brackets):
  retrieval  video_recall@1 / @2            gold video among the top retrieved videos
             segment_hit                   a retrieved 10-s segment overlaps the gold span   [temporal context recall]
             temporal_iou                  IoU of the union of retrieved segments vs gold span
             frame_precision               selected frames inside gold span (+-3 s)          [visual context precision]
             frame_recall                  gold span contains >= 1 selected frame           [visual context recall]
  generation answer_correctness            LLM judge vs gold
             mm_faithfulness               statements supported by the frames + transcript the model actually saw
                                           (vision judge)                                     [multimodal faithfulness]
             answer_relevancy              as RAGAS
  ablations  full / text-only (no frames) / frames-only (no transcript) / frame selector uniform vs relevance vs mlp
"""
import re

import numpy as np

from . import llm
from .common import DATA, RESULTS, read_json, save_json
from .ragas_eval import answer_correctness, answer_relevancy, mean_ci
from .video_ingest import INDEX, load_corpus

QA_DIR = DATA / 'video_qa'
OUT = RESULTS / 'part3_video'

DRAFT_SCHEMA = {'type': 'OBJECT', 'properties': {'qa': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
    'question': {'type': 'STRING'}, 'answer': {'type': 'STRING'}, 'start': {'type': 'NUMBER'}, 'end': {'type': 'NUMBER'},
    'modality': {'type': 'STRING', 'enum': ['speech', 'visual', 'both']},
    'follow_up': {'type': 'STRING'}, 'follow_up_answer': {'type': 'STRING'}},
    'required': ['question', 'answer', 'start', 'end', 'modality', 'follow_up', 'follow_up_answer']}}}, 'required': ['qa']}


def draft_benchmark(args):
    """Gemini drafts QA from each video's transcript + captions; YOU must check answers/time spans by watching."""
    vids = load_corpus()
    out = []
    for v in vids:
        body = '\n'.join('[%d–%d 秒] 語音：%s｜畫面：%s｜畫面文字：%s' % (s['start'], s['end'], s['asr'] or '無', s['caption'],
                                                             s['screen_text']) for s in v['segments'])
        r = llm.generate('以下是影片「%s」（%s）逐段的語音與畫面描述。請出 5 題測試 VideoRAG 用的繁體中文問答：\n'
                         '- 至少 2 題只有看畫面才答得出來（modality=visual），有語音的影片至少 2 題靠語音（speech）。\n'
                         '- start/end 是答案出現的秒數範圍（盡量窄，10–20 秒）。\n'
                         '- follow_up 是接在該題後面的追問，要用代名詞或省略（例如「那下一步呢？」），follow_up_answer 是它的答案。\n\n%s'
                         % (v['title'], '有說話' if v['has_speech'] else '無說話的操作影片', body[:15000]),
                         schema=DRAFT_SCHEMA, temperature=0.4)
        for i, q in enumerate((r['json'] or {}).get('qa') or []):
            base = {'video': v['name'], 'start': q['start'], 'end': q['end'], 'modality': q['modality']}
            qid = '%s-%d' % (v['vid'][:12], i)
            out.append(dict(base, id=qid, question=q['question'], answer=q['answer'], history=[]))
            if q.get('follow_up'):
                out.append(dict(base, id=qid + 'f', question=q['follow_up'], answer=q['follow_up_answer'],
                                history=[{'role': 'user', 'content': q['question']},
                                         {'role': 'assistant', 'content': q['answer']}]))
    QA_DIR.mkdir(parents=True, exist_ok=True)
    save_json(QA_DIR / 'benchmark_draft.json', out)
    print('drafted %d questions -> %s\n請看影片逐題確認答案與秒數，修改後另存為 benchmark.json' % (len(out), QA_DIR / 'benchmark_draft.json'))


MMF_SCHEMA = {'type': 'OBJECT', 'properties': {'verdicts': {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
    'statement': {'type': 'STRING'}, 'supported': {'type': 'BOOLEAN'}}, 'required': ['statement', 'supported']}}},
    'required': ['verdicts']}


def mm_faithfulness(question, answer, out):
    """Multimodal faithfulness: a vision judge sees exactly the frames + transcript the generator saw."""
    parts = [{'text': '下方是 AI 回答時看到的影片畫面與逐字稿。請把「回答」拆成獨立事實陳述，逐一判斷是否能由這些畫面或文字直接得到。'
                      '拒答句（影片中沒有提到）不要列入。\n問題：%s\n回答：%s\n\n逐字稿／畫面描述：\n%s'
                      % (question, re.sub(r'\[[^\]]*\]', '', answer),
                         '\n'.join('[%s %d–%d] %s %s' % (r['title'], r['start'], r['end'], r['asr'], r['caption'])
                                   for r in out['references']) or '（無）')}]
    for f in out['frames']:
        parts.append({'text': '畫面 %s %ds' % (f['title'], f['t'])})
        vid, name = f['url'].split('/')[-2:]
        parts.append(llm.image_part(INDEX / vid / 'frames' / name, max_side=512))
    r = llm.generate(parts, schema=MMF_SCHEMA, role='judge')
    v = (r['json'] or {}).get('verdicts') or []
    return (sum(bool(x.get('supported')) for x in v) / len(v)) if v else None


def _iou(spans, a, b):
    if not spans:
        return 0.0
    covered = 0.0
    pts = sorted(spans)
    merged = []
    for s, e in pts:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    inter = sum(max(0, min(e, b) - max(s, a)) for s, e in merged)
    union = sum(e - s for s, e in merged) + (b - a) - inter
    return inter / union if union > 0 else 0.0


VARIANTS = {
    'full_relevance': dict(selector='relevance', use_frames=True, use_text=True),
    'full_mlp': dict(selector='mlp', use_frames=True, use_text=True),
    'full_uniform': dict(selector='uniform', use_frames=True, use_text=True),
    'text_only': dict(selector='relevance', use_frames=False, use_text=True),
    'frames_only': dict(selector='relevance', use_frames=True, use_text=False),
}


def evaluate(args):
    from .video_rag import VideoRAG
    path = QA_DIR / 'benchmark.json'
    if not path.exists():
        path = QA_DIR / 'benchmark_draft.json'
        print('注意：尚未有人工確認的 benchmark.json，暫用 benchmark_draft.json（報告會標示）')
    bench = read_json(path)
    R = VideoRAG()
    name2vid = {v['name']: v['vid'] for v in R.videos}
    table, detail = {}, {}
    snap = llm.usage_snapshot()
    for vname, kw in VARIANTS.items():
        def job(q):
            out = R.answer(q.get('history') or [], q['question'], **kw)
            gold_vid = name2vid.get(q['video'])
            vids = [x['vid'] for x in out['videos']]
            a, b = float(q['start']), float(q['end'])
            spans = [(r['start'], r['end']) for r in out['references'] if r['vid'] == gold_vid]
            fin = [f for f in out['frames'] if f['vid'] == gold_vid and a - 3 <= f['t'] <= b + 3]
            res = {'id': q['id'], 'modality': q['modality'], 'turn': 2 if q.get('history') else 1,
                   'video_r1': vids[:1] == [gold_vid], 'video_r2': gold_vid in vids[:2],
                   'segment_hit': any(s < b and e > a for s, e in spans), 'temporal_iou': _iou(spans, a, b),
                   'frame_precision': (len(fin) / len(out['frames'])) if out['frames'] else None,
                   'frame_recall': (len(fin) > 0) if out['frames'] else None,
                   'question': q['question'], 'gold': q['answer'], 'answer': out['answer'],
                   'latency_s': out['latency_s']}
            res['answer_correctness'], res['reason'] = answer_correctness(out['standalone'], q['answer'], out['answer'])
            res['answer_relevancy'] = answer_relevancy(out['standalone'], out['answer'])
            res['mm_faithfulness'] = mm_faithfulness(out['standalone'], out['answer'], out)
            return res

        res = llm.pmap(job, bench, workers=min(args.workers, 4), desc=vname)
        s = {'n': len(res)}
        for m in ('video_r1', 'video_r2', 'segment_hit', 'temporal_iou', 'frame_precision', 'frame_recall',
                  'answer_correctness', 'answer_relevancy', 'mm_faithfulness', 'latency_s'):
            vals = [float(x[m]) if isinstance(x[m], bool) else x[m] for x in res]
            mu, lo, hi = mean_ci(vals)
            s[m], s[m + '_ci'] = mu, [lo, hi]
        for mod in ('speech', 'visual', 'both'):
            sub = [x['answer_correctness'] for x in res if x['modality'] == mod]
            if sub:
                s['correctness_' + mod] = mean_ci(sub)[0]
        table[vname], detail[vname] = s, res
        print('  %-15s R@1=%.2f seg=%.2f frameP=%s correct=%.2f mmF=%s' % (
            vname, s['video_r1'], s['segment_hit'], s['frame_precision'] and round(s['frame_precision'], 2),
            s['answer_correctness'] or 0, s['mm_faithfulness'] and round(s['mm_faithfulness'], 2)), flush=True)
    save_json(OUT / 'video_eval.json', {'benchmark': path.name, 'n': len(bench), 'videos': len(R.videos),
                                        'table': table, 'usage': llm.usage_since(snap)})
    save_json(OUT / 'video_eval_detail.json', detail)
