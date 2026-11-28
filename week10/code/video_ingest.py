"""Part 2: build the Video Corpus index (offline stage of VideoRAG).

data/videos/talking/*.mp4   videos with speech
data/videos/silent/*.mp4    operation videos without speech
(optional) data/videos/meta.json  {"file name": {"title": "...", "description": "..."}}

Per video:
  1. sample frames at 1 fps (cv2)              -> data/video_index/<vid>/frames/*.jpg
  2. CLIP image features of every sampled frame
  3. K-means on CLIP features -> up to 64 representative key frames (lecture p60)
  4. audio -> Whisper (timestamps) when the video has speech; an RMS check avoids Whisper hallucinating on silence
  5. Gemini captions every ~10 s segment from 3 frames: actions, objects, on-screen text (auxiliary text for
     silent videos, as VideoRAG does when subtitles are missing)
  6. 10-second segments: text = ASR + caption (BGE-M3), visual = mean CLIP of its frames
  7. a short video summary (title + what it shows) for video-level retrieval
"""
import json
import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from . import embed, llm
from .common import DATA, read_json, save_json, to_tw

INDEX = DATA / 'video_index'
EXTS = ('.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v')
SEG = 10.0


def list_videos(root):
    root = Path(root)
    out = []
    meta = read_json(root / 'meta.json') if (root / 'meta.json').exists() else {}
    for kind in ('talking', 'silent'):
        for p in sorted((root / kind).glob('*')) if (root / kind).exists() else []:
            if p.suffix.lower() in EXTS:
                out.append({'path': p, 'kind': kind, 'meta': meta.get(p.name, {})})
    return out


def vid_id(p):
    import hashlib
    return Path(p).stem[:40].replace(' ', '_') + '_' + hashlib.md5(str(p.name).encode('utf-8')).hexdigest()[:6]


def probe_duration(path):
    import imageio_ffmpeg
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-i', str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    m = re.search(r'Duration: (\d+):(\d+):([\d.]+)', r.stderr.decode('utf-8', 'replace'))
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0


def sample_frames(path, out_dir, fps=1.0, max_frames=900):
    """ffmpeg fps filter: robust to VFR, phone rotation metadata and odd codecs (better than cv2 seeking)."""
    import imageio_ffmpeg
    dur = probe_duration(path)
    if dur and dur * fps > max_frames:
        fps = max_frames / dur
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob('*.jpg'):
        f.unlink()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-i', str(path), '-vf',
                    'fps=%g,scale=640:640:force_original_aspect_ratio=decrease' % fps, '-q:v', '3',
                    str(out_dir / 'f%06d.jpg')], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    frames = []
    for i, f in enumerate(sorted(out_dir.glob('f*.jpg'))):
        t = round(i / fps, 1)
        g = out_dir / ('t%06.1f.jpg' % t)
        f.replace(g)
        frames.append({'t': t, 'file': g.name})
    return frames, max(dur, frames[-1]['t'] + 1 if frames else 0), fps


def extract_audio(path, wav):
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run([exe, '-y', '-i', str(path), '-vn', '-ac', '1', '-ar', '16000', '-f', 'wav', str(wav)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return r.returncode == 0 and wav.exists() and wav.stat().st_size > 1000


def read_wav(wav):
    with wave.open(str(wav)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return x


def speech_ratio(x, sr=16000):
    """Share of 30 ms frames clearly above the noise floor — a cheap voice-activity estimate."""
    if len(x) < sr:
        return 0.0
    f = x[:len(x) // 480 * 480].reshape(-1, 480)
    rms = np.sqrt((f ** 2).mean(1) + 1e-12)
    floor = np.percentile(rms, 10)
    return float((rms > max(floor * 4, 0.01)).mean())


_asr = None


def whisper(x):
    global _asr
    import torch
    from transformers import pipeline
    if _asr is None:
        dev = 0 if torch.cuda.is_available() else -1
        _asr = pipeline('automatic-speech-recognition', model=str(DATA / 'models' / 'whisper-medium'),
                        torch_dtype=torch.float16 if dev == 0 else torch.float32, device=dev)
    out = _asr({'raw': x, 'sampling_rate': 16000}, chunk_length_s=30, batch_size=4, return_timestamps=True,
               generate_kwargs={'language': 'zh', 'task': 'transcribe'})
    segs = []
    for c in out.get('chunks', []):
        a, b = c['timestamp']
        txt = to_tw(c['text'].strip())
        if txt:
            segs.append({'start': float(a or 0), 'end': float(b if b is not None else (a or 0) + 5), 'text': txt})
    return segs


def kmeans_keyframes(feats, k=64, seed=0):
    from sklearn.cluster import KMeans
    # static scenes (slides) give duplicate frames: never ask for more clusters than distinct frames
    k = min(k, len(np.unique(np.round(feats, 3), axis=0)))
    if k <= 1:
        return list(range(len(feats)))
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(feats)
    keys = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        if not len(idx):
            continue
        d = ((feats[idx] - km.cluster_centers_[c]) ** 2).sum(1)
        keys.append(int(idx[np.argmin(d)]))
    return sorted(set(keys))


CAP_SCHEMA = {'type': 'OBJECT', 'properties': {'caption': {'type': 'STRING'}, 'screen_text': {'type': 'STRING'}},
              'required': ['caption', 'screen_text']}
CAP_PROMPT = ('這是影片「{title}」在 {a}–{b} 秒、依時間排列的 {n} 張畫面（每張前面標了秒數）。請用繁體中文：\n'
              'caption：依時間順序描述畫面「看得到」的變化：人物動作、按了哪個位置、切換到哪個頁面（寫出頁面標題）、'
              '介面顏色（深色／淺色）或數值是否改變、出現什麼物品或文字。1–4 句，只寫畫面上確實可見的事，'
              '不要推測操作目的或功能名稱；看不出按了什麼就說「點了某個按鈕」。\n'
              'screen_text：列出畫面上看得到的重要文字（標題、按鈕、數字），每個只寫一次、不要逐秒重複，'
              '最多 150 字；沒有就留空。')


def caption_segment(title, a, b, frame_paths, times=None):
    parts = [{'text': CAP_PROMPT.format(title=title, a=int(a), b=int(b), n=len(frame_paths))}]
    for i, p in enumerate(frame_paths):
        if times:
            parts.append({'text': '第 %.0f 秒：' % times[i]})
        parts.append(llm.image_part(p, max_side=640))
    r = llm.generate(parts, schema=CAP_SCHEMA)
    j = r['json'] or {}
    if not j and r.get('text'):
        # the model sometimes loops on screen_text until the token limit; keep the caption from the truncated JSON
        m = re.search(r'"caption"\s*:\s*"((?:[^"\\]|\\.)*)"', r['text'])
        j = {'caption': m.group(1) if m else ''}
        print('    caption JSON truncated at %d-%ds, recovered caption: %s' % (a, b, bool(m)), flush=True)
    return (j.get('caption') or '').strip(), (j.get('screen_text') or '').strip()[:400]


def ingest(v, args, force=False):
    vid = vid_id(v['path'])
    d = INDEX / vid
    if (d / 'index.json').exists() and not force:
        idx = read_json(d / 'index.json')
        if idx.get('source_mtime') == v['path'].stat().st_mtime:
            print('  cached', v['path'].name)
            return idx
    t0 = time.time()
    title = v['meta'].get('title') or v['path'].stem
    print('  ingest %s (%s)' % (v['path'].name, v['kind']), flush=True)
    frames, dur, fps = sample_frames(v['path'], d / 'frames')
    from PIL import Image
    clip = embed.get('clip')
    feats = clip.images([Image.open(d / 'frames' / f['file']).convert('RGB') for f in frames])
    keys = kmeans_keyframes(feats, 64)
    # ---- speech
    asr, sp = [], 0.0
    wav = d / 'audio.wav'
    if extract_audio(v['path'], wav):
        x = read_wav(wav)
        sp = speech_ratio(x)
        if sp > 0.15 or v['kind'] == 'talking':
            asr = whisper(x)
        wav.unlink()
    # ---- segments
    n_seg = max(1, int(np.ceil(dur / SEG)))
    segs = []
    for s in range(n_seg):
        a, b = s * SEG, min(dur, (s + 1) * SEG)
        fidx = [i for i, f in enumerate(frames) if a <= f['t'] < b] or [min(range(len(frames)), key=lambda i: abs(frames[i]['t'] - a))]
        text = ' '.join(x['text'] for x in asr if x['end'] > a and x['start'] < b)
        cap, scr = '', ''
        if args.caption_backend == 'gemini' and llm.available():
            # up to 6 evenly spaced frames (about one every 2 s) so short UI changes are not skipped
            pick = list(dict.fromkeys(fidx[round(k * (len(fidx) - 1) / 5)] for k in range(6))) if len(fidx) > 6 else fidx
            cap, scr = caption_segment(title, a, b, [d / 'frames' / frames[i]['file'] for i in pick],
                                       [frames[i]['t'] for i in pick])
        segs.append({'sid': s, 'start': a, 'end': b, 'asr': text, 'caption': cap, 'screen_text': scr,
                     'frames': fidx})
    # ---- summary for video-level retrieval
    summary = ''
    if llm.available():
        body = '\n'.join('[%02d:%02d] %s %s %s' % (s['start'] // 60, s['start'] % 60, s['asr'], s['caption'],
                                                    s['screen_text']) for s in segs)
        summary = llm.generate('以下是影片「%s」逐段的語音轉文字與畫面描述。請用 2–3 句繁體中文摘要影片內容與主題。\n%s'
                               % (title, body[:12000]))['text'].strip()
    E = embed.get('embed')
    seg_text = ['%s｜%s %s %s' % (title, s['asr'], s['caption'], s['screen_text']) for s in segs]
    tvec = E.encode(seg_text, max_len=512)
    vvec = np.stack([feats[s['frames']].mean(0) for s in segs])
    vvec /= np.linalg.norm(vvec, axis=1, keepdims=True) + 1e-8
    svec = E.encode([title + '\n' + summary + '\n' + (v['meta'].get('description') or '')], max_len=512)[0]
    np.savez(d / 'vectors.npz', frame_clip=feats, seg_text=tvec, seg_clip=vvec, summary=svec)
    idx = {'vid': vid, 'file': str(v['path']), 'name': v['path'].name, 'kind': v['kind'], 'title': title,
           'duration': dur, 'fps': fps, 'has_speech': bool(asr), 'speech_ratio': sp, 'frames': frames,
           'keyframes': keys, 'asr': asr, 'segments': segs, 'summary': summary,
           'source_mtime': v['path'].stat().st_mtime, 'ingest_s': time.time() - t0}
    save_json(d / 'index.json', idx)
    print('    %.0fs video, %d frames, %d key frames, %d ASR chunks, %d segments, %.0fs' % (
        dur, len(frames), len(keys), len(asr), len(segs), time.time() - t0), flush=True)
    return idx


def ingest_all(args):
    vids = list_videos(args.videos)
    if not vids:
        print('找不到影片：請把影片放在 %s\\talking 與 %s\\silent' % (args.videos, args.videos))
        return []
    snap = llm.usage_snapshot()
    out = [ingest(v, args) for v in vids]
    save_json(INDEX / 'corpus.json', {'videos': [{k: i[k] for k in ('vid', 'name', 'kind', 'title', 'duration',
                                                                    'has_speech')} for i in out],
                                      'root': str(args.videos), 'usage': llm.usage_since(snap)})
    return out


def load_corpus(root=None):
    c = read_json(INDEX / 'corpus.json') if (INDEX / 'corpus.json').exists() else {'videos': []}
    out = []
    for v in c['videos']:
        d = INDEX / v['vid']
        if (d / 'index.json').exists():
            idx = read_json(d / 'index.json')
            idx['vec'] = dict(np.load(d / 'vectors.npz'))
            out.append(idx)
    return out
