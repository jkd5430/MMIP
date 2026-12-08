"""HW2 advanced — speech functions (10, 11) so the agent can hold a spoken conversation.

10 text_to_speech  Windows SAPI (System.Speech), voice "Microsoft Hanhan" zh-TW — offline, no key
11 speech_to_text  Whisper-medium (Hugging Face transformers, the model downloaded in week 10) on GPU/CPU

Audio in any format the browser records (webm/ogg/wav/mp3) is decoded with the ffmpeg bundled in imageio-ffmpeg.
"""
import base64
import re
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np

from .common import DATA, OUT, WEEK10, rel, resolve, to_tw

AUDIO = OUT / 'audio'
_asr, _asr_lock = None, threading.Lock()


def _ps_quote(s):
    return "'" + str(s).replace("'", "''") + "'"


def text_to_speech(text, output_name='', rate=0):
    text = re.sub(r'[*#`>|]', ' ', str(text)).strip()          # markdown symbols are read out loud otherwise
    if not text:
        return {'error': 'text 不可為空'}
    AUDIO.mkdir(parents=True, exist_ok=True)
    name = re.sub(r'[^\w\-]+', '_', output_name)[:40] if output_name else 'tts_%d' % int(time.time() * 1000)
    out = AUDIO / (name + '.wav')
    cjk = len(re.findall(r'[一-鿿]', text))
    voice = 'Microsoft Hanhan Desktop' if cjk or not text.isascii() else 'Microsoft Zira Desktop'
    txt_file = AUDIO / (name + '.txt')                     # pass text via a UTF-8 file: no quoting problems
    txt_file.write_text(text, encoding='utf-8')
    script = ('Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
              'try { $s.SelectVoice(%s) } catch {}; $s.Rate = %d; $s.SetOutputToWaveFile(%s); '
              '$s.Speak([IO.File]::ReadAllText(%s, [Text.Encoding]::UTF8)); $s.Dispose()'
              % (_ps_quote(voice), int(rate), _ps_quote(str(out)), _ps_quote(str(txt_file))))
    t0 = time.perf_counter()
    r = subprocess.run(['powershell', '-NoProfile', '-Command', script], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=120)
    txt_file.unlink()
    if r.returncode != 0 or not out.exists():
        return {'error': 'TTS 失敗：%s' % r.stderr.decode('utf-8', 'replace')[:300]}
    with wave.open(str(out)) as w:
        dur = w.getnframes() / w.getframerate()
    return {'audio': rel(out), 'voice': voice, 'duration_s': round(dur, 2), 'characters': len(text),
            'synth_seconds': round(time.perf_counter() - t0, 2)}


def load_audio(path):
    """Any audio file -> float32 mono 16 kHz."""
    import imageio_ffmpeg
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-i', str(resolve(path)), '-vn', '-ac', '1', '-ar', '16000',
                        '-f', 's16le', '-'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise ValueError('無法解碼音訊：%s' % r.stderr.decode('utf-8', 'replace')[-300:])
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _model():
    global _asr
    if _asr is None:
        import torch
        from transformers import pipeline
        path = WEEK10 / 'data' / 'models' / 'whisper-medium'
        if not path.exists():
            raise RuntimeError('找不到 Whisper 模型：%s（第十週下載的模型）' % path)
        dev = 0 if torch.cuda.is_available() else -1
        try:
            _asr = pipeline('automatic-speech-recognition', model=str(path), device=dev,
                            torch_dtype=torch.float16 if dev == 0 else torch.float32)
        except RuntimeError:  # GPU full (LLM is loaded there): fall back to CPU
            _asr = pipeline('automatic-speech-recognition', model=str(path), device=-1)
    return _asr


def speech_to_text(audio_path, language='zh'):
    t0 = time.perf_counter()
    x = load_audio(audio_path)
    if len(x) < 1600:
        return {'error': '音訊太短（< 0.1 秒）'}
    with _asr_lock:
        out = _model()({'raw': x, 'sampling_rate': 16000}, chunk_length_s=30,
                       generate_kwargs={'language': language, 'task': 'transcribe'})
    text = out['text'].strip()
    if language.startswith('zh'):
        text = to_tw(text)
    return {'text': text, 'audio': rel(resolve(audio_path)), 'duration_s': round(len(x) / 16000, 2),
            'model': 'whisper-medium', 'asr_seconds': round(time.perf_counter() - t0, 2)}


def save_upload(b64, ext='webm'):
    AUDIO.mkdir(parents=True, exist_ok=True)
    p = AUDIO / ('mic_%d.%s' % (int(time.time() * 1000), re.sub(r'\W', '', ext) or 'webm'))
    p.write_bytes(base64.b64decode(b64))
    return p


def tools():
    from .registry import Tool
    return [
        Tool('text_to_speech', text_to_speech, '把文字轉成語音檔（wav，繁體中文女聲），讓使用者用聽的。',
             {'text': '要念出的文字', 'output_name': '輸出檔名（選填）', 'rate': '語速 -10~10，預設 0'},
             number=10, cacheable=True),
        Tool('speech_to_text', speech_to_text, '把語音檔（wav/webm/mp3）轉成文字（Whisper 語音辨識）。',
             {'audio_path': '音訊檔路徑', 'language': '語言代碼，預設 zh'}, number=11, file_args=('audio_path',)),
    ]
