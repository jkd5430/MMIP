"""Synthetic demo videos — ONLY to verify the VideoRAG pipeline before the student's own recordings exist.
NOT for submission (the assignment requires self-recorded videos).

talking/  demo_coffee_talk.mp4 : zh-TW Windows TTS narration (Microsoft Hanhan) over keyword slides
silent/   demo_app_settings.mp4: mock phone-app screen recording, cursor clicks through settings, no audio
"""
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .common import DATA

OUT = DATA / 'videos_demo'
FONT = 'C:/Windows/Fonts/msjh.ttc'

TALK = [
    ('手沖咖啡三步驟', '大家好，今天用一分鐘介紹手沖咖啡的三個步驟。'),
    ('步驟一：磨豆', '第一步是磨豆，建議使用中細研磨，粉量大約十五公克。'),
    ('步驟二：悶蒸', '第二步是悶蒸，先倒入三十毫升、攝氏九十二度的熱水，等待三十秒，讓咖啡粉釋放二氧化碳。'),
    ('步驟三：注水', '第三步是分段注水，以畫圓的方式慢慢注入，總水量大約二百二十五毫升，粉水比是一比十五。'),
    ('小提醒', '最後提醒大家，濾紙要先用熱水沖洗，可以去除紙味，也能預熱器具。'),
    ('謝謝收看', '以上就是今天的分享，謝謝收看。'),
]


def _font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def tts(text, wav):
    ps = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.SelectVoice('Microsoft Hanhan Desktop'); $s.Rate=0; $s.SetOutputToWaveFile('%s'); $s.Speak('%s'); $s.Dispose()"
          % (str(wav), text.replace("'", "''")))
    subprocess.run(['powershell', '-NoProfile', '-Command', ps], check=True)
    with wave.open(str(wav)) as w:
        return w.getnframes() / w.getframerate()


def slide(title, sub, idx):
    im = Image.new('RGB', (1280, 720), (250, 246, 238))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 1280, 90], fill=(92, 62, 40))
    d.text((40, 22), '咖啡小教室  第 %d 頁' % (idx + 1), font=_font(36), fill='white')
    d.text((80, 220), title, font=_font(84), fill=(60, 40, 25))
    # wrap subtitle
    line, y = '', 400
    for ch in sub:
        line += ch
        if len(line) >= 22:
            d.text((80, y), line, font=_font(40), fill=(80, 80, 80))
            line, y = '', y + 60
    if line:
        d.text((80, y), line, font=_font(40), fill=(80, 80, 80))
    # a simple drawn cup so frames have visual content
    d.ellipse([1000, 240, 1180, 300], outline=(92, 62, 40), width=6)
    d.rectangle([1010, 270, 1170, 420], outline=(92, 62, 40), width=6)
    return im


def make_talking(tmp):
    lst_v, lst_a = [], []
    for i, (title, text) in enumerate(TALK):
        wav = tmp / ('a%d.wav' % i)
        dur = tts(text, wav) + 0.6
        img = tmp / ('s%d.png' % i)
        slide(title, text, i).save(img)
        lst_v.append("file '%s'\nduration %.2f" % (img.as_posix(), dur))
        lst_a.append("file '%s'" % wav.as_posix())
    lst_v.append("file '%s'" % (tmp / ('s%d.png' % (len(TALK) - 1))).as_posix())
    (tmp / 'v.txt').write_text('\n'.join(lst_v), encoding='utf-8')
    (tmp / 'a.txt').write_text('\n'.join(lst_a), encoding='utf-8')
    out = OUT / 'talking' / 'demo_coffee_talk.mp4'
    out.parent.mkdir(parents=True, exist_ok=True)
    # pad each sentence's audio by the same 0.6 s used for the slide duration
    pads = []
    for i in range(len(TALK)):
        p = tmp / ('ap%d.wav' % i)
        subprocess.run([_ffmpeg(), '-y', '-i', str(tmp / ('a%d.wav' % i)), '-af', 'apad=pad_dur=0.6', str(p)],
                       check=True, capture_output=True)
        pads.append("file '%s'" % p.as_posix())
    (tmp / 'ap.txt').write_text('\n'.join(pads), encoding='utf-8')
    subprocess.run([_ffmpeg(), '-y', '-f', 'concat', '-safe', '0', '-i', str(tmp / 'v.txt'), '-f', 'concat', '-safe', '0',
                    '-i', str(tmp / 'ap.txt'), '-r', '10', '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-c:a', 'aac',
                    '-shortest', str(out)], check=True, capture_output=True)
    return out


STEPS = [  # (seconds, screen, cursor target, caption shown on screen)
    (4, 'home', (640, 650), '主畫面'),
    (5, 'home_tap', (1110, 80), '點右上角齒輪'),
    (6, 'settings', (640, 260), '設定頁'),
    (6, 'night_on', (1000, 260), '開啟夜間模式'),
    (7, 'slider', (900, 400), '亮度調到 70%'),
    (6, 'saved', (640, 600), '按下儲存'),
]


def app_frame(screen, cursor, label, t_in):
    im = Image.new('RGB', (1280, 720), (30, 30, 36) if screen in ('night_on', 'slider', 'saved') else (240, 242, 247))
    dark = screen in ('night_on', 'slider', 'saved')
    fg = (235, 235, 235) if dark else (30, 30, 30)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 1280, 120], fill=(46, 104, 196))
    d.text((40, 35), '智慧燈泡 App' if screen.startswith('home') else '設定', font=_font(44), fill='white')
    d.ellipse([1080, 50, 1140, 110], outline='white', width=5)
    d.text((1095, 55), '⚙', font=_font(36), fill='white')
    if screen.startswith('home'):
        d.text((80, 220), '客廳燈泡：開啟中', font=_font(48), fill=fg)
        d.rounded_rectangle([440, 600, 840, 690], 20, fill=(46, 104, 196))
        d.text((560, 620), '開／關', font=_font(40), fill='white')
    else:
        d.text((80, 230), '夜間模式', font=_font(44), fill=fg)
        on = screen in ('night_on', 'slider', 'saved')
        d.rounded_rectangle([940, 225, 1080, 295], 35, fill=(60, 180, 90) if on else (170, 170, 170))
        d.ellipse([1015, 230, 1075, 290] if on else [945, 230, 1005, 290], fill='white')
        d.text((80, 370), '亮度', font=_font(44), fill=fg)
        lvl = 0.4 if screen in ('settings', 'night_on') else min(0.7, 0.4 + 0.3 * t_in)
        d.rectangle([300, 395, 1100, 410], fill=(150, 150, 150))
        d.rectangle([300, 395, 300 + int(800 * lvl), 410], fill=(46, 104, 196))
        d.ellipse([300 + int(800 * lvl) - 20, 382, 300 + int(800 * lvl) + 20, 422], fill='white', outline=(46, 104, 196))
        d.text((1130, 380), '%d%%' % round(lvl * 100), font=_font(36), fill=fg)
        d.rounded_rectangle([490, 560, 790, 640], 20, fill=(46, 104, 196))
        d.text((585, 575), '儲存', font=_font(40), fill='white')
        if screen == 'saved':
            d.rounded_rectangle([390, 470, 890, 540], 15, fill=(60, 180, 90))
            d.text((480, 482), '✓ 設定已儲存', font=_font(36), fill='white')
    x, y = cursor
    d.polygon([(x, y), (x + 22, y + 52), (x + 30, y + 30), (x + 52, y + 22)], fill='white', outline='black')
    return im


def make_silent(tmp):
    fr_dir = tmp / 'frames'
    fr_dir.mkdir(exist_ok=True)
    fps, k, prev = 10, 0, (640, 360)
    for sec, screen, target, label in STEPS:
        n = sec * fps
        for j in range(n):
            a = min(1.0, j / (fps * 1.5))
            cur = (int(prev[0] + (target[0] - prev[0]) * a), int(prev[1] + (target[1] - prev[1]) * a))
            app_frame(screen, cur, label, j / n).save(fr_dir / ('%05d.png' % k))
            k += 1
        prev = target
    out = OUT / 'silent' / 'demo_app_settings.mp4'
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([_ffmpeg(), '-y', '-framerate', str(fps), '-i', str(fr_dir / '%05d.png'), '-pix_fmt', 'yuv420p',
                    '-c:v', 'libx264', str(out)], check=True, capture_output=True)
    return out


def build():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        a = make_talking(tmp)
        b = make_silent(tmp)
    print('demo videos:', a, b)
