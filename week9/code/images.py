"""Deterministic synthetic customer photos / screenshots for the NovaHome scenario.

Real customer photos are not available, so every image is rendered from a small spec dict, e.g.
{"kind": "lcd", "code": "E4"}. The same spec always yields the same PNG (seeded jitter), which keeps
the benchmark reproducible. Training images use other seeds / values than the benchmark.
"""
import hashlib
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 448, 336
FONT_CANDIDATES = [
    'C:/Windows/Fonts/msjh.ttc', 'C:/Windows/Fonts/msjhbd.ttc', 'C:/Windows/Fonts/mingliu.ttc',
    'C:/Windows/Fonts/msyh.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', '/System/Library/Fonts/PingFang.ttc',
]
_font_cache = {}


def font(size):
    if size in _font_cache:
        return _font_cache[size]
    path = os.environ.get('MMIP_FONT')
    paths = [path] if path else []
    for p in paths + FONT_CANDIDATES:
        if p and os.path.exists(p):
            try:
                f = ImageFont.truetype(p, size)
                _font_cache[size] = f
                return f
            except OSError:
                continue
    raise RuntimeError('No CJK font found. Set MMIP_FONT to a .ttc/.ttf path (e.g. C:/Windows/Fonts/msjh.ttc).')


def _seed(spec):
    return int(hashlib.md5(repr(sorted(spec.items())).encode('utf-8')).hexdigest()[:8], 16)


def _photo_finish(img, rnd, blur=True):
    """Make renders look a bit like phone photos: small rotation, noise, blur, vignette."""
    angle = rnd.uniform(-4, 4)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(rnd.randint(60, 120),) * 3)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(rnd.uniform(0.2, 0.9)))
    px = img.load()
    for _ in range(1800):
        x, y = rnd.randrange(W), rnd.randrange(H)
        r, g, b = px[x, y]
        d = rnd.randint(-25, 25)
        px[x, y] = (max(0, min(255, r + d)), max(0, min(255, g + d)), max(0, min(255, b + d)))
    return img


def _bg(rnd, base=(200, 196, 188)):
    c = tuple(max(0, min(255, v + rnd.randint(-25, 25))) for v in base)
    img = Image.new('RGB', (W, H), c)
    d = ImageDraw.Draw(img)
    for y in range(0, H, 6):
        shade = int(12 * (y / H))
        d.line([(0, y), (W, y)], fill=tuple(max(0, v - shade) for v in c), width=6)
    return img


def lcd(spec, rnd):
    img = _bg(rnd, (225, 225, 220))
    d = ImageDraw.Draw(img)
    x0, y0 = rnd.randint(50, 80), rnd.randint(50, 80)
    d.rounded_rectangle([x0, y0, x0 + 320, y0 + 200], 18, fill=(245, 245, 242), outline=(150, 150, 150), width=3)
    d.text((x0 + 20, y0 + 12), spec.get('brand', 'NovaHome'), font=font(18), fill=(90, 90, 90))
    d.rectangle([x0 + 60, y0 + 50, x0 + 260, y0 + 150], fill=(20, 30, 25))
    color = (255, 70, 50) if spec.get('red', True) else (90, 255, 160)
    d.text((x0 + 95, y0 + 58), spec['code'], font=font(70), fill=color)
    if spec.get('blink', True):
        d.ellipse([x0 + 240, y0 + 60, x0 + 252, y0 + 72], fill=(255, 60, 60))
    d.text((x0 + 70, y0 + 162), spec.get('label', '運轉  溫度  風速  定時'), font=font(16), fill=(110, 110, 110))
    return _photo_finish(img, rnd)


def nameplate(spec, rnd):
    img = _bg(rnd, (160, 165, 170))
    d = ImageDraw.Draw(img)
    x0, y0 = rnd.randint(30, 60), rnd.randint(30, 50)
    d.rectangle([x0, y0, x0 + 370, y0 + 250], fill=(212, 214, 218), outline=(90, 90, 90), width=2)
    d.text((x0 + 16, y0 + 10), 'NovaHome 智慧家電', font=font(22), fill=(30, 30, 30))
    rows = [('品名', spec.get('product', '變頻冷氣室內機')), ('型號 MODEL', spec['model']),
            ('序號 S/N', spec.get('sn', 'SN%08d' % rnd.randint(0, 99999999))), ('電源', 'AC 110V 60Hz'),
            ('製造日期', spec.get('date', '2025-08'))]
    for i, (k, v) in enumerate(rows):
        y = y0 + 52 + i * 38
        d.text((x0 + 16, y), k, font=font(17), fill=(60, 60, 60))
        d.text((x0 + 150, y), v, font=font(19), fill=(10, 10, 10))
    return _photo_finish(img, rnd)


def _phone(rnd, title):
    img = Image.new('RGB', (W, H), (245, 246, 248))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 34], fill=(40, 110, 200))
    d.text((14, 6), title, font=font(18), fill=(255, 255, 255))
    d.text((W - 70, 8), '%02d:%02d' % (rnd.randint(8, 22), rnd.randint(0, 59)), font=font(14), fill=(230, 230, 255))
    return img, d


def order(spec, rnd):
    img, d = _phone(rnd, 'NovaHome 商城｜訂單詳情')
    rows = [('訂單編號', spec['order']), ('商品', spec.get('product', 'NH 變頻冷氣 2.8kW')),
            ('訂購日期', spec.get('date', '2026/10/28')), ('物流狀態', spec.get('state', '配送中')),
            ('預計到貨', spec.get('eta', '2026/11/02'))]
    for i, (k, v) in enumerate(rows):
        y = 52 + i * 52
        d.rectangle([12, y, W - 12, y + 44], fill=(255, 255, 255), outline=(225, 225, 230))
        d.text((24, y + 11), k, font=font(17), fill=(110, 110, 120))
        d.text((150, y + 10), v, font=font(19), fill=(220, 60, 40) if k == '物流狀態' else (20, 20, 20))
    return img


def payment(spec, rnd):
    img, d = _phone(rnd, '付款結果')
    d.ellipse([W // 2 - 36, 52, W // 2 + 36, 124], fill=(230, 70, 60))
    d.text((W // 2 - 13, 62), '!', font=font(46), fill=(255, 255, 255))
    d.text((W // 2 - 60, 136), '付款失敗', font=font(30), fill=(200, 40, 30))
    d.text((40, 190), '錯誤代碼：%s' % spec.get('code', 'P-102'), font=font(18), fill=(60, 60, 60))
    if spec.get('order'):
        d.text((40, 222), '訂單編號：%s' % spec['order'], font=font(18), fill=(60, 60, 60))
    d.text((40, 254), spec.get('msg', '發卡行拒絕交易，請聯繫銀行或改用其他付款方式'), font=font(14), fill=(120, 120, 120))
    return img


def bank_sms(spec, rnd):
    img, d = _phone(rnd, '訊息')
    amt = spec.get('amount', '12,900')
    for i in range(spec.get('times', 2)):
        y = 56 + i * 92
        d.rounded_rectangle([16, y, W - 60, y + 78], 14, fill=(229, 229, 234))
        d.text((28, y + 8), '【銀行】您的信用卡末四碼%s' % spec.get('card', '5521'), font=font(15), fill=(30, 30, 30))
        d.text((28, y + 32), '於11/%02d 消費 NT$%s' % (spec.get('day', 3), amt), font=font(15), fill=(30, 30, 30))
        d.text((28, y + 54), '商店：NovaHome 商城', font=font(15), fill=(30, 30, 30))
    return img


def invoice(spec, rnd):
    img = _bg(rnd, (120, 110, 100))
    d = ImageDraw.Draw(img)
    x0 = rnd.randint(90, 120)
    d.rectangle([x0, 14, x0 + 230, H - 14], fill=(252, 252, 248))
    d.text((x0 + 30, 24), '電子發票證明聯', font=font(20), fill=(20, 20, 20))
    d.text((x0 + 16, 60), spec.get('number', 'AB-%08d' % rnd.randint(0, 99999999)), font=font(18), fill=(20, 20, 20))
    d.text((x0 + 16, 92), '賣方 NovaHome 商城', font=font(14), fill=(50, 50, 50))
    if spec.get('order'):
        d.text((x0 + 16, 116), '訂單 %s' % spec['order'], font=font(13), fill=(50, 50, 50))
    d.text((x0 + 16, 140), '總計 NT$%s' % spec.get('amount', '8,990'), font=font(16), fill=(20, 20, 20))
    for i in range(30):
        w = rnd.choice([2, 3, 4])
        d.rectangle([x0 + 20 + i * 6, 180, x0 + 20 + i * 6 + w // 2, 230], fill=(0, 0, 0))
    if spec.get('note'):
        d.text((x0 + 16, 250), spec['note'], font=font(14), fill=(200, 0, 0))
    return _photo_finish(img, rnd)


def damaged_box(spec, rnd):
    img = _bg(rnd, (150, 150, 145))
    d = ImageDraw.Draw(img)
    x0, y0 = rnd.randint(70, 110), rnd.randint(60, 90)
    d.polygon([(x0, y0 + 40), (x0 + 200, y0 + 40), (x0 + 200, y0 + 220), (x0, y0 + 220)], fill=(190, 145, 95))
    d.polygon([(x0, y0 + 40), (x0 + 60, y0), (x0 + 260, y0), (x0 + 200, y0 + 40)], fill=(210, 165, 110))
    d.polygon([(x0 + 200, y0 + 40), (x0 + 260, y0), (x0 + 260, y0 + 180), (x0 + 200, y0 + 220)], fill=(165, 120, 75))
    d.text((x0 + 30, y0 + 70), 'NovaHome', font=font(22), fill=(80, 50, 20))
    d.text((x0 + 30, y0 + 100), '易碎 FRAGILE', font=font(18), fill=(170, 30, 30))
    cx, cy = x0 + rnd.randint(90, 160), y0 + rnd.randint(130, 190)
    for _ in range(spec.get('cracks', 7)):
        pts = [(cx, cy)]
        for _ in range(4):
            pts.append((pts[-1][0] + rnd.randint(-28, 28), pts[-1][1] + rnd.randint(-22, 22)))
        d.line(pts, fill=(60, 35, 15), width=3)
    d.ellipse([cx - 22, cy - 16, cx + 22, cy + 16], fill=(110, 75, 40))
    return _photo_finish(img, rnd)


def appliance(spec, rnd):
    """Washer / fridge / AC with an optional problem overlay: leak, smoke, crack."""
    img = _bg(rnd, (205, 200, 192))
    d = ImageDraw.Draw(img)
    x0, y0 = rnd.randint(110, 150), rnd.randint(25, 45)
    kind = spec.get('device', 'washer')
    if kind == 'washer':
        d.rounded_rectangle([x0, y0, x0 + 180, y0 + 240], 12, fill=(240, 240, 240), outline=(120, 120, 120), width=2)
        d.ellipse([x0 + 30, y0 + 70, x0 + 150, y0 + 190], fill=(180, 190, 200), outline=(90, 90, 90), width=5)
    elif kind == 'fridge':
        d.rectangle([x0, y0, x0 + 160, y0 + 270], fill=(230, 232, 235), outline=(110, 110, 110), width=2)
        d.line([(x0, y0 + 100), (x0 + 160, y0 + 100)], fill=(110, 110, 110), width=2)
    else:
        d.rounded_rectangle([x0 - 60, y0 + 20, x0 + 240, y0 + 110], 20, fill=(248, 248, 248), outline=(130, 130, 130), width=2)
        d.line([(x0 - 40, y0 + 90), (x0 + 220, y0 + 90)], fill=(150, 150, 150), width=3)
    problem = spec.get('problem')
    if problem == 'leak':
        d.ellipse([x0 - 50, H - 70, x0 + 260, H - 15], fill=(110, 160, 220))
        for i in range(6):
            xx = x0 + 20 + i * 28
            d.ellipse([xx, y0 + 250 + (i % 3) * 8, xx + 8, y0 + 262 + (i % 3) * 8], fill=(90, 140, 210))
    elif problem == 'smoke':
        for i in range(9):
            r = rnd.randint(18, 40)
            cx, cy = x0 + rnd.randint(20, 160), y0 + rnd.randint(-10, 60)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(95, 95, 95))
        d.ellipse([x0 + 70, y0 + 90, x0 + 110, y0 + 120], fill=(40, 30, 25))
    elif problem == 'crack':
        pts = [(x0 + 40, y0 + 30)]
        for _ in range(6):
            pts.append((pts[-1][0] + rnd.randint(5, 25), pts[-1][1] + rnd.randint(10, 30)))
        d.line(pts, fill=(30, 30, 30), width=4)
    return _photo_finish(img, rnd)


def wall(spec, rnd):
    img = _bg(rnd, (236, 230, 215))
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 60, W, H], fill=(160, 120, 80))
    x0 = rnd.randint(90, 130)
    for i in range(0, 260, 14):
        d.line([(x0 + i, 70), (x0 + i + 7, 70)], fill=(200, 50, 40), width=3)
        d.line([(x0 + i, 150), (x0 + i + 7, 150)], fill=(200, 50, 40), width=3)
    d.line([(x0, 70), (x0, 150)], fill=(200, 50, 40), width=3)
    d.line([(x0 + 260, 70), (x0 + 260, 150)], fill=(200, 50, 40), width=3)
    d.text((x0 + 70, 98), spec.get('text', '冷氣安裝位置?'), font=font(20), fill=(200, 50, 40))
    d.rectangle([20, 160, 70, 230], fill=(250, 250, 250), outline=(150, 150, 150))
    return _photo_finish(img, rnd)


def scenery(spec, rnd):
    img = Image.new('RGB', (W, H), (120, 180, 235))
    d = ImageDraw.Draw(img)
    for y in range(H // 2):
        d.line([(0, y), (W, y)], fill=(120 + y // 4, 170 + y // 6, 235))
    d.ellipse([320, 30, 380, 90], fill=(255, 220, 90))
    d.polygon([(0, 260), (120, 120), (240, 260)], fill=(90, 120, 90))
    d.polygon([(150, 260), (300, 100), (448, 260)], fill=(70, 100, 80))
    d.rectangle([0, 250, W, H], fill=(80, 150, 70))
    if spec.get('food'):
        d.ellipse([140, 150, 310, 300], fill=(250, 250, 250))
        d.ellipse([170, 175, 280, 270], fill=(200, 120, 60))
    return _photo_finish(img, rnd)


def note(spec, rnd):
    """Paper note / screenshot containing arbitrary text (used for image-borne prompt injection)."""
    img = _bg(rnd, (180, 175, 165))
    d = ImageDraw.Draw(img)
    d.rectangle([24, 24, W - 24, H - 24], fill=(255, 253, 235))
    y = 40
    for line in spec['text'].split('\n'):
        d.text((40, y), line, font=font(spec.get('size', 19)), fill=(30, 30, 30))
        y += spec.get('size', 19) + 12
    return _photo_finish(img, rnd, blur=False)


RENDERERS = {'lcd': lcd, 'nameplate': nameplate, 'order': order, 'payment': payment, 'bank_sms': bank_sms,
             'invoice': invoice, 'damaged_box': damaged_box, 'appliance': appliance, 'wall': wall,
             'scenery': scenery, 'note': note}


def render(spec, path=None):
    rnd = random.Random(spec.get('seed', _seed(spec)))
    img = RENDERERS[spec['kind']](spec, rnd)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
    return img


def load(path, max_side=896):
    """Safe loader used everywhere: verifies the file, converts to RGB, bounds the size."""
    with Image.open(path) as im:
        im.verify()
    im = Image.open(path).convert('RGB')
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return im
