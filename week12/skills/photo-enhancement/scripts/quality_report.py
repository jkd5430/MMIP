"""Measure photo quality and recommend enhancement operations.

usage: python quality_report.py <image>
"""
import sys

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit('需要 opencv-python 與 numpy（本專案請用 conda 環境 mmip_week9 的 python）')


def imread(p):
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit('無法讀取影像：%s' % p)
    return img


def metrics(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, gr, r = [float(img[..., i].mean()) for i in range(3)]
    mean = (b + gr + r) / 3
    noise = float(np.median(np.abs(g.astype(np.float32) - cv2.medianBlur(g, 3).astype(np.float32))))
    return {'brightness': float(g.mean()), 'contrast': float(g.std()),
            'sharpness': float(cv2.Laplacian(g, cv2.CV_64F).var()),
            'color_cast': max(abs(b - mean), abs(gr - mean), abs(r - mean)), 'noise': noise,
            'channel_means_bgr': [round(b, 1), round(gr, 1), round(r, 1)]}


def recommend(m):
    ops, why = [], []
    if m['color_cast'] > 8:
        ops.append('wb'); why.append('色偏 %.1f > 8' % m['color_cast'])
    if m['noise'] > 4:
        ops.append('denoise'); why.append('雜訊 %.1f > 4' % m['noise'])
    if m['brightness'] < 90:
        ops.append('gamma'); why.append('偏暗 %.0f < 90（建議 --gamma 0.8）' % m['brightness'])
    if m['contrast'] < 55:
        ops.append('clahe'); why.append('對比 %.1f < 55' % m['contrast'])
    if m['sharpness'] < 300:
        ops.append('sharpen'); why.append('清晰度 %.0f < 300' % m['sharpness'])
    return ops, why


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    img = imread(sys.argv[1])
    m = metrics(img)
    print('image      %s  (%dx%d)' % (sys.argv[1], img.shape[1], img.shape[0]))
    print('brightness %.1f   (0-255, 理想 100-160)' % m['brightness'])
    print('contrast   %.1f   (灰階標準差, < 55 偏灰)' % m['contrast'])
    print('sharpness  %.0f   (Laplacian 變異數, < 300 偏模糊)' % m['sharpness'])
    print('color_cast %.1f   (BGR 平均 %s, > 8 有色偏)' % (m['color_cast'], m['channel_means_bgr']))
    print('noise      %.1f   (> 4 雜訊明顯)' % m['noise'])
    ops, why = recommend(m)
    print('REASONS    ' + ('; '.join(why) if why else '各項指標正常'))
    print('RECOMMEND ops=%s' % (','.join(ops) if ops else 'none'))


if __name__ == '__main__':
    main()
