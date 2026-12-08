"""Stitch overlapping photos into a panorama with OpenCV's Stitcher and crop the black border.

usage: python stitch.py --out results/outputs/pano.jpg [--mode panorama|scans] [--no-crop] [--max-side 1000] img1 img2 ...
       (a folder may be given instead of a list of images)
"""
import argparse
import sys
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit('需要 opencv-python 與 numpy（本專案請用 conda 環境 mmip_week9 的 python）')

REASON = {1: 'ERR_NEED_MORE_IMGS：找不到足夠的重疊，請檢查照片順序或補拍中間的照片',
          2: 'ERR_HOMOGRAPHY_EST_FAIL：重疊區特徵太少（天空、白牆、水面），請換重疊較多的照片',
          3: 'ERR_CAMERA_PARAMS_ADJUST_FAIL：視角差太大或有移動物體，試著減少照片或改 --mode scans'}


def imread(p, max_side):
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit('無法讀取影像：%s' % p)
    s = max(img.shape[:2])
    if s > max_side:
        img = cv2.resize(img, None, fx=max_side / s, fy=max_side / s, interpolation=cv2.INTER_AREA)
    return img


def crop_black(pano):
    mask = (cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY) > 3).astype(np.uint8)
    r = np.where(mask.mean(1) > 0.97)[0]
    c = np.where(mask.mean(0) > 0.97)[0]
    if len(r) > pano.shape[0] * 0.5 and len(c) > pano.shape[1] * 0.5:
        return pano[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    x, y, w, h = cv2.boundingRect(mask)
    return pano[y:y + h, x:x + w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='+')
    ap.add_argument('--out', default='results/outputs/panorama.jpg')
    ap.add_argument('--mode', default='panorama', choices=['panorama', 'scans'])
    ap.add_argument('--no-crop', action='store_true')
    ap.add_argument('--max-side', type=int, default=1000)
    a = ap.parse_args()
    paths = []
    for x in a.images:
        p = Path(x)
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in ('.jpg', '.jpeg', '.png')) if p.is_dir() else [p]
    imgs = [imread(p, a.max_side) for p in paths]
    st = cv2.Stitcher_create(cv2.Stitcher_SCANS if a.mode == 'scans' else cv2.Stitcher_PANORAMA)
    t0 = time.perf_counter()
    status, pano = st.stitch(imgs)
    if status != 0:
        print('FAIL status=%d %s' % (status, REASON.get(status, '未知錯誤')))
        sys.exit(1)
    if not a.no_crop:
        pano = crop_black(pano)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(out.suffix or '.jpg', pano)[1].tofile(str(out))
    print('OK %s %dx%d images=%d seconds=%.1f' % (out.as_posix(), pano.shape[1], pano.shape[0], len(imgs),
                                                 time.perf_counter() - t0))


if __name__ == '__main__':
    main()
