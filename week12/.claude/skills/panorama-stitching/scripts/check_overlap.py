"""Check that consecutive photos overlap enough to be stitched (SIFT + ratio test + RANSAC homography).

usage: python check_overlap.py <img1> <img2> [...]      or      python check_overlap.py <folder>
"""
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit('需要 opencv-python 與 numpy（本專案請用 conda 環境 mmip_week9 的 python）')


def imread(p, max_side=1000):
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)   # works with non-ASCII paths
    if img is None:
        sys.exit('無法讀取影像：%s' % p)
    s = max(img.shape[:2])
    if s > max_side:
        img = cv2.resize(img, None, fx=max_side / s, fy=max_side / s, interpolation=cv2.INTER_AREA)
    return img


def expand(args):
    out = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            out += sorted(x for x in p.iterdir() if x.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        else:
            out.append(p)
    return out


def main():
    paths = expand(sys.argv[1:])
    if len(paths) < 2:
        sys.exit(__doc__)
    sift = cv2.SIFT_create(4000)
    feats = []
    for p in paths:
        g = cv2.cvtColor(imread(p), cv2.COLOR_BGR2GRAY)
        k, d = sift.detectAndCompute(g, None)
        feats.append((k, d))
        print('%-40s keypoints=%d' % (p.name, len(k)))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    weak = 0
    for i in range(len(paths) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        good = [m[0] for m in bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        inl = 0
        if len(good) >= 4:
            H, mask = cv2.findHomography(np.float32([kb[m.trainIdx].pt for m in good]),
                                         np.float32([ka[m.queryIdx].pt for m in good]), cv2.RANSAC, 5.0)
            inl = int(mask.sum()) if mask is not None else 0
        ok = inl >= 30
        weak += not ok
        print('%s -> %s : good=%d inliers=%d  %s' % (paths[i].name, paths[i + 1].name, len(good), inl,
                                                     'OK' if ok else 'WEAK（重疊不足，可能接不起來）'))
    print('SUMMARY pairs=%d weak=%d -> %s' % (len(paths) - 1, weak, '可以拼接' if weak == 0 else '請先處理 WEAK 的照片'))


if __name__ == '__main__':
    main()
