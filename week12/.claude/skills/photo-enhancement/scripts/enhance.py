"""Enhance a photo with a chain of operations and report before/after metrics.

usage: python enhance.py --in <image> --out <output.jpg> --ops wb,clahe,denoise,sharpen,gamma [--gamma 0.8]
"""
import argparse
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit('需要 opencv-python 與 numpy（本專案請用 conda 環境 mmip_week9 的 python）')

sys.path.insert(0, str(Path(__file__).parent))
from quality_report import imread, metrics  # noqa: E402


def wb(img, a):
    """Gray-world white balance."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    f *= means.mean() / (means + 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def clahe(img, a):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=a.clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(img, a):
    return cv2.fastNlMeansDenoisingColored(img, None, a.h, a.h, 7, 21)


def sharpen(img, a):
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 1 + a.amount, blur, -a.amount, 0)


def gamma(img, a):
    lut = np.array([((i / 255.0) ** a.gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


OPS = {'wb': wb, 'clahe': clahe, 'denoise': denoise, 'sharpen': sharpen, 'gamma': gamma}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ops', default='wb,clahe,sharpen')
    ap.add_argument('--gamma', type=float, default=0.8)
    ap.add_argument('--clip', type=float, default=2.0, help='CLAHE clip limit')
    ap.add_argument('--h', type=float, default=6.0, help='denoise strength')
    ap.add_argument('--amount', type=float, default=0.6, help='unsharp amount')
    a = ap.parse_args()
    img = imread(a.inp)
    before = metrics(img)
    done = []
    for op in [o.strip() for o in a.ops.split(',') if o.strip() and o.strip() != 'none']:
        if op not in OPS:
            sys.exit('未知的 op：%s（可用：%s）' % (op, ', '.join(OPS)))
        img = OPS[op](img, a)
        done.append(op)
    after = metrics(img)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(out.suffix or '.jpg', img)[1].tofile(str(out))
    print('ops        %s' % (','.join(done) or 'none'))
    for k in ('brightness', 'contrast', 'sharpness', 'color_cast'):
        print('%-10s %.1f -> %.1f' % (k, before[k], after[k]))
    print('OK %s' % out.as_posix())


if __name__ == '__main__':
    main()
