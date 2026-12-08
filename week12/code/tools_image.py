"""HW2 — image functions (6-8) and the photo-fetching function (9).

6 detect_features  SIFT / ORB keypoints + visualisation                     (what can be matched in a photo)
7 match_images     ratio-test matching + RANSAC homography between 2 photos (do they overlap? how much?)
8 stitch_images    panorama from overlapping photos (OpenCV Stitcher: features -> bundle adjustment -> blending)
9 fetch_image      get a photo from Wikimedia Commons search, a direct URL, or an AI image model (Pollinations)

Together 6-8 are the three stages of image stitching, so with 5 + 3 = 8 functions the agent can do a stitching
task by itself: check each photo has enough features, check consecutive photos overlap, then stitch.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from .common import DATA, OUT, imread, imwrite, rel, resolve, urlopen

UA = {'User-Agent': 'MMIP-course-agent/1.0 (educational homework)'}
IMAGES = DATA / 'images'


def _shrink(img, max_side=1200):
    import cv2
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img, 1.0
    f = max_side / s
    return cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA), f


def _detector(method, n=2000):
    import cv2
    m = str(method).upper()
    if m == 'ORB':
        return cv2.ORB_create(nfeatures=n), cv2.NORM_HAMMING, 'ORB'
    return cv2.SIFT_create(nfeatures=n), cv2.NORM_L2, 'SIFT'


def _stem(p):
    return re.sub(r'[^\w\-]+', '_', Path(str(p)).stem)[:40]


# ------------------------------------------------------------------------------ 6 detect_features
def detect_features(image_path, method='SIFT', max_features=2000):
    import cv2
    img, f = _shrink(imread(image_path))
    det, _, name = _detector(method, int(max_features))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kps = det.detect(gray, None)
    vis = cv2.drawKeypoints(img, kps, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    out = imwrite(OUT / ('features_%s_%s.jpg' % (_stem(image_path), name)), vis)
    h, w = img.shape[:2]
    # spatial coverage: share of a 4x4 grid that has at least 5 keypoints (texture-less areas match badly)
    grid = np.zeros((4, 4), int)
    for k in kps:
        grid[min(int(k.pt[1] / h * 4), 3), min(int(k.pt[0] / w * 4), 3)] += 1
    resp = sorted([k.response for k in kps], reverse=True)
    return {'image': rel(resolve(image_path)), 'size': [w, h], 'method': name, 'keypoints': len(kps),
            'grid_coverage_pct': round(float((grid >= 5).mean() * 100), 1),
            'mean_top100_response': round(float(np.mean(resp[:100])), 4) if resp else 0.0,
            'enough_for_matching': len(kps) >= 200, 'visualization': rel(out)}


# --------------------------------------------------------------------------------- 7 match_images
def match_images(image_a, image_b, method='SIFT', ratio=0.75):
    import cv2
    a, _ = _shrink(imread(image_a), 1000)
    b, _ = _shrink(imread(image_b), 1000)
    det, norm, name = _detector(method, 4000)
    ka, da = det.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = det.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    res = {'image_a': rel(resolve(image_a)), 'image_b': rel(resolve(image_b)), 'method': name,
           'keypoints_a': len(ka), 'keypoints_b': len(kb)}
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        res.update({'good_matches': 0, 'inliers': 0, 'verdict': '特徵點太少，無法比對'})
        return res
    knn = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < float(ratio) * m[1].distance]
    res['good_matches'] = len(good)
    inl, H = [], None
    if len(good) >= 4:
        pa = np.float32([ka[m.queryIdx].pt for m in good])
        pb = np.float32([kb[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(pb, pa, cv2.RANSAC, 5.0)   # maps b -> a
        if mask is not None:
            inl = [g for g, k in zip(good, mask.ravel()) if k]
    res['inliers'] = len(inl)
    res['inlier_ratio'] = round(len(inl) / max(len(good), 1), 3)
    overlap = 0.0
    if H is not None and len(inl) >= 10:
        hb, wb = b.shape[:2]
        corners = cv2.perspectiveTransform(np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]]).reshape(-1, 1, 2), H)
        canvas = np.zeros(a.shape[:2], np.uint8)
        cv2.fillConvexPoly(canvas, np.int32(corners.reshape(-1, 2)), 1)
        overlap = float(canvas.mean())
        dx = float(corners[:, 0, 0].mean() - a.shape[1] / 2)
        res['b_is_to_the'] = 'right' if dx > 0 else 'left'
    res['overlap_pct_of_a'] = round(overlap * 100, 1)
    if len(inl) >= 30 and res['inlier_ratio'] >= 0.25:
        res['verdict'] = '同一場景且有重疊，可以拼接'
    elif len(inl) >= 12:
        res['verdict'] = '可能是同一場景但重疊少或視角差異大，拼接可能失敗'
    else:
        res['verdict'] = '幾乎沒有一致的對應點，應該不是同一場景/沒有重疊'
    vis = cv2.drawMatches(a, ka, b, kb, inl[:80] if inl else good[:40], None, matchColor=(0, 255, 0),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    out = imwrite(OUT / ('matches_%s__%s.jpg' % (_stem(image_a), _stem(image_b))), vis)
    res['visualization'] = rel(out)
    return res


# -------------------------------------------------------------------------------- 8 stitch_images
STATUS = {1: '需要更多影像（照片之間找不到足夠的重疊）', 2: '單應性估計失敗（重疊區特徵不足）',
          3: '相機參數調整失敗（視角差太大或照片順序/重疊有問題）'}


def _crop_black(pano):
    import cv2
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    mask = (gray > 3).astype(np.uint8)
    # largest axis-aligned rectangle that is (almost) fully covered: shrink rows/cols with too much black
    rows, cols = mask.mean(1), mask.mean(0)
    r = np.where(rows > 0.97)[0]
    c = np.where(cols > 0.97)[0]
    if len(r) > pano.shape[0] * 0.5 and len(c) > pano.shape[1] * 0.5:
        return pano[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    x, y, w, h = cv2.boundingRect(mask)
    return pano[y:y + h, x:x + w]


def stitch_images(image_paths, output_name='panorama', crop=True):
    import cv2
    if isinstance(image_paths, str):
        image_paths = [p.strip() for p in re.split(r'[,\n;]', image_paths) if p.strip()]
    paths = []
    for p in image_paths:          # allow a folder or a glob such as data/stitch/boat/*.jpg
        rp = resolve(p)
        if rp.is_dir():
            paths += sorted(str(x) for x in rp.iterdir() if x.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        elif '*' in str(p):
            base = resolve(str(Path(p).parent))
            paths += sorted(str(x) for x in base.glob(Path(p).name))
        else:
            paths.append(p)
    if len(paths) < 2:
        return {'error': '拼接至少需要 2 張影像，收到 %d 張：%s' % (len(paths), image_paths)}
    imgs = [_shrink(imread(p), 1000)[0] for p in paths]
    st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    t0 = time.perf_counter()
    status, pano = st.stitch(imgs)
    if status != 0:
        return {'error': '拼接失敗（status=%d）：%s' % (status, STATUS.get(status, '未知錯誤')),
                'images': [rel(resolve(p)) for p in paths]}
    if crop:
        pano = _crop_black(pano)
    out = imwrite(OUT / ('%s.jpg' % _stem(output_name)), pano)
    return {'images': [rel(resolve(p)) for p in paths], 'n_images': len(paths), 'status': 'OK',
            'panorama_size': [int(pano.shape[1]), int(pano.shape[0])], 'stitch_seconds': round(time.perf_counter() - t0, 2),
            'output': rel(out)}


# ---------------------------------------------------------------------------------- 9 fetch_image
def _download(url, dest, timeout=60, tries=3):
    import urllib.error
    for i in range(tries):
        try:
            with urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                data = r.read()
                ctype = r.headers.get('Content-Type', '')
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 or i == tries - 1:
                raise
        except OSError:            # timeouts / resets
            if i == tries - 1:
                raise
        time.sleep(4 * (i + 1))
    if not ctype.startswith('image/') and not data[:4] in (b'\xff\xd8\xff\xe0', b'\x89PNG') and data[:2] != b'\xff\xd8':
        raise ValueError('下載內容不是影像（Content-Type=%s）' % ctype)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def _strip_html(s):
    return re.sub(r'<[^>]+>', '', s or '').strip()[:120]


def fetch_image(query='', source='wikimedia', count=1, url='', save_as=''):
    """source: wikimedia (search Wikimedia Commons by keywords) | url (download `url`) | ai (text-to-image)."""
    source = str(source).lower()
    count = max(1, min(int(count or 1), 4))
    # the LLM sometimes passes a path ("data/x.jpg") or a list here: keep only a clean file stem
    save_as = _stem(save_as) if isinstance(save_as, str) and save_as.strip() else ''
    saved = []
    if source == 'url' or (url and source != 'ai'):
        if not url:
            return {'error': 'source=url 時需要提供 url'}
        name = save_as or _stem(urllib.parse.urlparse(url).path) or 'downloaded'
        ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
        dest = IMAGES / 'url' / (name + (ext if ext in ('.jpg', '.jpeg', '.png') else '.jpg'))
        _download(url, dest)
        saved.append({'path': rel(dest), 'source_url': url})
    elif source == 'ai':
        if not query:
            return {'error': 'source=ai 時需要 query（英文描述效果較好）'}
        seed = 42
        api = 'https://image.pollinations.ai/prompt/%s?width=768&height=512&nologo=true&seed=%d' % (
            urllib.parse.quote(str(query)), seed)
        dest = IMAGES / 'ai' / ((save_as or _stem(query)) + '.jpg')
        _download(api, dest, timeout=120)
        saved.append({'path': rel(dest), 'source_url': api.split('?')[0], 'generator': 'Pollinations (Flux)',
                      'prompt': query})
    else:
        if not query:
            return {'error': 'source=wikimedia 時需要 query（搜尋關鍵字）'}
        api = ('https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search&gsrnamespace=6'
               '&gsrlimit=%d&gsrsearch=%s&prop=imageinfo&iiprop=url|mime|extmetadata&iiurlwidth=1024'
               % (count * 4, urllib.parse.quote('filetype:bitmap ' + str(query))))
        with urlopen(urllib.request.Request(api, headers=UA), timeout=20) as r:
            pages = json.loads(r.read().decode('utf-8')).get('query', {}).get('pages', {})
        items = sorted(pages.values(), key=lambda p: p.get('index', 0))
        for p in items:
            ii = (p.get('imageinfo') or [{}])[0]
            if ii.get('mime') not in ('image/jpeg', 'image/png'):
                continue
            meta = ii.get('extmetadata', {})
            dest = IMAGES / 'wikimedia' / ('%s_%d.jpg' % (save_as or _stem(query), len(saved) + 1))
            try:
                _download(ii.get('thumburl') or ii['url'], dest)
            except Exception:
                continue
            saved.append({'path': rel(dest), 'title': p.get('title', ''), 'page': ii.get('descriptionurl', ''),
                          'author': _strip_html(meta.get('Artist', {}).get('value')),
                          'license': meta.get('LicenseShortName', {}).get('value', '')})
            if len(saved) >= count:
                break
        if not saved:
            return {'error': 'Wikimedia Commons 找不到「%s」的照片，請換英文關鍵字' % query}
    for s in saved:
        img = imread(s['path'])
        s['size'] = [int(img.shape[1]), int(img.shape[0])]
    return {'source': source, 'query': query, 'images': saved}


def tools():
    from .registry import Tool
    return [
        Tool('detect_features', detect_features,
             '偵測影像中的 SIFT/ORB 特徵點，回傳數量、空間分布並輸出標記特徵點的視覺化圖。用來判斷照片紋理是否足夠進行比對或拼接。',
             {'image_path': '影像路徑，如 data/stitch/boat/boat1.jpg', 'method': 'SIFT（預設）或 ORB',
              'max_features': '最多偵測幾個點，預設 2000'}, number=6, file_args=('image_path',)),
        Tool('match_images', match_images,
             '比對兩張影像的特徵點（ratio test + RANSAC 單應性），回傳一致對應點數、重疊比例、相對位置與能否拼接的判斷，並輸出對應線視覺化圖。',
             {'image_a': '第一張影像路徑', 'image_b': '第二張影像路徑', 'method': 'SIFT 或 ORB', 'ratio': 'Lowe ratio，預設 0.75'},
             number=7, file_args=('image_a', 'image_b')),
        Tool('stitch_images', stitch_images,
             '把多張有重疊的照片拼接成一張全景圖（OpenCV Stitcher），自動裁掉黑邊並輸出結果檔案。',
             {'image_paths': '影像路徑清單（JSON list），也可給資料夾路徑', 'output_name': '輸出檔名（不含副檔名）',
              'crop': '是否裁掉黑邊，預設 true'}, number=8, file_args=('image_paths',)),
        Tool('fetch_image', fetch_image,
             '從網路取得照片：source="wikimedia" 用關鍵字搜尋 Wikimedia Commons 並下載；source="url" 下載指定網址；source="ai" 用 AI 繪圖模型依描述生成。回傳存檔路徑與來源/授權。',
             {'query': '搜尋關鍵字或 AI 繪圖描述（英文較準）', 'source': 'wikimedia / url / ai',
              'count': '要幾張（1-4）', 'url': 'source=url 時的圖片網址', 'save_as': '存檔名稱（選填，不含路徑與副檔名；實際路徑以回傳的 path 為準）'}, number=9),
    ]
