---
name: panorama-stitching
description: 把多張有重疊的照片拼接成全景圖（panorama / image stitching），並在拼接前檢查相鄰照片的重疊與特徵點、拼接失敗時診斷原因。使用時機：使用者要把幾張照片「接起來／拼成一張寬圖／做全景」。
---

# Panorama Stitching（全景拼接）

## 環境
- 需要裝有 `opencv-python` 與 `numpy` 的 Python。本專案用 conda 環境 `mmip_week9`：
  `C:/Users/u1021/anaconda3/envs/mmip_week9/python.exe`（`python -c "import cv2"` 失敗時改用它）。
- 所有腳本都在本技能的 `scripts/` 底下，工作目錄為專案根目錄（week12/），路徑可含中文。

## 工作流程
1. **檢查重疊**：`python scripts/check_overlap.py <img1> <img2> ...`（照片依拍攝順序）
   - 每一對相鄰照片印出 SIFT 一致對應點（inliers）與判斷；inliers < 30 的那一對很可能接不起來。
   - 也可以給資料夾：`python scripts/check_overlap.py data/stitch/boat`
2. **拼接**：`python scripts/stitch.py --out results/outputs/<name>.jpg <img1> <img2> ...`
   - 參數：`--mode panorama|scans`（掃描文件/平面物體用 scans）、`--no-crop`（保留黑邊）、`--max-side 1000`
   - 成功時印出 `OK <輸出路徑> <寬>x<高>`；失敗時印出 `FAIL status=<n>` 與原因。
3. **失敗時**：讀 `references/troubleshooting.md`，依 status 碼處理（常見：照片順序錯、重疊太少、移動物體）。

## 腳本一覽
| 腳本 | 功能 | 輸出 |
|---|---|---|
| `scripts/check_overlap.py` | 相鄰照片 SIFT + RANSAC 檢查 | 每對的 inliers、重疊判斷 |
| `scripts/stitch.py` | OpenCV Stitcher 拼接＋自動裁黑邊 | 全景圖 jpg |

## 參考文件
| 文件 | 內容 |
|---|---|
| `references/troubleshooting.md` | 拼接失敗的原因與處理、拍攝建議 |
| `references/projections.md` | 小行星（tiny planet）、圓柱投影的**原理與公式**（沒有附程式） |

## 這個技能「沒有」提供的功能
- 沒有任何風格化或幾何特效的程式：小行星（tiny planet）／極座標轉換、魚眼、圓柱展開圖、濾鏡、加文字或邊框。
  其中小行星與圓柱投影的原理寫在 `references/projections.md`，需要時請讀完後自行撰寫程式碼。
- 不做畫質增強（亮度、對比、白平衡、銳利化）→ 請改用 `photo-enhancement` 技能。
