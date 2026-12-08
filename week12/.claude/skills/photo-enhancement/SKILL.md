---
name: photo-enhancement
description: 檢查照片畫質（亮度、對比、清晰度、色偏、雜訊）並自動改善（白平衡、CLAHE 對比增強、去雜訊、銳利化、Gamma）。使用時機：使用者說照片太暗、太灰、偏色、模糊，或要求「修圖／增強畫質」。
---

# Photo Enhancement（照片畫質檢查與增強）

## 環境
- 需要 `opencv-python` 與 `numpy`。本專案用 conda 環境 `mmip_week9`：
  `C:/Users/u1021/anaconda3/envs/mmip_week9/python.exe`。工作目錄為專案根目錄，路徑可含中文。

## 工作流程
1. **先量測**：`python scripts/quality_report.py <image>`
   - 印出亮度、對比（灰階標準差）、清晰度（Laplacian 變異數）、色偏、雜訊估計，
     最後一行 `RECOMMEND ops=...` 是建議的處理步驟（可直接交給下一步）。
2. **再處理**：`python scripts/enhance.py --in <image> --out results/outputs/<name>.jpg --ops wb,clahe,sharpen`
   - `--ops` 依序執行，可用：`wb`（灰色世界白平衡）、`clahe`（局部對比）、`denoise`（非局部平均去雜訊）、
     `sharpen`（Unsharp mask）、`gamma`（亮度校正，搭配 `--gamma 0.8` 變亮／`1.2` 變暗）
   - 執行後印出處理前後的亮度、對比、清晰度，方便確認有改善。
3. 參數怎麼選見 `references/parameters.md`。

## 腳本一覽
| 腳本 | 功能 |
|---|---|
| `scripts/quality_report.py` | 畫質量測＋建議處理步驟 |
| `scripts/enhance.py` | 依 `--ops` 進行增強並比較前後指標 |

## 這個技能「沒有」提供的功能
- 不做幾何變換：旋轉、透視校正、極座標／小行星（tiny planet）、魚眼、扭曲。
- 不做拼接（請用 `panorama-stitching`）、不做去背、不加文字或邊框、不做風格轉換。
- 需要上述功能時，請自行撰寫程式碼。
