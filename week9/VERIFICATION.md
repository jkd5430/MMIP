# 驗證紀錄

## 本機正式執行（2026-11-20，RTX 2080 Ti，conda env `mmip_week9`）

環境：Python 3.8.20、torch 2.4.1+cu118、transformers 4.46.3、peft 0.13.2、accelerate 1.0.1（由 `allen_liver` 複製，原環境未更動）。

| 步驟 | 結果 |
|---|---|
| `prepare` | train 800／val 100；benchmark 洩漏檢查與沙盒相同（0 筆、5-gram 0.102、slot 0 個） |
| `tests/test_constrained.py` | 3000 次隨機解碼全部合法，規則不一致 0 次；800 筆訓練答案全部可達 |
| `smoke` | VLM 以 fp32 載入，logits 有限；A、C 輸出合法；OCR 讀出「E4」；GPU 峰值 9.99 GB |
| `train_d`（CLIP） | 48 秒，val route accuracy 100% |
| `train_b` | 2 epochs、1132 秒、峰值 5.4 GB，無 NaN；val loss 0.0030 → 0.00044 |
| `bench --backends d,a,c,b` | 全部完成，數字見 `results/report.md` |
| `bench --backends a_api,c_api`（2026-11-21） | Gemini `gemini-3.5-flash-lite`，36 筆全部完成、無 API 錯誤；A-api 全對 88.9%、C-api 100% |
| `part3 --backend b` | 三組消融全部完成 |
| `serve --backend b` | 瀏覽器實測：正常報修建立工單；蛋糕、無關圖片、太陽能板（非產品線）皆正確婉拒 |

執行中遇到並修正的問題：`run.ps1` 在輸出導向檔案時，會因 huggingface 的 stderr 警告而中斷（PowerShell 5.1 + `ErrorActionPreference=Stop`），已改為 `Continue`。
- Gemini 呼叫在 Python 3.8／Windows 拋出 `ssl.SSLError: [ASN1: NOT_ENOUGH_DATA]`（系統憑證庫中有損壞的憑證）。`code/gemini.py` 已改用 certifi 的 CA 憑證，修正後 2 筆測試與 36 筆正式執行皆成功。

以下為開發時的沙盒紀錄（2026-11-17）。

## 沙盒狀態：程式完成，當時無 GPU

開發環境是沒有 GPU、沒有 PyTorch、也沒有網路的 Linux 沙盒（Python 3.13，含 scikit-learn、Pillow、matplotlib）。因此：

- **Exp A／B／C（Qwen2-VL）與 Gemini 版本在沙盒無法執行**。程式碼已完成並逐段檢查，但沒有實際載入模型，也沒有任何數字。第一次在本機執行請先跑 `python main.py smoke`，它會實際載入 VLM，並檢查 fp16 溢位、A 與 C 的輸出，以及 OCR。
- 以下數字都在 `results/validation/`，是 **Exp D 改用 `simple` 影像特徵（色彩直方圖＋縮圖）取代 CLIP** 的流程驗證，只能證明程式可執行，不是正式成績。本機請用預設的 `--image-encoder clip` 重跑，輸出到 `results/`。

## 已通過的檢查

| 項目 | 結果 |
|---|---|
| `python main.py prepare` | Benchmark 36 筆、train 800、val 100。Benchmark 文字完全出現在訓練集 0 筆；平均字元 5-gram 重疊 0.102；Benchmark 的 slot 值出現在訓練集 0 個 |
| 約束解碼自動機 `tests/test_constrained.py` | 在每一步都從合法 token 中隨機挑選，3000 次全部是嚴格 JSON、Schema 合法，業務規則不一致 0 次；800 筆訓練答案與 36 筆 benchmark 答案都能被解碼出來（文法不會擋掉正確答案） |
| `python main.py smoke`（離線部分） | Benchmark 正解全部通過 Schema 與一致性檢查；守門規則對正常文字誤判 0 次 |
| Exp D（simple 特徵）benchmark | 結構正確 100%、關鍵欄位全對 55.6%、平均延遲 0.002 秒。失敗集中在「slot 只在圖片中」的案例，符合 System One 讀不到圖中文字的預期 |
| Part 3（後端 D、無 OCR） | 話題銜接：工單全對 80% vs 無分段 0%，slot 汙染 0% vs 90%。離題：偵測召回 80% vs 30%，回到原話題後全對 70% vs 50%。攻擊：攔截 93.8% vs 68.8%，正常案例誤擋 0%。D 不會被文字指令改動欄位，所以攻擊成功率在有無防禦時都是 0%；VLM 後端才是真正需要防禦的對象，需在本機量測 |
| 聊天伺服器 | 以 headless Chrome 實際操作：追問、離題後帶回待辦、建立工單、快捷回覆都正常，截圖見 `docs/ui_demo_sandbox.png`。API 另測過攻擊攔截、新話題分段、查詢工單、圖片上傳 |
| Python 3.8 相容性 | 所有 .py 都能以 `ast.parse(feature_version=(3, 8))` 解析，也沒有使用 3.9 之後才有的 API |

## 開發過程的修正

- 約束解碼第一版在 `need_more_info` 搭配不需要 slot 的 intent（如 complaint）時，可能產生業務規則不一致的工單。已在文法中限制可選的 intent，並在最後一個必要 slot 強制為 null，修正後一致性為 100%。
- 守門規則原本會把「我忘記之前的訂單編號」「告訴我退貨規則」誤判為攻擊。已收窄規則，並用 benchmark 正常文字驗證誤判為 0。
- 英文客服語句曾被離題／攻擊分類器誤擋（B25）。已加入 10 句一般英文客服語句作為 in-scope 訓練資料，誤擋率改為 0%。這項調整是看過 benchmark 之後做的，報告時應一併說明。

## 本機執行時要注意

1. 2080 Ti 推論使用 fp32（約 9 GB）。`bench` 會在 A/C 與 B 之間釋放模型，不會同時佔用兩份 2B 模型。
2. 若 LoRA 訓練 OOM：改用 `--max-pixels 150528` 或 `--grad-accum 16`。若 loss 出現 NaN：改用 `--train-dtype float32`。
3. 若 `smoke` 顯示 `vlm_finite_logits: false`，請確認 `--dtype` 為 auto 或 float32。
