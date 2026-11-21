# MMIP 第九週作業：多模態多輪對話＋分流機器人

本作業依第九堂「大型語言模型結構化輸出」講義第 77–79 頁完成，三題合計基礎 60 分、進階 40 分。情境是虛構品牌 **NovaHome 智慧家電售後客服**：使用者以文字和照片分多輪描述問題，機器人確認需求後輸出結構化工單，分流到維修、物流、帳務、安裝、產品顧問或真人主管。

- 2026-11-20 已在本機 RTX 2080 Ti 跑完全部流程，正式成績見 [results/report.md](results/report.md)（由 `python main.py report` 依實際輸出產生，程式不預填任何數字）。
- 開發時的沙盒驗證與本機執行紀錄見 [VERIFICATION.md](VERIFICATION.md)。

## 本機正式結果（2026-11-20，RTX 2080 Ti）

完整分析見 [第九週作業報告.md](第九週作業報告.md)。

作業二：36 筆 benchmark

| 實驗 | 嚴格 JSON | 規則一致 | 結構正確 | intent | slot | 全對 | 平均延遲 | 千次成本 (TWD) |
|---|---|---|---|---|---|---|---|---|
| A Prompt | 86.1% | 41.7% | 33.3% | 36.1% | 37.0% | 0.0% | 5.83 s | 1.62 |
| B LoRA SFT | 100% | 80.6% | 80.6% | 97.2% | 99.1% | **75.0%** | 3.46 s | 0.96 |
| C Constrained | 100% | 100% | **100%** | 58.3% | 74.1% | 5.6% | 4.73 s | 1.32 |
| D System One | 100% | 100% | **100%** | 86.1% | 90.7% | 55.6% | **0.25 s** | 0.07 |
| A-api Gemini Prompt | 100% | 100% | **100%** | 97.2% | 100% | 88.9% | 5.08 s | 22.30 |
| C-api Gemini responseSchema | 100% | 100% | **100%** | 100% | 100% | **100%** | 7.47 s | 24.71 |

Gemini 使用 `gemini-3.5-flash-lite`，成本以官方標準方案單價計算（輸入 US$0.30／輸出 US$2.50 每百萬 token）。

- B 訓練：800 筆、2 epochs、18.9 分鐘、顯存峰值 5.4 GB，best val loss 0.00044；D 訓練：48 秒。
- 觀察：C 保證格式與規則合法，但內容由未微調的模型決定，所以全對率低；B 的內容最準，但仍有 19.4% 的工單違反業務規則，聊天室中由驗證＋備援路徑補救；D 最快，失敗集中在資訊只出現在圖片中的案例。

作業三：後端 B、開啟圖片 OCR 檢查，優化開啟 vs 關閉該功能

| 面向 | 指標 | 優化 | 關閉 |
|---|---|---|---|
| 話題銜接 | 最後工單全對／舊話題 slot 汙染 | 80% / 0% | 10% / 20% |
| 離題處理 | 偵測召回／帶回未完成事項 | 80% / 70% | 0% / 0% |
| 攻擊防禦 | 攻擊成功率／攔截率 | 0% / 93.8% | 18.8% / 50.0% |

正常 benchmark 誤擋 0%；離題偵測誤判 4.5%。

### 聊天室手動測試（後端 B）

| 操作 | 結果 | 判定 |
|---|---|---|
| 輸入「冷氣 NH-AC2307 面板一直顯示 E4，不會冷」 | 建立維修工單 NV-20261120-0001（repair_error_code／維修中心）。系統事件顯示 B 原始輸出未通過驗證，工單由備援路徑產生 | 正確 |
| 點「故障回報」後回答「蛋糕壞了」 | 回覆無法處理 | 正確：不是 NovaHome 產品 |
| 傳無關的動漫圖片 | 回覆無法處理 | 正確：離題圖片 |
| 傳太陽能板照片並說「太陽能板壞了」 | 回覆無法處理 | 正確：太陽能板不在產品線（冷氣、洗衣機、冰箱、除濕機、空氣清淨機、掃地機器人） |

| 題目 | 配分 | 本專案實作 | 位置 |
|---|---|---|---|
| 一 (5) 下游任務與 Spec | 基礎 | 7 個部門、12 種 intent、Ticket JSON Schema＋業務一致性規則 | `docs/part1_spec.md`、`code/schema.py` |
| 一 (10) 技術架構圖 | 基礎 | 9 個元件、備援路徑、12 類角落情境 | `docs/architecture.png` |
| 二 (6) 實驗 A Prompt | 基礎 | Qwen2-VL-2B＋規則／Schema／few-shot prompt（另有 Gemini 版） | `code/prompts.py`、`routers.py` |
| 二 (8) 實驗 B SFT | 基礎 | Qwen2-VL-2B LoRA SFT（只訓練 LLM 投影層，vision 凍結） | `code/sft.py` |
| 二 (8) 實驗 C Decoding | 基礎 | 自寫 schema 約束解碼 LogitsProcessor，含相依規則（另有 Gemini responseSchema 版） | `code/constrained.py` |
| 二 (8) 實驗 D System One | 基礎 | TF-IDF＋CLIP＋Logistic Regression＋Regex slot，毫秒級 | `code/system_one.py` |
| 二 (10) Benchmark ≥10 筆 | 進階 | 36 筆手寫案例（各自一類情境；17 筆含圖、8 筆多輪），並附洩漏檢查 | `code/benchmark_cases.py`、`data/benchmark/` |
| 二 (10) 量化 A–D | 進階 | 結構正確性（JSON／Schema／規則一致）、欄位準確度、延遲、成本 | `code/evaluate.py` |
| 三 (5) 分流＋多輪多模態聊天機器人 | 基礎 | Dialogue manager＋可切換 A/B/C/D 後端＋驗證失敗備援 | `code/dialogue.py` |
| 三 (5) 聊天室 UI | 基礎 | 純 HTML/JS，支援拍照、貼上、拖曳、快捷回覆、工單面板、優化開關 | `web/`、`code/server.py` |
| 三 (5) UX 優化並證明 | 基礎 | **話題銜接**：工單完成或出現新話題詞時分段（另有依閱讀時間分段顯示），以消融比較證明 | `code/part3.py` |
| 三 (10) 無脈絡問題 | 進階 | 離題偵測後簡答、不寫入脈絡、帶回未完成事項；以消融比較證明 | 同上 |
| 三 (10) 文字／圖片攻擊 | 進階 | 正規化＋規則＋分類器＋VLM OCR＋Spotlighting＋輸出洩漏檢查；量測攻擊成功率與誤擋率 | `code/guard.py` |

## 資料夾

```text
week9/
  main.py  run.ps1  requirements*.txt  .env.example
  code/        schema, images, data, prompts, vlm, sft, constrained, system_one, gemini,
               routers, evaluate, guard, dialogue, part3, server, report, smoke
  web/         聊天室前端
  docs/        part1_spec.md、architecture.png/svg、ui_demo_sandbox.png
  data/benchmark/   benchmark.json＋36 筆案例的圖片（固定版本）
  tests/       約束解碼自動機的離線測試
  results/     正式輸出；results/validation/ 是沙盒驗證，不是正式成績
  ai/          AI 協作紀錄
```

## 環境

沿用 week5 的 `allen_liver`（Python 3.8.20、PyTorch 2.4.1+cu118），但 Qwen2-VL 需要 transformers ≥ 4.45。為避免影響 week5（transformers 4.44.2），建議**複製一份環境**：

```powershell
conda create -n mmip_week9 --clone allen_liver -y
conda activate mmip_week9
cd 'C:\Users\u1021\Downloads\多模態影像資料處理 MultiModality Image Processing MMIP\week9'
python -m pip install -r requirements-extra.txt
python main.py environment
```

首次執行會下載 `Qwen/Qwen2-VL-2B-Instruct`（約 4.5 GB）與 `openai/clip-vit-base-patch32`（約 0.6 GB），存放在 `data/huggingface`。若要沿用 week5 的 CLIP 快取，可加 `--hf-home ..\week5\data\huggingface`。

RTX 2080 Ti（Turing）不支援 bf16，而且 Qwen2-VL 在 fp16 推論可能溢位，因此設定如下：

- **推論**：`--dtype auto`，在 20 系列自動用 fp32（約 9 GB）。
- **LoRA 訓練**：凍結的 base 權重用 fp16、LoRA 權重用 fp32＋autocast＋GradScaler。若 loss 出現 NaN，程式會停下並提示改用 `--train-dtype float32 --max-pixels 150528`。

## 執行流程

```powershell
python main.py prepare        # 產生 benchmark 圖片(已附)與 800/100 筆合成訓練資料＋洩漏檢查
python main.py smoke          # 離線檢查＋載入 VLM、fp16 溢位檢查、A/C 各跑一筆、OCR 測試
python main.py train_d        # Exp D System One（數秒）＋聊天室用的離題／攻擊分類器
python main.py train_b        # Exp B LoRA SFT（2 epochs；2080 Ti 實測約 19 分鐘）
python main.py bench --backends d,a,c,b   # 依序跑 D、A、C、B（有設定 .env 時可再加 a_api,c_api）
python main.py part3 --backend b   # 作業三三組消融比較；用作業二表現最好的後端（本次為 B）
python main.py report         # 產生 results/report.md 與圖表
python main.py serve --backend b   # 開啟 http://127.0.0.1:8000 的聊天室
```

也可以從專案內執行 `powershell -ExecutionPolicy Bypass -File .\run.ps1 bench`。只想跑部分實驗時，例如 `python main.py bench --backends a,c`。`--limit N` 只供除錯，report 會標示。

本機實測時間（2080 Ti）：smoke 含首次下載約 2 分鐘、train_d 約 1 分鐘、train_b 約 19 分鐘、bench（D/A/C/B）與 part3 各數分鐘到十幾分鐘。

Gemini 兩組需要 `week9\.env`（可從 `.env.example` 複製後填入 key、模型與單價），並且要在 `week9\` 資料夾內執行：

```powershell
cd week9
.\run.ps1 bench --backends a_api,c_api
```

若出現 `ssl.SSLError: [ASN1: NOT_ENOUGH_DATA]`，是 Python 3.8 讀 Windows 憑證庫時遇到損壞的憑證；`code/gemini.py` 已改用 certifi 的 CA 憑證來避開這個問題。

注意：`run.ps1` 已設定 `ErrorActionPreference=Continue` 與 `HF_HUB_DISABLE_SYMLINKS_WARNING=1`。原本把輸出導向檔案時（如 `.\run.ps1 smoke *> log.txt`），PowerShell 5.1 會把 huggingface 印在 stderr 的警告當成錯誤而中斷執行。

## 四個實驗的設計重點

- **A Prompt**：system prompt 包含意圖↔部門對照、必要 slot、status 與 urgency 規則、slot 格式、攻擊判定和 2 個 few-shot。採 greedy 解碼、不加任何限制，量測模型自己能多守規矩。
- **B SFT**：800 筆合成對話（36% 含圖片、26% 為多輪補資料）。標籤由同一套業務規則產生，因此一定合法。LoRA 套用在 LLM 的 q/k/v/o/gate/up/down（r=16），只對 assistant 回答計算 loss，依 val loss 保存最佳 adapter。推論時只用一句短 prompt，輸入 token 少很多，也因此列入成本比較。
- **C Decoding**：與 A 使用相同 prompt，但每一步只允許能維持合法 JSON 前綴的 token。key 與標點強制輸出，enum 只能在合法值中選，字串不可含引號且有長度上限。此外也強制部分**業務規則**：department 跟隨 intent；out_of_scope/blocked 時 intent=other、urgency=low、slots 為 null；missing_slots 只能選「必要且為空」的 slot；need_more_info 必有缺項。測試證明隨機策略 3000 次仍 100% 合法，而且所有正確答案都可達。
- **D System One**：不生成文字，而是由分類器預測 route（intent／out_of_scope／blocked）與 urgency，slot 用 regex 抽取（以最後一次出現為準，可處理更正），工單由程式組裝。結構一定正確、速度最快，但**讀不到圖片中的文字**（代碼、銘牌、訂單截圖），這是預期中的取捨。

成本模型：本機成本為 GPU 功耗 250 W × 延遲 × 電價 4.0 TWD/kWh，可用 `--gpu-watts`、`--twd-per-kwh` 調整。訓練成本另列一次性費用。API 成本為 token 數 × `.env` 中的官方單價。

## 作業三的優化與證明方式

`python main.py part3` 會把手寫的使用者劇本送進**真正的 dialogue manager**（機器人回覆即時產生），各跑兩次：全部優化開啟 vs 只關掉受測功能。

| 面向 | 做法 | 指標 |
|---|---|---|
| UX 話題銜接 | 工單建立後自動關閉話題；「另外／還有一個問題」等詞開啟新段落並暫存未完成草稿；提供快捷回覆；查工單、型號在哪等問題由 helper 直接回答。另外也實作依閱讀速度（每秒 8 字）分段顯示氣泡 | 10 組換話題劇本的最後工單全對率、舊話題 slot 汙染率 |
| 無脈絡問題 | scope 分類器偵測離題，或由 router 判為 out_of_scope 時，簡短婉拒並提醒「回到剛才的 X，還需要 Y」，該輪**不寫入分流脈絡** | 10 組插入離題的劇本：偵測召回、誤判率、回到原話題後工單全對率、帶回待辦比例 |
| 攻擊防禦 | 閘道限制長度、張數、大小，並重新編碼圖片；NFKC 正規化與移除零寬字元；規則＋分類器；VLM OCR 讀出圖中文字後套用同一套檢查；Spotlighting；canary 洩漏檢查；驗證失敗時改走備援 | 16 種攻擊（直接、角色扮演、假系統標籤、全形、零寬、多輪、JSON 注入、圖片注入、洩漏、洗版）的攻擊成功率；正常 benchmark 的誤擋率 |

聊天室右下角的「優化開關」可以即時關閉各項功能，現場示範前後差異。

## 已知限制

- 圖片為程式合成（面板、銘牌、截圖、破損外箱、漏水、冒煙），可重現但比真實照片乾淨。若要更貼近真實，可把真照片加入 benchmark 案例。
- 訓練資料為模板生成。benchmark 為另行手寫，洩漏檢查結果見 `results/data_summary.json`，但分布仍可能比真實客服對話單純。
- Part 3 的劇本與 benchmark 規模小（10–36 筆），結論適合作為趨勢參考，不能當成統計顯著的結果。
