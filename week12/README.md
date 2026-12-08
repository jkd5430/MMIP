# MMIP 第十二週作業：Function Calling／ReAct AI Agent／Agent Skills

依第十二堂講義第 98–100 頁完成三題作業：作業一是 LLM AI Agent，作業二是多模態 AI Agent，作業三是結合 Agent Skills 與自行撰寫程式碼的 Agent。ReAct 迴圈是自己寫的（`code/agent.py`），沒有用 LangChain 之類的框架，所以每一步的 Thought／Action／Observation 都完整記錄在 JSON。

- 第一顆 LLM：本機 LM Studio 的 **Qwen3-VL-8B**。第二顆 LLM：**Gemini 3.5 Flash-Lite**（API），只用在作業一進階的比較。
- 正式數字見 [results/report.md](results/report.md)，由 `python main.py report` 根據 `results/` 下的 JSON 產生，不手填。
- 文字報告與討論見 [第十二週作業報告.md](第十二週作業報告.md)。
- AI 協作紀錄見 [ai/README.md](ai/README.md)。

## 需要你做的事（依優先順序）

| # | 事項 | 期限／必要性 | 怎麼做 |
|---|---|---|---|
| 1 | **填期末報告構想表單** | **2026/12/1（二）14:00 前，必做** | 打開 [Google 表單](https://docs.google.com/forms/d/e/1FAIpQLSfzlGCF35jNAAilcmJoGgKdaw36X9iAJkZfzytkaM2w6tIvMg/viewform) 自己填寫。這是作業三進階的一部分，AI 不能代填。 |
| 2 | **用商用 AI Agent 測試 2 個 Skill 並截圖** | 作業三基礎，必做 | 見下方〈用 Claude Code／Codex 測試 Skill〉。我在這台電腦上沒辦法從 Claude Code 裡再啟動一個 Claude Code（巢狀執行時顯示 "Not logged in"），所以要由你自己跑。 |
| 3 | **用麥克風實際對話一次並截圖** | 作業二進階，建議做 | `python main.py serve` → 瀏覽 http://127.0.0.1:8012 → 函數集選「作業二進階：11 個（+TTS/STT）」並勾選「語音回覆（TTS）」→ 按麥克風說話，再按一次送出。截下有 STT 文字、ReAct 過程和語音播放器的畫面。程式產生的 3 輪語音對話（TTS 合成的使用者語音）已經在 report 裡。 |
| 4 | 看過自動截圖，必要時重截 | 建議 | `results/screenshots/functions/` 有 11 張 Function 呼叫截圖，`traces/` 有 34 張 ReAct 過程截圖，都是程式把真實回傳值畫成卡片後用 Edge 截圖。如果老師要求真實介面的截圖，可以在網頁「函數測試台」分頁逐一呼叫後自己截。 |
| 5 | 讀過報告的討論，改成自己的話 | 必做 | [第十二週作業報告.md](第十二週作業報告.md) 的觀察與討論是 AI 根據實驗數據寫的，請確認內容並改成自己的語氣。 |
| 6 | （可選）用自己拍的照片做拼接 | 可選 | 原地轉身拍 4–6 張、相鄰重疊約 30–50%，放到 `data/stitch/<名稱>/`，在網頁對話裡請 Agent 拼接。目前用的 boat1–6 來自 OpenCV 官方測試資料。 |
| 7 | （可選）AI 繪圖 | 可選 | `fetch_image(source='ai')` 用的 Pollinations 免費服務在 11/29 回傳 402（要付費），所以 F3 實際上是 Agent 自己改用 Wikimedia 搜尋。之後服務恢復的話可以重跑 `python main.py hw2`。 |

### 用 Claude Code／Codex 測試 Skill

兩個技能放在 `skills/`，也已經複製到 Claude Code 會自動讀取的 `.claude/skills/`。

**方法 A：Claude 桌面版或 `claude` CLI（推薦）**

1. 在 Claude 桌面版的 Code 分頁開一個新 session，資料夾選 `week12`；或在 `week12` 資料夾開終端機後執行 `claude`。
2. 依序貼上下面兩個 prompt（`code/hw3.py` 的 `CC_PROMPTS`）：
   - CC1：`請把 data/stitch/boat 資料夾裡的照片拼接成一張全景圖，輸出到 results/hw3/claude_code/boat_panorama.jpg，完成後告訴我圖片尺寸。`
   - CC2：`data/images/wikimedia/demo_taipei101_1.jpg 這張照片看起來有點灰灰的，請檢查畫質並改善，輸出到 results/hw3/claude_code/taipei101_enhanced.jpg，並說明你做了哪些處理、前後指標差多少。`
3. 截圖要拍到三件事：(a) Claude Code 呼叫 **Skill**（`panorama-stitching`／`photo-enhancement`）；(b) 它執行了技能裡的 `scripts/*.py`；(c) 最後的回答與輸出圖片。
4. 第三題「影像任務至少用到一個 skill」也可以用這兩個測試當證據。若想再測「自行寫程式」，可以加問：`把剛剛的全景圖做成小行星（tiny planet）效果`。技能裡沒有這支腳本，Claude Code 應該會去讀 `references/projections.md`，再自己寫程式。

想自動記錄成 JSON：在**已登入 `claude` 的一般終端機**（不是在 Claude Code 裡）執行下面的指令，結果會存到 `results/hw3/claude_code.json`，`report` 也會自動納入：

```powershell
python main.py hw3_claude
```

**方法 B：OpenAI Codex CLI**

把兩個技能資料夾複製到 Codex 的技能目錄（新版 Codex 讀 `~/.codex/skills/`，實際位置以你的 Codex 版本文件為準），再在 `week12` 資料夾執行 `codex`，貼上同樣的 prompt：

```powershell
New-Item -ItemType Directory -Force "$HOME\.codex\skills"; Copy-Item -Recurse -Force skills\* "$HOME\.codex\skills\"
```

## 本機結果摘要（2026-11-29，RTX 2080 Ti）

**作業一**：3 個任務 × 3 種問法（條列、口語、英文）。Qwen3-VL-8B 搭配 Zero-shot ReAct 時 9/9 全對，平均 5 步、9.7 秒。

| LLM | Zero-shot | Few-shot | Plan-and-Solve |
|---|---|---|---|
| Qwen3-VL-8B（本機） | 9/9，9.7 秒 | 8/9，10.1 秒 | 8/9，11.1 秒 |
| Gemini 3.5 Flash-Lite（API） | 7/9，49.8 秒 | **9/9**，39.0 秒 | 6/9，56.0 秒 |

- Gemini 慢，是因為免費額度要限速（每分鐘 12 次），而且常回傳空白回應，要多花步數恢復。
- 本機 Few-shot 唯一答錯的那題，是維基百科 API 回 429，晴空塔查不到。

**作業二**：
- 只給 8 個 Function 時，Agent 依序做了特徵點檢查 → 5 對相鄰照片比對 → 拼接，得到 2763×686 的全景圖（8 步、15.8 秒）。
- 加上第 9 個 `fetch_image` 後完成三個任務：下載 4 張報紙照片拼回整張；搜尋兩張台北 101 照片並正確判斷不能拼接；AI 繪圖服務失敗時自己改用 Wikimedia。
- 快取：開啟後第 2 次起從約 16 秒降到 0.0–0.1 秒，LLM 呼叫變 0 次。語意快取能接住換句話說的問題，但把「3 張照片」的問題誤判成「6 張」的舊答案（cosine 0.924）。
- 語音 3 輪對話：STT 的 CER 為 0，第 2 輪「那東京呢？」能接上前文。

**作業三**：
- 動作空間是 2 個 Skill、11 個 Function、1 個自行撰寫程式碼工具。
- 主任務的路線是 Skill（拼接、增強）→ Code（技能沒有小行星功能，先讀 `projections.md` 再自己寫）→ 輸出 686×686 彩色小行星圖。
- 三個任務共 18 步，宣告的 Decision 與實際呼叫的類別 18/18 一致。

## 題目對照

| 題目 | 要求 | 本專案實作 | 證據 |
|---|---|---|---|
| 一 基礎 | 5 個 Function 呼叫並截圖、說明用途 | `get_current_time`、`get_weather`（Open-Meteo）、`search_wikipedia`、`calculator`（安全 AST）、`convert_currency`（open.er-api） | `code/tools_general.py`、`results/functions/demo.json`、`results/screenshots/functions/01–05` |
| 一 基礎 | ≥2 個任務，每個用 ≥2 個 Function，5 個都用到 | T1 時間＋天氣＋溫差、T2 維基＋匯率＋計算、T3 多跳比較 | report 作業一 §2 |
| 一 基礎 | ReAct Agent，同一任務 ≥2 種問法 | 自寫 ReAct（Thought／Action／Action Input／Observation），每個任務 3 種問法，程式依同一次執行的工具回傳判定對錯 | `code/agent.py`、`results/hw1/runs_local_zeroshot.json`、report §3 |
| 一 進階 | 第 2 個 LLM × 3 種 Prompting，討論 6 組測試 | Qwen3-VL-8B／Gemini × Zero-shot／Few-shot／Plan-and-Solve，每組 9 題 | `results/hw1/runs_*_*.json`、report §4、報告第一章 |
| 一 進階 | 展開一次 ReAct | Plan-and-Solve T3 逐步展開 | report §5、`results/screenshots/traces/hw1_local_plan_T3_b.png` |
| 二 基礎 | ≥3 個影像 Function 呼叫並截圖 | `detect_features`、`match_images`、`stitch_images` | `code/tools_image.py`、`results/screenshots/functions/06–08` |
| 二 基礎 | 8 個 Function 的 ReAct 做 Image Stitching | Agent 只知道 8 個 Function，自行完成檢查 → 比對 → 拼接 | `results/hw2/basic.json`、`results/outputs/panorama_boat.jpg` |
| 二 基礎 | 第 9 個 Function 取得照片，再做影像任務 | `fetch_image`（Wikimedia 搜尋、網址下載、AI 繪圖）；F1–F3 | `results/hw2/basic.json`、report 作業二 §3 |
| 二 進階 | 快取設計，比較前後速度與品質 | 工具快取、LLM 快取、語意快取三層，各重複 3 次，另測換句話說與相似但不同的問題 | `code/cache.py`、`code/registry.py`、`results/hw2/cache.json` |
| 二 進階 | TTS（第 10 個）＋STT（第 11 個）語音對話 | Windows SAPI 中文語音、Whisper-medium；網頁麥克風對話 | `code/tools_speech.py`、`results/hw2/voice.json`、`web/` |
| 三 基礎 | 2 個 Agent Skills，用商用／開源 Agent 測試 | `panorama-stitching`、`photo-enhancement`（SKILL.md＋scripts＋references，三層漸進揭露） | `skills/`、`.claude/skills/`；**Claude Code 測試截圖待你補**（見上方第 2 項） |
| 三 基礎 | 影像任務至少用到一個 skill | H3_main（兩個技能都用到）、H3_mix | `results/hw3/agent_runs.json` |
| 三 基礎 | 自行撰寫程式碼的機制 | `write_and_run_code`：技能沒有小行星功能，Agent 讀 `references/projections.md` 後自己寫程式並執行 | `code/skills.py`、`results/hw3/generated_code/` |
| 三 進階 | 展開 ReAct，證明每次都在 2 Skill／11 Function／自寫之間選擇 | 每步要求先寫 `Decision:`，程式再比對實際呼叫的類別 | report 作業三 §4 |
| 三 進階 | 期末報告構想表單 | — | **你要自己填（12/1 14:00 前）** |

## 環境

沿用第九週的 conda 環境 `mmip_week9`（Python 3.8.20、PyTorch 2.4.1+cu118），額外套件見 `requirements-extra.txt`。STT 用的 Whisper-medium 直接讀第十週下載好的 `week10/data/models/`。

```powershell
conda activate mmip_week9
```

```powershell
pip install -r requirements-extra.txt
```

Gemini 金鑰：`.env` 裡的 `GEMINI_API_KEY`；沒有 `week12/.env` 時，會讀 `week10/.env`。

LLM：在 LM Studio 載入 Qwen3-VL-8B（16k context，作業三的長流程需要）與 embedding 模型（語意快取用），再啟動伺服器：

```powershell
lms load qwen/qwen3-vl-8b --gpu max -c 16384 --parallel 2 --identifier qwen/qwen3-vl-8b -y
```

```powershell
lms load text-embedding-nomic-embed-text-v1.5 -y
```

```powershell
lms server start
```

## 執行

依序：`environment` → `functions` → `hw1` → `hw1_prompting` → `hw2` → `hw2_cache` → `hw2_voice` → `hw3` → `shots` → `report`。

```powershell
python main.py functions
```

```powershell
python main.py hw3
```

```powershell
python main.py report
```

`hw1_prompting` 的 Gemini 部分受免費額度限速，約需 1 小時；其他每項幾分鐘。開啟網頁介面（對話 Agent＋函數測試台）：

```powershell
python main.py serve
```

然後瀏覽 http://127.0.0.1:8012。單題測試：`python main.py ask "東京現在幾點？" --set hw1 --style plan`。

## 目錄

```
main.py                所有任務的入口
code/
  agent.py             自寫 ReAct（三種 prompting、Decision 宣告、格式修復、防重複失敗）
  llm.py               本機 LM Studio／Gemini 統一介面、LLM 快取、embedding
  registry.py          工具註冊、工具快取、Function／Skill／Code 分類
  tools_general.py     Function 1–5      tools_image.py  Function 6–9      tools_speech.py  Function 10–11
  skills.py            load_skill／read_skill_file／run_skill_script／write_and_run_code
  cache.py             語意快取          experiments.py  作業一、二的實驗      hw3.py  作業三
  shots.py             截圖              report.py       產生 report.md        server.py  網頁後端
skills/                兩個 Agent Skill（.claude/skills/ 是給 Claude Code 讀的副本）
web/                   網頁介面
data/                  拼接照片、下載的照片、快取（data/cache 可刪）
results/               各題 JSON、輸出影像與音檔、截圖、report.md
```
