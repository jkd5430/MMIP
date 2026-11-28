# MMIP 第十週作業：RAG／VideoRAG／RAG 評估／GraphRAG

依第十堂「檢索增強生成」講義第 72–75 頁完成四題作業。所有 LLM 呼叫預設由本機 LM Studio 的 **Qwen3-VL-8B** 處理（免費、無速率限制；Gemini 免費額度跑不完全部實驗，保留為選項）。

- 正式數字見 [results/report.md](results/report.md)，由 `python main.py report` 根據 `results/` 下的 JSON 產生，不手填。
- AI 協作紀錄見 [ai/README.md](ai/README.md)。

完整報告見 [第十週作業報告.md](第十週作業報告.md)。

## 本機結果（2026-11-25～11-29，RTX 2080 Ti，LLM 與評審皆為 Qwen3-VL-8B）

**作業一**：81 篇維基條目 → 684 筆知識庫 QA；測試集 54 題單輪＋20 段 3 輪對話（60 輪）。最終共 3288 個 embedding（2604 chunk＋684 QA 問題）。

- 最穩定設定：chunk 256 字、overlap 128、top-10，Hit@10 89.5%，穩定度 85.1%。加上 reranker 後 Hit 93.0%、MRR 0.672 → 0.749。只用 QA 問題索引時 Hit 僅 47%，所以最終只用 chunk。
- Prompting（32 輪）：

| Pipeline | 正確率 | 單輪 | 多輪 | 引用命中 |
|---|---|---|---|---|
| P1 原句＋基本 prompt | 85.9% | 92.5% | 75.0% | 9.4% |
| **P3 改寫＋grounded（最佳）** | **96.9%** | 97.5% | **95.8%** | 90.6% |
| P4 多查詢 | 95.3% | 97.5% | 91.7% | 87.5% |
| P5 Step-back | 92.2% | 97.5% | 83.3% | 84.4% |
| P7 改寫＋CoT | 90.6% | 95.0% | 83.3% | 84.4% |
| P8 改寫＋rerank | 95.3% | 95.0% | 95.8% | 90.6% |

  多輪問題差異最大：不改寫直接檢索，多輪正確率只有 75%。

**作業三（RAGAS，60 輪）**：最終系統 P3 的 faithfulness 0.882、answer relevancy 0.778、context precision 0.793、context recall 0.883、answer correctness 0.883、引用命中 81.7%（P1 基準：0.848／0.796／0.768／0.844／0.859／9.4%）。

- Context relevance 只有 0.068，因為 top-10 會帶回約 2500 字，其中真正需要的句子很少。這是 RAGAS 定義下的正常現象，也說明 top-K 還有縮小空間。
- 評審有效性：在 19 個正確答案中各植入一個錯誤事實，faithfulness 評審抓到 68%、correctness 評審 42%、兩者合併 79%。8B 評審對單一事實錯誤並不敏感，分數應視為相對比較用。

**作業三進階（VideoRAG，自錄兩支影片，21 題人工確認的 benchmark）**：影片 R@1 100%、片段命中 90.5%、時間 IoU 0.384。

| 變體 | 答案正確率 | 成績單（有說話） | 手機操作（無說話） |
|---|---|---|---|
| 文字＋影格（relevance） | 66.7% | 80.8% | 43.8% |
| 文字＋影格（MLP） | 69.0% | 88.5% | 37.5% |
| 文字＋影格（uniform） | 69.0% | 80.8% | 50.0% |
| 只用文字 | 66.7% | 84.6% | 37.5% |
| 只用影格 | 45.2% | 50.0% | 37.5% |

- 有說話的影片主要靠語音轉文字；無說話的手機操作影片是瓶頸，8B 視覺模型會把「設定」主頁認成藍牙頁，也數不清深色／淺色切換次數。

**作業四（GraphRAG，VideoRAG 論文，32 題）**：圖譜有 395 個實體、364 條關係、20 個社群。

| 系統 | 正確率 | local | relational | global | Faithfulness |
|---|---|---|---|---|---|
| No-RAG | 25.0% | 22.5% | 28.6% | 30.0% | – |
| 一般 RAG | **79.7%** | 75.0% | 100% | 70.0% | 0.959 |
| GraphRAG local | 70.3% | 65.0% | 78.6% | **80.0%** | **0.978** |
| GraphRAG global | 32.8% | 32.5% | 28.6% | 40.0% | 0.845 |
| GraphRAG auto | 65.6% | 65.0% | 71.4% | 60.0% | 0.978 |

- 觀察：這篇論文只有 21 頁，一般 RAG 直接檢索原文段落就很有效。GraphRAG local 在綜觀題上較好（80% vs 70%），faithfulness 也最高；但事實題常因中文問題對到英文實體名稱不準而漏掉細節。
- Global 只看社群摘要，具體數字在摘要中流失，因此不適合事實題。它的延遲是把平行執行的 map 呼叫累加起來，實際等待時間較短。
- 開發中修正過的問題（GraphRAG local 超出 context、多輪測試題被模型照抄範例句）記錄在 [ai/README.md](ai/README.md)。

## 題目對照

| 題目 | 配分 | 本專案實作 | 位置 |
|---|---|---|---|
| 一 (5) 自製主題 QA 資料集 | 基礎 | 中文維基「AI／電腦視覺」81 篇 → LLM 依段落出題，證據必須逐字出現在原文才收錄；另有獨立的評估集（單輪＋3 輪對話） | `code/wiki.py`、`code/qa_gen.py`、`data/qa/` |
| 一 (10) 多輪 RAG＋Reference | 基礎 | 對話改寫成獨立問題 → BGE-M3 稠密檢索（chunk＋QA 問題索引，RRF 融合）→ bge-reranker → 附 [n] 引用的回答 | `code/rag.py`、`results/part1/demo_dialogue.json` |
| 一 (5) 最穩定的 chunk／overlap／top-K | 進階 | 6 種大小 × 4 種 overlap × 6 種 top-K 格點；以 bootstrap 5% 分位數與鄰近設定的最小值衡量穩定度，並限制 context 長度 | `code/experiments.py`、`results/part1/retrieval_*.json`、`part1_grid.png` |
| 一 (5) 最佳 Prompting | 進階 | 比較原句、改寫、多查詢、Step-back、CoT、Rerank 等管線，以 faithfulness／correctness／hit 評分 | `results/part1/prompting.json` |
| 一 (5) UI | 進階 | 網頁介面：可即時切換 chunk／overlap／top-K／檢索模式／管線，引用可點擊 | `web/`、`code/server.py` |
| 二 (5) 自錄影片語料 | 基礎 | 自錄兩支：成績單說明（有說話，73 秒）、手機操作（無說話，21 秒）。影片含個人資料，只留在本機，沒有上傳 | `code/video_ingest.py` |
| 二 (10) VideoRAG 多輪聊天 | 基礎 | Whisper 語音轉文字＋1 fps 抽幀＋CLIP＋K-means 關鍵影格＋每 10 秒畫面描述；文字與 CLIP 視覺分數加權檢索；影格挑選有 relevance＋MMR／MLP／uniform 三種 | `code/video_rag.py` |
| 三 (10) RAGAS 評估第一題 | 基礎 | 依 RAGAS 論文重新實作 faithfulness、answer relevancy、context relevance，加上 context precision／recall、answer correctness，附 bootstrap 信賴區間與 meta-evaluation | `code/ragas_eval.py`、`results/part3/` |
| 三 (10) 延伸到 VideoRAG | 進階 | 影片 R@1／R@2、片段命中、時間 IoU、影格 precision／recall、多模態 faithfulness；消融比較 5 種設定 | `code/video_eval.py`、`results/part3_video/` |
| 四 (5) 論文轉知識圖譜 | 基礎 | VideoRAG 論文 → 實體／關係抽取（含 gleaning 補抽）→ 名稱正規化 → Louvain 社群 → 社群報告；可匯出 Neo4j Cypher | `code/graph_rag.py`、`data/graph/` |
| 四 (5) ≥20 題 QA benchmark | 基礎 | 32 題（局部事實 20、跨段關係 7、全域摘要 5），附論文頁碼 | `data/paper/benchmark.json` |
| 四 (10) 實作並評估 | 基礎 | No-RAG／一般 RAG／GraphRAG local／global／自動路由，比較正確率與 faithfulness | `results/part4/graph_eval.json` |

## 環境

沿用第九週的 conda 環境 `mmip_week9`（Python 3.10、PyTorch 2.4.1+cu118），另外安裝：

```powershell
conda activate mmip_week9
```

```powershell
pip install -r requirements-extra.txt
```

```powershell
copy .env.example .env
```

LLM：安裝 [LM Studio](https://lmstudio.ai)，下載 `qwen/qwen3-vl-8b`，再載入並啟動 API 伺服器（RTX 2080 Ti 11 GB 實測約佔 6–9 GB）：

```powershell
lms load qwen/qwen3-vl-8b --gpu max -c 8192 --parallel 2 --identifier qwen/qwen3-vl-8b -y
```

```powershell
lms server start
```

想改用 Gemini：在 `.env` 設 `LLM_BACKEND=gemini` 並填 `GEMINI_API_KEY`（免費額度每分鐘約 15 次，完整實驗需要付費方案）。

## 執行順序

```powershell
python main.py download
```

```powershell
python main.py corpus
```

```powershell
python main.py qa
```

之後的實驗可以一次跑完（Git Bash；檢索格點實驗時會先卸載 LLM，讓 BGE-M3 使用 GPU）：

```powershell
bash scripts/run_pipeline.sh
```

或逐步執行：`tune` → `prompting` → `rag_demo` → `part3` → `graph_build` → `graph_eval` → `video_ingest` → `video_qa_draft` → `video_demo` → `video_eval` → `report`。在本機 RTX 2080 Ti 上全部跑完約需數小時，主要時間花在 LLM 評審。

開啟網頁介面：

```powershell
python main.py serve
```

然後瀏覽 http://127.0.0.1:8010。

## 影片要準備什麼（第二題）

本作業使用的兩支自錄影片（2026-11-28 錄製）沒有上傳到 GitHub，所以 `data/videos/` 與 `data/video_index/` 不在 repo 中；`data/video_qa/benchmark.json` 與 `results/part3_video/` 保留了題目與結果。`data/videos_demo/` 裡的兩支影片是程式合成的，只用來確認流程能跑。

要用自己的影片重跑：

| 類型 | 數量 | 內容建議 | 放置位置 |
|---|---|---|---|
| 有說話 | 2–3 支，每支 1–3 分鐘 | 對著鏡頭或旁白講解一個主題（例如介紹一道料理、一個課程概念），口齒清楚，最好提到具體數字、步驟和名詞，方便出題 | `data/videos/talking/` |
| 無說話 | 2–3 支，每支 30 秒–2 分鐘 | 純操作畫面，例如手機／電腦設定步驟的螢幕錄影，或雙手示範組裝、摺紙；畫面上要有可辨識的文字、按鈕或物品變化 | `data/videos/silent/` |

- 格式：mp4／mov／mkv／webm 都可以，手機直錄即可。
- 可選：`data/videos/meta.json` 寫影片標題，例如 `{"cooking.mp4": {"title": "番茄炒蛋教學"}}`。
- 放好後依序執行：

```powershell
python main.py video_ingest
```

```powershell
python main.py video_qa_draft
```

打開 `data/video_qa/benchmark_draft.json`，逐題確認答案和時間區間，修正後另存為 `data/video_qa/benchmark.json`，再執行：

```powershell
python main.py video_demo
```

```powershell
python main.py video_eval
```

```powershell
python main.py report
```

## 第四題論文

選用 **VideoRAG: Retrieval-Augmented Generation over Video Corpus**（Jeong et al., arXiv 2501.05874）。PDF 沒有放進 repo，請從 https://arxiv.org/abs/2501.05874 下載，存成 `data/paper/videorag_2501.05874.pdf`。換其他論文：`python main.py graph_build --paper <pdf 路徑>`，並自備 benchmark。

## 目錄

```
main.py                 所有任務的入口
code/                   common, llm（本機／Gemini 後端＋快取）, wiki, qa_gen, embed, rag, ragas_eval,
                        experiments, video_ingest, video_rag, video_eval, demo_videos, graph_rag, server, report
web/                    網頁介面（三個分頁）
scripts/run_pipeline.sh 一次跑完實驗
data/                   語料、QA、影片索引、論文、知識圖譜（data/cache 是 LLM 回應快取，可刪）
results/                各題 JSON、圖、report.md
```
