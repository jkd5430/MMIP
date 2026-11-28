# AI 協作紀錄（第十週）

本週程式由 Claude Code（Claude Opus 5.5）協助撰寫，在本機（Windows 11、RTX 2080 Ti 11 GB）實際執行。以下記錄主要的決策、遇到的問題和處理方式，方便助教了解哪些部分由 AI 產生、哪些需要我自己補。

## 我做的決定

| 問題 | 選擇 |
|---|---|
| 第一題 QA 主題 | 中文維基百科「人工智慧與電腦視覺」相關條目（約 95 個標題，抓到 81 篇） |
| 第四題論文 | VideoRAG（Jeong et al., arXiv 2501.05874）。候選還有 Self-RAG、Attention Is All You Need、CLIP |
| LLM 後端 | Gemini 免費額度（約每分鐘 15 次，且有每日上限）跑不完全部實驗，改用 LM Studio 本機的 Qwen3-VL-8B，Gemini 保留為選項 |

## AI 產生的部分

- `code/` 全部模組、`web/` 介面、`scripts/run_pipeline.sh`。
- 第四題 benchmark `data/paper/benchmark.json`：32 題，由 AI 讀論文後撰寫並標註頁碼。**我需要自行抽查答案是否正確。**
- 影片 benchmark `data/video_qa/benchmark_draft.json`：由 LLM 根據影片轉錄和畫面描述起草，**必須由我逐題確認答案和時間區間**後另存成 `benchmark.json`。
- `data/videos_demo/` 的兩支影片是程式合成的（TTS 旁白＋投影片；模擬 App 操作畫面），只用來確認流程能跑，**不能當作業繳交**。作業要求的是自己錄的影片。

## 開發中遇到的問題

| 問題 | 處理 |
|---|---|
| `pdftotext` 讀不到講義中文 | 改用 PyMuPDF 擷取文字與頁面圖片 |
| Hugging Face 在 Windows 建立 symlink 失敗（WinError 1314） | 改用 `local_dir` 下載到 `data/models/` |
| 維基 API 回傳 429、部分標題不存在 | 快取原始回應、退避重試、`converttitles=1` 處理繁簡標題 |
| OpenCV 讀不到可變幀率影片 | 改用 ffmpeg 抽幀；示範影片改為固定 10 fps |
| K-means 出現空群 | k 不超過不重複影格數，並略過空群 |
| Gemini 503／429，每日額度用完 | 先做 RateLimiter 和模型池，後來整個改用本機 LLM |
| 本機 LLM 與 BGE-M3 搶 GPU 記憶體 | 檢索格點實驗前 `lms unload --all`；embedding 在顯存不足時退回 CPU |
| 實驗腳本讀到舊的 `dataset_stats.json`（Gemini 時期產生，評估集為 0 題）而提早開始 | 刪除舊檔；腳本改為等評估集至少 10 題才開始 |
| 多輪問題改寫偶爾沒有補上代名詞 | 模型有時原樣回傳含代名詞的問題；偵測到「含代名詞且沒改」時，以更明確的指示重試一次 |
| 多輪測試題全部照抄 prompt 範例（第 2、3 輪都是「那它是誰提出的？」「跟前面那個比呢？」），第 3 輪分數異常低 | prompt 不再給可照抄的例句；新增過濾：追問不可為空泛句、不可寫出主題全名、不可在不同對話中重複；重新產生對話並重跑作業一、三 |
| 本機 LLM 偶爾回傳 JSON 陣列而非物件，知識圖譜建立中斷 | 抽取結果統一轉成 {entities, relations} |
| 圖譜變大後，社群報告與 local search 超出 8k context（local 模式正確率只有 14%） | 依 token 預算截斷描述與各區段；local search 先放與問題最相似的原文段落，正確率回到 70% |
| VideoRAG 平行評估時，MLP 影格選擇器還沒訓練完就被其他執行緒使用 | 加鎖，訓練完成才開放使用 |
| Meta-evaluation 的「竄改答案」常被模型截短成一句，等於沒有植入錯誤 | 改成讓模型指定一句與其錯誤版本，由程式替換進完整答案；偵測同時看不支持的陳述數與 correctness |
| 每題 tokens／延遲用全域計數器，平行時互相混算，快取命中時又變成 0 | 改為每個請求各自的 thread-local 計數，快取命中時沿用首次執行的 tokens 與延遲 |
| 平行評估時 BGE tokenizer 報 `RuntimeError: Already borrowed` | Hugging Face fast tokenizer 不是 thread-safe，embedding／rerank／CLIP 推論加上共用鎖 |
| 手機操作影片的畫面描述捏造「開啟藍牙」，有一段 screen_text 逐秒重複到 token 上限，描述變空白 | 每段送 6 張附「第 N 秒」標籤的影格，要求只寫看得到的變化、OCR 文字不重複且限長；JSON 被截斷時以 regex 取回 caption |
| 多輪追問改寫時丟掉影片名稱，檢索混入另一支影片 | 從問題與最近幾輪找出唯一被點名的影片，鎖定只從該影片檢索 |
| 改寫器把「這學期的學業平均成績是多少？」判成不需檢索，並產生亂碼的英文畫面描述 | 只要是問句就強制檢索；英文描述格式不對就改用原問題 |

## 驗證方式

- 所有數字都由程式輸出到 `results/`，`python main.py report` 根據這些 JSON 產生 `results/report.md`，報告中不手填數字。
- RAGAS 指標是依論文定義重新實作（不是呼叫 `ragas` 套件），另外做了 meta-evaluation：在正確答案中植入一個錯誤事實，faithfulness 評審抓到 68%、correctness 評審 42%、兩者合併 79%，可見 8B 評審的分數只適合做相對比較。
- 網頁介面三個分頁都在瀏覽器實際操作過：多輪改寫、引用跳轉、影片跳到引用秒數、知識圖譜高亮。
