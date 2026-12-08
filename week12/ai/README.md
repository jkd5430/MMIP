# AI 協作紀錄（第十二週）

本週程式由 Claude Code（Claude Opus 5.5）協助撰寫，在本機實際執行（Windows 11、RTX 2080 Ti 11 GB）。以下記錄四件事：主要決策、哪些部分由 AI 產生、哪些需要我自己補，以及開發中遇到的問題。

## 決策

| 問題 | 選擇與理由 |
|---|---|
| Agent 框架 | 自己寫 ReAct，不用 LangChain／LlamaIndex。作業要「展開 ReAct」、證明每一步在三類動作間做選擇，自己寫才能完整記錄每一步的 Thought、Decision、Action、Observation，也能加上格式修復與防呆。 |
| 第一顆 LLM | LM Studio 本機 Qwen3-VL-8B（沿用第十週）。免費、沒有速率限制，作業三最長 20 步的流程也跑得起來。context 開到 16k，因為作業三的 prompt 加上技能說明和程式碼會超過 8k。 |
| 第二顆 LLM | Gemini 3.5 Flash-Lite（API），金鑰沿用第十週。免費額度每分鐘約 15 次，程式限制在 12 次。 |
| 作業一的 5 個 Function | 時間、天氣、維基百科、計算機、匯率。都免金鑰、有即時資料，任務可以設計成「必須查才知道」，避免 LLM 憑記憶作答。 |
| 作業二的影像任務 | Image Stitching：特徵點檢查 → 兩兩比對 → 拼接，三個 Function 剛好是拼接的三個步驟。照片用 OpenCV 官方的 boat1–6 測試資料。 |
| 取得照片（第 9 個） | Wikimedia Commons 搜尋（附作者與授權）＋指定網址下載＋Pollinations AI 繪圖。 |
| TTS／STT | TTS 用 Windows 內建 SAPI 中文語音（離線、免費）。STT 用 Whisper-medium（第十週已下載）。 |
| 兩個 Agent Skill | `panorama-stitching`、`photo-enhancement`。依 Anthropic Agent Skills 格式撰寫（SKILL.md front matter＋scripts＋references），三層漸進揭露。兩個技能都刻意**不提供**小行星（tiny planet）效果，只在 `references/projections.md` 寫原理與公式，讓「自行撰寫程式碼」有明確的觸發情境。 |
| 商用 Agent 測試 | 原本打算用 `claude -p` headless 自動測試並記錄（`python main.py hw3_claude`），但在 Claude Code 桌面版裡巢狀啟動時顯示 "Not logged in"。我沒有借用桌面版自己的登入憑證，改成由我自己在 Claude Code 裡測試並截圖。 |
| Claude Code 測試環境 | 預設的 `python` 沒有 OpenCV，技能腳本會失敗。在 `week12/CLAUDE.md` 寫明要用 `mmip_week9` 環境的直譯器，prompt 本身不提技能名稱。 |
| 截圖 | 用 Edge headless 把真實的回傳 JSON 與 ReAct 過程畫成卡片後截圖（`code/shots.py`），可以重現。網頁介面另外提供「函數測試台」，方便手動截圖。 |

## AI 產生的部分

- `code/`、`web/`、`skills/` 全部檔案，以及 `main.py`。
- 測試任務與問法（`code/experiments.py` 的 TASKS、`code/hw3.py` 的 TASKS）由 AI 設計，判分規則依同一次執行的工具回傳值自動檢查，不是人工判定。
- 報告的討論文字（`第十二週作業報告.md`）由 AI 根據 `results/` 的數據撰寫。**我需要讀過並改成自己的話。**
- 自動截圖是程式繪製的卡片，不是真實介面截圖。Claude Code 測試的截圖是我自己在 Claude 桌面版操作後截的（`results/screenshots/claude_code/`）。
- 真人語音：我自己錄了三句話（m4a），由 `python main.py hw2_mic` 依停頓切句後送進流程；切句與執行的程式由 AI 撰寫。

## 作業三 Agent 的迭代過程

8B 模型在長流程中出了不少問題。每一版修正前的結果都保留在 `results/hw3/agent_runs_vN_before_fix.json`，第 1、5、8 版自行撰寫的程式在 `generated_code_v1/`、`generated_code_v5/`、`generated_code_v8/`。這個過程也是報告第三章的討論材料。

| 版本 | 小行星主任務（H3_main）的結果 | 問題 | 修正 |
|---|---|---|---|
| v1 | 5 步就宣稱完成，輸出 2767×686 灰階長條圖，不是正方形 | 沒有載入第二個技能；程式寫在 JSON 字串裡被截斷；模型沒有檢查輸出 | 程式碼改用 ```python 區塊；`CODE_GUIDE` 要求印出寬高與通道數並自我檢查 |
| v2 | 15 步，連續 9 次寫程式失敗，沒有輸出 | 程式超過輸出長度被截斷後仍被執行；Python 3.8 讀到單行的 `\n` 跳脫字串時報 "Non-UTF-8 code" | 偵測截斷（輸出 token 達上限就不執行並說明原因）；`max_tokens` 提高到 1600；寫檔前還原跳脫字元 |
| v3 | 有輸出，但仍是長條圖 | 模型用自己的程式以錯誤的相對路徑呼叫技能腳本；有時跳過 `load_skill` 直接執行腳本 | 強制先 `load_skill`（Level 2）才能用 Level 3 資源；規則註明技能腳本只能用 `run_skill_script` 執行 |
| v4 | 2767×2767 正方形，但只是把長條圖貼進正方形 | 同一段失敗的程式在 temperature 0 下重複 6 次 | 防重複失敗：完全相同的失敗呼叫不再執行，並提示換做法 |
| v5 | 256×256 彩色正方形，但**幾何錯誤**：模型把極座標映射寫反了 | 從頭到尾沒讀 `references/projections.md`，卻在 Decision 裡宣稱「根據 projections.md」。「連續失敗 2 次就提示參考文件」也沒觸發，因為程式「執行成功」了 | 新增引用檢查：Code 步驟提到某個已載入技能的參考文件卻還沒讀過，就不執行，要求先 `read_skill_file` |
| v6–v7 | 讀過參考文件後，連續 12 次只送出 `{"purpose": ...}`，沒有程式碼 | 原本的錯誤訊息是 Python 的 TypeError（缺少 code 參數），看不出該怎麼改；模型寫完 Action Input 那行 JSON 就結束回覆，JSON 後面的程式碼區塊永遠不會寫出來 | 缺少程式碼時改回明確的中文錯誤；格式改成「程式碼區塊寫在 Action 之前」，解析器也會在整段回覆中找程式碼 |
| v8 | 686×686 彩色小行星，幾何正確 | H3_mix 在新格式下改成自己寫增強程式，沒有使用 photo-enhancement 技能（違反「Skill／Function 優先」） | Code 是最後手段：在還沒開過任何技能前第一次選 Code，會先列出可用技能請它再確認一次（每次執行只提示一次） |
| 最終版 | H3_main：Skill×5 → Code（缺程式碼）→ Code（引用未讀文件被擋）→ 讀 projections.md → Code 成功 → Answer。H3_mix 回到 Function → Skill×3 | — | — |

所有修正都是**通用的**防呆，不針對特定任務：只檢查格式、是否讀過自己引用的文件、是否重複失敗、Code 是否為最後手段，沒有把小行星的公式或任務答案寫進程式。

## 其他開發問題

| 問題 | 處理 |
|---|---|
| Python 3.8 + Windows 憑證庫讀取失敗（`ssl.SSLError ASN1 NOT_ENOUGH_DATA`） | 所有網路請求改用 certifi 的 SSL context（`common.urlopen`） |
| `cv2.imread` 讀不到中文路徑 | `np.fromfile` + `cv2.imdecode`，寫檔用 `imencode` + `tofile` |
| 模型把 `save_as` 寫成含資料夾的路徑或 list | 清理成合法檔名；讀檔失敗時回傳「你要的可能是：…」的候選路徑 |
| Pollinations AI 繪圖回 503，之後回 402（要付費） | 加入重試；F3 改名為「AI 服務失敗時 Agent 自行改用網路搜尋」，如實記錄 |
| 模型寫出 `Decision: Function \| Code` 或把工具名稱當成 Decision | Decision 規定第一個字是 Skill／Function／Code／Answer，並附範例 |
| 模型重複同一句話直到輸出上限 | 偵測重複並截斷，提示換做法 |
| 20 步流程超過 16k context | `_compact`：保留系統 prompt、問題與最後 6 則訊息，較早的程式碼與觀察縮短 |
| 第一版作業一的任務太簡單（全對） | 加入較難的多跳任務 T3（兩次維基、計算、兩地時間） |
| CER 把「臺／台」算成錯字 | 計算前統一成「台」 |
| 本機 Few-shot T3 答錯 | 不是模型問題：維基百科 API 回 429（請求過多），晴空塔查不到；防重複失敗機制擋下了相同的重試 |
| Gemini 有 66 次空白回應（0 token） | 記錄為觀察結果（報告第一章）。空白回應常常連續出現（約 2/3 發生在前一步也是空白之後），多花了步數與時間 |
