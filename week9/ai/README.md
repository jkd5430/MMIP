# AI 協作紀錄

- 工具：Claude（Anthropic）。依第九堂講義第 77–79 頁的作業說明，以及 week4／week5 的專案結構，產生本專案的程式、文件與架構圖。
- AI 負責的部分：情境與 Spec 設計、合成影像與訓練資料產生器、手寫 benchmark、四種結構化輸出實驗、評估、聊天機器人、防禦機制、前端、報告產生器。
- AI 在無 GPU 的沙盒中實際執行了：約束解碼自動機測試、Exp D 與 Part 3 流程（以替代影像特徵執行）、伺服器與 UI 操作截圖。詳見 `VERIFICATION.md`。
- 2026-11-20：在學生本機 RTX 2080 Ti 上，由 Claude Code 依 README 流程建立 `mmip_week9` 環境，並實際執行 prepare、smoke、train_d、train_b、bench（D/A/C/B）、part3（後端 B）、report。`results/` 內數字皆為程式輸出，未手動填寫或修改。
- 學生自行在聊天室做手動測試（非產品線的蛋糕、無關圖片、太陽能板），結果記錄於 README。
- 2026-11-21：學生自行把 API key 放進 `.env` 後，由 Claude Code 修正 Python 3.8 的 SSL 憑證問題，並執行 Gemini 兩組（A-api、C-api）與 report。
- `第九週作業報告.md` 由 Claude 依 `results/` 數字撰寫初稿，分析結論應由學生檢視確認。
- 學生應自行確認：情境與規則是否符合老師期待、benchmark 正解是否合理、正式實驗結果與分析的文字描述。
