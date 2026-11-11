# AI 協作紀錄

本作業程式由 Claude（Anthropic，Cowork 模式）協助建立，依據本地第七堂講義第 64–66 頁（作業一 LLM、作業 B VLM、作業 C DPO），資料夾配置參考 `C:\Users\u1021\Downloads\MMIP\week5`。

AI 負責：程式架構與實作（benchmark 題目與自動評分規則、提示策略、bitsandbytes 量化與 GPU 記憶體取樣、Gemini 評審、LoRA + DPO 訓練、POPE 幻覺評估與影像擾動）、README 撰寫。
本人負責：在本機 RTX 2080 Ti 建立 mmip_w7 環境並實際執行所有實驗、提供 Gemini API Key、檢查結果與題目設計。

所有數據只由實際執行產生；`results/smoke` 為極小模型 3 題的流程驗證，不可當作作業結果。
Gemini 評分屬商用 LLM 主觀評估，與規則式正確率並列呈現。
