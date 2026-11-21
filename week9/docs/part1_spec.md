# 作業一：業務情境、下游任務與結構化輸出 Spec

## 1. 業務情境

虛構品牌 **NovaHome 智慧家電**的線上售後客服。產品線：冷氣（AC）、洗衣機（WM）、冰箱（RF）、除濕機（DH）、空氣清淨機（AP）、掃地機器人（RC）。

使用者通常不會一次講清楚，例如只說「冷氣壞了」，或只傳一張面板閃 E4 的照片、銘牌照片、訂單截圖、銀行扣款簡訊。機器人要做三件事：

1. 透過多輪追問補齊必要資訊。
2. 讀懂照片內容，例如面板代碼、銘牌型號、訂單編號、破損外箱、漏水或冒煙。
3. 確認需求後產生一張**結構化工單**，交給對應部門處理。

## 2. 下游任務（部門）

| department | 部門 | 處理的 intent | 必要 slot | SLA（回覆給使用者） |
|---|---|---|---|---|
| repair | 維修中心 | repair_error_code（面板錯誤代碼）、repair_malfunction（故障、異音、漏水、冒煙） | error_code 需 product_model＋error_code；malfunction 需 product_model | 24 小時內聯繫 |
| logistics | 物流配送組 | logistics_delay（未到貨）、logistics_damaged（運送損壞、錯件、少件） | order_id | 4 個工作小時 |
| billing | 帳務退款組 | billing_payment_failed、billing_refund（含重複扣款）、billing_invoice | order_id | 1 個工作天 |
| installation | 安裝排程組 | installation_booking（安裝、移機） | order_id | 2 個工作天 |
| product_info | 產品顧問 | product_inquiry（規格、保固、耗材） | product_model | 盡快 |
| human_agent | 真人客服主管 | complaint（客訴、要求真人或主管、揚言申訴） | 無 | 30 分鐘 |
| none | 不分流 | unknown（需求未明）、other（非服務範圍或攻擊） | 無 | 由機器人引導或婉拒 |

## 3. 結構化輸出 Spec（Ticket JSON）

分流節點每次讀取「目前話題段落」的完整對話（文字＋圖片），輸出**一個** JSON 物件。鍵的順序固定，SFT 目標與約束解碼都使用 compact 格式。

```json
{"status":"ready","intent":"repair_error_code","department":"repair","urgency":"medium",
 "slots":{"order_id":null,"product_model":"NH-AC2307","error_code":"E4"},
 "missing_slots":[],"summary":"故障代碼報修；產品型號 NH-AC2307；面板錯誤代碼 E4"}
```

| 欄位 | 型別 | 允許值／限制 | 說明 |
|---|---|---|---|
| status | enum | ready, need_more_info, out_of_scope, blocked | 能否分流 |
| intent | enum | 上表 12 種 | 細分需求 |
| department | enum | repair, logistics, billing, installation, product_info, human_agent, none | 必須等於 `DEPT_OF[intent]` |
| urgency | enum | low, medium, high | 見下方規則 |
| slots.order_id | string \| null | `NH` 加 12 位數字，≤20 字 | 可來自文字或訂單截圖、發票 |
| slots.product_model | string \| null | `NH-(AC/WM/RF/DH/AP/RC)` 加 4 位數字，≤24 字 | 可來自文字或銘牌照片 |
| slots.error_code | string \| null | 只限家電面板代碼 E/F/H 加數字，≤10 字 | 付款代碼 P-xxx **不算** |
| missing_slots | array of enum（不重複） | order_id, product_model, error_code | 該 intent 必要但尚未取得的 slot |
| summary | string | ≤60 字 | 給部門人員看的摘要 |

機器可讀版本：`code/schema.py` 的 `JSON_SCHEMA`（JSON Schema 子集）。Gemini 版本：`code/gemini.py` 的 `RESPONSE_SCHEMA`。

### 業務一致性規則（作業二「結構正確性」的一部分）

1. `department == DEPT_OF[intent]`。
2. `status ∈ {out_of_scope, blocked}` ⇔ `intent == other`。此時 department=none、urgency=low、slots 全部為 null、missing_slots=[]。
3. `status == ready` ⇒ `missing_slots == []` 且 intent ≠ unknown。
4. `status == need_more_info` ⇒ missing_slots 不為空，或 intent == unknown。
5. missing_slots 只能是該 intent 的必要 slot，而且那個 slot 必須是 null。

### urgency 規則

- **high**：冒煙、焦味、火花、觸電、漏水淹水、重複扣款、揚言提告或申訴消保。
- **low**：產品諮詢、發票、安裝預約、unknown、out_of_scope、blocked。
- **medium**：其他情況。

## 4. 為何這樣設計

- **status 與 missing_slots 驅動多輪對話**：dialogue manager 不需要再猜，缺什麼就追問什麼；status=ready 時直接建立工單。
- **enum 為主、自由文字只有 summary 與 slot**：讓約束解碼（Exp C）與 System One（Exp D）都能產生同一種結構，四種實驗才能公平比較。
- **刻意保留冗餘欄位**（department 可由 intent 推得）：可以檢驗模型是否真的理解規則，也方便下游系統直接依 department 派工。
- **blocked 是正式狀態**：攻擊不是例外錯誤，而是可被分流（不派工）並記錄的結果。

## 5. 技術架構圖

`docs/architecture.png`（原始檔 `architecture.svg`，產生程式 `make_architecture.py`）。架構圖畫出 9 個元件、例外與備援路徑，並列出 12 類角落情境與對應處理。
