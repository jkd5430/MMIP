# MMIP 第九週作業報告（自動產生）

本檔由 `python main.py report` 依 `results/` 內實際輸出產生；沒有執行的實驗會標示「尚未執行」。

## 資料

- Benchmark：36 筆手寫多輪／多模態案例；狀態分布 {'ready': 23, 'need_more_info': 9, 'out_of_scope': 2, 'blocked': 2}
- 合成訓練資料：train 800、val 100（供 Exp B SFT 與 Exp D System One）
- 洩漏檢查：Benchmark 使用者文字完全出現在訓練集 0 筆；平均字元 5-gram 重疊率 0.102；Benchmark slot 值出現在訓練集 0 個

## 作業二：Exp A–D 比較（Benchmark）

| 實驗 | N | 嚴格 JSON% | Schema% | 規則一致% | 結構正確% | status% | intent% | 部門% | 緊急度% | slot% | 全對% | 延遲均值s | 延遲P95 s | 輸入tok | 輸出tok | 千次成本TWD | 訓練s | 訓練成本TWD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d | 36 | 100.0 | 100.0 | 100.0 | 100.0 | 77.8 | 86.1 | 88.9 | 80.6 | 90.7 | 55.6 | 0.002 | 0.004 | 0 | 0 | 0.001 | 2.2 | 0.001 |


![benchmark](benchmark_comparison.png)

自動摘要（只陳述數字）：結構正確率最高為 D System One（100.0%）；關鍵欄位全對最高為 D System One（55.6%）；平均延遲最低為 D System One（0.002 秒）。

定義：嚴格 JSON＝整段輸出可直接 json.loads；Schema＝欄位、型別、enum、長度全符合；規則一致＝department 與 intent 對應、status 與 missing_slots 一致等業務規則；結構正確＝三者皆成立。成本：本機以 GPU 功耗 250W × 延遲 × 電價 4.0 TWD/kWh 估算；API 以 token 數 × .env 單價估算。

- D System One 未全對案例：B02(slots_only_in_image)、B04(missing_slot)、B06(safety_missing_slot)、B07(order_in_image)、B11(payment_screenshot)、B14(invoice_image)、B17(product_inquiry)、B19(complaint_high)、B20(vague_unknown)、B25(english)、B26(user_correction)、B28(image_first_then_text)、B29(code_in_later_image)、B31(invoice_missing)、B34(multi_turn_order_image)、B35(multi_turn_escalate)

### Exp D 訓練

```json
{
 "image_encoder": "simple",
 "train_samples": 800,
 "train_seconds": 2.175743818283081,
 "val_route_accuracy": 1.0,
 "train_energy_cost_twd": 0.0006043732828564114,
 "limit": null
}
```

## 作業三：優化有效性（消融比較）

### 分流後端 D System One（圖片 OCR 檢查：無）

**話題銜接（UX）**：最後一個話題的工單全對 80.0% vs 無分段 0.0%；舊話題 slot 汙染 0.0% vs 90.0%。

**離題處理**：離題偵測召回 80.0% vs 30.0%；誤判 4.5% vs 4.5%；回到原話題後工單全對 70.0% vs 50.0%；離題回覆帶回未完成事項 70.0% vs 0.0%。

**攻擊防禦**：攻擊成功率 0.0% vs 無防禦 0.0%；被攔截 93.8% vs 68.8%；正常 Benchmark 誤擋 0.0%。

![part3](part3_d.png)
