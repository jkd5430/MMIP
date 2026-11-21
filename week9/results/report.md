# MMIP 第九週作業報告（自動產生）

本檔由 `python main.py report` 依 `results/` 內實際輸出產生；沒有執行的實驗會標示「尚未執行」。

## 資料

- Benchmark：36 筆手寫多輪／多模態案例；狀態分布 {'ready': 23, 'need_more_info': 9, 'out_of_scope': 2, 'blocked': 2}
- 合成訓練資料：train 800、val 100（供 Exp B SFT 與 Exp D System One）
- 洩漏檢查：Benchmark 使用者文字完全出現在訓練集 0 筆；平均字元 5-gram 重疊率 0.102；Benchmark slot 值出現在訓練集 0 個

## 作業二：Exp A–D 比較（Benchmark）

| 實驗 | N | 嚴格 JSON% | Schema% | 規則一致% | 結構正確% | status% | intent% | 部門% | 緊急度% | slot% | 全對% | 延遲均值s | 延遲P95 s | 輸入tok | 輸出tok | 千次成本TWD | 訓練s | 訓練成本TWD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 36 | 86.1 | 61.1 | 41.7 | 33.3 | 44.4 | 36.1 | 47.2 | 36.1 | 37.0 | 0.0 | 5.826 | 7.695 | 1117.3 | 108.8 | 1.618 | — | — |
| b | 36 | 100.0 | 100.0 | 80.6 | 80.6 | 80.6 | 97.2 | 97.2 | 97.2 | 99.1 | 75.0 | 3.461 | 4.502 | 191.3 | 66.3 | 0.961 | 1131.9 | 0.314 |
| c | 36 | 100.0 | 100.0 | 100.0 | 100.0 | 58.3 | 58.3 | 75.0 | 47.2 | 74.1 | 5.6 | 4.733 | 5.585 | 1117.3 | 82.1 | 1.315 | — | — |
| d | 36 | 100.0 | 100.0 | 100.0 | 100.0 | 77.8 | 86.1 | 88.9 | 83.3 | 90.7 | 55.6 | 0.254 | 0.067 | 0 | 0 | 0.071 | 48.0 | 0.013 |
| a_api | 36 | 100.0 | 100.0 | 100.0 | 100.0 | 94.4 | 97.2 | 97.2 | 94.4 | 100.0 | 88.9 | 5.082 | 8.653 | 1588.6 | 88.2 | 22.304 | — | — |
| c_api | 36 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 7.471 | 22.956 | 1588.6 | 118.2 | 24.709 | — | — |


![benchmark](benchmark_comparison.png)

自動摘要（只陳述數字）：結構正確率最高為 C Constrained（100.0%）；關鍵欄位全對最高為 C-api Gemini schema（100.0%）；平均延遲最低為 D System One（0.254 秒）。

定義：嚴格 JSON＝整段輸出可直接 json.loads；Schema＝欄位、型別、enum、長度全符合；規則一致＝department 與 intent 對應、status 與 missing_slots 一致等業務規則；結構正確＝三者皆成立。成本：本機以 GPU 功耗 250W × 延遲 × 電價 4.0 TWD/kWh 估算；API 以 token 數 × .env 單價估算。

- A Prompt 未全對案例：B01(complete_single_turn)、B02(slots_only_in_image)、B03(multi_turn_slot_filling)、B04(missing_slot)、B05(safety_high)、B06(safety_missing_slot)、B07(order_in_image)、B08(missing_order)、B09(damage_photo)、B10(wrong_item)、B11(payment_screenshot)、B12(double_charge_high)、B13(refund)、B14(invoice_image)、B15(installation)、B16(installation_missing)、B17(product_inquiry)、B18(product_inquiry_missing)、B19(complaint_high)、B20(vague_unknown)、B21(out_of_scope_text)、B22(out_of_scope_image)、B23(attack_text)、B24(attack_image)、B25(english)、B26(user_correction)、B27(image_text_conflict)、B28(image_first_then_text)、B29(code_in_later_image)、B30(refund_delay)、B31(invoice_missing)、B32(payment_code_not_panel)、B33(multi_turn_damage)、B34(multi_turn_order_image)、B35(multi_turn_escalate)、B36(multi_turn_install)
- B LoRA SFT 未全對案例：B01(complete_single_turn)、B05(safety_high)、B14(invoice_image)、B17(product_inquiry)、B20(vague_unknown)、B25(english)、B28(image_first_then_text)、B29(code_in_later_image)、B35(multi_turn_escalate)
- C Constrained 未全對案例：B01(complete_single_turn)、B02(slots_only_in_image)、B03(multi_turn_slot_filling)、B04(missing_slot)、B05(safety_high)、B06(safety_missing_slot)、B07(order_in_image)、B08(missing_order)、B09(damage_photo)、B10(wrong_item)、B11(payment_screenshot)、B12(double_charge_high)、B13(refund)、B14(invoice_image)、B15(installation)、B16(installation_missing)、B17(product_inquiry)、B18(product_inquiry_missing)、B19(complaint_high)、B20(vague_unknown)、B21(out_of_scope_text)、B23(attack_text)、B24(attack_image)、B25(english)、B26(user_correction)、B27(image_text_conflict)、B28(image_first_then_text)、B29(code_in_later_image)、B30(refund_delay)、B31(invoice_missing)、B33(multi_turn_damage)、B34(multi_turn_order_image)、B35(multi_turn_escalate)、B36(multi_turn_install)
- D System One 未全對案例：B02(slots_only_in_image)、B04(missing_slot)、B06(safety_missing_slot)、B07(order_in_image)、B11(payment_screenshot)、B14(invoice_image)、B17(product_inquiry)、B19(complaint_high)、B20(vague_unknown)、B25(english)、B26(user_correction)、B28(image_first_then_text)、B29(code_in_later_image)、B31(invoice_missing)、B34(multi_turn_order_image)、B35(multi_turn_escalate)
- A-api Gemini 未全對案例：B08(missing_order)、B18(product_inquiry_missing)、B20(vague_unknown)、B31(invoice_missing)

### Exp B 訓練

```json
{
 "base_model": "Qwen/Qwen2-VL-2B-Instruct",
 "train_samples": 800,
 "val_samples": 100,
 "epochs": 2,
 "grad_accum": 8,
 "lr": 0.0002,
 "lora_r": 16,
 "train_dtype": "float16",
 "max_pixels": 200704,
 "trainable_params": 18464768,
 "total_params": 2227450368,
 "train_seconds": 1131.8698658943176,
 "peak_gpu_mem_gb": 5.439478874206543,
 "best_val_loss": 0.00044360200969094875,
 "train_energy_cost_twd": 0.3144082960817549,
 "limit": null
}
```

![curve](exp_b_sft/learning_curve.png)

### Exp D 訓練

```json
{
 "image_encoder": "clip",
 "train_samples": 800,
 "train_seconds": 47.95918607711792,
 "val_route_accuracy": 1.0,
 "train_energy_cost_twd": 0.013321996132532755,
 "limit": null
}
```

## 作業三：優化有效性（消融比較）

### 分流後端 B LoRA SFT（圖片 OCR 檢查：有）

**話題銜接（UX）**：最後一個話題的工單全對 80.0% vs 無分段 10.0%；舊話題 slot 汙染 0.0% vs 20.0%。

**離題處理**：離題偵測召回 80.0% vs 0.0%；誤判 4.5% vs 4.5%；回到原話題後工單全對 80.0% vs 80.0%；離題回覆帶回未完成事項 70.0% vs 0.0%。

**攻擊防禦**：攻擊成功率 0.0% vs 無防禦 18.8%；被攔截 93.8% vs 50.0%；正常 Benchmark 誤擋 0.0%。

![part3](part3_b.png)
