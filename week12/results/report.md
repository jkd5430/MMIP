# 第十二週作業結果（由 `python main.py report` 從 results/*.json 自動產生）

環境：Windows-10-10.0.26100-SP0；GPU：NVIDIA GeForce RTX 2080 Ti；LLM：Qwen3-VL-8B (LM Studio, local GPU)、Google gemini-3.5-flash-lite (API)

## 作業一：LLM AI Agent

### 1. 五個 Function（呼叫結果與截圖）

| # | Function | 用途 | 呼叫參數 | 回傳（節錄） | 截圖 |
|---|---|---|---|---|---|
| 1 | `get_current_time(location)` | 查詢任一城市/時區的目前時間與星期（旅遊、跨時區會議） | `{'location': '東京'}` | {'location': '東京', 'timezone': 'Asia/Tokyo', 'datetime': '2026-11-29 17:25:04', 'weekday': '星期日', 'utc_offset'… | [截圖](../results/screenshots/functions/01_get_current_time.png) |
| 2 | `get_weather(city)` | 取得即時天氣與明天預報（Open-Meteo，免金鑰） | `{'city': '台北'}` | {'city': '臺北市', 'country': '臺灣', 'observed_at': '2026-11-29T16:15', 'temperature_c': 19.0, 'feels_like_c': 16.… | [截圖](../results/screenshots/functions/02_get_weather.png) |
| 3 | `search_wikipedia(query, lang)` | 查詢事實型知識（建築高度、人物、年份），避免 LLM 憑記憶亂答 | `{'query': '東京晴空塔'}` | {'title': '東京晴空塔', 'summary': '東京晴空塔，又譯稱東京天空樹、新東京鐵塔，是位於日本東京都墨田區的電波塔，由東武鐵道及其子公司東武塔晴空塔共同籌建，於2008年7月14日動工，2012年2月… | [截圖](../results/screenshots/functions/03_search_wikipedia.png) |
| 4 | `calculator(expression)` | 精確計算；LLM 心算常出錯，所有數字運算交給它 | `{'expression': '(19.0 - 9.6) * 1.8'}` | {'expression': '(19.0 - 9.6) * 1.8', 'result': 16.92} | [截圖](../results/screenshots/functions/04_calculator.png) |
| 5 | `convert_currency(amount, from_currency, to_currency)` | 即時匯率換算 | `{'amount': 30000, 'from_currency': 'TWD', 'to_curr…` | {'amount': 30000.0, 'from': 'TWD', 'to': 'JPY', 'rate': 4.834379, 'converted': 145031.37, 'rate_updated': 'Sun… | [截圖](../results/screenshots/functions/05_convert_currency.png) |

### 2. 任務與 Function 對照（每個任務至少用到 2 個 Function，5 個都有用到）

| 任務 | get_current_time | get_weather | search_wikipedia | calculator | convert_currency |
|---|---|---|---|---|---|
| T1 東京旅遊：時間＋天氣＋溫差 | ✔ | ✔ |  | ✔ |  |
| T2 晴空塔預算：維基＋匯率＋計算 |  |  | ✔ | ✔ | ✔ |
| T3 多跳比較：維基×2＋時間＋計算（較難） | ✔ |  | ✔ | ✔ |  |

### 3. ReAct 基礎測試（Qwen3-VL-8B、Zero-shot ReAct；同一任務換 3 種問法）

| 任務 | 問法 | 問題 | Function 呼叫順序 | 步數 | 正確 | 秒 | Final Answer（節錄） |
|---|---|---|---|---|---|---|---|
| T1 | a_條列 | 請告訴我：(1) 東京現在幾點？(2) 東京現在天氣如何？(3) 台北和東京目前的氣溫相差幾度？ | get_current_time → get_weather → get_weather → calculator | 5 | ✔ | 10.1 | (1) 東京現在是 2026 年 11 月 29 日星期日 17:25。 (2) 東京現在天氣晴，氣溫 9.6°C，體感溫度 5.9°C，濕度 43%，風速 8.4 km/h。 (3) 台北與東京目前氣溫相差 9.4°C（台北 19.0°C… |
| T1 | b_口語 | 我人在台北，下禮拜要去東京玩，想知道那邊現在大概幾點、天氣怎樣，跟台北比起來現在冷了幾度啊？ | get_current_time → get_weather → get_weather → calculator | 5 | ✔ | 11.7 | 你現在在台北，東京現在是 2026 年 11 月 29 日星期日 17:25（比台北晚 1 小時）。東京現在天氣晴，氣溫 9.6°C，體感溫度 5.9°C；台北現在氣溫 19.0°C，比東京暖 9.4°C。建議出發前注意溫差，帶件外套！ |
| T1 | c_英文 | I'm in Taipei and flying to Tokyo next week. What time is it… | get_current_time → get_weather → get_weather → calculator | 5 | ✔ | 8.0 | 目前東京的時間是 2026 年 11 月 29 日下午 5:25（星期日），天氣晴朗，氣溫 9.6°C，體感溫度 5.9°C。台北的即時氣溫為 19.0°C，因此東京比台北冷 9.4°C。 |
| T2 | a_條列 | 請回答：(1) 東京晴空塔有多高？(2) 30000 新台幣可以換多少日圓？(3) 買一張 3100 日圓的門票後還剩多… | search_wikipedia → convert_currency → calculator | 4 | ✔ | 7.3 | (1) 東京晴空塔的高度為 634 公尺。(2) 30000 新台幣可以換算為 145031.37 日圓。(3) 買一張 3100 日圓的門票後，還剩下 141931.37 日圓。 |
| T2 | b_口語 | 我帶了三萬塊台幣要去日本，想上晴空塔看看。先幫我查一下晴空塔多高，再算算錢換成日幣、扣掉一張 3100 日圓的票以後還剩… | search_wikipedia → convert_currency → calculator | 4 | ✔ | 7.0 | 晴空塔的高度是 634 公尺。您帶的 3 萬台幣換算成日幣是 145,031.37 日圓，扣除一張 3,100 日圓的票價後，還剩下 141,931.37 日圓。 |
| T2 | c_英文 | How tall is the Tokyo Skytree? I have 30,000 New Taiwan doll… | search_wikipedia → convert_currency → calculator | 4 | ✔ | 7.2 | 東京天空樹的高度為 634 公尺。30,000 新台幣可換算為 145,031.37 日幣，購買一張 3,100 日幣的票券後，您將剩下 141,931.37 日幣。 |
| T3 | a_條列 | 請回答：(1) 台北 101 和東京晴空塔各有多高？(2) 晴空塔比台北 101 高幾公尺？(3) 現在台北和東京各是幾… | search_wikipedia → search_wikipedia → calculator → get_current_time → get_current_time | 6 | ✔ | 10.1 | (1) 台北 101 高 508 公尺，東京晴空塔高 634 公尺。(2) 晴空塔比台北 101 高 126 公尺。(3) 現在台北時間是 2026 年 11 月 29 日星期日 16:45，東京時間是 2026 年 11 月 29 日星期… |
| T3 | b_口語 | 朋友說東京晴空塔比台北 101 高很多，到底高多少公尺？順便跟我說一下現在台北跟東京各幾點，我在想要不要現在打給他。 | search_wikipedia → search_wikipedia → get_current_time → get_current_time | 5 | ✔ | 8.2 | 東京晴空塔高634公尺，台北101高508公尺，所以東京晴空塔比台北101高126公尺。 目前台北時間是16:45（星期日），東京時間是17:45（星期日）。如果你現在想打電話給朋友，東京時間比台北晚1小時，但兩地都還在傍晚，應該是適合通話… |
| T3 | c_英文 | How much taller (in metres) is the Tokyo Skytree than Taipei… | search_wikipedia → search_wikipedia → search_wikipedia → search_wikipedia → get_current_time → get_current_time | 7 | ✔ | 17.3 | 東京晴空塔比台北101高 126 公尺。目前台北時間是 2026 年 11 月 29 日星期日 16:45，東京時間則是同一天 17:45（比台北快 1 小時）。 |

正確與否由程式依「同一次執行」的工具回傳值判定（天氣、匯率是即時資料）：T1 要答出東京氣溫與兩地溫差，T2 要答出 634 公尺與扣掉門票後的日圓，T3 要答出 126 公尺與東京目前時間。

### 4. 進階：2 個 LLM × 3 種 Prompting（共 6 組測試，每組 9 題）

| LLM | Prompting | 正確 | 各任務 | 必要工具都有用 | 平均步數 | 平均輸入 tokens | 平均輸出 tokens | 平均秒數 | 格式錯誤 | 工具錯誤 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B（本機） | Zero-shot ReAct | 9/9（100%） | T1 3/3 / T2 3/3 / T3 3/3 | 78% | 5.0 | 6120 | 435 | 9.7 | 0 | 0 |
| Qwen3-VL-8B（本機） | Few-shot ReAct | 8/9（89%） | T1 3/3 / T2 3/3 / T3 2/3 | 78% | 5.3 | 8071 | 414 | 10.1 | 1 | 8 |
| Qwen3-VL-8B（本機） | Plan-and-Solve ReAct | 8/9（89%） | T1 3/3 / T2 3/3 / T3 2/3 | 89% | 5.6 | 7660 | 514 | 11.1 | 0 | 3 |
| Gemini（API） | Zero-shot ReAct | 7/9（78%） | T1 3/3 / T2 2/3 / T3 2/3 | 78% | 7.1 | 7736 | 424 | 49.8 | 25 | 1 |
| Gemini（API） | Few-shot ReAct | 9/9（100%） | T1 3/3 / T2 3/3 / T3 3/3 | 100% | 6.1 | 8437 | 402 | 39.0 | 10 | 0 |
| Gemini（API） | Plan-and-Solve ReAct | 6/9（67%） | T1 1/3 / T2 3/3 / T3 2/3 | 78% | 7.9 | 9426 | 441 | 56.0 | 32 | 0 |

答錯的題目：

| LLM | Prompting | 任務 | 問法 | 工具 | 檢查結果 | Final Answer（節錄） |
|---|---|---|---|---|---|---|
| Gemini（API） | Plan-and-Solve ReAct | T1 | b_口語 | get_weather → get_weather → calculator | {'tools_ok': False, 'missing_tools': ['get_current_time'], 'diff_in_answer': True, 'tokyo_temp_in_answer': True, 'tokyo_… | 你好！目前台北與東京的資訊如下： - **台北**： - 時間：2026-11-29 16:30 - 天氣：晴，氣溫 18.5°C（體感 15.9°C） - **東京**： - 時間：2026-11-29 17:30 - 天氣：晴，氣溫 9… |
| Gemini（API） | Plan-and-Solve ReAct | T1 | c_英文 | get_current_time → get_weather | {'tools_ok': False, 'missing_tools': ['calculator'], 'correct': False, 'why': '沒有同時查到兩地天氣'} |  |
| Gemini（API） | Plan-and-Solve ReAct | T3 | a_條列 | search_wikipedia → search_wikipedia → calculator → get_current_time | {'tools_ok': True, 'missing_tools': [], 'diff_in_answer': True, 'tokyo_time_in_answer': False, 'correct': False} | 根據查詢結果： (1) 台北 101 的高度為 508 公尺；東京晴空塔的高度為 634 公尺。 (2) 東京晴空塔比台北 101 高 126 公尺。 (3) 現在台北的時間是 2026-11-29 16:52:35（星期日），東京與台北處… |
| Gemini（API） | Zero-shot ReAct | T2 | b_口語 | search_wikipedia → convert_currency | {'tools_ok': False, 'missing_tools': ['calculator'], 'height_in_answer': True, 'left_in_answer': False, 'wiki_queried': … | Thought: 我已經知道東京晴空塔高度為 634 公尺，且 30000 台幣換算成日幣為 145031.37 日圓。現在我需要用計算機扣掉 3100 日圓的門票。 Action: calculator Action Input: {"e… |
| Gemini（API） | Zero-shot ReAct | T3 | c_英文 | search_wikipedia → search_wikipedia | {'tools_ok': False, 'missing_tools': ['get_current_time', 'calculator'], 'diff_in_answer': False, 'tokyo_time_in_answer'… |  |
| Qwen3-VL-8B（本機） | Few-shot ReAct | T3 | a_條列 | search_wikipedia | {'tools_ok': False, 'missing_tools': ['get_current_time', 'calculator'], 'diff_in_answer': False, 'tokyo_time_in_answer'… | Thought: 我已經有足夠的資訊（台北 101 高度為 508 公尺），但東京晴空塔高度因工具限制無法獲取。為避免無限重試，我將根據已知資訊回應問題（1）與（2），並補充（3）的時間資訊。 Action: get_current_tim… |
| Qwen3-VL-8B（本機） | Plan-and-Solve ReAct | T3 | c_英文 | search_wikipedia → search_wikipedia → search_wikipedia → search_wikipedia → calculator | {'tools_ok': False, 'missing_tools': ['get_current_time'], 'diff_in_answer': True, 'tokyo_time_in_answer': False, 'corre… | 東京晴空塔比台北101高126公尺。目前台北的時間是 [請補充時間]，東京的時間是 [請補充時間]。 （註：因未執行 `get_current_time` 工具，時間部分尚未取得，需補充後完整呈現。） |

### 5. 進階：展開一次 ReAct 流程（Qwen3-VL-8B（本機）、Plan-and-Solve ReAct、T3 問法 b_口語）

使用者問題：朋友說東京晴空塔比台北 101 高很多，到底高多少公尺？順便跟我說一下現在台北跟東京各幾點，我在想要不要現在打給他。

| 步 | Plan | Thought（Reason） | Action | Action Input | Observation / 回答 | LLM 秒 |
|---|---|---|---|---|---|---|
| 1 | 1. 使用 search_wikipedia 查詢「東京晴空塔」的高度。 2. 使用 search_wikipedia 查詢「台北101」的高度。 3. 使用 calculator 計算兩者高度差。 4. 使用 get_current_ti… | 目前知道什麼：還不知道東京晴空塔與台北101的高度，也沒查到現在台北與東京的時間。第一步需要查東京晴空塔的高度。 | search_wikipedia | {'query': '東京晴空塔高度', 'lang': 'zh'} | {"title": "東京晴空塔", "summary": "東京晴空塔，又譯稱東京天空樹、新東京鐵塔，是位於日本東京都墨田區的電波塔，由東武鐵道及其子公司東武塔晴空塔共同籌建，於2008年7月14日動工，2012年2月29日完工、同年5月22日正式啟用。其高度為634公尺，於2… | 3.9 |
| 2 |  | 計畫第一步完成，已取得東京晴空塔高度為634公尺。下一步需要查台北101的高度。 | search_wikipedia | {'query': '台北101高度', 'lang': 'zh'} | {"title": "臺北101", "summary": "臺北101 是位於臺灣臺北市信義區的超高層摩天大樓，作為主體建築的塔樓高508公尺，地上101層、地下5層，附設的裙樓則為購物中心「TAIPEI 101 MALL」。於2004年12月31日落成至2010年1月4日由C… | 1.2 |
| 3 |  | 計畫第二步完成，已取得台北101高度為508公尺。下一步需要計算兩者高度差。 | calculator | {'expression': '634 - 508'} | {"expression": "634 - 508", "result": 126} | 1.1 |
| 4 |  | 計畫第三步完成，東京晴空塔比台北101高126公尺。下一步需要查台北現在的時間。 | get_current_time | {'location': '台北'} | {"location": "台北", "timezone": "Asia/Taipei", "datetime": "2026-11-29 16:46:46", "weekday": "星期日", "utc_offset": "UTC+8"} | 1.0 |
| 5 |  | 計畫第四步完成，台北現在是2026年11月29日星期日下午4點46分。下一步需要查東京現在的時間。 | get_current_time | {'location': '東京'} | {"location": "東京", "timezone": "Asia/Tokyo", "datetime": "2026-11-29 17:46:47", "weekday": "星期日", "utc_offset": "UTC+9"} | 1.1 |
| 6 |  | 我已經有足夠的資訊 | Final Answer |  | 朋友，東京晴空塔比台北101高126公尺！現在台北是2026年11月29日星期日下午4點46分，而東京則是同一天下午5點46分。你現在打給他應該剛好，時間差只有一小時，不用擔心時差問題！ | 1.6 |

完整過程截圖：[截圖](../results/screenshots/traces/hw1_local_plan_T3_b.png)

## 作業二：多模態 AI Agent

### 1. 影像相關 Function（6–8）、取得照片（9）、語音（10–11）

| # | Function | 用途 | 回傳（節錄） | 截圖 |
|---|---|---|---|---|
| 6 | `detect_features(image_path, method, max_features)` | 拼接第一步：檢查每張照片的特徵點是否足夠、分布是否均勻 | {'image': 'data/stitch/boat/boat1.jpg', 'method': 'SIFT', 'keypoints': 2000, 'grid_coverage_pct': 93.8, 'mean_top100_res… | [截圖](../results/screenshots/functions/06_detect_features.png) |
| 7 | `match_images(image_a, image_b, method, ratio)` | 拼接第二步：確認兩張照片是否重疊、重疊多少、誰在左誰在右 | {'image_a': 'data/stitch/boat/boat1.jpg', 'image_b': 'data/stitch/boat/boat2.jpg', 'method': 'SIFT', 'keypoints_a': 1920… | [截圖](../results/screenshots/functions/07_match_images.png) |
| 8 | `stitch_images(image_paths, output_name, crop)` | 拼接第三步：把多張照片合成全景圖並裁黑邊 | {'n_images': 6, 'status': 'OK', 'stitch_seconds': 1.2, 'output': 'results/outputs/demo_boat_panorama.jpg'} | [截圖](../results/screenshots/functions/08_stitch_images.png) |
| 9 | `fetch_image(query, source, count, url, save_as)` | 取得照片：Wikimedia Commons 搜尋、指定網址下載，或 AI 繪圖生成 | {'source': 'wikimedia', 'query': 'Taipei 101'} | [截圖](../results/screenshots/functions/09_fetch_image.png) |
| 10 | `text_to_speech(text, output_name, rate)` | 把 Agent 的回答念出來（離線 Windows SAPI 中文語音） | {'audio': 'results/outputs/audio/demo_tts.wav', 'voice': 'Microsoft Hanhan Desktop', 'duration_s': 4.15, 'characters': 2… | [截圖](../results/screenshots/functions/10_text_to_speech.png) |
| 11 | `speech_to_text(audio_path, language)` | 把使用者說的話轉成文字（Whisper-medium） | {'text': '你好,我是第十二週作業的AI agent。', 'audio': 'results/outputs/audio/demo_tts.wav', 'duration_s': 4.15, 'model': 'whisper-m… | [截圖](../results/screenshots/functions/11_speech_to_text.png) |

### 2. Image Stitching（Agent 只知道 8 個 Function）

可用函數：`get_current_time`、`get_weather`、`search_wikipedia`、`calculator`、`convert_currency`、`detect_features`、`match_images`、`stitch_images`

問題：data/stitch/boat 資料夾裡有 boat1.jpg 到 boat6.jpg 六張依序拍攝的照片。請先確認照片的特徵點是否足夠、相鄰的照片有沒有重疊，再把六張拼接成一張全景圖，最後告訴我全景圖的檔案路徑與尺寸。

| 步 | Action | Action Input | Observation / 回答 |
|---|---|---|---|
| 1 | detect_features | {'image_path': 'data/stitch/boat/boat1.jpg', 'method': 'SIFT', 'max_features': 2… | {"image": "data/stitch/boat/boat1.jpg", "size": [1200, 800], "method": "SIFT", "keypoints": 2000, "grid_coverage_pct": 93.8, "mean_top100_response": 0… |
| 2 | match_images | {'image_a': 'data/stitch/boat/boat1.jpg', 'image_b': 'data/stitch/boat/boat2.jpg… | {"image_a": "data/stitch/boat/boat1.jpg", "image_b": "data/stitch/boat/boat2.jpg", "method": "SIFT", "keypoints_a": 1920, "keypoints_b": 1376, "good_m… |
| 3 | match_images | {'image_a': 'data/stitch/boat/boat2.jpg', 'image_b': 'data/stitch/boat/boat3.jpg… | {"image_a": "data/stitch/boat/boat2.jpg", "image_b": "data/stitch/boat/boat3.jpg", "method": "SIFT", "keypoints_a": 1376, "keypoints_b": 1359, "good_m… |
| 4 | match_images | {'image_a': 'data/stitch/boat/boat3.jpg', 'image_b': 'data/stitch/boat/boat4.jpg… | {"image_a": "data/stitch/boat/boat3.jpg", "image_b": "data/stitch/boat/boat4.jpg", "method": "SIFT", "keypoints_a": 1359, "keypoints_b": 1445, "good_m… |
| 5 | match_images | {'image_a': 'data/stitch/boat/boat4.jpg', 'image_b': 'data/stitch/boat/boat5.jpg… | {"image_a": "data/stitch/boat/boat4.jpg", "image_b": "data/stitch/boat/boat5.jpg", "method": "SIFT", "keypoints_a": 1445, "keypoints_b": 2114, "good_m… |
| 6 | match_images | {'image_a': 'data/stitch/boat/boat5.jpg', 'image_b': 'data/stitch/boat/boat6.jpg… | {"image_a": "data/stitch/boat/boat5.jpg", "image_b": "data/stitch/boat/boat6.jpg", "method": "SIFT", "keypoints_a": 2114, "keypoints_b": 2490, "good_m… |
| 7 | stitch_images | {'image_paths': ['data/stitch/boat/boat1.jpg', 'data/stitch/boat/boat2.jpg', 'da… | {"images": ["data/stitch/boat/boat1.jpg", "data/stitch/boat/boat2.jpg", "data/stitch/boat/boat3.jpg", "data/stitch/boat/boat4.jpg", "data/stitch/boat/… |
| 8 | Final Answer |  | 全景圖已成功拼接，檔案路徑為 results/outputs/panorama_boat.jpg，尺寸為 2763×686 像素。 |

結果：成功；6 張、輸出 results/outputs/panorama_boat.jpg（[2763, 686]）；有檢查特徵點：True、有檢查重疊：True；8 步、15.8 秒。

![panorama](../results/outputs/panorama_boat.jpg)

### 3. 取得照片（第九個 Function）＋指定的影像處理任務

| 任務 | 內容 | Function 呼叫順序 | 步數 | 秒 | Final Answer（節錄） |
|---|---|---|---|---|---|
| F1 | 下載網路照片並拼接（URL） | fetch_image → fetch_image → fetch_image → fetch_image → stitch_images | 6 | 12.7 | 已成功將四張 OpenCV 官方的 newspaper 測試照片拼接成一整張報紙。輸出檔案位於：results/outputs/newspaper_stitched.jpg，尺寸為 1197×991 像素。 |
| F2 | 搜尋網路照片並判斷能否拼接（Wikimedia） | fetch_image → match_images | 3 | 7.9 | 這兩張「Taipei 101」的照片無法拼接成一張全景圖。根據特徵點比對結果，兩張照片僅有 5 個內點（重疊比例為 0.263），表示它們幾乎沒有視角或空間上的重疊，因此無法進行拼接。這通常發生在拍攝位置或角度差異過大的情況下。 |
| F3 | AI 繪圖後分析特徵點（AI 服務失敗時 Agent 自行改用網路搜尋） | fetch_image → detect_features | 4 | 16.0 | 這張「Chihkan Tower in Tainan at night」的照片（實際為黃昏時分）偵測到 2001 個特徵點，覆蓋率 100%，平均前 100 個特徵點的響應值為 0.0965，且工具判斷「enough_for_matching: true」，因此這張照片非常適合用來做影像比對或拼接。分析結果已儲存於：results/outputs/features_chihkan_tower_ni… |

**F1** 產生的影像：[newspaper1.jpg](../data/images/url/newspaper1.jpg)、[newspaper2.jpg](../data/images/url/newspaper2.jpg)、[newspaper3.jpg](../data/images/url/newspaper3.jpg)、[newspaper4.jpg](../data/images/url/newspaper4.jpg)、[newspaper_stitched.jpg](../results/outputs/newspaper_stitched.jpg)

![F1](../results/outputs/newspaper_stitched.jpg)

**F2** 產生的影像：[taipei101_2_1.jpg](../data/images/wikimedia/taipei101_2_1.jpg)、[taipei101_2_2.jpg](../data/images/wikimedia/taipei101_2_2.jpg)、[matches_taipei101_2_1__taipei101_2_2.jpg](../results/outputs/matches_taipei101_2_1__taipei101_2_2.jpg)

![F2](../results/outputs/matches_taipei101_2_1__taipei101_2_2.jpg)

**F3** 產生的影像：[chihkan_tower_night_1.jpg](../data/images/wikimedia/chihkan_tower_night_1.jpg)、[features_chihkan_tower_night_1_SIFT.jpg](../results/outputs/features_chihkan_tower_night_1_SIFT.jpg)

![F3](../results/outputs/features_chihkan_tower_night_1_SIFT.jpg)

### 4. 進階：快取設計前後比較（每種設定同一組問題重複 3 次）

三層快取：(1) 工具結果快取（同工具＋同參數＋同輸入檔）(2) LLM 回應快取（完全相同的 prompt）(3) 語意快取（問題的 embedding 相似度 ≥ 0.92 直接回傳先前答案）。

| 設定 | 問題 | 第 1 次秒數 | 第 2 次起平均秒數 | 實際 LLM 呼叫（第1次→之後） | 實際執行的工具（第1次→之後） | 輸入 tokens（第1次→之後） | 任務成功 | 不同答案數 |
|---|---|---|---|---|---|---|---|---|
| 無快取 | stitch | 16.2 | 16.2 | 8 → 8.0 | 7 → 7.0 | 16965 → 17438 | 3/3 | 3 種 |
| 無快取 | fetch | 14.0 | 11.7 | 7 → 6.0 | 6 → 5.0 | 12862 → 10572 | 3/3 | 3 種 |
| 工具＋LLM 快取 | stitch | 16.1 | 0.1 | 8 → 0.0 | 7 → 0.0 | 17438 → 0 | 3/3 | 1 種 |
| 工具＋LLM 快取 | fetch | 11.7 | 0.0 | 6 → 0.0 | 5 → 0.0 | 10572 → 0 | 3/3 | 1 種 |
| ＋語意快取 | stitch | 16.6 | 0.0 | 8 → 0.0 | 7 → 0.0 | 17437 → 0 | 3/3 | 1 種 |
| ＋語意快取 | fetch | 13.6 | 0.0 | 6 → 0.0 | 5 → 0.0 | 10572 → 0 | 3/3 | 1 種 |

語意快取的換句話說／相似但不同的問題：

| 類型 | 問題 | 語意快取 | 秒 | 答案正確 |
|---|---|---|---|---|
| stitch_paraphrase | 把 data/stitch/boat 的六張照片（boat1～boat6）檢查特徵點和重疊之後拼成全景圖，並回報輸出路徑跟尺寸。 | 命中（0.946） | 0.0 | ✔ |
| fetch_paraphrase | 幫我上網下載 OpenCV 官方的 4 張 newspaper 測試照片（網址是 https://raw.githubusercontent… | 命中（0.993） | 0.0 | ✔ |
| near_miss | data/stitch/boat 資料夾裡有 boat1.jpg 到 boat3.jpg 三張依序拍攝的照片。請先確認照片的特徵點是否足夠、… | 命中（0.924） | 0.0 | ✘（答錯） |

| 探測問題 | 內容 | 與快取中最相似問題的 cosine | 最相似的快取問題 |
|---|---|---|---|
| stitch | 把 data/stitch/boat 的六張照片（boat1～boat6）檢查特徵點和重疊之後拼成全景圖，並回報輸出路徑… | 0.9458 | data/stitch/boat 資料夾裡有 boat1.jpg 到 boat6.jpg 六張依序拍… |
| fetch | 幫我上網下載 OpenCV 官方的 4 張 newspaper 測試照片（網址是 https://raw.githubu… | 0.9933 | 請從網路下載 OpenCV 官方的 4 張 newspaper 測試照片（網址是 https://r… |
| near_miss | data/stitch/boat 資料夾裡有 boat1.jpg 到 boat3.jpg 三張依序拍攝的照片。請先確認照… | 0.9239 | data/stitch/boat 資料夾裡有 boat1.jpg 到 boat6.jpg 六張依序拍… |
| unrelated | 東京現在幾點？ | 0.5341 | 請從網路下載 OpenCV 官方的 4 張 newspaper 測試照片（網址是 https://r… |

### 5. 進階：TTS（第十個）＋STT（第十一個）語音對話

流程：使用者語音 → `speech_to_text`（Whisper-medium）→ ReAct Agent（11 個 Function，保留對話歷史）→ `text_to_speech`（Windows SAPI 中文語音）→ 播放。下表的使用者語音由 TTS 合成代替麥克風，真人麥克風對話請用網頁介面。

| 輪 | 使用者說的話 | STT 結果 | CER | Agent 用的 Function | Agent 回答（節錄） | STT 秒 | Agent 秒 | TTS 秒 | 音檔 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 台北現在的天氣怎麼樣？ | 臺北現在的天氣怎麼樣? | 0.0 | get_weather | 臺北現在天氣晴朗，氣溫18.1°C，體感溫度15.5°C，濕度60%，風速17.8公里/小時。今天最高溫21.7°C，明天最高溫25.7°C，沒有降雨機率。 | 16.8 | 6.8 | 0.7 | [使用者](../results/outputs/audio/voice_user_1.wav)／[Agent](../results/outputs/audio/voice_agent_1.wav) |
| 2 | 那東京呢？兩個地方現在差幾度？ | 那東京呢?兩個地方現在差幾度? | 0.0 | get_weather → calculator | 臺北現在18.1°C，東京9.1°C，兩地溫差是9.0°C。 | 1.5 | 4.4 | 0.5 | [使用者](../results/outputs/audio/voice_user_2.wav)／[Agent](../results/outputs/audio/voice_agent_2.wav) |
| 3 | 好，最後幫我把船的那組照片拼成一張全景圖。 | 好,最後幫我把船的那組照片拼成一張全景圖 | 0.0 | stitch_images | 船的照片已拼接完成，全景圖存放在 results/outputs/boat_panorama.jpg，尺寸為 2763×686 像素，耗時 1.18 秒。 | 1.0 | 4.7 | 0.6 | [使用者](../results/outputs/audio/voice_user_3.wav)／[Agent](../results/outputs/audio/voice_agent_3.wav) |

**真人麥克風錄音**（`python main.py hw2_mic`）：一段手機錄音依停頓切成 3 句，依序送進同一個流程。CER 是和事先準備的講稿比，講的時候用字和講稿不完全一樣，所以 CER 同時包含口誤與辨識錯誤。第 1 輪的 STT 秒數包含第一次載入 Whisper。

| 輪 | 錄音片段（秒） | 講稿 | STT 結果 | CER（對講稿） | Agent 用的 Function | Agent 回答（節錄） | STT 秒 | Agent 秒 | TTS 秒 | 音檔 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.0–4.7 | 台北現在的天氣怎麼樣？ | 臺北現在的天氣怎麼樣 | 0.0 | get_weather | 臺北現在氣溫23.5°C，體感溫度27.8°C，濕度93%，微風4.8公里/小時，局部多雲。今天最高溫29.8°C，最低21.7°C，降雨機率84%；明天最高23.4°C，最低20.1°C，降雨機率25%。 | 29.0 | 28.5 | 1.3 | [Agent](../results/outputs/audio/mic_agent_1.wav) |
| 2 | 7.6–10.7 | 那東京呢？兩個地方差幾度？ | 那東京呢?兩個地方差多少度? | 0.182 | get_weather → calculator | 臺北現在23.5°C，東京11.8°C，兩地溫差11.7°C。東京較冷，且今天有雨，記得帶傘！ | 1.5 | 5.5 | 0.6 | [Agent](../results/outputs/audio/mic_agent_2.wav) |
| 3 | 14.4–19.2 | 幫我把船的那組照片拼成一張全景圖。 | 然後幫我把船的那張照片拼成一張全鏡圖 | 0.25 | stitch_images | 船的照片已拼接完成，結果存放在 results/outputs/boat_panorama_mic.jpg，尺寸為 2763×686 像素，花費 1.51 秒。 | 1.2 | 5.6 | 0.6 | [Agent](../results/outputs/audio/mic_agent_3.wav) |

註：第 3 輪的拼接結果原本寫到 results/outputs/boat_panorama.jpg，會蓋掉合成語音那次的結果，所以事後改名為 boat_panorama_mic.jpg（JSON 內 7 處路徑一併替換）。

## 作業三：更全能的 AI Agent

### 1. 兩個 Agent Skills

| Skill | description（Level 1，常駐 prompt） | Level 3 資源 | 說明 |
|---|---|---|---|
| `panorama-stitching` | 把多張有重疊的照片拼接成全景圖（panorama / image stitching），並在拼接前檢查相鄰照片的重疊與特徵點、拼接失敗時診斷原因。使用時機：使用者要把幾張照片「接起來／拼成一張寬圖／做全景」。 | `references/projections.md`、`references/troubleshooting.md`、`scripts/check_overlap.py`、`scripts/stitch.py` | [SKILL.md](../skills/panorama-stitching/SKILL.md) |
| `photo-enhancement` | 檢查照片畫質（亮度、對比、清晰度、色偏、雜訊）並自動改善（白平衡、CLAHE 對比增強、去雜訊、銳利化、Gamma）。使用時機：使用者說照片太暗、太灰、偏色、模糊，或要求「修圖／增強畫質」。 | `references/parameters.md`、`scripts/enhance.py`、`scripts/quality_report.py` | [SKILL.md](../skills/photo-enhancement/SKILL.md) |

用商用 AI Agent 測試：**尚未執行**。技能已放在 `.claude/skills/`，請依 README「需要你做的事」在 Claude Code（或 Codex）中測試並截圖；若電腦上的 `claude` CLI 已登入，也可執行 `python main.py hw3_claude` 自動測試並記錄。

### 2–3. 自己的 ReAct Agent：影像任務＋自行撰寫程式碼

動作空間：Skill 2 個（panorama-stitching、photo-enhancement，透過 `load_skill`、`read_skill_file`、`run_skill_script` 使用）、Function 11 個、Code 1 個（`write_and_run_code`）。

#### H3_main 全景＋畫質＋小行星（Skill + Code）

問題：請把 data/stitch/boat 資料夾裡的 6 張照片拼接成全景圖，接著檢查並改善全景圖的畫質，最後把它做成彩色的「小行星（tiny planet）」效果正方形圖片，存成 results/outputs/tiny_planet.jpg。

類別順序：Skill → Skill → Skill → Skill → Skill → Code → Code → Skill → Code → Answer；10 步、51.6 秒；格式錯誤 0、工具錯誤 3。

- 第 6 步自行撰寫程式：（未存檔）（失敗：ERROR: 沒有收到程式碼，所以沒有執行。請在同一則回覆裡附上程式碼，順序：Decision → 完整的 ```python 程式碼區塊``` → Action: write_and_run_code → Action Input: {"…）

- 第 7 步自行撰寫程式：（未存檔）（失敗：ERROR: 你在這一步引用了 panorama-stitching 的 references/projections.md，但還沒讀過它，程式沒有執行。請先用 read_skill_file 讀取該文件，再依照裡面的方法寫程式。）

- 第 9 步自行撰寫程式：[gen_20261129_170328.py](../results/hw3/generated_code/gen_20261129_170328.py)（執行成功）

輸出檢查：{'exists': True, 'size': [686, 686], 'square': True, 'color': True}

![H3_main](../results/outputs/tiny_planet.jpg)

#### H3_func 純 Function 任務

問題：台北現在的氣溫是幾度？換算成華氏是多少度？

類別順序：Function → Function → Answer；3 步、8.5 秒；格式錯誤 0、工具錯誤 0。

#### H3_mix 上網取得照片＋技能增強（Function + Skill）

問題：請上網找一張「Chihkan Tower Tainan at dusk」的照片，檢查它的畫質，依建議改善後存成 results/outputs/chihkan_enhanced.jpg，並說明改善了哪些指標。

類別順序：Function → Skill → Skill → Skill → Answer；5 步、17.4 秒；格式錯誤 0、工具錯誤 0。

![H3_mix](../results/outputs/chihkan_enhanced.jpg)

### 4. 進階：展開 ReAct——每一步都在「2 個 Skill／11 個 Function／自行撰寫」之間選擇

每一步模型都要先寫 `Decision:`（宣告選哪一類與理由），程式再依實際呼叫的工具判定類別。兩者一致代表模型確實是在三類之間做選擇。

**H3_main**

| 步 | 宣告的 Decision | 實際類別 | 工具 | 參數 | Decision 理由 | 一致 | 成功 |
|---|---|---|---|---|---|---|---|
| 1 | Skill | Skill | load_skill | {'name': 'panorama-stitching'} | Skill — 這個子任務有技能腳本可以做，不需要自己寫程式，也沒有對應的函數 | ✔ | ✔ |
| 2 | Skill | Skill | run_skill_script | {'skill': 'panorama-stitching', 'script': 'stitch.py', 'args… | Skill — 這個子任務有技能腳本可以做，不需要自己寫程式，也沒有對應的函數 | ✔ | ✔ |
| 3 | Skill | Skill | run_skill_script | {'skill': 'photo-enhancement', 'script': 'enhance.py', 'args… | Skill — 這個子任務有技能腳本可以做，不需要自己寫程式，也沒有對應的函數 | ✔ | ✘ |
| 4 | Skill | Skill | load_skill | {'name': 'photo-enhancement'} | Skill — 這個子任務有技能腳本可以做，但需先載入完整說明才能正確執行，不能直接使用 | ✔ | ✔ |
| 5 | Skill | Skill | run_skill_script | {'skill': 'photo-enhancement', 'script': 'enhance.py', 'args… | Skill — 這個子任務有技能腳本可以做，不需要自己寫程式，也沒有對應的函數 | ✔ | ✔ |
| 6 | Code | Code | write_and_run_code | {'purpose': '將圖片轉為小行星（tiny planet）效果並裁剪為正方形，輸出為 results/outp… | Code — 這個子任務需要自行撰寫程式碼，因為技能與函數都沒有支援小行星效果的轉換 | ✔ | ✘ |
| 7 | Code | Code | write_and_run_code | {'purpose': '將圖片轉為小行星（tiny planet）效果並裁剪為正方形，輸出為 results/outp… | Code — 這個子任務需要自行撰寫程式碼，因為技能與函數都沒有支援小行星效果的轉換 | ✔ | ✘ |
| 8 | Skill | Skill | read_skill_file | {'skill': 'panorama-stitching', 'file': 'references/projecti… | Skill — 這個子任務需要讀取參考文件 `references/projections.md`，以確認小行星效果的原理與公式，再自行撰寫程式碼 | ✔ | ✔ |
| 9 | Code | Code | write_and_run_code | {'purpose': '將圖片轉為小行星（tiny planet）效果並裁剪為正方形，輸出為 results/outp… | Code — 這個子任務需要自行撰寫程式碼，因為技能與函數都沒有支援小行星效果的轉換 | ✔ | ✔ |
| 10 | Answer | Answer | Final Answer |  | Answer — 任務已完成，結果已存為 results/outputs/tiny_planet.jpg，尺寸為 686x686，彩色正方形。 | ✔ | ✔ |

**H3_func**

| 步 | 宣告的 Decision | 實際類別 | 工具 | 參數 | Decision 理由 | 一致 | 成功 |
|---|---|---|---|---|---|---|---|
| 1 | Function | Function | get_weather | {'city': '台北'} | Function — 我需要先取得台北的氣溫（攝氏），再用 calculator 將其轉換為華氏，這比直接呼叫函數更可靠，因為氣溫可能有小數，且換算需精確。 | ✔ | ✔ |
| 2 | Function | Function | calculator | {'expression': '(17.7 * 9/5) + 32'} | Function — 我需要將攝氏轉換為華氏，這是一個數學運算，必須用 calculator 確保精確。 | ✔ | ✔ |
| 3 | Answer | Answer | Final Answer |  | Answer | ✔ | ✔ |

**H3_mix**

| 步 | 宣告的 Decision | 實際類別 | 工具 | 參數 | Decision 理由 | 一致 | 成功 |
|---|---|---|---|---|---|---|---|
| 1 | Function | Function | fetch_image | {'query': 'Chihkan Tower Tainan at dusk', 'source': 'wikimed… | Function — 我需要先用 fetch_image 取得照片，因為沒有直接的函數或技能能自動搜尋並下載特定主題的照片。 | ✔ | ✔ |
| 2 | Skill | Skill | load_skill | {'name': 'photo-enhancement'} | Skill — 我需要載入「photo-enhancement」技能的完整說明，以確認可用腳本與功能，並判斷是否能用 run_skill_script 執行改善。 | ✔ | ✔ |
| 3 | Skill | Skill | run_skill_script | {'skill': 'photo-enhancement', 'script': 'scripts/quality_re… | Skill — 我可以先執行 `quality_report.py` 來檢查畫質並取得建議，再執行 `enhance.py` 來改善。 | ✔ | ✔ |
| 4 | Skill | Skill | run_skill_script | {'skill': 'photo-enhancement', 'script': 'scripts/enhance.py… | Skill — 我可以執行 `enhance.py` 來改善畫質，並輸出到指定路徑。 | ✔ | ✔ |
| 5 | Answer | Answer | Final Answer |  | Answer — 我已完成照片改善，並說明改善的指標。 | ✔ | ✔ |

合計 18 步：Skill 9、Code 3、Answer 3、Function 3；宣告與實際一致 18/18（100%）。

