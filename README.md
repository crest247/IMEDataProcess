# IMEDataProcess

[FlickBopomofo（Flick注音輸入法）](https://github.com/crest247/FlickBopomofo) 的候選字模型資料與訓練程式。

產生 FlickBopomofo 的候選字語言模型：先訓練 Transformer 老師模型，蒸餾給 2 層 GRU 學生模型，量化後匯出。
App 端只用 GRU 做推論，不包含老師模型，也不需要網路。

## 目錄結構

| 路徑 | 內容 |
|---|---|
| `source/` | 原始資料：CNS11643、Unihan、小麥注音、twllm-data 句子、g2pW 模型等 |
| `preprocessed/` | 訓練資料：字表 `all_chars.csv`、音節表 `chars.csv`、詞表 `units.csv`、帶注音的句子 `lines.jsonl.xz`。跑完 `data_preprocess/` 後由腳本建立的軟連結 |
| `data_preprocess/` | 資料處理流程：`corpus/` 產生語料 `lines.jsonl.xz`，`chars/` 產生 `chars.csv`、`units.csv`、`all_chars.csv` |
| `training/` | 資料前處理、老師／學生模型、訓練、量化、匯出 |
| `verification/` | 評估用的注音解碼器、N-gram 基線、評測資料產生與評分腳本 |
| `app_assets/` | 匯出結果，複製到 FlickBopomofo 的 `app/src/main/res/raw/` 使用 |
| `bopomofo_candidate_tester/` | 用瀏覽器（純 JavaScript）驗證 `app_assets/` 的候選字網頁，由 GitHub Pages 部署 |
| `training_output/` | 訓練過程的中間產物（checkpoint、評測結果等），不納入版本控制 |

## 輸出檔案

`app_assets/` 裡的四個檔案對應 FlickBopomofo `res/raw/` 下的同名檔案：

| 檔案 | 內容 |
|---|---|
| `bopomofo_chars.csv` | 音節表（由 `preprocessed/chars.csv` 複製） |
| `bopomofo_all_chars.csv` | 字表，單字與其讀音（由 `preprocessed/all_chars.csv` 複製） |
| `bopomofo_units.bin` | 詞表：文字、讀音、對應模型詞表的索引、unigram 機率與依讀音建立的字典樹 |
| `bopomofo_model.bin` | int8 量化的 GRU 模型權重 |

## 完整流程

```mermaid
flowchart TD
    A[twllm-data 語料] --> B[lines.jsonl.xz]
    R[removed.tsv<br/>濾除簡體句] --> B
    B --> C[units.csv / chars.csv]
    D[CNS11643 / Unihan / 小麥注音] --> E[all_chars.csv]
    C --> E
    B --> F[prep_data]
    C --> F
    F --> G["tf_teacher<br/>Transformer 老師"]
    F --> H["gru_aug<br/>GRU 資料增強"]
    H --> I["gru_kd<br/>GRU 向老師蒸餾"]
    G -. 蒸餾 .-> I
    I --> J["quantize (int8)"]
    J --> K[export_assets]
    E -. 原樣複製 .-> K
    K --> L[app_assets/]
```

## 訓練

訓練前要先跑完 `data_preprocess/`：`corpus` 的步驟 1 到 6，再跑 `chars` 的步驟 1 到 5（`chars` 的步驟 4 要用 `corpus` 步驟 5 的輸出）。最後的結果會以軟連結出現在 `preprocessed/`。

parquet、`G2PWModel/`、`cns11643/` 三個大檔下載後放進 `source/`，來源見下方「資料來源」。

需求：Python 3.10 以上、`numpy`、`torch`；訓練老師模型建議使用 GPU。

```bash
pip install -r requirements.txt
```

以下指令都在專案根目錄執行：

```bash
# 1. 前處理
python -m training.prep_data

# 2. 老師模型
python -m training.train_lm teacher --name tf_teacher --set epochs=8

# 3. 學生模型
python -m training.train_lm student --name gru_aug

# 4. 蒸餾
python -m training.train_lm student --name gru_kd --init gru_aug --teacher tf_teacher --set epochs=4 lr=1e-3

# 5. 量化
python -m training.quantize gru_kd

# 6. 匯出
python -m training.export_assets gru_kd
```

## 評估

```bash
# 產生評測資料
python -m verification.make_eval test 3000

# 評估量化後的模型
python -m verification.run_eval gru_kd_int8 --cpu

# 與 Kneser-Ney bigram 基線比較
python -m verification.run_bigram
```

## 候選字測試網頁

[bopomofo_candidate_tester](https://crest247.github.io/IMEDataProcess/bopomofo_candidate_tester/bopomofo_candidate_tester.html)

## 資料來源

- **字表與注音**：
  - [全字庫 CNS11643](https://data.gov.tw/dataset/5961)（政府資料開放授權條款第 1 版）：漢字範圍與主要注音。
  - [Unicode Unihan Database](https://github.com/unicode-org/unihan-database)（Unicode License V3）：用來排除簡體字。
  - [小麥注音](https://github.com/openvanilla/McBopomofo)（MIT）的 `BPMFBase.txt`、`BPMFMappings.txt`：補充 CNS 沒有的讀音。
- **句子**：取自 Hugging Face 資料集 [yentinglin/twllm-data](https://huggingface.co/datasets/yentinglin/twllm-data)（Apache 2.0）。
  - 使用 [g2pW](https://huggingface.co/YC-Chen/g2pW)（Apache 2.0）產生注音。
  - 使用 [jieba](https://github.com/fxsjy/jieba)（MIT）進行斷詞。
  - 濾除簡體中文的句子：依 `source/removed.tsv` 刪除。

## 授權條款

本專案採用 [MIT License](LICENSE) 釋出，與 FlickBopomofo 相同。訓練資料各自適用上方「資料來源」所列的授權。
