# 2D CT 自動分割：執行與成果位置

已實作本機 PNG/JPG 推論流程，不需要人工 point/box，也沒有重新訓練。
原始 PDF/JPG 均保留；PDF 中的單張影像已提取成 PNG。

**流程可執行，但病灶預測尚不可靠。** 肝臟樣本結果比第一套基準改善；病灶候選仍有明顯誤分。
成果適合展示實際實驗與失敗分析，不能宣稱已完成準確的腫瘤偵測。

## 先看這些檔案

- [實跑結果報告](output/automatic_2d/REPORT.md)
- [樣本總覽](output/automatic_2d_samples/sample_overview.jpg)
- [全影像統計](output/automatic_2d/predictions.csv)
- [檔名編號組統計](output/automatic_2d/filename_groups.csv)
- [完整性與格式驗證](output/verification_2d.json)
- [原始檔盤點](output/image_audit/files.csv)

## 使用的兩個模型

| 輸出 | 實際使用的公開權重 | 模型輸入 |
|---|---|---|
| 肝臟 mask | [ShankarOmmi / Liver-Segmentation](https://huggingface.co/spaces/ShankarOmmi/Liver-Segmentation/blob/2541cdee699e7690d292d3f76cad87d0dee20a90/app.py)，MONAI 2D U-Net | 256 × 256 灰階，縮放至 0–1 |
| 病灶候選 mask | [siddharth02022002 / liver-detector-final](https://huggingface.co/spaces/siddharth02022002/liver-detector-final/blob/c8f0957a4873867eee0f551a65abf8cff563bd2d/app.py)，Hybrid 2D segmentation checkpoint | 128 × 128 灰階，縮放至 0–1 |

兩個模型都輸出密集像素分割，不是分類 Grad-CAM。每份權重均固定版本並保存 SHA256。
原作者資料未完整公開訓練病例、切分及外部驗證，不能以這些公開檔案推定在本資料的準確率。
肝臟模型原處理使用 HU 窗 [-30, 140]；目前截圖已調窗，保留現有顯示值後 /255，屬於未驗證的輸入域適配。

## 這台電腦直接重跑

在專案根目錄的 PowerShell 執行：

```powershell
# 同一批 7 張樣本
.\.venv-2d\Scripts\python.exe scripts/automatic_2d.py --samples 01-1 01-1a 02-1 05-1 99-1 201-1 202-1 --output output/automatic_2d_samples

# 全部已提取的 PNG
.\.venv-2d\Scripts\python.exe scripts/automatic_2d.py --output output/automatic_2d

# 另一個只有 PNG/JPG 的資料夾；檔名主幹需要唯一
.\.venv-2d\Scripts\python.exe scripts/automatic_2d.py --input "C:\path\to\images" --output "C:\path\to\results"

# CPU 也可執行
.\.venv-2d\Scripts\python.exe scripts/automatic_2d.py --device cpu --samples 01-1 --output output/cpu_sample
```

也可使用 `run_2d_samples.ps1`、`run_2d_all.ps1`。重跑相同輸出資料夾會更新同名產物。
新影像一律用這兩個模型固定前處理與 0.5 閾值，不以病例逐張調整參數。

## 每張影像的產物

| 檔案 | 內容 |
|---|---|
| `original.png` | 原始顯示影像的 RGB 像素 |
| `liver_mask.png` | 獨立的肝臟二值 mask；背景 0、前景 255 |
| `lesion_mask.png` | 獨立的病灶候選二值 mask；背景 0、前景 255 |
| `labels.png` | 0 背景、1 肝臟、2 病灶候選；重疊處以 2 顯示 |
| `mask_color.png` | 綠色肝臟、紅色病灶候選 |
| `overlay.png` | 原圖疊圖；保持原圖尺寸 |
| `comparison.jpg` | 原圖、mask、overlay 三欄比較 |
| `scores.npz` | 原尺寸兩個模型的分數圖；float16，未校準 |

二值 mask 在模型自己的尺寸上使用 >0.5，再以最近鄰插值還原原尺寸。
兩個 mask 保留原始獨立輸出，不把病灶強制裁進肝臟；肝臟外的候選像素另行計數以便檢查。
影像只有顯示像素，因此統計單位僅為像素；沒有計算毫米、毫升、5-mm ring 或 3D 體積。

## 新環境安裝

本次測試環境是 Windows、Python 3.13、PyTorch 2.6.0+cu124、RTX 4070 SUPER。
目前 `.venv-2d` 已可執行，不需要再次安裝。

```powershell
python -m venv .venv-2d
.\.venv-2d\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv-2d\Scripts\python.exe -m pip install -r requirements-2d.txt
.\.venv-2d\Scripts\python.exe scripts/download_2d_models.py
.\.venv-2d\Scripts\python.exe scripts/audit_images.py --input ".\去識別化影像" --output output/image_audit
```

權重下載腳本不需要帳號。實際推論只讀本機資料，不連外傳送影像。
舊 Keras checkpoint 的相容層在 `scripts/hybrid_keras.py`：保留所有學習權重，將已固定檔案中的 TF 加法與 L2 normalization 明確重建，不執行序列化的 Python Lambda bytecode。

## 驗證

```powershell
.\.venv-2d\Scripts\python.exe scripts/verify_2d_results.py
```

檢查涵蓋：模型權重內容、原圖像素、二值編碼、原尺寸對應、CSV 像素計數與原始檔 SHA256。
這些工程檢查通過不代表分割準確；本資料沒有 ground-truth mask，所以沒有宣稱 Dice、IoU、敏感度或癌症診斷率。
