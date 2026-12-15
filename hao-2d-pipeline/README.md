# HCC 2D 腫瘤分割（hao 分支）

從 2D 增強 CT 截圖自動畫出肝腫瘤範圍。**目前最佳版本是 v3**：整合明英的 Mask 套件（`hcc_masks_2026-11-20`）和 Hao 的資料處理、固定分組與評估方式，重新訓練。

## 成果

在 170 張醫師審核切片（169 位病人）上，**每位病人都由沒看過他的模型預測**（patient-level 5-fold，out-of-fold）：

| 模型 | Dice | 95% CI（病人層級） | HD95 中位數 | 病灶偵測率 |
|---|---|---|---|---|
| 明英套件 U-Net（非 OOF，偏樂觀） | 0.749 | 0.699–0.799 | 23.0 px | 0.847 |
| U-Net ResNet34 | 0.774 | 0.734–0.821 | 23.8 px | 0.852 |
| U-Net MiT-B2 | 0.807 | 0.768–0.847 | 20.4 px | 0.885 |
| SegFormer MiT-B2 | 0.818 | 0.784–0.852 | 19.6 px | 0.896 |
| **最終：SegFormer ×2 + U-Net MiT-B2 集成** | **0.826** | **0.790–0.861** | **16.7 px** | 0.896 |

- 最終模型比明英套件 U-Net 高 **+0.077**（配對 bootstrap 95% CI 0.044–0.112，不含 0）；比 U-Net ResNet34 高 +0.049（0.022–0.080）。
- 最大的進步來自換成 Transformer 編碼器（MiT-B2）。集成對 Dice 只多 +0.008（不顯著），但邊界距離和多餘區塊明顯改善。
- 分組分數：Method A 勾選 77 張 **0.881**；醫師圈＋SAM 93 張 **0.780**（套件 0.661）；傳播到其他期別 398 張 **0.665**（套件 0.555）。
- 逐張比較（Dice 差 ±0.05）：審核切片 43 張較好／115 張相近／12 張較差；不是每一張都贏，差距主要在小腫瘤、粗略圈選和其他期別。
- 2D 特徵：23 個特徵中 16 個在「參考 vs 預測」間 ICC ≥ 0.75；形狀細節（圓度、離心率、峰度）不穩定。
- 完整比較表、配對檢定、試過但沒採用的做法（ConvNeXt、TTA、後處理）：[`output/v3_unified/REPORT.md`](output/v3_unified/REPORT.md)

**限制（引用前請先看）**
1. 參考 Mask 的邊界**還沒經過醫師確認**。Dice 是「和 Method A／SAM 輪廓的重疊」，不是診斷準確率。
2. 模型在 18 張無腫瘤影像中有 17 張誤畫一塊，只適合「已知有 HCC、找腫瘤位置」，不能判斷有沒有腫瘤。
3. 只有螢幕截圖：沒有 HU、像素間距、期別，面積只有相對意義。
4. 選模型和評估用同一份交叉驗證，絕對分數略偏樂觀；對套件的配對差距不受影響。
5. 套件的 liver_B 肝臟 Mask 有 45/170 顆腫瘤落在肝外，不可靠，所以沒有做肝臟模型。

## 怎麼用

| 要什麼 | 去哪裡 |
|---|---|
| 919 張的腫瘤 Mask（原圖尺寸，255 = 腫瘤） | `output/v3_unified/predictions/masks/<影像>.png`；每張面積、區塊數見 `predictions.csv` |
| 各模型每張分數、總表 | `output/v3_unified/eval/<模型>/per_image.csv`、`summary.json` |
| 2D 特徵與 ICC | `output/v3_unified/features/` |
| 給醫師複核的 38 張 | `output/v3_unified/review_v3/review_list.csv` + `img/`（左黃＝參考，右紅＝模型；`doctor_decision` 欄待填） |
| 資料集定義（病人、fold、標註來源、裁切框） | `output/v3_unified/dataset.csv` |
| 每個模型的設定與訓練曲線 | `output/v3_unified/runs/<模型>/` |

重跑流程（程式在 `scripts/v3_*.py`，指令見 REPORT.md 最後一節）：`prepare → train → evaluate → predict → features → review_list`。
環境：Python 3.11、PyTorch 2.7（CUDA）、segmentation-models-pytorch 0.5、albumentations 2.0。RTX 3060 Laptop 一個 fold 約 10–17 分鐘。

**沒放進 git 的東西**：模型權重 `models/v3/`（15 個，各約 100 MB）、OOF 機率 `.npz`、機率圖、`reference_full/`、明英的 Mask 套件（病人資料）。需要的話私下傳；套件放在 repo 旁的 `hcc_masks_2026-11-20/` 即可重現。

## 方法摘要

- **資料**：標註 568 張（169 人）＋無腫瘤 18 張（4 人）；321 張沒有標註、12 張排除，只做預測。標註 = 套件 `used_as_training_label` 的 Mask 聯集；有 QC 問題的傳播 Mask 周圍設成「忽略區」，訓練與評估都不算。
- **前處理**：灰階 → 用 inpainting 抹掉 107 張的彩色箭頭 → 裁切身體 → 等比例補邊到 512×512。
- **訓練**：ImageNet 預訓練編碼器，35 epochs，AdamW + OneCycle，BCE + Dice，混合精度；不做左右翻轉；固定用最後一個 epoch。
- **集成**：機率平均、門檻 0.5、不做後處理。
- **評估**：原圖解析度的 Dice／IoU／HD95／病灶偵測；固定分組 `output/crossval_v2/folds_frozen.json`，同一病人的所有期別在同一 fold。

## 先前版本（v1／v2，Hao 到 2026-11-16）

| 項目 | 結果 |
|---|---|
| 影像與審核 | 919 張、175 位病人；醫師審核 175 筆（`hcc_review_answers.csv`） |
| v2 腫瘤模型 | 173 位 5-fold Dice 0.695（CI 0.65–0.74）；用舊參考 Mask，與 v3 不能直接比 |
| 臨床預測 P1–P4 | 沒有臨床資料與追蹤結局，無法執行；範本在 `output/proposal_aligned_v1/` |

| 路徑 | 內容 |
|---|---|
| `output/physician_review_improvement_v2/` | v2 改善實驗與報告、對 919 張的預測 |
| `output/physician_review_unet_v1/` | v1 U-Net、174 張舊參考 Mask |
| `output/crossval_v2/` | 5-fold 結果與固定分組 |
| `output/proposal_aligned_v1/` | 對照提案的總結（`RESULTS.md`）、給醫師的信、臨床資料範本 |
| `output/image_audit/` | 919 張轉成 PNG 與檔名／病人對照 |
| `output/automatic_2d/`、`output/msd_2d_all/` | 公開模型的自動分割（品質不足，僅供參考） |
| `review/` | 給醫師的審閱頁面 |
| `docs/` | 提案簡報與報告 PDF |

## 下一步

1. 請醫師看 `review_v3/` 的 38 張，並確認一批腫瘤邊界，重新評估才有「醫師確認 Dice」。
2. 請醫師提供肝臟標註（或確認肝臟範圍），並補無腫瘤切片降低偽陽性。
3. 取得 DICOM 與臨床資料，才能做 3D 特徵與 P1–P4 預測。
