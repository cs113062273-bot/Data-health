"""Build the local, reproducible research report after the held-out evaluation."""
import csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from train_review_unet import ROOT,sha,dump

def main():
    out=ROOT/'output/physician_review_unet_v1'
    audit=json.loads((out/'dataset_audit.json').read_text(encoding='utf-8'))
    metrics=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
    history=list(csv.DictReader((out/'history.csv').open(encoding='utf-8-sig')))
    held=list(csv.DictReader((out/'heldout_metrics.csv').open(encoding='utf-8-sig')))
    manifest=json.loads((out/'dataset_manifest.json').read_text(encoding='utf-8'))
    lease=json.loads((out/'gpu_lease.json').read_text(encoding='utf-8'))
    test=[r for r in held if r['split']=='test'];positive=[r for r in test if int(r['reference_pixels_256'])>0]
    # Held-out patients are distinct, so patient bootstrap equals image bootstrap here.
    assert len({r['patient'] for r in test})==len(test)
    rng=np.random.default_rng(20261116);vals=np.array([float(r['dice']) for r in positive])
    samples=rng.choice(vals,(5000,len(vals)),replace=True).mean(1);ci=np.quantile(samples,[.025,.975])
    dump(out/'test_bootstrap.json',dict(metric='positive-patient macro Dice',n=len(vals),iterations=5000,seed=20261116,
        mean=float(vals.mean()),percentile_95_interval=list(map(float,ci)),
        caveat='Sampling uncertainty only; does not capture reference-boundary error or external-domain shift.'))
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    ep=[int(r['epoch']) for r in history]
    axs[0].plot(ep,[float(r['train_loss']) for r in history],color='#205ecf');axs[0].set(title='Training loss',xlabel='Epoch',ylabel='Weighted BCE + Dice')
    axs[1].plot(ep,[float(r['val_positive_macro_dice']) for r in history],color='#168578',label='Validation, threshold 0.5')
    axs[1].axvline(metrics['best_epoch'],color='#b36028',ls='--',label=f"Selected epoch {metrics['best_epoch']}")
    axs[1].set(title='Validation tumor-region agreement',xlabel='Epoch',ylabel='Positive-image macro Dice',ylim=(0,1));axs[1].legend(fontsize=8)
    for ax in axs:ax.grid(alpha=.2);ax.spines[['right','top']].set_visible(False)
    fig.savefig(out/'training_curve.png',dpi=170);plt.close(fig)
    # Show every test example in patient order, including failures and the negative.
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for start in range(0,len(test),9):
        subset=test[start:start+9];sheet=Image.new('RGB',(1260,len(subset)*200+65),'#101820');dr=ImageDraw.Draw(sheet)
        dr.text((12,8),'Held-out test patients | input / reference (yellow) / prediction (red)',fill='white',font=font)
        dr.text((12,31),'All examples in patient order; references are approximate. Dice uses the 256x256 padded grid.',fill='#cfcebf',font=font)
        for j,r in enumerate(subset):
            key=next(x['key'] for x in manifest if str(x['patient'])==r['patient'] and x['slice']==r['slice'])
            panel=Image.open(out/'test_predictions'/f'{key}_comparison.jpg').convert('RGB');panel.thumbnail((1000,190))
            y=j*200+65;sheet.paste(panel,(250,y));dr.text((10,y+40),f"{r['slice']} | Dice {float(r['dice']):.3f}",fill='white',font=font)
            dr.text((10,y+69),'coarse ellipse' if 'ellipse' in r['reference_type'] else ('accepted A' if 'accepted' in r['reference_type'] else 'negative slice'),fill='#d4bd79',font=font)
        sheet.save(out/f'test_overview_{start//9+1:02d}.jpg',quality=92)
    t=metrics['test'];v=metrics['val'];b=metrics['train_only_spatial_prior_test']
    text=f'''# 醫師審查資料：2D HCC 腫瘤區域 U-Net 訓練結果

已實際使用 RTX 4070 SUPER 完成 **50 epochs** 訓練，依驗證集選擇 **epoch {metrics['best_epoch']}**。模型檔為 [best_model.pt](best_model.pt)。原本 NLP GPU 程序已恢復，詳見 [GPU 暫停／恢復紀錄](gpu_lease.json)。

## 結果

| 指標 | 數值 |
|---|---:|
| 驗證集：有腫瘤參考區域的 26 位病人，平均 Dice | {v['positive_macro_dice']:.4f} |
| 獨立測試集：有腫瘤參考區域的 26 位病人，平均 Dice | {t['positive_macro_dice']:.4f} |
| 同上，平均 IoU | {t['positive_macro_iou']:.4f} |
| 測試集包含 1 張明確陰性，共 27 位的平均 Dice | {t['all_image_macro_dice']:.4f} |
| 測試集接受 A 輪廓（12 位），平均 Dice | {t['by_reference']['accepted_A_recovered_contour']['mean_dice']:.4f} |
| 測試集醫師粗圈選（14 位），平均 Dice | {t['by_reference']['physician_coarse_ellipse']['mean_dice']:.4f} |
| 只用訓練標籤建立固定位置先驗：測試陽性平均 Dice | {b['positive_macro_dice']:.4f} |
| 陽性測試 Dice 的病人 bootstrap 95% 區間 | {ci[0]:.4f}–{ci[1]:.4f} |

評估使用 256×256 補零後的模型座標。分數表示與粗略參考區域的一致程度，不能解讀為精確人工輪廓準確率。bootstrap 僅反映這批樣本的抽樣不確定性。測試中唯一明確陰性（171-3）仍有 **{t['negative_predicted_pixels'][0]} 個模型網格像素**被誤標；陰性案例太少，不能推估可靠的特異度。

驗證集最佳權重先以 threshold=0.5 選 epoch，再只在驗證集搜尋 0.15–0.75 的閾值；固定為 **{metrics['threshold']}** 後才評估測試集。固定位置先驗也只用訓練參考遮罩建立，並在驗證集選閾值。測試結果未用於重新選模型、閾值或再訓練。

## 依據與可訓練範圍

閱讀 `Group7_Image-based treatment HCC.pdf` 全文，並核對第 19–25 頁的方法：醫師審核後可訓練專用分割模型；第 23–24 頁提到 U-Net 與 50 epochs。P1–P4 復發、NTR、移植後復發及 PHLF 模型需要臨床、事件與追蹤標籤。這份審查 CSV 不提供這些終點，因此本次完成的是 **2D 腫瘤區域分割模型**。

目前沒有人工肝臟分割標籤，因此採單一腫瘤輸出，不製造 liver head 的訓練答案。這批截圖也不具 HU、體素間距或完整三維資料，因此沒有宣稱完成 3D radiomics、5 mm ring 或 SMI。

## 資料處理與病人切分

原始 CSV 共 175 位：77 位接受 A、93 位 neither、4 位 notumor，另 1 位未勾選但畫了區域。醫師畫了 97 個區域，分布於 93 位病人。依醫師備註排除 81（不適合學習）與 202（需要其他切片）。82 同時標了 82-1 和 82-5，兩張均保留且在同一 partition。

最終 **173 位、174 張影像**：77 張接受 A 的還原輪廓、93 張醫師粗圈選參考區域、4 張明確陰性。

| 分區 | 病人數 | 影像數 |
|---|---:|---:|
| Train | 119 | 120 |
| Validation | 27 | 27 |
| Test | 27 | 27 |

依標籤來源分層，固定 seed=20261116，整位病人切分。已檢查病人集合不重疊、清理後完全相同影像不跨集合；尚未建立近似重複影像或跨病人身分誤植的完整排查。

以原始 PDF 內嵌的裁切 CT 影像作為座標基準，沒有使用帶版面留白的方形 PDF 預覽。每張做飽和彩色註記遮罩與 inpainting、灰階 /255、置中補方形、縮放 256×256。沒有使用全資料集統計量正規化。低飽和度或灰階註記未保證完全清除。

## 標籤可信度與限制

- **醫師圈選：** CSV 的四值依範圍檢查與影像對齊推定為 normalized `x,y,width,height`，畫為橢圓參考區域。這是位置／粗範圍標記，並非手工沿腫瘤邊界逐像素描繪。訓練權重設 0.6。
- **接受 A：** 現有 review 原圖與紅輪廓 JPEG 可逐位對應患者和切片，已檢查長寬比、輪廓封閉性與舊 metadata 面積，還原填滿輪廓作參考。權重為 1.0。醫師訊息也指出 A 不夠精確。
- **版本缺口：** 本機 `review.zip` 和 `review/review/index.html` 是 v1；醫師使用的是 v5。沒有 v5 的 HTML／原始遮罩，所以目前無法完全證明舊 review 的輪廓就是 v5 Method A 的同一版本。CSV 圈選座標格式也只能由數值與視覺對齊推定。若要正式研究，應補齊 v5 來源並重新核對；本次保留完整來源與 hash，模型定位為可重現的初步基線。
- **陰性：** notumor 僅表示該切片沒有腫瘤，不代表整位病人沒有 HCC。4 張陰性不足以評估偽陽性控制。
- **範圍：** 影像是人工挑選的切片且多為已知 HCC；不能把結果外推為一般篩檢、完整 CT 自動找腫瘤或治療決策能力。未進行外部驗證。

## 模型與訓練

自建四層 encoder/decoder 2D U-Net，base channels=12、GroupNorm、灰階單通道、單一腫瘤輸出；從隨機初始化訓練。AdamW，起始 LR=0.001，cosine decay，batch=2、4 次梯度累積、AMP，50 epochs。損失為加權 BCE（positive weight=5）與 Dice；只有 train 做 ±12 度旋轉、縮放、平移及亮度／gamma 擾動。負例保留 BCE 項。

訓練與最終評估約 {metrics['elapsed_seconds']:.1f} 秒（不含資料整理）。NLP 工作透過程序暫停保留狀態，顯存配置仍保留；U-Net 使用剩餘顯存，完成後四個原程序均已 resume，沒有終止原工作。

## 檔案

- [完整數據](metrics.json)、[逐病人驗證／測試數據](heldout_metrics.csv)、[資料清單](dataset_manifest.csv)、[資料稽核](dataset_audit.json)
- [訓練曲線](training_curve.png)、[訓練歷史](history.csv)、[訓練設定](config.json)、[日誌](train.log)
- [完成後獨立檢查](verification.json)：重新載入模型於 CPU 重算測試分數，核對 919 張輸出尺寸、數值範圍與二值遮罩，確認來源 hash、病人切分與 GPU 程序恢復。
- 所有測試比較圖：[1–9](test_overview_01.jpg)、[10–18](test_overview_02.jpg)、[19–27](test_overview_03.jpg)；單張原尺寸遮罩及機率圖在 `test_predictions/`。
- 所有訓練參考標記總覽在 `audit/references_*.jpg`；黃色為參考區域。
- 919 張原始影像的批次預測在 `all_predictions/`，每張有遮罩、機率圖和紅色疊圖；[彙總 CSV](all_predictions/predictions.csv) 標示患者是否屬 train/val/test。未標註切片與訓練病人的批次預測不構成額外獨立準確率證據。

## 重跑與套用

在 `Project` 目錄使用 PowerShell：

```powershell
# 用同一份資料重新訓練到新目錄，避免覆蓋此實驗
.\\.venv-2d\\Scripts\\python.exe -X utf8 scripts/train_review_unet.py --output output/physician_review_unet_rerun --epochs 50

# 用已完成的模型處理裁切 CT 圖，預設 CPU；需要 GPU 可加 --device cuda
.\\.venv-2d\\Scripts\\python.exe -X utf8 scripts/predict_review_unet.py --input "去識別化影像" --output output/review_model_predictions
```

模型 SHA256：`{metrics['model_sha256']}`

原始 CSV SHA256：`{audit['review_csv_sha256']}`
'''
    (out/'TRAINING_REPORT.md').write_text(text,encoding='utf-8')
    print('REPORT COMPLETE',out/'TRAINING_REPORT.md')

if __name__=='__main__':main()
