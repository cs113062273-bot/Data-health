"""Render the full v2 experiment comparison and package portable inference artifacts."""
import csv,json,math,shutil,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
import improve_review_model as m
from train_review_unet import ROOT,sha,dump,csvwrite

def main():
    out=m.STUDY;compare=json.loads((out/'comparison.json').read_text(encoding='utf-8'));selection=json.loads((out/'selection_frozen.json').read_text(encoding='utf-8'))
    deployment=json.loads((out/'deployment_model.json').read_text(encoding='utf-8'))
    runs=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'runs').glob('*/complete.json'))]
    rows=list(csv.DictReader((out/'test_comparison.csv').open(encoding='utf-8-sig')))
    summary=[dict(run=r['run'],architecture=r['config']['architecture'],size=r['config']['size'],seed=r['config']['seed'],epochs=r['epochs_run'],selected_epoch=r['best_epoch'],validation_dice=r['validation']['positive_dice'],tta=r['validation']['tta'],threshold=r['validation']['threshold'],min_area=r['validation']['min_area'],seconds=r['elapsed_seconds']) for r in runs]
    csvwrite(out/'experiment_summary.csv',summary)
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    for r in runs:
        hist=list(csv.DictReader((out/'runs'/r['run']/'history.csv').open(encoding='utf-8-sig')))
        h=[x for x in hist if x['selection_score']]
        ax.plot([int(x['epoch']) for x in h],[float(x['selection_score']) for x in h],label=r['run'],lw=1.5)
    ax.set(xlabel='Epoch',ylabel='Validation Dice averaged at thresholds 0.3 / 0.5 / 0.7',title='Validation-only model comparison',ylim=(.3,.9));ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'experiment_curves.png',dpi=160);plt.close(fig)
    old=np.array([float(r['v1_dice']) for r in rows]);new=np.array([float(r['v2_dice']) for r in rows]);ids=[r['slice'] for r in rows]
    colors=['#c87b32' if 'ellipse' in r['reference_type'] else '#178a7b' for r in rows]
    fig,axs=plt.subplots(1,2,figsize=(13,5.4),layout='constrained');axs[0].plot([0,1],[0,1],color='#9aa3ad',ls='--');axs[0].scatter(old,new,c=colors,s=48,edgecolors='white')
    axs[0].set(xlabel='v1 Dice',ylabel='v2 Dice',title='Same 27 retrospective test patients',xlim=(-.03,1.03),ylim=(-.03,1.03));axs[0].set_aspect('equal')
    order=np.argsort(new-old);axs[1].barh(np.array(ids)[order],(new-old)[order],color=np.array(colors)[order]);axs[1].axvline(0,color='#888');axs[1].set(xlabel='Dice change (v2 minus v1)',title='Every test case, including regressions');axs[1].tick_params(axis='y',labelsize=7)
    for ax in axs:ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'test_change.png',dpi=170);plt.close(fig)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    for start in range(0,len(rows),6):
        subset=rows[start:start+6];sheet=Image.new('RGB',(1440,len(subset)*390+50),'#111923');dr=ImageDraw.Draw(sheet)
        dr.text((12,10),'Retrospective test comparison | all patients in order | yellow: reference, red: v1, green: v2',fill='white',font=font)
        for i,r in enumerate(subset):sheet.paste(Image.open(out/r['comparison']).convert('RGB'),(0,50+i*390))
        sheet.save(out/f'test_overview_{start//6+1:02d}.jpg',quality=92)
    bundle=out/'model_bundle';(bundle/'models').mkdir(parents=True,exist_ok=True);(bundle/'scripts').mkdir(exist_ok=True)
    recipe=json.loads(json.dumps(deployment))
    for member in recipe['members']:
        src=Path(member['checkpoint']);name=member['run']+'.pt';shutil.copy2(src,bundle/'models'/name);member['checkpoint']='models/'+name
    dump(bundle/'deployment_model.json',recipe)
    for name in ['predict_improved_review.py','predict_review_unet.py','improve_review_model.py','train_review_unet.py','finalize_review_improvement.py']:
        shutil.copy2(ROOT/'scripts'/name,bundle/'scripts'/name)
    (bundle/'requirements.txt').write_text('torch==2.6.0\ntorchvision==0.21.0\nnumpy==2.2.6\nscipy==1.16.1\nPillow==12.3.0\nopencv-python-headless==4.13.0.92\npymupdf==1.28.2\n',encoding='utf-8')
    (bundle/'README.md').write_text('''# HCC coarse tumor-region model\n\nUnzip the whole folder. Use the existing Project `.venv-2d` Python, or install the requirements in a compatible Python environment. No original review data or ImageNet initialization download is required for inference.\n\n```powershell\npython -X utf8 scripts/predict_improved_review.py --recipe deployment_model.json --input "C:/path/to/cropped_CT_images" --output "C:/path/to/results"\n```\n\nAdd `--device cuda` for a compatible NVIDIA GPU. Default: CPU. Inputs: cropped PNG/JPG CT screenshots, or one-image PDF exports. This model predicts approximate 2D tumor regions and has no clinical-outcome or treatment-decision capability. Read the full experiment report before interpreting results.\n''',encoding='utf-8')
    with zipfile.ZipFile(out/'model_bundle.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in bundle.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(out))
    b=compare['v1_test'];v=compare['refit_146_patient_deployment_test'];s=compare['selected_119_patient_ensemble_test'];change=compare['paired_change'];interval=change['bootstrap_95_interval']
    table='\n'.join(f"| {r['run']} | {r['size']} | {r['epochs']} / {r['selected_epoch']} | {r['validation_dice']:.4f} | {r['tta']} |" for r in sorted(summary,key=lambda x:x['validation_dice'],reverse=True))
    members='\n'.join(f"- `{r['run']}`，權重 {r['weight']:.2f}，TTA={r['tta']}，refit={r['refit']}。" for r in deployment['members'])
    strata='\n'.join(f"| {'接受 A 的還原輪廓' if 'accepted' in k else ('醫師粗圈選' if 'ellipse' in k else '明確陰性')} | {r['n']} | {r['v1_dice']:.4f} | {r['v2_dice']:.4f} |" for k,r in compare['by_reference'].items())
    sizes='\n'.join(f"| {'參考區域低於影像 1%' if 'under' in k else '參考區域至少影像 1%'} | {r['n']} | {r['v1_dice']:.4f} | {r['v2_dice']:.4f} |" for k,r in compare['by_lesion_size'].items())
    result_word='提升' if v['positive_dice']>b['positive_dice'] else '未提升'
    text=f'''# HCC 腫瘤區域模型：第二輪改善實驗

本次實際完成 **{len(runs)} 組有效訓練比較**、驗證集選擇與集成，並將選定方案用原 train+val 的 **146 位病人**重新訓練。所有方案、TTA、集成權重、閾值、連通區域門檻及重訓 epoch 均在再次讀取測試參考遮罩前固定。

**主要結果：同一批 26 位陽性測試病人，平均 Dice 由 {b['positive_dice']:.4f} 到 {v['positive_dice']:.4f}，{result_word} {v['positive_dice']-b['positive_dice']:+.4f}。** 這是粗略參考區域的重疊分數，不是診斷正確率。該測試集在 v1 階段已看過，這次是回溯性內部比較，並非全新外部驗證。

## 同一測試集的公平比較

| 指標 | v1 | v2 最終重訓模型 |
|---|---:|---:|
| 陽性病人平均 Dice（26 位） | {b['positive_dice']:.4f} | {v['positive_dice']:.4f} |
| 全部 27 位平均 Dice，包含 1 張陰性 | {b['all_dice']:.4f} | {v['all_dice']:.4f} |
| 陽性病人平均 IoU | {b['positive_iou']:.4f} | {v['positive_iou']:.4f} |
| 唯一陰性測試切片的誤標像素（256 網格） | {sum(b['negative_pixels'])} | {sum(v['negative_pixels'])} |

所有比較都用與 v1 相同的原影像補方形 256×256 網格、相同測試病人、相同參考標籤。沒有換一批容易的測試資料，也沒有省略失敗病例。

26 位陽性病人中：{change['improved_patients']} 位改善、{change['worse_patients']} 位下降、{change['unchanged_patients']} 位變化不超過 0.001。配對病人 bootstrap（5,000 次）的平均 Dice 差異 95% 區間為 **[{interval[0]:+.4f}, {interval[1]:+.4f}]**。此區間只反映這批病人的抽樣差異，不涵蓋粗標籤錯誤、調參歷史或醫院間資料差異。

| 標籤來源 | 人數 | v1 Dice | v2 Dice |
|---|---:|---:|---:|
{strata}

| 二維參考區域大小 | 人數 | v1 Dice | v2 Dice |
|---|---:|---:|---:|
{sizes}

## 實際做了什麼

1. 保留 v1 原始資料、病人切分與輸出，重新稽核裁切幾何。train/val 的參考區域全部完整保留。所有推論裁切都只看影像，沒有利用答案框、圈選或遮罩定位。
2. 比較較大且訓練較久的 U-Net、ImageNet ResNet-18／EfficientNet-B0 編碼器、灰階／CLAHE 對比通道、Dice／Tversky 損失。ImageNet 權重來自 [Torchvision 官方 ResNet-18](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.resnet18.html) 與 [EfficientNet-B0](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.efficientnet_b0.html)，不是醫學腫瘤預訓練權重；遷移訓練依據可參考 [PyTorch 官方說明](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)。
3. 對驗證表現最佳架構做獨立 seed 重訓，另測 384 解析度與更嚴格的殘留彩色箭頭去除。訓練有旋轉、尺度、平移、水平翻轉與亮度／gamma／雜訊擾動。
4. 每個候選先在驗證集比較無 TTA、水平鏡像與多尺度鏡像。再以驗證機率圖比較單模型與固定候選集成，選閾值及去除微小連通區域的門檻。
5. 凍結方案後，用原 train+val 共 146 位／147 張影像重新訓練選定成員；訓練 epoch 固定為各成員先前選到的 epoch，保持原 cosine schedule 的前段，沒有依測試結果選 epoch 或重新調閾值。原 27 位測試病人的所有切片均未用作訓練。

首次 ResNet FP16 實驗在 epoch 41 出現非有限損失，已封存為失敗；其結果沒有加入有效候選或集成。後續改 BF16 forward 與 FP32 loss，並檢查非有限值。所有有效實驗及這個失敗紀錄均保留。

## 驗證實驗表

以下都是**選方案的內部驗證分數**，不可當成最後重訓模型的獨立準確率。

| 實驗 | 解析度 | 已跑 / 選定 epoch | 驗證陽性 Dice | TTA |
|---|---:|---:|---:|---|
{table}

集成選擇後的驗證陽性 Dice：**{selection['validation']['positive_dice']:.4f}**。選定 119 位訓練模型在舊測試集的 Dice 為 **{s['positive_dice']:.4f}**；依事前計畫加入原驗證標籤、重訓 146 位後，最終交付模型為 **{v['positive_dice']:.4f}**。兩者都列出，沒有看哪個測試分數高就改選哪個。

最終成員：

{members}

固定機率閾值：`{deployment['threshold']}`。固定最小連通區面積：`{deployment['min_area']}` 個 256 網格像素。網格分數不是毫米或腫瘤體積。

## 仍然存在的限制

- 醫師手畫橢圓是粗範圍，不是逐像素腫瘤邊界；接受的 A 輪廓也有原醫師指出的精度限制。提高 Dice 不等同證明真實腫瘤邊界更準確。
- 舊 review 說明指出候選通常每位只標一個病灶，不能保證其他位置皆為陰性；若另有未標出的真病灶，目前訓練／評估可能把它當成背景或誤標。完整病灶標註仍需要醫師核對。
- 本機和可搜尋的 Google Drive 都沒有找到 `review_v5`；舊 review 是 v1，因此 A 輪廓是否完全等同 v5 Method A，以及 CSV 四座標的正式定義，仍缺原始版本佐證。沒有私自把模型猜測改寫成醫師答案。
- 原始截圖本身含臨床箭頭／文字；雖有去色與 inpainting，仍不能保證完全消除殘留位置線索。需要沒有這類註記的新影像檢查泛化能力。
- CSV 只有 4 張明確陰性、測試僅 1 張陰性，無法可靠評估特異度或一般篩檢表現。仍應檢查漏標、誤標及小病灶。
- v1 的測試病例先前已檢視，新增方案受既有觀察啟發；雖然這次的參數與重訓方案不依重測結果選擇，仍須稱為回溯性內部比較。需要新的醫師標註／新病人做下一輪獨立驗證。
- 僅適用此類 2D CT 截圖的初步區域預測；沒有肝臟人工標籤、HU、三維間距、臨床終點或追蹤資料，沒有完成肝臟分割訓練、3D radiomics、P1–P4 或治療選擇模型。

## 交付檔案

- [可攜模型與推論程式 ZIP](model_bundle.zip)，解壓後不需要原始醫師標籤或再下載 ImageNet 權重即可推論。
- [最終模型組合與權重位置](deployment_model.json)、[選擇凍結紀錄](selection_frozen.json)、[重訓事前計畫](refit_protocol_frozen.json)
- [完整比較數據](comparison.json)、[每位測試病人的差異](test_comparison.csv)、[所有實驗彙整](experiment_summary.csv)
- [驗證訓練曲線](experiment_curves.png)、[全部測試病例的分數變化圖](test_change.png)
- 所有 27 位測試比較圖：`test_overview_01.jpg` 到 `test_overview_05.jpg`；單張圖在 `test_predictions/`。
- [919 張影像批次預測 CSV](all_predictions/predictions.csv)，每張的原尺寸遮罩、機率圖與綠色疊圖在 `all_predictions/`。訓練資料的預測沒有被當成額外測試證據。
- [完成後驗證紀錄](verification.json)；GPU 暫停／恢復紀錄在各 `lease_*/gpu_lease.json`。

## 使用新模型

在 Project 目錄，使用既有環境：

```powershell
.\\.venv-2d\\Scripts\\python.exe -X utf8 scripts/predict_improved_review.py --input "去識別化影像" --output output/new_review_predictions
```

預設 CPU；可加 `--device cuda`。輸入支援 PNG/JPG 或每份含單張裁切 CT 的 PDF。可攜 ZIP 的 README 有獨立環境的執行方式。
'''
    (out/'IMPROVEMENT_REPORT.md').write_text(text,encoding='utf-8');print('REPORT AND BUNDLE COMPLETE',out)

if __name__=='__main__':main()
