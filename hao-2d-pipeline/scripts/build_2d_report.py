"""Create a reproducible local report and sample overview from completed runs."""
from pathlib import Path
import csv
import json
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def overview():
    out=ROOT/'output/automatic_2d_samples'
    rows=read_csv(out/'predictions.csv')
    wanted=['01-1.pdf','02-1.pdf','201-1.jpg','202-1.jpg']
    selected=[next(r for r in rows if r['source']==name) for name in wanted]
    canvas=Image.new('RGB',(1920,90+len(selected)*345),'#111923')
    draw=ImageDraw.Draw(canvas)
    title=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
    draw.text((20,12),'2D CT sample inference - actual pretrained model outputs',font=title,fill='white')
    draw.text((20,48),'Candidate lesion masks show errors. These are review materials, not validated tumor annotations.',font=font,fill='#efc96f')
    for i,row in enumerate(selected):
        directory=out/row['result_folder']
        y=90+i*345
        draw.text((20,y),row['source'],font=font,fill='white')
        for j,(name,label) in enumerate([('original.png','Original'),('liver_mask.png','Predicted liver'),('lesion_mask.png','Candidate lesion'),('overlay.png','Overlay')]):
            with Image.open(directory/name) as image:
                tile=ImageOps.contain(image.convert('RGB'),(460,285))
            canvas.paste(tile,(j*480+(480-tile.width)//2,y+48+(285-tile.height)//2))
            draw.text((j*480+20,y+24),label,font=font,fill='#b9c6cf')
    canvas.save(out/'sample_overview.jpg',quality=95)


def main():
    overview()
    out=ROOT/'output/automatic_2d'
    run=json.loads((out/'run.json').read_text(encoding='utf-8'))
    if run['errors'] or run['processed_count']!=run['requested_count']:
        raise RuntimeError('Do not publish a report for an incomplete batch')
    rows=read_csv(out/'predictions.csv')
    audit=json.loads((ROOT/'output/image_audit/summary.json').read_text(encoding='utf-8'))
    sample=json.loads((ROOT/'output/automatic_2d_samples/run.json').read_text(encoding='utf-8'))
    baseline=json.loads((ROOT/'output/msd_2d_all/run.json').read_text(encoding='utf-8'))
    verify=json.loads((ROOT/'output/verification_2d.json').read_text(encoding='utf-8'))
    if not verify['passed'] or verify['checked_result_images']!=len(rows):
        raise RuntimeError('Complete result verification must pass before report generation')
    empty=sum(int(r['liver_pixels'])==0 for r in rows)
    outside=sum(int(r['lesion_outside_predicted_liver_pixels'])>0 for r in rows)
    review=[]
    for row in rows:
        flags=[]
        if int(row['liver_pixels'])==0:flags.append('empty_liver_prediction')
        if int(row['lesion_outside_predicted_liver_pixels'])>0:flags.append('candidate_outside_predicted_liver')
        if row['candidate_lesion_present']=='True':flags.append('lesion_candidate_positive')
        review.append(dict(source=row['source'],filename_group=row['filename_group'],
            flags=';'.join(flags) or 'no_lesion_candidate',
            liver_pixels=row['liver_pixels'],candidate_lesion_pixels=row['candidate_lesion_pixels'],
            lesion_outside_fraction=row['lesion_outside_fraction'],review_status='pending',
            reviewer='',corrected_liver_mask='',corrected_lesion_mask='',notes=''))
    review.sort(key=lambda r:('empty_liver_prediction' in r['flags'],
                             'candidate_outside_predicted_liver' in r['flags'],
                             int(r['candidate_lesion_pixels'])>0),reverse=True)
    with (out/'review_queue.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(review[0]));writer.writeheader();writer.writerows(review)
    text=f'''# 2D CT 自動分割實跑報告

產生時間：{run['created_at']}（Asia/Taipei）。

**已完成現有 2D PNG/JPG 的全自動本機推論與輸出；病灶候選品質仍未達可靠腫瘤分割標準。**
肝臟分割樣本結果較第一套基準改善。病灶模型有明顯誤分，結果必須保留為「候選」，不能視為醫師標註、癌症診斷或治療決策輸入。

## 已完成

| 項目 | 實際數量 |
|---|---:|
| 原始影像檔 | {audit['source_file_count']} |
| 單頁 PDF / JPG | {audit['formats']['.pdf']} / {audit['formats']['.jpg']} |
| 提取 PNG | {audit['exported_png_count']} |
| 檔名前綴編號組 | {audit['filename_group_count']} |
| 先行雙模型樣本推論 | {sample['processed_count']} 張 |
| 全批次雙模型推論 | {run['processed_count']} 張 |
| 執行錯誤 | {len(run['errors'])} |
| 全批次推論及輸出時間 | {run['elapsed_seconds']:.1f} 秒 |
| 通過檔案格式與對應驗證 | {verify['checked_result_images']} 張 |

編號組是依檔名整理，**未確認等同病人數**。同一組不同影像也不能假定是相鄰切片或同一顯影期。
本次沒有訓練、人工 point/box、偽造 3D 體積或對外上傳影像。

## 實際模型與前處理

1. **肝臟：MONAI 2D U-Net**。公開來源 [ShankarOmmi/Liver-Segmentation](https://huggingface.co/spaces/ShankarOmmi/Liver-Segmentation/blob/2541cdee699e7690d292d3f76cad87d0dee20a90/app.py)。
   灰階輸入、縮放 256 × 256、除以 255，sigmoid > 0.5。原模型對原始 CT 使用 HU 窗 [-30,140]；目前截圖已調窗，因此只保留顯示值，屬於未驗證的輸入域適配。
2. **病灶候選：Hybrid 2D segmentation checkpoint**。公開來源 [siddharth02022002/liver-detector-final](https://huggingface.co/spaces/siddharth02022002/liver-detector-final/blob/c8f0957a4873867eee0f551a65abf8cff563bd2d/app.py)。
   灰階輸入、縮放 128 × 128、除以 255，sigmoid > 0.5。來源未提供可核實的訓練隊列、切分與獨立驗證，因此不能宣稱是已驗證的 LiTS/HCC 模型。

權重版本與 SHA256 保存在 [run.json](run.json)。肝臟權重 strict load 全部匹配；病灶模型的 {verify['hybrid_learned_arrays_compared']} 個學習權重陣列逐一與原 H5 檔完全一致。
舊 Keras 格式的非參數運算使用明確的加法與 L2 normalization 相容層，沒有重新訓練或以隨機權重代替。
模型輸入各自縮放；二值 mask 用最近鄰插值還原到各張原圖尺寸。

## 模型輸出統計：不是疾病診斷

| 項目 | 數量 |
|---|---:|
| 至少出現 1 個病灶候選前景像素的影像 | {run['candidate_positive_image_count']} / {len(rows)} |
| 至少一張影像有病灶候選的編號組 | {run['candidate_positive_filename_group_count']} / {run['filename_group_count']} |
| 肝臟 mask 為空的影像 | {empty} |
| 病灶候選有像素位於預測肝臟外的影像 | {outside} |

「有候選」只是固定閾值下模型產生非空 mask；不能解讀成確認有病灶。
空 mask 同樣不能解讀成排除病灶。沒有 ground-truth，因此未計算本資料的 Dice、IoU、敏感度、特異度。
像素數不代表毫米、面積或體積；沒有輸出腫瘤直徑、5-mm 周邊圈或毫升。

## 樣本比較與已觀察到的限制

[四張樣本總覽](../automatic_2d_samples/sample_overview.jpg)包含 PDF 提取圖與 JPG，不只展示候選陽性的影像。
7 張雙模型樣本中有 {sample['candidate_positive_image_count']} 張產生病灶候選。
對 01-1、201-1 的視覺檢查可見紅色候選範圍過大或與可見局部變化不對應；這是需要修正的失敗結果，不是成功偵測證據。
部分 JPG 有原先存在的箭頭與裁切視野，輸入外觀不一致，可能影響泛化。
肝臟樣本邊界仍有漏分，沒有得到臨床簽核。

## 其他實際試驗

| 路線 | 實際處理狀態 |
|---|---|
| [MSD Liver 2D U-Net 公開專案](https://github.com/Maor-Oz/Medical-Segmentation-Decathlon-U-net-CNN-with-Generalized-Dice-Coefficient) | 全 {baseline['processed_count']} 張已實跑，{baseline['predicted_lesion_positive_image_count']} 張輸出非空腫瘤 mask；肝臟誤分明顯，未選為主流程。原始訓練程式直接將 HU 轉 uint8 並做整體 z-score，與顯示截圖差異大。 |
| [SAMA-UNet 2D demo](https://huggingface.co/spaces/MuhammadWaqasIshaq/LITS-SAMA-UNET-Inference) | 公開權重已 strict load 並跑作者範例與本機樣本；只有二分類肝臟輸出，不能提供獨立腫瘤類別。未選為主流程。 |
| [BiomedParse v1](https://github.com/microsoft/BiomedParse/tree/main) | 程式與相依套件已檢查，官方權重要求登入／同意，研究專案 Drive 連結亦無法讀取；未取得權重，未執行推論，不冒稱已完成。 |

主流程每張的原圖、兩個獨立 mask、彩色 mask、overlay、比較圖與分數圖，都在同名結果資料夾中。
來源對照與候選統計見 [predictions.csv](predictions.csv)；編號組見 [filename_groups.csv](filename_groups.csv)。
[review_queue.csv](review_queue.csv)依空肝臟及肝臟外候選等工程異常排查順序排列，**不是臨床風險排序**。

## 可回報群組的進度文字

> 我已把現有 919 份 2D CT 截圖整理成 PNG，先測試 7 張，再跑完全部影像。已輸出肝臟 mask、病灶候選 mask、overlay、原圖比較與統計，沒有人工框選，也沒有重新訓練。肝臟樣本初步有可用輪廓，但病灶模型仍有明顯誤判，現在的產物是待審查的模型候選，還不能當正式腫瘤標註。這輪可以展示實際 pipeline、模型比較與失敗分析。

重跑方式與安裝步驟見 [README_2D.md](../../README_2D.md)。
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    print(json.dumps({'processed':len(rows),'candidate_positive_images':run['candidate_positive_image_count'],
        'candidate_positive_filename_groups':run['candidate_positive_filename_group_count'],
        'empty_liver':empty,'candidate_outside_liver':outside,'report':str(out/'REPORT.md')},ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
