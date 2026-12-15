"""Package completed masks and review images without environments or checkpoints."""
from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'output/automatic_2d'
SAMPLES=ROOT/'output/automatic_2d_samples'
DEST=ROOT/'output/share'
STAMP='2026-11-03'
ALL_IMAGES=['original.png','liver_mask.png','lesion_mask.png','labels.png',
            'mask_color.png','overlay.png','comparison.jpg']
MASKS=['liver_mask.png','lesion_mask.png','labels.png']


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def guide(kind):
    detail=('此為小包：包含全部 919 張影像的兩種獨立 mask 與 labels，'
            '以及 7 張樣本的原圖、疊圖與比較圖。全部原圖與全批次疊圖請看完整包。'
            if kind=='samples_and_masks' else
            '此為完整包：包含全部 919 張影像的原圖、兩種獨立 mask、labels、彩色 mask、疊圖與比較圖。')
    return f'''# 2D CT 分割結果交接（2026-11-03）

{detail}

## 先看

1. `output/automatic_2d_samples/sample_overview.jpg`：四張樣本總覽。
2. `output/automatic_2d/REPORT.md`：模型、試驗與結果限制。
3. `output/automatic_2d/predictions.csv`：每張原始檔名、結果資料夾、原尺寸與像素統計。
4. `output/automatic_2d/review_queue.csv`：可填寫審查者、修正遮罩路徑與備註。

## 和 SAM 結果合併時

- 使用 `predictions.csv` 的 `source` 欄（例如 `01-1.pdf`、`201-1.jpg`）對齊原始影像，
  `result_folder` 欄則對應 `output/automatic_2d/` 下的資料夾。
- `liver_mask.png` 與 `lesion_mask.png` 都是原圖尺寸的單通道 PNG，0 為背景、255 為前景。
- `labels.png`：0 背景、1 預測肝臟、2 病灶候選；重疊處顯示 2。
  需要保留兩模型的獨立輸出時，請使用前兩個二值 mask。
- 疊圖綠色是預測肝臟，紅色是病灶候選。
- 如果 SAM 使用不同裁切、旋轉或縮放，先對齊相同原圖與像素格線再比較。
  不要只依資料夾排列順序配對。
- 檔名前綴共 175 組，尚未確認等同 175 位病人，也未確認不同影像的顯影期。

## 結果狀態

已跑完 919 張，沒有重新訓練或人工 point/box，檔案完整性及格式檢查通過。
肝臟使用 MONAI 2D U-Net，病灶候選使用另一份公開 Hybrid 2D checkpoint；
模型版本、下載來源與 SHA256 在 `run.json`，可由附帶的下載腳本重新取得。

**病灶候選有明顯誤判，目前不是正式腫瘤標註。**
684 張的 mask 非空只代表模型產生候選，不是確認 684 張有腫瘤；空 mask 也不能排除病灶。
來源未完整提供訓練／外部驗證資料，本批沒有標準答案，未估計準確率或 Dice。
所有結果的臨床審查狀態都是 pending。
review_queue 的排序是工程異常排查順序，不是臨床風險排序。

這包沒有 Python 虛擬環境、模型權重、分數 NPZ 或未採用模型的試驗產物。
原始工作資料夾中的檔案都保留。
附帶的程式供重現流程；接收者需自行安裝環境，並保留／取得原先的去識別化影像。

`PACKAGE_MANIFEST.json` 列出封裝檔案的 SHA256；壓縮檔已做完整 CRC 與檔案數檢查。
'''


def main():
    run=json.loads((RESULTS/'run.json').read_text(encoding='utf-8'))
    verification=json.loads((ROOT/'output/verification_2d.json').read_text(encoding='utf-8'))
    rows=read_rows(RESULTS/'predictions.csv')
    samples=read_rows(SAMPLES/'predictions.csv')
    if run['errors'] or run['processed_count']!=919 or len(rows)!=919 or not verification['passed']:
        raise RuntimeError('Completed and verified run required')
    DEST.mkdir(parents=True,exist_ok=True)
    manifest_results=[]
    for kind in ['samples_and_masks','completed_results']:
        package=f'CT_2D_{kind}_{STAMP}'
        target=DEST/(package+'.zip')
        temporary=target.with_suffix('.zip.part')
        if target.exists():
            raise FileExistsError(f'Existing share archive will not be overwritten: {target}')
        files={}
        for row in rows:
            for name in (MASKS if kind=='samples_and_masks' else ALL_IMAGES):
                path=RESULTS/row['result_folder']/name
                if not path.is_file():raise FileNotFoundError(path)
                files[path.relative_to(ROOT).as_posix()]=path
        for row in samples:
            for name in ALL_IMAGES:
                path=SAMPLES/row['result_folder']/name
                files[path.relative_to(ROOT).as_posix()]=path
        extras=[SAMPLES/'sample_overview.jpg',RESULTS/'REPORT.md',
                RESULTS/'predictions.csv',RESULTS/'filename_groups.csv',RESULTS/'review_queue.csv',
                SAMPLES/'predictions.csv',ROOT/'output/verification_2d.json',
                ROOT/'output/verification_2d_samples.json',ROOT/'output/image_audit/files.csv',
                ROOT/'README_2D.md',ROOT/'requirements-2d.txt',
                ROOT/'run_2d_samples.ps1',ROOT/'run_2d_all.ps1']
        extras += [ROOT/'scripts'/name for name in ['automatic_2d.py','hybrid_keras.py',
                    'download_2d_models.py','audit_images.py','verify_2d_results.py','build_2d_report.py']]
        for path in extras:
            files[path.relative_to(ROOT).as_posix()]=path
        if kind=='samples_and_masks':
            # The report links to the sample overview and root setup guide;
            # its whole-cohort figures are explicitly distinguished from samples.
            pass
        manifest=[]
        raw_bytes=0
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
            for index,(relative,path) in enumerate(sorted(files.items()),1):
                digest=hashlib.sha256()
                count=0
                with archive.open(f'{package}/{relative}','w',force_zip64=True) as output, path.open('rb') as source:
                    while data:=source.read(1024*1024):
                        output.write(data);digest.update(data);count+=len(data)
                raw_bytes+=count
                manifest.append(dict(path=relative,bytes=count,sha256=digest.hexdigest()))
                if index%1000==0:print(f'{kind}: {index}/{len(files)} files',flush=True)
            generated={'START_HERE.md':guide(kind)}
            for result_dir in ['automatic_2d','automatic_2d_samples']:
                data=json.loads((ROOT/f'output/{result_dir}/run.json').read_text(encoding='utf-8'))
                data['input']='Original filenames are mapped in predictions.csv; native-size originals are supplied with the review images.'
                generated[f'output/{result_dir}/run.json']=json.dumps(data,ensure_ascii=False,indent=2)
            for relative,contents in generated.items():
                payload=contents.encode('utf-8')
                archive.writestr(f'{package}/{relative}',payload)
                manifest.append(dict(path=relative,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
                raw_bytes+=len(payload)
            metadata=dict(package=package,created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
                kind=kind,all_mask_pairs=919,review_image_cases=7 if kind=='samples_and_masks' else 919,
                sample_image_cases=7,files=manifest)
            archive.writestr(f'{package}/PACKAGE_MANIFEST.json',json.dumps(metadata,ensure_ascii=False,indent=2).encode('utf-8'))
        with zipfile.ZipFile(temporary) as archive:
            if bad:=archive.testzip():raise RuntimeError(f'Corrupt archive member: {bad}')
            names=archive.namelist()
            if len(names)!=len(manifest)+1 or len(names)!=len(set(names)):
                raise RuntimeError('Unexpected or duplicate archive members')
            for filename in MASKS:
                expected=919
                actual=sum(n.startswith(package+'/output/automatic_2d/') and n.endswith('/'+filename) for n in names)
                if actual!=expected:raise RuntimeError(f'Missing full-cohort mask file: {filename}: {actual}')
        temporary.replace(target)
        with target.open('rb') as stream:
            archive_hash=hashlib.file_digest(stream,'sha256').hexdigest()
        target.with_suffix('.zip.sha256').write_text(f'{archive_hash}  {target.name}\n',encoding='ascii')
        entry=dict(file=target.name,bytes=target.stat().st_size,raw_bytes=raw_bytes,
                   files=len(manifest)+1,mask_pairs=919,crc_verified=True,sha256=archive_hash)
        manifest_results.append(entry)
        print(json.dumps(entry),flush=True)
    (DEST/'packages.json').write_text(json.dumps(manifest_results,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
