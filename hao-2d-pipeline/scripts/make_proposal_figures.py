"""Figures/tables that replace the illustrative ones in the Group7 proposal.

- figure17_actual.png : Fig.17-style comparison on held-out test cases chosen by a
  fixed rule (best / median / worst v2 Dice), not hand-picked.
- method_comparison.png : per-patient Dice and HD95 for each method (test set).
- table14_actual.png, table8_status.png, table9_status.png : updated tables.
Reads only outputs of proposal_aligned_eval.py / build_qc_log.py and existing masks.
"""
from __future__ import annotations
import csv, json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / 'output/physician_review_unet_v1'
V2 = ROOT / 'output/physician_review_improvement_v2'
AUTO = ROOT / 'output/automatic_2d'
OUT = ROOT / 'output/proposal_aligned_v1'

font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
plt.rcParams['font.family'] = font_manager.FontProperties(fname='C:/Windows/Fonts/msjh.ttc').get_name()
plt.rcParams['axes.unicode_minus'] = False
SURFACE, INK, INK2, GRID_C, BLUE = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6'

METHODS = [('public_hybrid_lesion_model (no training on our data)', '公開病灶模型\n(未用本資料訓練)'),
           ('v1 U-Net (from scratch, 119 patients)', 'v1 U-Net\n(119 位)'),
           ('v2 ensemble trained on 119 patients', 'v2 集成\n(119 位)'),
           ('v2 deployment, refit on 146 patients', 'v2 最終\n(146 位重訓)')]


def rd(p):
    return list(csv.DictReader(open(p, encoding='utf-8-sig')))


def contour(img, mask, color, thick, dashed=False):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not dashed:
        cv2.drawContours(img, cs, -1, color, thick); return
    for c in cs:
        pts = c[:, 0, :]
        for i in range(0, len(pts) - 1, 14):
            seg = pts[i:i + 8]
            if len(seg) > 1:
                cv2.polylines(img, [seg.reshape(-1, 1, 2)], False, color, thick)


def fill(img, mask, color, alpha):
    img[mask] = ((1 - alpha) * img[mask] + alpha * np.array(color)).astype(np.uint8)


def figure17(eval_json, per_image):
    manifest = {(str(r['patient']), r['slice']): r for r in json.loads((V1 / 'dataset_manifest.json').read_text(encoding='utf-8'))}
    v2 = [r for r in per_image if r['method'].startswith('v2 deployment') and int(r['reference_pixels']) > 0]
    v2.sort(key=lambda r: -float(r['dice']))
    picks = [('最佳', v2[0]), ('中位數', v2[len(v2) // 2]), ('最差', v2[-1])]
    fig, axes = plt.subplots(len(picks), 4, figsize=(16, 4.1 * len(picks)), facecolor=SURFACE)
    titles = ['(a) 原始 CT 截圖', '(b) 模型預測\n綠＝肝臟(公開模型，未驗證)  紅＝腫瘤(v2)', '(c) 醫師參考標註（黃）', '(d) 疊圖比較\n黃＝重疊  橘虛線＝參考邊界  紅＝預測邊界']
    for row, (tag, rec) in enumerate(picks):
        r = manifest[(rec['patient'], rec['slice'])]
        img = np.asarray(Image.open(V1 / r['image']).convert('RGB')); h, w = img.shape[:2]; t = max(2, w // 260)
        ref = np.asarray(Image.open(V1 / r['reference'])) > 0
        native = Path(r['native_source']).stem
        rs = lambda p: cv2.resize((np.asarray(Image.open(p).convert('L')) > 127).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        pred = rs(V2 / 'all_predictions' / native / 'tumor_region_mask.png')
        liver = rs(AUTO / native / 'liver_mask.png')
        b = img.copy(); fill(b, liver, (40, 180, 70), .35); fill(b, pred, (220, 50, 50), .55)
        c = img.copy(); fill(c, ref, (240, 200, 0), .55)
        d = img.copy(); fill(d, pred & ref, (240, 200, 0), .6); contour(d, ref, (255, 140, 0), t, dashed=True); contour(d, pred, (220, 40, 40), t)
        for col, im in enumerate([img, b, c, d]):
            ax = axes[row, col]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=12, color=INK, pad=8)
        ref_name = '已接受 A 輪廓' if 'accepted' in r['reference_type'] else '醫師粗圈選'
        axes[row, 0].set_ylabel(f"{tag}：{rec['slice']}\nDice {float(rec['dice']):.2f}｜IoU {float(rec['iou']):.2f}\n"
                                f"HD95 {('%.0f px' % float(rec['hd95_review_px'])) if rec['hd95_review_px'] not in ('', 'nan') else '無法計算'}\n參考：{ref_name}",
                                fontsize=11, color=INK, rotation=0, ha='right', va='center', labelpad=14)
    fig.suptitle('Figure 17（實際結果）：獨立測試病例的分割比較　｜　依 v2 Dice 排名固定取最佳、中位數、最差，非人工挑選',
                 fontsize=13, color=INK, y=0.995)
    fig.text(0.5, 0.005, '測試集 26 位陽性病人；肝臟遮罩來自公開 2D 模型，在本資料未驗證且常誤判（見 liver_mask_qc）。截圖無像素間距，HD95 以 review 影像像素表示。',
             ha='center', fontsize=10, color=INK2)
    fig.tight_layout(rect=(0.04, 0.02, 1, 0.98))
    fig.savefig(OUT / 'figure17_actual.png', dpi=130, facecolor=SURFACE); plt.close(fig)


def method_comparison(per_image):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), facecolor=SURFACE)
    rng = np.random.default_rng(0)
    for ax, key, label, logy in [(axes[0], 'dice', 'Dice（越高越好）', False), (axes[1], 'hd95_review_px', 'HD95，review 影像像素（越低越好，對數尺度）', True)]:
        ax.set_facecolor(SURFACE)
        for i, (m, short) in enumerate(METHODS):
            vals = np.array([float(r[key]) if r[key] not in ('', 'nan') else np.nan for r in per_image if r['method'] == m and int(r['reference_pixels']) > 0])
            ok = vals[~np.isnan(vals)]
            x = i + rng.uniform(-.17, .17, len(ok))
            ax.scatter(x, ok, s=34, color=BLUE, alpha=.75, edgecolors=SURFACE, linewidths=1.2, zorder=3)
            med = np.median(ok)
            ax.plot([i - .28, i + .28], [med, med], color=INK, lw=2, zorder=4)
            note = f'中位數 {med:.2f}' if key == 'dice' else f'中位數 {med:.0f}'
            if np.isnan(vals).any():
                note += f'\n{int(np.isnan(vals).sum())} 例無預測'
            ax.text(i + .31, med, note, va='center', fontsize=9, color=INK2)
        ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([s for _, s in METHODS], fontsize=10, color=INK)
        ax.set_title(label, fontsize=12, color=INK, loc='left')
        if logy:
            ax.set_yscale('log')
        else:
            ax.set_ylim(-.03, 1.03)
        ax.grid(axis='y', color=GRID_C, lw=.8); ax.set_axisbelow(True)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        for s in ['left', 'bottom']:
            ax.spines[s].set_color(GRID_C)
        ax.tick_params(colors=INK2)
        ax.set_xlim(-.5, len(METHODS) - .2)
    fig.suptitle('同一批 26 位陽性測試病人，每點一位病人；黑線為中位數', fontsize=12, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(OUT / 'method_comparison.png', dpi=140, facecolor=SURFACE); plt.close(fig)


def table_png(path, title, header, rows, col_w=None, note=None):
    import textwrap
    def tw(s):  # display width: CJK counts double
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in str(s))
    cols = list(zip(header, *rows))
    units = [max(tw(c) for c in col) + 3 for col in cols]          # characters, with padding
    inch_per_unit = 0.105
    widths = [u * inch_per_unit for u in units]
    W = sum(widths); n = len(rows) + 1; row_h = 0.40
    note_lines = textwrap.wrap(note, width=int(W / 0.085)) if note else []
    H_table = n * row_h; H = H_table + 0.55 + 0.22 * len(note_lines) + (0.15 if note_lines else 0)
    fig = plt.figure(figsize=(W, H), facecolor='white')
    ax = fig.add_axes([0, (0.22 * len(note_lines) + (0.15 if note_lines else 0)) / H, 1, H_table / H]); ax.axis('off')
    tb = ax.table(cellText=rows, colLabels=header, colWidths=[w / W for w in widths], cellLoc='center', bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False); tb.set_fontsize(11)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor('#b9c4d6')
        if i == 0:
            cell.set_facecolor('#dfe7f3'); cell.set_text_props(weight='bold', color=INK)
        else:
            cell.set_facecolor('#f4f7fb' if j == 0 else 'white'); cell.set_text_props(color=INK)
    fig.text(0.5, 1 - 0.16 / H, title, ha='center', va='top', fontsize=12, color=INK)
    for k, line in enumerate(note_lines):
        fig.text(0.01, (0.22 * (len(note_lines) - k) - 0.08) / H, line, fontsize=9, color=INK2, va='bottom')
    fig.savefig(path, dpi=150, facecolor='white', bbox_inches='tight', pad_inches=0.08); plt.close(fig)


def tables(ev, qc):
    s = {x['method']: x for x in ev['segmentation_test_summary']}
    v2 = s['v2 deployment, refit on 146 patients']; v1 = s['v1 U-Net (from scratch, 119 patients)']
    pub = s['public_hybrid_lesion_model (no training on our data)']
    L = ev['liver_qc']
    cvp = ROOT / 'output/crossval_v2/cv_summary.json'
    cv_rows = []
    if cvp.exists():
        cv = json.loads(cvp.read_text(encoding='utf-8'))
        lo, hi = cv['dice_patient_bootstrap_95']
        cv_rows = [['Tumor — v2 做法，5-fold 交叉驗證', f"{cv['dice_mean']:.3f}（95% CI {lo:.2f}–{hi:.2f}）", f"{cv['iou_mean']:.3f}",
                    f"{cv['hd95_review_px_median']:.1f}", f"全部 {cv['patients']} 位、{cv['positive_images']} 張陽性"]]
    table_png(OUT / 'table14_actual.png', 'Table 14（實際結果）：Segmentation Evaluation Results',
              ['Segmentation Target', 'Dice ↑', 'IoU ↑', 'HD95 ↓（像素，中位數）', '參考標註'],
              cv_rows +
              [['Tumor — v2 最終模型（27 人測試）', f"{v2['dice_mean']:.3f}", f"{v2['iou_mean']:.3f}", f"{v2['hd95_review_px_median']:.1f}", '醫師接受輪廓 12 + 粗圈 14'],
               ['Tumor — v1 U-Net', f"{v1['dice_mean']:.3f}", f"{v1['iou_mean']:.3f}", f"{v1['hd95_review_px_median']:.1f}", '同上'],
               ['Tumor — 公開病灶模型', f"{pub['dice_mean']:.3f}", f"{pub['iou_mean']:.3f}", f"{pub['hd95_review_px_median']:.1f}", f"同上（{pub['hd95_undefined_empty_prediction']} 例無預測）"],
               ['Liver', '無法評估', '無法評估', '無法評估', '沒有肝臟參考標註']],
              [2.4, .9, .9, 2.0, 2.6],
              note=f"交叉驗證：173 位病人依病人分 5 組，固定 v2 做法、不再調參，每位病人由沒看過他的模型評估；做法本身是用原驗證病人選的，該部分可能略偏樂觀。Dice/IoU 為平均；HD95 單位是 review 影像像素（截圖無像素間距，無法換算 mm）。v2 在接受輪廓 Dice {v2['dice_mean__accepted_A_recovered_contour']:.3f}、粗圈 {v2['dice_mean__physician_coarse_ellipse']:.3f}。"
                   f"公開肝臟模型 170 個腫瘤參考中 {L['reference_mostly_outside_liver_lt50pct']} 個大半落在其肝臟遮罩外，不可作為肝臟結果。測試集先前看過，屬回溯性內部比較。")
    table_png(OUT / 'table8_status.png', 'Table 8（更新）：Required Data and Availability — 2026-11-16 實況',
              ['資料類型', '主要內容', '本研究用途', '目前狀態'],
              [['CT JPG/PDF 截圖', '919 張 2D 顯示影像，175 組', '2D 分割試驗', '已使用（無 HU、無像素間距）'],
               ['CT DICOM', '完整 CT 與空間資訊', '3D 分割、Radiomics、SMI', '尚未取得'],
               ['Clinical Data', 'AFP、ALBI、MELD 等', '臨床風險模型', '尚未取得（已備欄位範本）'],
               ['Expert Masks', '腫瘤參考標註', '分割評估與訓練', f"已取得 R1：接受輪廓 {qc['reference_types']['accepted_A_recovered_contour']}、粗圈 {qc['reference_types']['physician_coarse_ellipse']}、陰性 {qc['reference_types']['reviewed_negative_slice']}"],
               ['Liver Masks', '肝臟參考標註', '肝臟評估、5 mm ring', '無；公開模型候選未通過檢查'],
               ['LR Follow-up', '復發、NTR、PHLF', 'P1、P2、P4 標籤', '尚未取得'],
               ['LT Follow-up', '移植後復發', 'P3 標籤', '尚未取得']],
              [1.6, 2.4, 2.2, 3.4])
    table_png(OUT / 'table9_status.png', 'Table 9（更新）：Segmentation Methods and Their Roles — 2026-11-16 實況',
              ['方法', '主要用途', '目前狀態'],
              [['TotalSegmentator', '肝臟定位', '未執行：需要 3D CT/HU，截圖不適用'],
               ['公開 2D 肝臟 U-Net（替代）', '肝臟候選', f"已跑 919 張；{L['reference_mostly_outside_liver_lt50pct']}/170 腫瘤參考大半在遮罩外 → 不採用"],
               ['review 方法 A 候選遮罩', '候選腫瘤遮罩', f"醫師接受 {qc['method_A_acceptance_among_outlined']}（是否為 MedSAM：本機無紀錄）"],
               ['U-Net v1（自訓練）', '腫瘤分割', f"測試 Dice {v1['dice_mean']:.3f}"],
               ['ResNet U-Net 集成 v2', '腫瘤分割', f"測試 Dice {v2['dice_mean']:.3f}，HD95 中位數 {v2['hd95_review_px_median']:.0f} px"],
               ['nnU-Net', '任務專屬模型', '未做：待更多驗證標註與 DICOM'],
               ['Physician Review', '確認與修正', '第 1 輪完成；第 2 輪重標清單已備']],
              [2.4, 1.8, 4.6])


def main():
    ev = json.loads((OUT / 'evaluation.json').read_text(encoding='utf-8'))
    qc = json.loads((OUT / 'qc_summary.json').read_text(encoding='utf-8'))
    per_image = rd(OUT / 'segmentation_test_per_image.csv')
    figure17(ev, per_image); method_comparison(per_image); tables(ev, qc)
    print('figures written to', OUT)


if __name__ == '__main__':
    main()
