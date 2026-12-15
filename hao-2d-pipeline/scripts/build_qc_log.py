"""Build the physician QC log, mask-version registry and re-annotation request list.

Proposal Sec. 3.3.4 / 4.1.2 and presentation slide 8 ask for "versioned masks +
expert QC log". This script assembles them from files that already exist. It does
not modify any source image, reference mask, CSV or model output.
"""
from __future__ import annotations
import csv, json, hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / 'output/physician_review_unet_v1'
V2 = ROOT / 'output/physician_review_improvement_v2'
OUT = ROOT / 'output/proposal_aligned_v1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    answers = list(csv.DictReader(open(ROOT / 'hcc_review_answers.csv', encoding='utf-8-sig')))
    manifest = json.loads((V1 / 'dataset_manifest.json').read_text(encoding='utf-8'))
    by_patient = {}
    for r in manifest:
        by_patient.setdefault(int(r['patient']), []).append(r)
    test_cmp = {(int(r['patient']), r['slice']): r for r in csv.DictReader(open(V2 / 'test_comparison.csv', encoding='utf-8-sig'))}
    seg = {}
    p = OUT / 'segmentation_test_per_image.csv'
    if p.exists():
        for r in csv.DictReader(open(p, encoding='utf-8-sig')):
            if r['method'].startswith('v2 deployment'):
                seg[(int(r['patient']), r['slice'])] = r

    # ---------------- 1. Physician QC log (one row per patient in the doctor's CSV)
    log = []
    for a in answers:
        pid = int(a['patient']); used = by_patient.get(pid, [])
        circles = [c for c in a['circles'].split('|') if c]
        if not used:
            reason = 'excluded per physician comment: ' + (a['comment'] or 'no usable slice')
        else:
            reason = ''
        log.append(dict(
            patient=a['patient'], slice_shown=a['slice_shown'], method_A_status=a['method_A_status'],
            physician_answer=a['answer'] or '(blank)',
            physician_interpretation={'A': 'Method A outline accepted', 'neither': 'A/B/C all rejected; physician drew circle(s)',
                                      'notumor': 'physician: no tumour on shown slice', '': 'no checkbox; circle present'}[a['answer']],
            physician_circles=len(circles), circle_slices=';'.join(sorted({c.split(':')[0] for c in circles})),
            physician_comment=a['comment'], A_B_lesion_overlap_iou=a['A_B_lesion_overlap_iou'],
            used_images=';'.join(r['slice'] for r in used), split=';'.join(sorted({r['split'] for r in used})),
            reference_type=';'.join(sorted({r['reference_type'] for r in used})), exclusion_reason=reason))
    write_csv(OUT / 'physician_qc_log.csv', log)

    # ---------------- 2. Mask-version registry
    registry = []
    for r in manifest:
        native = Path(r['native_source']).stem
        v2_mask = V2 / 'all_predictions' / native / 'tumor_region_mask.png'
        v1_pred = V1 / f"{r['split']}_predictions" / f"{r['key']}_mask.png" if r['split'] in ('val', 'test') else None
        registry.append(dict(
            key=r['key'], patient=r['patient'], slice=r['slice'], split=r['split'],
            source_review_image=str(r['source']), source_review_image_sha256=r['source_sha256'],
            native_image=str(r['native_source']), native_image_sha256=r['native_source_sha256'],
            reference_version='R1 (2026-11-12 physician CSV; review v1 JPEG contour recovery)',
            reference_type=r['reference_type'], reference_mask=f"output/physician_review_unet_v1/{r['reference']}",
            reference_mask_sha256=r['reference_sha256'], reference_area_pct=round(r['reference_area_pct'], 4),
            physician_verified=('accepted outline (physician: not precise)' if r['reference_type'] == 'accepted_A_recovered_contour'
                                else 'physician-drawn coarse ellipse' if r['reference_type'] == 'physician_coarse_ellipse'
                                else 'physician: no tumour on this slice'),
            v1_prediction_mask=str(v1_pred.relative_to(ROOT)) if v1_pred and v1_pred.exists() else '',
            v2_prediction_mask=str(v2_mask.relative_to(ROOT)) if v2_mask.exists() else '',
            v2_prediction_mask_sha256=sha(v2_mask) if v2_mask.exists() else '',
            v2_prediction_status=('held-out test (not trained on)' if r['split'] == 'test' else 'training data of deployed v2 (fit, not evidence)')))
    write_csv(OUT / 'mask_version_registry.csv', registry)

    # ---------------- 3. Re-annotation request (priority order, with reason)
    req = []
    for r in manifest:
        key = (int(r['patient']), r['slice']); t = test_cmp.get(key); s = seg.get(key)
        reasons, prio = [], 9
        if r['split'] == 'test' and r['reference_type'] != 'reviewed_negative_slice' and t and float(t['v2_dice']) < .5:
            prio = 1; reasons.append(f"held-out test: v2 Dice {float(t['v2_dice']):.2f} (model and reference disagree; need exact tumour outline to know which is wrong)")
        if r['split'] == 'test' and r['reference_type'] == 'physician_coarse_ellipse':
            prio = min(prio, 2); reasons.append('test reference is a coarse ellipse; exact outline makes Dice/HD95 meaningful')
        if r['split'] == 'test' and r['reference_type'] == 'accepted_A_recovered_contour':
            prio = min(prio, 3); reasons.append('test reference is accepted Method A outline, which the physician said is not precise; please confirm/adjust border')
        if r['split'] == 'val' and r['reference_type'] == 'physician_coarse_ellipse':
            prio = min(prio, 4); reasons.append('validation reference is a coarse ellipse')
        if r['reference_type'] == 'reviewed_negative_slice':
            prio = min(prio, 5); reasons.append('confirm no tumour anywhere on this slice (only 4 negatives exist)')
        if reasons:
            req.append(dict(priority=prio, patient=r['patient'], slice=r['slice'], split=r['split'], reference_type=r['reference_type'],
                            v1_dice=t['v1_dice'] if t else '', v2_dice=t['v2_dice'] if t else '',
                            v2_hd95_review_px=s['hd95_review_px'] if s else '', reasons=' | '.join(reasons),
                            review_image=f"output/physician_review_unet_v1/{r['image']}"))
    for a in answers:
        pid = int(a['patient'])
        if a['answer'] == '':
            req.append(dict(priority=6, patient=a['patient'], slice=a['slice_shown'], split=';'.join({r['split'] for r in by_patient.get(pid, [])}),
                            reasons='answer checkbox left blank although a circle was drawn; confirm circle = tumour'))
        if pid not in by_patient:
            req.append(dict(priority=6, patient=a['patient'], slice=a['slice_shown'], split='excluded',
                            reasons='excluded: ' + (a['comment'] or 'no usable slice') + '; supply another slice if possible'))
    req.sort(key=lambda x: (x['priority'], int(x['patient'])))
    write_csv(OUT / 'reannotation_request.csv', req)

    # Contact sheet for priority-1 cases: review image | reference (yellow) | v2 prediction (green)
    p1 = [x for x in req if x['priority'] == 1]
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    tiles = []
    for x in p1:
        r = next(r for r in manifest if str(r['patient']) == str(x['patient']) and r['slice'] == x['slice'])
        img = np.asarray(Image.open(V1 / r['image']).convert('RGB')); h, w = img.shape[:2]
        ref = np.asarray(Image.open(V1 / r['reference'])) > 0
        v2 = np.asarray(Image.open(V2 / 'all_predictions' / Path(r['native_source']).stem / 'tumor_region_mask.png').convert('L')) > 127
        v2 = cv2.resize(v2.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        panels = []
        for mk, col in [(None, None), (ref, (255, 200, 0)), (v2, (0, 220, 120))]:
            im = img.copy()
            if mk is not None:
                cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cs, -1, col, max(2, w // 300))
            panels.append(Image.fromarray(im).resize((360, int(360 * h / w))))
        row = Image.new('RGB', (1100, panels[0].height + 34), '#111820'); d = ImageDraw.Draw(row)
        d.text((8, 6), f"{x['slice']}  v2 Dice {float(x['v2_dice']):.2f}   |   original   |   physician reference (yellow)   |   v2 model (green)", font=font, fill='white')
        for i, pnl in enumerate(panels):
            row.paste(pnl, (5 + i * 365, 30))
        tiles.append(row)
    if tiles:
        sheet = Image.new('RGB', (1100, sum(t.height for t in tiles)), '#111820'); y = 0
        for t in tiles:
            sheet.paste(t, (0, y)); y += t.height
        sheet.save(OUT / 'reannotation_priority1_cases.jpg', quality=90)

    summary = dict(created=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
                   physician_csv_sha256=sha(ROOT / 'hcc_review_answers.csv'),
                   patients_in_physician_csv=len(answers), patients_used=len(by_patient), images_used=len(manifest),
                   answers=dict(Counter(a['answer'] or '(blank)' for a in answers)),
                   method_A_status=dict(Counter(a['method_A_status'] for a in answers)),
                   method_A_acceptance_among_outlined=f"{sum(1 for a in answers if a['method_A_status']=='outlined' and a['answer']=='A')}/{sum(1 for a in answers if a['method_A_status']=='outlined')}",
                   excluded_patients=[a['patient'] for a in answers if int(a['patient']) not in by_patient],
                   reference_types=dict(Counter(r['reference_type'] for r in manifest)),
                   physician_free_text=[dict(patient=a['patient'], comment=a['comment']) for a in answers if a['comment']],
                   physician_chat_feedback=['Only Method A found tumours, still not precise; tumour visible only on dark phases.',
                                            'Method C sometimes finds it but marks many non-tumour regions.',
                                            'Method B unclear how it separates regions.'],
                   reannotation_requests=dict(Counter(x['priority'] for x in req)),
                   correction_time='not recorded (physician review was asynchronous; proposal Sec. 3.3.5 item cannot be computed from existing data)')
    (OUT / 'qc_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
