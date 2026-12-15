"""Proposal-aligned evaluation of existing 2D outputs (CPU only, no training).

Implements the segmentation metrics listed in the Group7 proposal (Sec. 3.7.2):
Dice, IoU and HD95, plus liver-mask QC and a 2D feature-robustness analysis.

Inputs are files that already exist; nothing here changes models, references or
source images. All distances are in pixels of the review image because the 2D
screenshots carry no pixel spacing (HD95 in mm is impossible with this data).
"""
from __future__ import annotations
import csv, json, hashlib, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage, stats
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve_review_model as m  # noqa: E402  (read-only helpers: rows, reference rasterization, scores)

ROOT = m.ROOT
V1 = m.DATA
V2 = m.STUDY
AUTO = ROOT / 'output/automatic_2d'
OUT = ROOT / 'output/proposal_aligned_v1'
GRID = 256


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def review_size(r):
    im = Image.open(V1 / r['image'])
    return im.height, im.width


def native_mask_to_review(path, h, w):
    a = np.asarray(Image.open(path).convert('L')) > 127
    return cv2.resize(a.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def review_to_grid(mask):
    """Identical rasterization to v1 targets: centre square zero-pad, nearest resize."""
    h, w = mask.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    sq[top:top + h, left:left + w] = mask.astype(np.uint8)
    return cv2.resize(sq, (GRID, GRID), interpolation=cv2.INTER_NEAREST) > 0


def grid_to_review(mask, h, w):
    side = max(h, w)
    sq = cv2.resize(mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
    top, left = (side - h) // 2, (side - w) // 2
    return sq[top:top + h, left:left + w] > 0


def auto_folder(r):
    return AUTO / Path(r['native_source']).stem


def boundary(a):
    return a & ~ndimage.binary_erosion(a, structure=np.ones((3, 3)), border_value=0)


def hd95(pred, ref):
    """Proposal Eq.(5): max of the 95th percentiles of directed boundary distances."""
    if pred.sum() == 0 or ref.sum() == 0:
        return float('nan')
    bp, br = boundary(pred), boundary(ref)
    d_to_ref = ndimage.distance_transform_edt(~br)
    d_to_pred = ndimage.distance_transform_edt(~bp)
    return float(max(np.percentile(d_to_ref[bp], 95), np.percentile(d_to_pred[br], 95)))


def seg_metrics(pred, ref, scale):
    inter = int((pred & ref).sum()); pa = int(pred.sum()); ga = int(ref.sum())
    dice = 2 * inter / (pa + ga) if pa + ga else 1.0
    iou = inter / (pa + ga - inter) if pa + ga - inter else 1.0
    h = hd95(pred, ref)
    lab, n = ndimage.label(pred)
    fp_components = sum(1 for i in range(1, n + 1) if not (ref & (lab == i)).any())
    return dict(dice=dice, iou=iou, hd95_grid_px=h, hd95_review_px=h * scale if h == h else float('nan'),
                hit=bool(inter > 0), predicted_pixels=pa, reference_pixels=ga,
                predicted_components=int(n), false_positive_components=int(fp_components))


def summarize(records, method):
    pos = [r for r in records if r['reference_pixels'] > 0]
    neg = [r for r in records if r['reference_pixels'] == 0]
    hd = np.array([r['hd95_review_px'] for r in pos], float)
    defined = hd[~np.isnan(hd)]
    return dict(method=method, n_positive=len(pos), n_negative=len(neg),
                dice_mean=float(np.mean([r['dice'] for r in pos])),
                dice_median=float(np.median([r['dice'] for r in pos])),
                iou_mean=float(np.mean([r['iou'] for r in pos])),
                hd95_review_px_median=float(np.median(defined)) if len(defined) else float('nan'),
                hd95_review_px_mean=float(np.mean(defined)) if len(defined) else float('nan'),
                hd95_undefined_empty_prediction=int(np.isnan(hd).sum()),
                lesion_hit_rate=float(np.mean([r['hit'] for r in pos])),
                mean_false_positive_components=float(np.mean([r['false_positive_components'] for r in pos])),
                negative_slice_predicted_pixels=[r['predicted_pixels'] for r in neg])


# ---------------------------------------------------------------- 2D features
def first_order(vals):
    hist, _ = np.histogram(vals, bins=32, range=(0, 256))
    p = hist[hist > 0] / hist.sum()
    return dict(fo_mean=float(vals.mean()), fo_std=float(vals.std()), fo_skewness=float(stats.skew(vals)),
                fo_kurtosis=float(stats.kurtosis(vals)), fo_p10=float(np.percentile(vals, 10)),
                fo_p90=float(np.percentile(vals, 90)), fo_entropy=float(-(p * np.log2(p)).sum()))


def shape_feats(mask):
    props = max(regionprops(label(mask)), key=lambda p: p.area)
    area = float(mask.sum()); per = float(sum(p.perimeter for p in regionprops(label(mask))))
    return dict(shape_area_px=area, shape_perimeter_px=per,
                shape_circularity=float(4 * np.pi * area / per ** 2) if per else float('nan'),
                shape_eccentricity=float(props.eccentricity), shape_solidity=float(props.solidity),
                shape_major_axis_px=float(props.axis_major_length), shape_minor_axis_px=float(props.axis_minor_length))


def glcm_feats(gray, mask):
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = gray[y0:y1, x0:x1]; mk = mask[y0:y1, x0:x1]
    q = (g.astype(np.int32) * 32 // 256) + 1  # levels 1..32
    q[~mk] = 0
    M = graycomatrix(q.astype(np.uint8), distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=33, symmetric=True, normed=False).astype(np.float64)
    M = M[1:, 1:, :, :]  # drop pairs touching outside-mask pixels
    s = M.sum(axis=(0, 1), keepdims=True); s[s == 0] = 1; M = M / s
    out = {}
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        out[f'glcm_{prop}'] = float(np.nanmean(graycoprops(M, prop)))
    return out


def features(gray, mask):
    vals = gray[mask].astype(np.float64)
    return {**shape_feats(mask), **first_order(vals), **glcm_feats(gray, mask)}


def icc_a1(x, y):
    """ICC(2,1) absolute agreement, two-way random, single rater (Shrout & Fleiss)."""
    Y = np.column_stack([x, y]).astype(float); n, k = Y.shape
    gm = Y.mean(); rm = Y.mean(1); cm = Y.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1)
    msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    sse = ((Y - rm[:, None] - cm[None, :] + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den else float('nan')


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    created = datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
    all_rows = m.get_rows()
    test = m.get_rows('test'); val = m.get_rows('val')
    ys_test = m.targets_eval(test) > 0
    ys_val = m.targets_eval(val) > 0

    v1_thr = json.loads((V1 / 'metrics.json').read_text(encoding='utf-8'))['threshold']
    dep = json.loads((V2 / 'deployment_model.json').read_text(encoding='utf-8'))
    sel = json.loads((V2 / 'selection_frozen.json').read_text(encoding='utf-8'))
    p_v1 = np.load(V2 / 'test_v1_probabilities.npy')
    p_v2 = np.load(V2 / 'test_probabilities.npy')
    p_v2_pre = np.load(V2 / 'test_pre_refit_probabilities.npy')
    p_val = np.load(V2 / 'selected_val_probabilities.npy')

    # Consistency guards: must reproduce the frozen published numbers exactly.
    chk_v1 = m.scores(p_v1, ys_test, v1_thr)['positive_dice']
    chk_v2 = m.scores(p_v2, ys_test, dep['threshold'], dep['min_area'])['positive_dice']
    chk_val = m.scores(p_val, ys_val, sel['threshold'], sel['min_area'])['positive_dice']
    comp = json.loads((V2 / 'comparison.json').read_text(encoding='utf-8'))
    assert abs(chk_v1 - comp['v1_test']['positive_dice']) < 1e-6, chk_v1
    assert abs(chk_v2 - comp['refit_146_patient_deployment_test']['positive_dice']) < 1e-6, chk_v2
    assert abs(chk_val - sel['validation']['positive_dice']) < 1e-6, chk_val

    def binarize(p, thr, area=0):
        a = p >= thr
        if area:
            lab, n = ndimage.label(a); c = np.bincount(lab.ravel()); c[0] = 0; a = np.isin(lab, np.flatnonzero(c >= area))
        return a

    pred_sets = {
        'public_hybrid_lesion_model (no training on our data)': None,
        'v1 U-Net (from scratch, 119 patients)': [binarize(p, v1_thr) for p in p_v1],
        'v2 ensemble trained on 119 patients': [binarize(p, sel['threshold'], sel['min_area']) for p in p_v2_pre],
        'v2 deployment, refit on 146 patients': [binarize(p, dep['threshold'], dep['min_area']) for p in p_v2],
    }

    # Liver masks (public MONAI 2D model, unvalidated) and public lesion masks on the 256 grid.
    def auto_grid(r, name):
        h, w = review_size(r)
        return review_to_grid(native_mask_to_review(auto_folder(r) / name, h, w))

    liver_test = [auto_grid(r, 'liver_mask.png') for r in test]
    pred_sets['public_hybrid_lesion_model (no training on our data)'] = [auto_grid(r, 'lesion_mask.png') for r in test]

    # ---------------- 1. Segmentation metrics on the 27 held-out test images
    per_image, summary = [], []
    for method, preds in pred_sets.items():
        recs = []
        for r, y, p in zip(test, ys_test, preds):
            h, w = review_size(r); scale = max(h, w) / GRID
            rec = dict(method=method, patient=r['patient'], slice=r['slice'], reference_type=r['reference_type'],
                       review_px_per_grid_px=round(scale, 4), **seg_metrics(p, y, scale))
            recs.append(rec)
        per_image += recs
        s = summarize(recs, method)
        for kind in ['accepted_A_recovered_contour', 'physician_coarse_ellipse']:
            sub = [x for x in recs if x['reference_type'] == kind]
            s[f'dice_mean__{kind}'] = float(np.mean([x['dice'] for x in sub]))
            hh = np.array([x['hd95_review_px'] for x in sub]); hh = hh[~np.isnan(hh)]
            s[f'hd95_review_px_median__{kind}'] = float(np.median(hh)) if len(hh) else float('nan')
        summary.append(s)
    write_csv(OUT / 'segmentation_test_per_image.csv', per_image)
    write_csv(OUT / 'segmentation_test_summary.csv', [{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in s.items()} for s in summary])

    # Public lesion model on ALL 174 annotated images (it never saw our labels, so every image is held-out for it).
    pub_all = []
    ys_all = m.targets_eval(all_rows) > 0
    for r, y in zip(all_rows, ys_all):
        h, w = review_size(r)
        pub_all.append(dict(patient=r['patient'], slice=r['slice'], split=r['split'], reference_type=r['reference_type'],
                            **seg_metrics(auto_grid(r, 'lesion_mask.png'), y, max(h, w) / GRID)))
    pub_all_summary = summarize(pub_all, 'public_hybrid_lesion_model on all 174 annotated images')
    write_csv(OUT / 'public_lesion_model_all174.csv', pub_all)

    # ---------------- 2. Liver-mask QC (public MONAI 2D liver model; no liver ground truth exists)
    liver_rows = []
    for r, y in zip(all_rows, ys_all):
        L = auto_grid(r, 'liver_mask.png')
        Ld = ndimage.binary_dilation(L, iterations=3)
        ga = int(y.sum())
        liver_rows.append(dict(patient=r['patient'], slice=r['slice'], split=r['split'], reference_type=r['reference_type'],
                               liver_pixels_grid=int(L.sum()), liver_empty=bool(L.sum() == 0), reference_pixels_grid=ga,
                               reference_inside_liver=float((y & L).sum() / ga) if ga else None,
                               reference_inside_liver_dilated3=float((y & Ld).sum() / ga) if ga else None))
    write_csv(OUT / 'liver_mask_qc_all174.csv', liver_rows)
    inside = np.array([x['reference_inside_liver'] for x in liver_rows if x['reference_inside_liver'] is not None])
    inside_d = np.array([x['reference_inside_liver_dilated3'] for x in liver_rows if x['reference_inside_liver_dilated3'] is not None])
    v2_test_bin = pred_sets['v2 deployment, refit on 146 patients']
    outside_frac = [float((p & ~L).sum() / p.sum()) for p, L in zip(v2_test_bin, liver_test) if p.sum()]
    liver_qc = dict(
        model='public MONAI 2D liver U-Net (ShankarOmmi/Liver-Segmentation), unvalidated on this data; see output/automatic_2d/REPORT.md',
        images=len(liver_rows), empty_liver_masks=int(sum(x['liver_empty'] for x in liver_rows)),
        positive_references=int(len(inside)),
        reference_fully_inside_liver=int((inside >= .999).sum()),
        reference_mostly_inside_liver_ge50pct=int((inside >= .5).sum()),
        reference_mostly_outside_liver_lt50pct=int((inside < .5).sum()),
        reference_inside_liver_median=float(np.median(inside)),
        reference_inside_liver_dilated3_median=float(np.median(inside_d)),
        v2_test_predicted_pixels_outside_liver_median_fraction=float(np.median(outside_frac)),
        v2_test_images_with_any_prediction_outside_liver=int(sum(f > 0 for f in outside_frac)),
        meaning='Fraction of the physician/accepted tumour reference covered by the public liver mask. Low values mean the liver model excludes the tumour or misses that liver region; a liver mask that excludes tumours cannot be used as-is to constrain tumour predictions or build a peritumoural ring.')

    # Liver-constraint post-processing: chosen on VALIDATION only, then applied once to test.
    liver_val = [auto_grid(r, 'liver_mask.png') for r in val]

    def constrain(preds_bin, livers, dil, min_overlap):
        out = []
        for p, L in zip(preds_bin, livers):
            if dil:
                L = ndimage.binary_dilation(L, iterations=dil)
            lab, n = ndimage.label(p); keep = np.zeros_like(p)
            for i in range(1, n + 1):
                c = lab == i
                if (c & L).sum() / c.sum() >= min_overlap:
                    keep |= c
            out.append(keep)
        return out

    def quick(preds_bin, ys):
        pos = ys.sum((1, 2)) > 0
        d = [2 * (p & y).sum() / (p.sum() + y.sum()) if p.sum() + y.sum() else 1. for p, y in zip(preds_bin, ys)]
        return float(np.mean(np.array(d)[pos])), [int(p.sum()) for p, y in zip(preds_bin, ys) if y.sum() == 0]

    val_bin = [binarize(p, sel['threshold'], sel['min_area']) for p in p_val]
    base_val, base_neg = quick(val_bin, ys_val)
    trials = [dict(dilation=0, min_overlap=0.0, val_positive_dice=base_val, val_negative_pixels=base_neg, note='no constraint (frozen v2)')]
    for dil in [0, 5, 10]:
        for mo in [0.1, 0.25, 0.5]:
            d, neg = quick(constrain(val_bin, liver_val, dil, mo), ys_val)
            trials.append(dict(dilation=dil, min_overlap=mo, val_positive_dice=d, val_negative_pixels=neg, note=''))
    best = max(trials, key=lambda t: (round(t['val_positive_dice'], 4), -sum(t['val_negative_pixels'])))
    adopt = best['val_positive_dice'] >= base_val + 0.005
    if adopt:
        test_constrained = constrain(v2_test_bin, liver_test, best['dilation'], best['min_overlap'])
        tc, tneg = quick(test_constrained, ys_test)
    else:
        tc, tneg = None, None
    liver_constraint = dict(rule_selected_on='validation set only (27 images, v2 ensemble trained on 119 patients)',
                            trials=trials, best=best, adopted=bool(adopt),
                            adoption_rule='adopt only if validation positive Dice improves by >= 0.005 over the unconstrained frozen v2',
                            test_positive_dice_after_constraint=tc, test_negative_pixels_after_constraint=tneg,
                            test_positive_dice_without_constraint=chk_v2,
                            caveat='Test set was previously inspected (retrospective). This post-processing is an exploratory analysis and does NOT replace the frozen v2 deployment model.')

    # ---------------- 3. 2D feature robustness: features on physician reference vs v2 prediction (test positives)
    feat_rows, pairs = [], {}
    excluded = []
    for r, y, p in zip(test, ys_test, v2_test_bin):
        if y.sum() == 0:
            continue
        h, w = review_size(r)
        gray = np.asarray(Image.open(V1 / r['image']).convert('L'))
        ref_n = np.asarray(Image.open(V1 / r['reference'])) > 0
        pred_n = grid_to_review(p, h, w)
        if pred_n.sum() < 10:
            excluded.append(dict(patient=r['patient'], slice=r['slice'], reason='empty or <10 px v2 prediction'))
            continue
        fr, fp = features(gray, ref_n), features(gray, pred_n)
        feat_rows.append(dict(patient=r['patient'], slice=r['slice'], reference_type=r['reference_type'], mask='reference', **fr))
        feat_rows.append(dict(patient=r['patient'], slice=r['slice'], reference_type=r['reference_type'], mask='v2_prediction', **fp))
        for k in fr:
            pairs.setdefault(k, []).append((fr[k], fp[k]))
    write_csv(OUT / 'features_2d_reference_vs_v2.csv', feat_rows)
    robust = []
    for k, v in pairs.items():
        a = np.array(v, float); ok = ~np.isnan(a).any(1); a = a[ok]
        rel = np.abs(a[:, 1] - a[:, 0]) / np.where(np.abs(a[:, 0]) > 1e-9, np.abs(a[:, 0]), np.nan)
        rho = stats.spearmanr(a[:, 0], a[:, 1]).statistic
        icc = icc_a1(a[:, 0], a[:, 1])
        robust.append(dict(feature=k, n=int(len(a)), icc_2_1=icc, spearman_rho=float(rho),
                           median_abs_relative_difference=float(np.nanmedian(rel)),
                           agreement=('good (ICC>=0.75)' if icc >= .75 else 'moderate (0.5-0.75)' if icc >= .5 else 'poor (<0.5)')))
    robust.sort(key=lambda x: -x['icc_2_1'])
    write_csv(OUT / 'feature_robustness_icc.csv', robust)

    result = dict(created=created,
                  inputs=dict(v1_manifest_sha256=sha(V1 / 'dataset_manifest.json'), v2_deployment_sha256=sha(V2 / 'deployment_model.json'),
                              v2_selection_sha256=sha(V2 / 'selection_frozen.json'), review_csv_sha256=sha(ROOT / 'hcc_review_answers.csv')),
                  reproduced_published_numbers=dict(v1_test_positive_dice=chk_v1, v2_test_positive_dice=chk_v2, v2_val_positive_dice=chk_val),
                  segmentation_test_summary=summary, public_lesion_model_all174=pub_all_summary,
                  liver_qc=liver_qc, liver_constraint_experiment=liver_constraint,
                  feature_robustness=dict(n_cases=len(pairs.get('shape_area_px', [])), excluded=excluded,
                                          good=sum(r['icc_2_1'] >= .75 for r in robust), moderate=sum(.5 <= r['icc_2_1'] < .75 for r in robust),
                                          poor=sum(r['icc_2_1'] < .5 for r in robust),
                                          caveat='2D display-grey-level features from screenshots (not HU, no pixel spacing). Purpose: measure how segmentation error propagates into radiomics-type features, NOT to build a prognostic model.'),
                  units='HD95 in review-image pixels (scaled from 256 grid). Screenshots have no pixel spacing, so mm cannot be reported.')
    (OUT / 'evaluation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(reproduced=result['reproduced_published_numbers'],
                          summary=[{k: s[k] for k in ['method', 'dice_mean', 'iou_mean', 'hd95_review_px_median', 'hd95_undefined_empty_prediction', 'lesion_hit_rate', 'negative_slice_predicted_pixels']} for s in summary],
                          public_all174={k: pub_all_summary[k] for k in ['n_positive', 'dice_mean', 'hd95_review_px_median', 'lesion_hit_rate']},
                          liver_qc=liver_qc, liver_constraint={k: liver_constraint[k] for k in ['best', 'adopted', 'test_positive_dice_after_constraint']},
                          feature_robustness={k: result['feature_robustness'][k] for k in ['n_cases', 'good', 'moderate', 'poor', 'excluded']}),
                     ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
