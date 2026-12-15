"""Patient-level 5-fold cross-validation of the FROZEN v2 recipe.

Purpose: an honest performance estimate over all 173 annotated patients instead of
the single, previously inspected 27-patient test set. Nothing is tuned here:
members, epochs, LR schedule, TTA, ensemble weights, threshold and min-area are
copied from selection_frozen.json / the original runs, exactly as in the v2 refit.

Caveat recorded in the output: the recipe itself was chosen on the original
validation patients, so CV scores for those patients may be mildly optimistic;
results are also broken down by original split.
Resumable: each (fold, member) writes complete.json; finished work is skipped.
"""
from __future__ import annotations
import csv, gc, json, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve_review_model as m  # noqa: E402
from train_review_unet import sha, dump  # noqa: E402
from proposal_aligned_eval import seg_metrics, review_size, GRID  # noqa: E402

OUT = m.ROOT / 'output/crossval_v2'
K = 5
SEED = 20261116


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def make_folds(rows):
    path = OUT / 'folds_frozen.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    ptype = {}
    for r in rows:
        ptype.setdefault(r['patient'], r['reference_type'])
    strata = defaultdict(list)
    for p, t in sorted(ptype.items()):
        strata[t].append(p)
    rng = np.random.default_rng(SEED); fold_of = {}; i = 0
    for t in sorted(strata):
        ps = list(strata[t]); rng.shuffle(ps)
        for p in ps:
            fold_of[int(p)] = i % K; i += 1
    frozen = dict(created_utc=datetime.now(timezone.utc).isoformat(), k=K, seed=SEED, unit='patient',
                  stratified_by='reference_type', fold_of_patient={str(k): v for k, v in sorted(fold_of.items())},
                  fold_sizes=[sum(1 for v in fold_of.values() if v == f) for f in range(K)],
                  manifest_sha256=sha(m.DATA / 'dataset_manifest.json'))
    OUT.mkdir(parents=True, exist_ok=True); dump(path, frozen)
    return frozen


def recipe():
    sel = json.loads((m.STUDY / 'selection_frozen.json').read_text(encoding='utf-8'))
    members = []
    for mem in sel['members']:
        ck = torch.load(m.STUDY / 'runs' / mem['run'] / 'best.pt', map_location='cpu', weights_only=False)
        members.append(dict(run=mem['run'], tta=mem['tta'], weight=mem['weight'], config=ck['config'], epochs=int(ck['epoch'])))
        del ck
    return dict(members=members, threshold=sel['threshold'], min_area=sel['min_area'],
                selection_sha256=sha(m.STUDY / 'selection_frozen.json'))


def train_member(mem, train_rows, out, device, fold):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        print('SKIP', fold, mem['run'], flush=True); return
    cfg = mem['config']; epochs = mem['epochs']
    m.seed_all(cfg['seed'] + fold)
    ds = m.ImprovedDataset(train_rows, cfg, True); model = m.build(cfg, True).to(device)
    opt = torch.optim.AdamW(m.optimizer_groups(model, cfg), weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['epochs'], eta_min=.000003)  # same schedule length as original/refit
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True, num_workers=2, persistent_workers=True,
                        pin_memory=True, worker_init_fn=m.worker_init)
    accum = max(1, 8 // cfg['batch_size']); started = time.monotonic(); hist = []
    for epoch in range(1, epochs + 1):
        model.train(); losses = []; opt.zero_grad(set_to_none=True)
        for step, (x, y, w) in enumerate(loader):
            x, y, w = x.to(device), y.to(device), w.to(device); group = min(accum, len(loader) - (step // accum) * accum)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(x)
            loss = m.loss_fn(logits.float(), y, w, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss fold={fold} {mem["run"]} epoch={epoch}')
            (loss / group).backward(); losses.append(float(loss.detach()))
            if (step + 1) % accum == 0 or step + 1 == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True); opt.step(); opt.zero_grad(set_to_none=True)
        sched.step(); h = dict(epoch=epoch, loss=float(np.mean(losses)), elapsed_seconds=time.monotonic() - started); hist.append(h)
        dump(out / 'progress.json', h)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print('CV', fold, mem['run'], json.dumps(h), flush=True)
    torch.save(dict(state_dict=model.state_dict(), config=cfg, epoch=epochs, fold=fold), out / 'model.pt')
    write_csv(out / 'history.csv', hist)
    dump(out / 'complete.json', dict(run=mem['run'], fold=fold, epochs=epochs, train_images=len(train_rows),
                                     train_patients=len({r['patient'] for r in train_rows}),
                                     checkpoint_sha256=sha(out / 'model.pt'), elapsed_seconds=time.monotonic() - started))
    del model, opt, ds, loader; gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


@torch.inference_mode()
def predict_fold(rec, held, fold, device):
    path = OUT / f'fold{fold}' / 'heldout_probabilities.npy'
    if path.exists():
        return np.load(path)
    result = np.zeros((len(held), GRID, GRID), np.float32)
    for mem in rec['members']:
        ck = torch.load(OUT / f'fold{fold}' / mem['run'] / 'model.pt', map_location='cpu', weights_only=False)
        model = m.build(ck['config']); model.load_state_dict(ck['state_dict']); model = model.to(device).eval()
        ds = m.ImprovedDataset(held, ck['config'])
        result += mem['weight'] * m.to_eval(m.probs(model, ds, device, mem['tta']), ds)
        del model, ds, ck; gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    np.save(path, result)
    return result


def main():
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = m.get_rows(); folds = make_folds(rows); rec = recipe()
    dump(OUT / 'recipe_frozen.json', dict(rec, members=[{k: v for k, v in x.items()} for x in rec['members']]))
    fold_of = {int(k): v for k, v in folds['fold_of_patient'].items()}
    print('FOLDS', folds['fold_sizes'], 'members', [(x['run'], x['epochs'], x['tta']) for x in rec['members']], flush=True)
    per_image = []
    for f in range(K):
        train_rows = [r for r in rows if fold_of[int(r['patient'])] != f]
        held = [r for r in rows if fold_of[int(r['patient'])] == f]
        assert not {r['patient'] for r in train_rows} & {r['patient'] for r in held}
        for mem in rec['members']:
            train_member(mem, train_rows, OUT / f'fold{f}' / mem['run'], device, f)
        ps = predict_fold(rec, held, f, device)
        ys = m.targets_eval(held) > 0
        recs = []
        for r, p, y in zip(held, ps, ys):
            h, w = review_size(r)
            pred = p >= rec['threshold']
            recs.append(dict(fold=f, patient=r['patient'], slice=r['slice'], original_split=r['split'],
                             reference_type=r['reference_type'], reference_area_pct=r['reference_area_pct'],
                             **seg_metrics(pred, y, max(h, w) / GRID)))
        pos = [x for x in recs if x['reference_pixels'] > 0]
        print('FOLD DONE', f, json.dumps(dict(images=len(recs), positive_dice=float(np.mean([x['dice'] for x in pos])))), flush=True)
        per_image += recs
    write_csv(OUT / 'cv_per_image.csv', per_image)

    pos = [x for x in per_image if x['reference_pixels'] > 0]
    neg = [x for x in per_image if x['reference_pixels'] == 0]
    # patient-level bootstrap: average a patient's positive images first
    by_patient = defaultdict(list)
    for x in pos:
        by_patient[x['patient']].append(x['dice'])
    pdice = np.array([np.mean(v) for v in by_patient.values()])
    rng = np.random.default_rng(SEED)
    boot = rng.choice(pdice, (5000, len(pdice)), replace=True).mean(1)
    hd = np.array([x['hd95_review_px'] for x in pos], float)

    def grp(key, fn):
        out = {}
        for x in pos:
            out.setdefault(fn(x), []).append(x)
        return {k: dict(n=len(v), dice_mean=float(np.mean([y['dice'] for y in v])),
                        hd95_median=float(np.nanmedian([y['hd95_review_px'] for y in v])),
                        hit_rate=float(np.mean([y['hit'] for y in v]))) for k, v in sorted(out.items(), key=lambda kv: str(kv[0]))}

    summary = dict(
        completed_utc=datetime.now(timezone.utc).isoformat(), k=K, patients=len(fold_of), images=len(per_image),
        positive_images=len(pos), negative_images=len(neg),
        dice_mean=float(np.mean([x['dice'] for x in pos])), dice_median=float(np.median([x['dice'] for x in pos])),
        dice_patient_mean=float(pdice.mean()), dice_patient_bootstrap_95=np.quantile(boot, [.025, .975]).tolist(),
        iou_mean=float(np.mean([x['iou'] for x in pos])),
        hd95_review_px_median=float(np.nanmedian(hd)), hd95_review_px_iqr=np.nanpercentile(hd, [25, 75]).tolist(),
        hd95_undefined_empty_prediction=int(np.isnan(hd).sum()),
        lesion_hit_rate=float(np.mean([x['hit'] for x in pos])),
        dice_below_0_1=int(sum(x['dice'] < .1 for x in pos)),
        negative_slice_predicted_pixels=[x['predicted_pixels'] for x in neg],
        by_fold=grp('fold', lambda x: x['fold']),
        by_reference_type=grp('ref', lambda x: x['reference_type']),
        by_original_split=grp('split', lambda x: x['original_split']),
        by_size=grp('size', lambda x: 'small_under_1pct' if x['reference_area_pct'] < 1 else 'at_least_1pct'),
        recipe_selection_sha256=rec['selection_sha256'],
        caveats=['Recipe (architecture, epochs, threshold, TTA, weights) was selected on the original validation patients; their CV scores may be mildly optimistic (see by_original_split).',
                 'References include 93 coarse physician ellipses; Dice measures agreement with references, not diagnostic accuracy.',
                 'Each fold model is trained on ~4/5 of patients (fewer than the 146-patient deployment model), so CV slightly underestimates the deployed model.',
                 'HD95 in review-image pixels; screenshots have no pixel spacing.'])
    dump(OUT / 'cv_summary.json', summary)
    print('CV COMPLETE', json.dumps({k: summary[k] for k in ['dice_mean', 'dice_patient_mean', 'dice_patient_bootstrap_95', 'hd95_review_px_median', 'lesion_hit_rate']}), flush=True)


if __name__ == '__main__':
    main()
