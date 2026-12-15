"""Image model for NTR on the imaging cohort, and clinical + image fusion.

No tumour masks exist, so the whole body cross-section is used.  Two approaches,
both with patient-level cross-validation:
  1. frozen ImageNet backbone features -> PCA + logistic regression
  2. ResNet-18 fine-tuned end to end
The clinical risk comes from the Stage-1 model, which never saw these patients.
"""
import json
import re

import joblib
import numpy as np
import torch
import torchvision
from PIL import Image
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from data import IMAGE_DIR, RESULTS, load_imaging
from train_clinical import metrics, prepare

SEED = 42
SIZE = 384
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
torch.manual_seed(SEED)


def crop_body(path):
    """Grayscale, keep the largest bright region (drops the CT table), pad square."""
    a = np.array(Image.open(path).convert("L"))
    lab, n = ndimage.label(ndimage.binary_opening(a > 30, iterations=3))
    if n:
        body = lab == 1 + np.argmax(ndimage.sum(np.ones_like(a), lab, range(1, n + 1)))
        rows, cols = np.where(ndimage.binary_fill_holes(body))
        a = a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    side = max(a.shape)
    canvas = np.zeros((side, side), np.uint8)
    top, left = (side - a.shape[0]) // 2, (side - a.shape[1]) // 2
    canvas[top:top + a.shape[0], left:left + a.shape[1]] = a
    return np.array(Image.fromarray(canvas).resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def load_images(patient_ids):
    wanted = set(patient_ids)
    images, owner = [], []
    for path in sorted(IMAGE_DIR.glob("*.jpg")):
        match = re.match(r"(\d+)-\d+\w*\.jpg", path.name)
        if match and int(match.group(1)) in wanted:
            images.append(crop_body(path))
            owner.append(int(match.group(1)))
    return torch.from_numpy(np.stack(images)), np.array(owner)


def to_input(batch):
    x = batch.to(DEVICE).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
    return v2.functional.normalize(x, MEAN, STD)


@torch.inference_mode()
def extract(images, owner, patient_ids, name):
    weights = torchvision.models.get_model_weights(name).DEFAULT
    net = torchvision.models.get_model(name, weights=weights)
    if name.startswith("resnet"):
        net.fc = torch.nn.Identity()
    else:
        net.classifier[-1] = torch.nn.Identity()
    net.eval().to(DEVICE)
    feats = torch.cat([net(to_input(images[k:k + 8])).flatten(1).cpu()
                       for k in range(0, len(images), 8)]).numpy()
    # one vector per patient: mean and max over that patient's phases
    return np.stack([np.concatenate([feats[owner == p].mean(0), feats[owner == p].max(0)])
                     for p in patient_ids])


def head():
    return make_pipeline(StandardScaler(), PCA(32, random_state=SEED),
                         LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cv_frozen(feats, clin, y, repeats=10, make_head=None):
    make_head = make_head or head
    """Image-only and nested-stacked fusion predictions (out-of-fold)."""
    img_p, fus_p = np.zeros(len(y)), np.zeros(len(y))
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(feats, y):
            inner = np.zeros(len(tr))
            for a, b in StratifiedKFold(4, shuffle=True, random_state=r).split(feats[tr], y[tr]):
                m = make_head().fit(feats[tr][a], y[tr][a])
                inner[b] = m.decision_function(feats[tr][b])
            model = make_head().fit(feats[tr], y[tr])
            test_score = model.decision_function(feats[te])
            stack = LogisticRegression(C=1.0).fit(np.c_[clin[tr], inner], y[tr])
            img_p[te] += model.predict_proba(feats[te])[:, 1]
            fus_p[te] += stack.predict_proba(np.c_[clin[te], test_score])[:, 1]
    return img_p / repeats, fus_p / repeats


class Slices(Dataset):
    def __init__(self, images, labels, augment):
        self.images, self.labels = images, labels
        self.aug = v2.Compose([
            v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            v2.ColorJitter(brightness=0.15, contrast=0.15),
        ]) if augment else None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, k):
        x = self.images[k].unsqueeze(0)
        if self.aug:
            x = self.aug(x)
        return x.squeeze(0), self.labels[k]


def cv_finetune(images, owner, patient_ids, y, epochs=8):
    label_of = dict(zip(patient_ids, y))
    ids = np.array(patient_ids)
    out = np.zeros(len(y))
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(ids, y)):
        mask = np.isin(owner, ids[tr])
        labels = torch.tensor([label_of[p] for p in owner[mask]], dtype=torch.float32)
        loader = DataLoader(Slices(images[mask], labels, True), batch_size=16, shuffle=True,
                            drop_last=True)
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        net.fc = torch.nn.Linear(net.fc.in_features, 1)
        net.to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=epochs * len(loader))
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=(1 - labels.mean()) / labels.mean())
        net.train()
        for _ in range(epochs):
            for x, t in loader:
                loss = loss_fn(net(to_input(x)).squeeze(1), t.to(DEVICE))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        net.eval()
        with torch.inference_mode():
            for k in te:
                x = images[owner == ids[k]]
                out[k] = torch.sigmoid(net(to_input(x))).mean().item()
        print(f"  fold {fold + 1}: AUC {roc_auc_score(y[te], out[te]):.3f}", flush=True)
    return out


def paired_delta(y, p_new, p_old, n_boot=2000):
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(n_boot):
        k = rng.integers(0, len(y), len(y))
        if 0 < y[k].sum() < len(k):
            deltas.append(roc_auc_score(y[k], p_new[k]) - roc_auc_score(y[k], p_old[k]))
    return {"delta_auc": float(roc_auc_score(y, p_new) - roc_auc_score(y, p_old)),
            "ci": [float(v) for v in np.percentile(deltas, [2.5, 97.5])]}


def main():
    d = load_imaging()
    d = d[d.ntr.notna()].reset_index(drop=True)
    images, owner = load_images(d.patient_id)
    d = d[d.patient_id.isin(owner)].reset_index(drop=True)
    ids, y = d.patient_id.to_numpy(), d.ntr.to_numpy().astype(int)
    print(f"{len(d)} patients, {y.sum()} NTR events, {len(images)} images", flush=True)

    clinical = joblib.load(RESULTS / "clinical_full.joblib")
    p_clin = clinical["model"].predict_proba(prepare(d, clinical["features"]))[:, 1]
    report = {"n": len(d), "events": int(y.sum()), "images": len(images),
              "clinical_only": metrics(y, p_clin)}
    preds = {"patient_id": ids, "ntr": y, "clinical": p_clin}

    for name in ["resnet50", "convnext_tiny"]:
        feats = extract(images, owner, ids, name)
        p_img, p_fus = cv_frozen(feats, logit(p_clin), y)
        report[f"frozen_{name}"] = {
            "image_only": metrics(y, p_img),
            "clinical_plus_image": metrics(y, p_fus),
            "fusion_minus_clinical": paired_delta(y, p_fus, p_clin)}
        preds[f"{name}_image"], preds[f"{name}_fusion"] = p_img, p_fus
        print(name, "image", round(roc_auc_score(y, p_img), 3),
              "fusion", round(roc_auc_score(y, p_fus), 3), flush=True)

    p_ft = cv_finetune(images, owner, ids, y)
    report["finetuned_resnet18"] = {
        "image_only": metrics(y, p_ft), "auprc": float(average_precision_score(y, p_ft))}
    preds["resnet18_finetuned"] = p_ft

    import pandas as pd
    pd.DataFrame(preds).to_csv(RESULTS / "imaging_predictions.csv", index=False)
    (RESULTS / "image_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
