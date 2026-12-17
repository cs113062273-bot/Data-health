"""CT 原圖深度特徵對 NTR 的最後一次檢驗。

腫瘤裁切（v3 分割，沒看過該病人）→ 凍結的 ImageNet 骨幹（ResNet50、ConvNeXt-T）→ 病人層級平均嵌入
→ 影像組內重複 5-fold×20：訓練折內做 PCA(k) + Cox，疊在大族群臨床集成風險上，比較 C-index。
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch, torchvision
import torch.nn.functional as F
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "fusion"))
import imaging_fusion as IF  # noqa: E402

OUT = ROOT / "results" / "best"
SEG = IF.SEG
dev = "cuda"


def crops(X, M, idx, margin=0.3, size=224):
    out = []
    for i in idx:
        r, c = np.where(M[i])
        h, w = r.max() - r.min() + 1, c.max() - c.min() + 1
        s = int(max(h, w) * (1 + 2 * margin)); s = max(s, 48)
        cy, cx = (r.min() + r.max()) // 2, (c.min() + c.max()) // 2
        y0, x0 = max(0, min(512 - s, cy - s // 2)), max(0, min(512 - s, cx - s // 2))
        a = torch.from_numpy(X[i, y0:y0 + s, x0:x0 + s]).float().div(255)[None, None]
        out.append(F.interpolate(a, size=(size, size), mode="bilinear", align_corners=False)[0])
    return torch.stack(out).repeat(1, 3, 1, 1)


def embed(name, x):
    if name == "resnet50":
        m = torchvision.models.resnet50(); m.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")); m.fc = torch.nn.Identity()
    else:
        m = torchvision.models.convnext_tiny(); m.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth")); m.classifier[2] = torch.nn.Identity()
    m = m.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)
    feats = []
    with torch.no_grad():
        for b in range(0, len(x), 32):
            feats.append(m(((x[b:b + 32].to(dev)) - mean) / std).cpu().numpy())
    return np.vstack(feats)


def run_cv(s, emb_cols, k, n_rep=20, add_r=True, pen=0.1):
    oofs, cs = [], []
    for r in range(n_rep):
        oof = np.zeros(len(s))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=IF.SEED + r).split(s, s.E):
            cols = ["_r"] if add_r else []
            A, B = s.iloc[tr].copy(), s.iloc[te].copy()
            if emb_cols is not None:
                mu, sd = A[emb_cols].mean(), A[emb_cols].std().replace(0, 1)
                p = PCA(k, random_state=0).fit(((A[emb_cols] - mu) / sd).values)
                za = p.transform(((A[emb_cols] - mu) / sd).values); zb = p.transform(((B[emb_cols] - mu) / sd).values)
                z_sd = za.std(0)
                for j in range(k):
                    A[f"pc{j}"] = za[:, j] / z_sd[j]; B[f"pc{j}"] = zb[:, j] / z_sd[j]
                cols += [f"pc{j}" for j in range(k)]
            m = CoxPHFitter(penalizer=pen).fit(A[["T", "E"] + cols], "T", "E")
            oof[te] = m.predict_log_partial_hazard(B[cols]).values
        oofs.append(oof); cs.append(concordance_index(s["T"], -oof, s["E"]))
    return np.array(cs), np.mean(oofs, 0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    meta = pd.read_csv(SEG / "meta.csv", dtype={"patient": str}); meta["pid"] = meta.patient.astype(int)
    X = np.load(SEG / "images.npy"); M = np.load(SEG / "pred_v3.npy") > 127
    ok = np.where(meta.is_source.values & (M.reshape(len(M), -1).sum(1) >= IF.M14.MIN_PX))[0]
    print("source images with mask:", len(ok), "patients:", meta.pid.iloc[ok].nunique(), flush=True)
    x = crops(X, M, ok)
    q = IF.imaging_clinical(); risks = IF.clinical_risks(q)
    clin = IF.M14.load_clinical()
    base = clin[["pid", "t", "ntr"]].merge(risks[["pid", "集成（Cox、RSF、GB）"]], on="pid").merge(q[["pid", "milan_in"]], on="pid")
    base = base[base.t.notna() & (base.t > 0)].rename(columns={"t": "T", "ntr": "E", "集成（Cox、RSF、GB）": "_r"})
    base["_r"] = IF.zscore(base["_r"])
    rows = []
    for bb in ("resnet50", "convnext_tiny"):
        e = embed(bb, x)
        cols = [f"e{j}" for j in range(e.shape[1])]
        pe = pd.DataFrame(e, columns=cols); pe["pid"] = meta.pid.values[ok]
        pe = pe.groupby("pid", as_index=False).mean()
        d = base.merge(pe, on="pid").reset_index(drop=True)
        for sub_name, sub in [("全部", d), ("Milan 內", d[d.milan_in].reset_index(drop=True))]:
            c0, o0 = run_cv(sub, None, 0)
            print(f"{bb} {sub_name} n={len(sub)} ev={int(sub.E.sum())} 臨床 C={c0.mean():.3f}", flush=True)
            rows.append(dict(backbone=bb, cohort=sub_name, n=len(sub), events=int(sub.E.sum()), design="臨床集成", k=0, c=c0.mean(), gain=0.0, ci="", pos=""))
            for k in (2, 5, 10):
                c1, o1 = run_cv(sub, cols, k)
                ci = IF.boot_c(sub, o1, o0, 1000)
                rows.append(dict(backbone=bb, cohort=sub_name, n=len(sub), events=int(sub.E.sum()), design="臨床＋影像嵌入", k=k, c=c1.mean(), gain=c1.mean() - c0.mean(), ci="%+.3f 至 %+.3f" % ci, pos=f"{int((c1 > c0).sum())}/20"))
                print(f"  +emb k={k}: C={c1.mean():.3f} gain={c1.mean()-c0.mean():+.3f} CI {ci} pos={(c1>c0).sum()}/20", flush=True)
            c2, _ = run_cv(sub, cols, 5, add_r=False)
            rows.append(dict(backbone=bb, cohort=sub_name, n=len(sub), events=int(sub.E.sum()), design="只用影像嵌入", k=5, c=c2.mean(), gain=np.nan, ci="", pos=""))
            print(f"  image only k=5: C={c2.mean():.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "img_embed.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
