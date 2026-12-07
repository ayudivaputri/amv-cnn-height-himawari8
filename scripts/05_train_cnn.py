# Ablation step 2: patch-CNN cloud-top height (daytime), direct height target, single-value Huber head.
#   --patch 15  : 15 x 15 px context around the CALIPSO pixel (main configuration)
#   --patch 1   : centre pixel only, same network depth (= MLP); isolates the effect of spatial context
# Inputs: 16 AHI bands (normalised with training statistics) + cos(SAZ), cos(SOZ), latitude.
# Model choice and early stopping on 2021 only. Output: models/cnn_day_p{patch}.pt, tables/ml_day_scores.csv
import argparse
import importlib
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

base = importlib.import_module("06_train_lightgbm")
ML = base.ML


class Net(nn.Module):
    def __init__(self, patch, nb=16, ng=3, w=64):
        super().__init__()
        k = 3 if patch > 1 else 1
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2), nn.BatchNorm2d(cout), nn.GELU())
        self.stem = block(nb, w)
        self.res = nn.ModuleList([nn.Sequential(block(w, w), block(w, w)) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(2 * w + ng, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, g):
        h = self.stem(x)
        for r in self.res:
            h = h + r(h)
        c = h.shape[-1] // 2
        z = torch.cat([h.mean((2, 3)), h[:, :, c, c], g], 1)   # context mean + centre-pixel features
        return self.head(z).squeeze(1)


def tensors(df, patches, patch, stats=None):
    c, r = patches.shape[-1] // 2, patch // 2
    x = np.asarray(patches[df.idx.values][:, :, c - r:c + r + 1, c - r:c + r + 1], dtype=np.float32)
    if stats is None:
        stats = (np.nanmean(x, (0, 2, 3)), np.nanstd(x, (0, 2, 3)))
    x = (x - stats[0][None, :, None, None]) / stats[1][None, :, None, None]
    x = np.nan_to_num(x, nan=0.0)
    g = np.stack([np.cos(np.deg2rad(df.SAZ)), np.cos(np.deg2rad(df.SOZ)), df.lat / 45.0], 1).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(g), torch.tensor(df.cth_km.values, dtype=torch.float32), stats


def predict(net, x, g, dev, bs=4096):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(net(x[i:i + bs].to(dev), g[i:i + bs].to(dev)).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=15)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=1024)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    df = base.load()
    patches = np.load(f"{ML}/patches_day.npy", mmap_mode="r")
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    xtr, gtr, ytr, stats = tensors(tr, patches, a.patch)
    xva, gva, yva, _ = tensors(va, patches, a.patch, stats)
    print(f"train {len(ytr)}, validation {len(yva)}, input {tuple(xtr.shape[1:])}")

    net = Net(a.patch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = a.epochs * (len(ytr) // a.bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    loss_fn = nn.HuberLoss(delta=1.0)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    best, best_state, bad = np.inf, None, 0
    for ep in range(a.epochs):
        net.train()
        t0 = time.time()
        perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), a.bs):
            j = perm[i:i + a.bs]
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = loss_fn(net(xtr[j].to(dev, non_blocking=True), gtr[j].to(dev)), ytr[j].to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        mae = np.abs(predict(net, xva, gva, dev) - yva.numpy()).mean()
        print(f"epoch {ep + 1:2d}  val MAE {mae:.3f} km  ({time.time() - t0:.0f} s)", flush=True)
        if mae < best - 1e-3:
            best, bad = mae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                print("early stop")
                break
    net.load_state_dict(best_state)
    base.MODELS.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "stats": stats, "patch": a.patch}, base.MODELS / f"cnn_day_p{a.patch}.pt")
    p = predict(net, xva, gva, dev)
    name = "patch-CNN 15x15" if a.patch > 1 else "MLP (centre pixel, same net)"
    if a.patch not in (1, 15):
        name = f"patch-CNN {a.patch}x{a.patch}"
    t = base.scores(yva.numpy(), p, va, name)
    base.append_scores(t)
    print(t.round(3).to_string(index=False))
    pd.DataFrame({"idx": va.idx, "cth_km": va.cth_km, f"pred_p{a.patch}": p}).to_csv(f"{ML}/pred_val_p{a.patch}.csv", index=False)


if __name__ == "__main__":
    main()
