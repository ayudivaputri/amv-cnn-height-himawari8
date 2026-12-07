# Module: CNN cloud-top height on full images.
#   load_net     : loads the CALIPSO-trained patch CNN (05_train_cnn.py)
#   image_inputs : normalised input bands and geometry of one image
#   full_map     : CNN height for every pixel. The convolutional trunk runs once over the whole image, the
#                  15 x 15 context mean is a moving average of the feature map, and the head is applied per
#                  pixel, which equals cutting a 15 x 15 patch around every pixel.
#   cnn_heights  : CNN template heights of a set of AMVs (maps are cached per image in CACHE)
# Set CNN_PATCH=15 (default) for the patch CNN used in the manuscript.
import importlib
import os
import numpy as np
import torch
import torch.nn.functional as F

base = importlib.import_module("06_train_lightgbm")
cnn = importlib.import_module("05_train_cnn")
app = importlib.import_module("height_tools")
fix = importlib.import_module("cloud_mask")
ts = importlib.import_module("tracking")
torch.set_num_threads(fix.NT)
PATCH = int(os.environ.get("CNN_PATCH", 15))     # 15 = patch-CNN, 1 = same net on the centre pixel
TAG = f"p{PATCH}"
CACHE = f"{base.ML}/map_cache_cnn_{TAG}"


def load_net():
    ck = torch.load(base.MODELS / f"cnn_day_{TAG}.pt", weights_only=False)
    net = cnn.Net(ck["patch"])
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck["stats"], ck["patch"]


def image_inputs(ds, stats):
    x = np.stack([ds[b].values for b in base.BANDS]).astype(np.float32)
    x = (x - stats[0][:, None, None]) / stats[1][:, None, None]
    x = np.nan_to_num(x, nan=0.0)
    ny, nx = x.shape[1:]
    lat2 = np.repeat(ds.latitude.values[:, None], nx, 1)
    g = np.stack([np.cos(np.deg2rad(ds.SAZ.values)), np.cos(np.deg2rad(ds.SOZ.values)), lat2 / 45.0]).astype(np.float32)
    return x, np.nan_to_num(g)


def full_map(net, x, g, patch, chunk=200000):
    with torch.no_grad():
        h = net.stem(torch.from_numpy(x)[None])
        for r in net.res:
            h = h + r(h)
        m = F.avg_pool2d(h, patch, stride=1, padding=patch // 2, count_include_pad=False)
        z = torch.cat([m, h, torch.from_numpy(g)[None]], 1)[0]
        nc, ny, nx = z.shape
        z = z.reshape(nc, -1).T
        out = torch.cat([net.head(z[i:i + chunk]).squeeze(1) for i in range(0, len(z), chunk)])
    return out.reshape(ny, nx).numpy()


def cnn_heights(net, stats, patch, case, a):
    os.makedirs(CACHE, exist_ok=True)
    out = np.full(len(a), np.nan)
    for t, g in a.groupby("time"):
        f = f"{CACHE}/{case}_{t:%Y%m%d}_{t:%H%M}.npz"
        if os.path.exists(f):
            mp = np.load(f)["cth"].astype(np.float32)
        else:
            ds = app.load_image(case, t)
            mp = full_map(net, *image_inputs(ds, stats), patch)
            np.savez_compressed(f, cth=mp.astype(np.float16))
        c = np.load(f"{ts.CACHE}/{case}_{t:%Y%m%d}_{t:%H%M}.npz")
        pc, bt = c["pc"].astype(np.float32), c["bt13"]
        for k, r in zip(g.index, g.itertuples(index=False)):
            h = int(r.tpl_px)
            out[k] = ts.tpl_height(mp, pc, bt, int(r.row) - h // 2, int(r.col) - h // 2, h, r.channel)
    return out
