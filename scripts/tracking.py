# Module: AMV tracking with a MERRA-2 first guess.
#   track       : normalised cross-correlation tracking of one image triplet (t-10, t, t+10 min). A template
#                 centred on a grid point is matched forward and backward; the search window is centred on
#                 the displacement predicted by the MERRA-2 wind at the first-guess height of the template.
#                 The vector is the mean of the two displacements and is kept only when both correlations
#                 exceed config.MIN_CORR and the two displacements agree.
#   build_cache : per-image LightGBM cloud-top height and cloud probability used for the first guess
#   tpl_height  : template height from the coldest 25 % of cloudy pixels
#   score       : radiosonde scores of a set of AMVs
import importlib
import os
from datetime import date, timedelta
import cv2
import numpy as np
import pandas as pd
import lightgbm as lgb
import config as C

app = importlib.import_module("height_tools")
fix = importlib.import_module("cloud_mask")
qi_mod = importlib.import_module("quality_index")
SEARCHES = {"wide": 32, "fg": 8}
DZ_CROSS = {"Baiu2018": 0.75, "Nanmadol2022": 1.25}
CACHE = f"{importlib.import_module('06_train_lightgbm').ML}/map_cache"
R_EARTH = 6371.0e3


def build_cache():
    """ML cloud-top height and cloud probability for every middle image (computed once)."""
    os.makedirs(CACHE, exist_ok=True)
    reg = lgb.Booster(model_file=str(fix.MODELS / "lgbm_day.txt"))
    clf = fix.cloud_mask_model()
    ml = importlib.import_module("06_train_lightgbm")
    for case, (a, b) in C.CASE_DAYS.items():
        d, end = date.fromisoformat(a), date.fromisoformat(b)
        while d <= end:
            for s in C.DAY_SLOTS[1:-1]:
                f = f"{CACHE}/{case}_{d:%Y%m%d}_{s}.npz"
                if os.path.exists(f):
                    continue
                t = pd.Timestamp(f"{d} {s[:2]}:{s[2:]}")
                ds = app.load_image(case, t)
                cth = app.predict_map(reg, ds)
                lat2, _ = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
                cols = {bb: ds[bb].values.ravel() for bb in ml.BANDS + ["SAZ", "SOZ"]}
                cols["lat"] = lat2.ravel()
                pc = clf.predict(ml.features(pd.DataFrame(cols)), num_threads=fix.NT).reshape(lat2.shape)
                np.savez_compressed(f, cth=cth.astype(np.float16), pc=pc.astype(np.float16), bt13=ds.tbb_13.values.astype(np.float32))
            d += timedelta(days=1)


def tpl_height(cth, pc, bt, r0, c0, h, ch):
    sl = (slice(r0, r0 + h), slice(c0, c0 + h))
    z, b, ok = cth[sl].astype(np.float32).ravel(), bt[sl].ravel(), pc[sl].ravel() >= 0.5
    ok &= np.isfinite(z) & np.isfinite(b)
    if ok.sum() < 4:
        return np.nan
    z, b = z[ok], b[ok]
    if ch == "B03":
        low = z[z < 4.0]
        return np.median(low) if low.size >= 0.1 * h * h else np.median(z)
    return np.median(z[np.argsort(b)[: max(1, z.size // 4)]])


def match(img, tpl, r0, c0, dr0, dc0, rad):
    h = tpl.shape[0]
    rs, cs = r0 + dr0 - rad, c0 + dc0 - rad
    if rs < 0 or cs < 0:
        return None
    win = img[rs:rs + h + 2 * rad, cs:cs + h + 2 * rad]
    if win.shape != (h + 2 * rad,) * 2 or not np.isfinite(win).all():
        return None
    cc = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    i, j = np.unravel_index(np.argmax(cc), cc.shape)
    if i in (0, cc.shape[0] - 1) or j in (0, cc.shape[1] - 1):
        return None
    par = lambda a, b, c: 0.0 if (a - 2 * b + c) == 0 else 0.5 * (a - c) / (a - 2 * b + c)
    return (i + par(cc[i - 1, j], cc[i, j], cc[i + 1, j]) - rad + dr0,
            j + par(cc[i, j - 1], cc[i, j], cc[i, j + 1]) - rad + dc0, float(cc[i, j]))


def track(args):
    case, d, slots, h, search = args
    trk = importlib.import_module("himawari_image")
    imgs = [trk.load(case, d, s) for s in slots]
    if any(x is None for x in imgs):
        return []
    prev, mid, nxt = imgs
    t = pd.Timestamp(f"{d} {slots[1][:2]}:{slots[1][2:]}")
    cache = np.load(f"{CACHE}/{case}_{d:%Y%m%d}_{slots[1]}.npz")
    cth, pc, bt = cache["cth"], cache["pc"], cache["bt13"]
    lat, lon = mid["lat"], mid["lon"]
    dlat, dlon = float(lat[1] - lat[0]), float(lon[1] - lon[0])
    ny, nx = len(lat), len(lon)
    rad = SEARCHES[search]
    margin = 40                                   # identical target grid for every configuration
    step = C.GRID_STEP_PX
    targets = []
    for ch, var in C.TRACK_CHANNELS.items():
        for rc in range(margin, ny - margin, step):
            for ccen in range(margin, nx - margin, step):
                r0, c0 = rc - h // 2, ccen - h // 2
                tpl = mid[var][r0:r0 + h, c0:c0 + h]
                if not np.isfinite(tpl).all() or tpl.std() < C.MIN_CONTRAST[var]:
                    continue
                if var.startswith("albedo") and np.nanmax(mid["SOZ"][r0:r0 + h, c0:c0 + h]) > C.MAX_SZA_VIS:
                    continue
                z = tpl_height(cth, pc, bt, r0, c0, h, ch)
                targets.append((ch, var, rc, ccen, r0, c0, z))
    if not targets:
        return []
    tg = pd.DataFrame(targets, columns=["channel", "var", "row", "col", "r0", "c0", "cth_km"])
    tg["lat"] = lat[tg.row]
    tg["lon"] = lon[tg.col]
    tg["time"] = t
    tg["p_fg"] = app.merra_height_to_p(case, tg.time.values, tg.lat.values, tg.lon.values, tg.cth_km.values - DZ_CROSS[case])
    ufg, vfg = qi_mod.merra_wind(case, tg.time.values, tg.lat.values, tg.lon.values, tg.p_fg.values)
    rows = []
    for k, r in enumerate(tg.itertuples(index=False)):
        kx = np.deg2rad(dlon) * R_EARTH * np.cos(np.deg2rad(r.lat)) / C.DT_S
        ky = np.deg2rad(dlat) * R_EARTH / C.DT_S
        if search == "fg":
            if not (np.isfinite(ufg[k]) and np.isfinite(vfg[k])):
                continue
            dr0, dc0 = int(round(vfg[k] / ky)), int(round(ufg[k] / kx))
        else:
            dr0 = dc0 = 0
        tpl = mid[r.var][r.r0:r.r0 + h, r.c0:r.c0 + h]
        fw = match(nxt[r.var], tpl, r.r0, r.c0, dr0, dc0, rad)
        bw = match(prev[r.var], tpl, r.r0, r.c0, -dr0, -dc0, rad)
        if fw is None or bw is None or min(fw[2], bw[2]) < C.MIN_CORR:
            continue
        uf, vf, ub, vb = fw[1] * kx, fw[0] * ky, -bw[1] * kx, -bw[0] * ky
        u, v = 0.5 * (uf + ub), 0.5 * (vf + vb)
        spd, dv = float(np.hypot(u, v)), float(np.hypot(uf - ub, vf - vb))
        if dv > C.MAX_CONSIST or dv > max(0.3 * spd, 1.0):
            continue
        rows.append(dict(case=case, time=t, channel=r.channel, row=r.row, col=r.col, lat=r.lat, lon=r.lon,
                         u=u, v=v, speed=spd, u_fw=uf, v_fw=vf, u_bw=ub, v_bw=vb, cth_km=r.cth_km))
    return rows


def score(df):
    w = df.dropna(subset=["vd"])
    return dict(N=len(w), MVD=w.vd.mean(), RMSVD=np.sqrt((w.vd ** 2).mean()), speed_bias=w.spd_bias.mean(),
                frac_constrained=w.constrained.mean())
