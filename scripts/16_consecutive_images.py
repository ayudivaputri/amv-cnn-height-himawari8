# Extra consecutive image times for one case day (paper figure of 10-min consecutive CNN AMVs vs ERA5).
# Runs exactly the final chain of 08_tune_select.track_test_cases + 14_omb_era5.ours_all + omb on more
# middle images than the paper set (00:20-00:50): tracking (24 px, MERRA-2 first guess, dz_fg 0.75 km),
# CNN p15 template heights, final channel heights/dz, QI, JMA channel rules, B08 filters.
# Equal yield: the paper set cuts the QI-ranked vectors to JMA's count per channel over the whole case.
# For the extra times the same cut is applied as a frozen QI threshold per channel (lowest QI kept in
# omb_era5_ours_{case}.csv); no reference data are used for the selection.
# Check: the recomputed 00:20-00:50 vectors are compared with omb_era5_ours_{case}.csv.
# Usage: python 16_consecutive_images.py Nanmadol2022 2022-09-19 0010,0020,...,0140
# Output (new files only): intermediate/extra_slots/omb_era5_ours_{case}_{yyyymmdd}_slots.csv
import os
os.environ["CNN_PATCH"] = "15"
import sys
import importlib
from datetime import date
from multiprocessing import Pool
import numpy as np
import pandas as pd
import lightgbm as lgb
import config as C

t27 = importlib.import_module("14_omb_era5")
t26, app, qi_mod, r21 = t27.t26, t27.app, t27.qi_mod, t27.r21
t24 = importlib.import_module("07_amv_tuning_2021")
ts = importlib.import_module("tracking")
fix = importlib.import_module("cloud_mask")
r20 = importlib.import_module("cnn_inference")
ml = importlib.import_module("06_train_lightgbm")

case, day, slots = sys.argv[1], date.fromisoformat(sys.argv[2]), sys.argv[3].split(",")
H = t27.H
OUTD = C.INTER / "extra_slots"
os.makedirs(OUTD, exist_ok=True)
fout = OUTD / f"omb_era5_ours_{case}_{day:%Y%m%d}_slots.csv"
if fout.exists():
    sys.exit(f"exists {fout}")


def lgbm_cache(s):
    f = f"{ts.CACHE}/{case}_{day:%Y%m%d}_{s}.npz"
    if os.path.exists(f):
        return "cached"
    reg = lgb.Booster(model_file=str(fix.MODELS / "lgbm_day.txt"))
    clf = fix.cloud_mask_model()
    t = pd.Timestamp(f"{day} {s[:2]}:{s[2:]}")
    ds = app.load_image(case, t)
    cth = app.predict_map(reg, ds)
    lat2, _ = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
    cols = {bb: ds[bb].values.ravel() for bb in ml.BANDS + ["SAZ", "SOZ"]}
    cols["lat"] = lat2.ravel()
    pc = clf.predict(ml.features(pd.DataFrame(cols)), num_threads=fix.NT).reshape(lat2.shape)
    np.savez_compressed(f, cth=cth.astype(np.float16), pc=pc.astype(np.float16), bt13=ds.tbb_13.values.astype(np.float32))
    return "new"


mids = slots[1:-1]
for s in mids:
    print("LightGBM cache", s, lgbm_cache(s), flush=True)

# 1. tracking, as 08_tune_select.track_test_cases
ts.DZ_CROSS[case] = t24.DZ_FG
tasks = [(case, day, slots[k - 1:k + 2], H, "fg") for k in range(1, len(slots) - 1)]
with Pool(fix.NT) as pool:
    res = pool.map(ts.track, tasks)
a = pd.DataFrame([r for rs in res for r in rs]).reset_index(drop=True)
a["tpl_px"] = H
net, stats, patch = r20.load_net()
a["cth_cnn_km"] = r20.cnn_heights(net, stats, patch, case, a)
print("tracked", len(a), a.groupby(a.time.dt.strftime("%H:%M")).size().to_dict(), flush=True)

# 2. final heights, QI, rules and filters, as 14_omb_era5.ours_all
box = C.CASES[case]
a = a[a.lat.between(*box["lat"]) & a.lon.between(*box["lon"])].reset_index(drop=True)
out = []
for ch in ("B03", "B08", "B13"):
    b = a[a.channel == ch].reset_index(drop=True)
    if ch == "B03":
        z = b.cth_cnn_km.values - t27.B03_DZ
    else:
        b = pd.concat([b, t26.template_features(case, b)], axis=1)
        b["spread"] = b.z_q90 - b.z_q10
        hv, dz, dm, T = t27.CHOICE[ch]
        z = t26.height(b, hv) - dz
    b["p"] = app.merra_height_to_p(case, b.time.values, b.lat.values, b.lon.values, z)
    b = b.dropna(subset=["p"]).reset_index(drop=True)
    b["qi"] = qi_mod.quality_index(b, case)
    b = b[r21.rule(ch, b.p.values)]
    if ch != "B03":
        if dm:
            b = b[(b.p < 400) | (b.p > 700)]
        if T is not None:
            b = b[b.spread <= T]
    out.append(b)
a = pd.concat(out, ignore_index=True)

# 3. frozen equal-yield QI threshold from the paper set
ref = pd.read_csv(C.INTER / f"omb_era5_ours_{case}.csv", parse_dates=["time"])
thr = ref.groupby("channel").qi.min().to_dict()
print("QI thresholds", {k: round(v, 3) for k, v in thr.items()}, flush=True)
a = a[a.qi >= a.channel.map(thr)]
e = t27.Era5(case)
a = t27.omb(a, e).dropna(subset=["vd_b"])
a.to_csv(fout, index=False)

# 4. check against the paper set on the shared times
r = ref[ref.time.dt.date == day]
key = ["time", "channel", "row", "col"]
m = a.merge(r[key + ["vd_b"]], on=key, how="outer", suffixes=("", "_ref"), indicator=True)
print("check vs paper set (shared times):", m[m.time.isin(r.time.unique())]._merge.value_counts().to_dict(), flush=True)
both = m[m._merge == "both"]
print("  max |vd_b - vd_b_ref| on shared vectors:", round(float((both.vd_b - both.vd_b_ref).abs().max()), 4), flush=True)
for t, g in a.groupby(a.time.dt.strftime("%H:%M")):
    print(f"  {t}: N {len(g)}  RMSVD {np.sqrt((g.vd_b ** 2).mean()):.2f}  {g.channel.value_counts().to_dict()}", flush=True)
print("wrote", fout, flush=True)
