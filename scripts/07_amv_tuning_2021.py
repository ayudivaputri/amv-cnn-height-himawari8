# AMVs for the 2021 tuning periods with exactly the processing chain of the cases, so that every parameter
# can be chosen on 2021 and Baiu 2018 / Nanmadol 2022 become pure test cases.
#  1. LightGBM cloud-top height + cloud probability for every middle image (tracking cache)
#  2. tracking with the MERRA-2 first-guess search (+-8 px) for template sizes 16 and 24 px (the two sizes
#     chosen in the cases; the size itself is chosen on the tuning periods in the next step)
#     first-guess level = LightGBM height - 0.75 km (dz of the final CNN configuration)
#  3. CNN p15 template heights (cnn_inference.cnn_heights)
# Pressure and QI stored here use LightGBM height - 0.75 km; they are recomputed per dz in the tuning step.
# Images: HSD converted to the P-Tree layout (tuning2021/himawari), domain 20-42N 128-145E.
# Output: intermediate/amv_day_final_{period}_{h}px.csv, intermediate/amv_day_cnn_p15_{period}_{h}px.csv
import os
os.environ["CNN_PATCH"] = "15"
import importlib
from datetime import date, timedelta
from multiprocessing import Pool
import pandas as pd
import config as C

# the tuning periods behave like cases for every shared function (in-place, so modules that imported the
# dictionaries by name see them too); C.CASES itself is left unchanged in config.py
C.CASES.update(C.TUNE_CASES)
C.DAY_DIRS.update({p: C.TUNE_HIMAWARI for p in C.TUNE_CASES})
C.CASE_DAYS = dict(C.TUNE_DAYS)               # build_cache loops over C.CASE_DAYS: tuning periods only
app = importlib.import_module("height_tools")
fix = importlib.import_module("cloud_mask")
qi_mod = importlib.import_module("quality_index")
ts = importlib.import_module("tracking")
DZ_FG = 0.75
TEMPLATES = [16, 24]
ts.DZ_CROSS.update({p: DZ_FG for p in C.TUNE_CASES})


def days(p):
    a, b = (date.fromisoformat(x) for x in C.TUNE_DAYS[p])
    while a <= b:
        yield a
        a += timedelta(days=1)


def main():
    print("1. LightGBM map cache", flush=True)
    ts.build_cache()
    for p in C.TUNE_CASES:
        for h in TEMPLATES:
            f = C.INTER / f"amv_day_final_{p}_{h}px.csv"
            if f.exists():
                print("exists", f, flush=True)
                continue
            tasks = [(p, d, C.DAY_SLOTS[k - 1:k + 2], h, "fg") for d in days(p) for k in range(1, len(C.DAY_SLOTS) - 1)]
            with Pool(fix.NT) as pool:
                res = pool.map(ts.track, tasks)
            amv = pd.DataFrame([r for rs in res for r in rs]).reset_index(drop=True)
            amv["tpl_px"] = h
            amv["p"] = app.merra_height_to_p(p, amv.time.values, amv.lat.values, amv.lon.values, amv.cth_km.values - DZ_FG)
            amv["qi"] = qi_mod.quality_index(amv, p)
            amv.to_csv(f, index=False)
            print(f"2. {p} {h} px: {len(amv)} AMVs {amv.channel.value_counts().to_dict()}", flush=True)
    r20 = importlib.import_module("cnn_inference")
    net, stats, patch = r20.load_net()
    for p in C.TUNE_CASES:
        for h in TEMPLATES:
            f = C.INTER / f"amv_day_cnn_p15_{p}_{h}px.csv"
            if f.exists():
                print("exists", f, flush=True)
                continue
            a = pd.read_csv(C.INTER / f"amv_day_final_{p}_{h}px.csv", parse_dates=["time"])
            a["cth_cnn_km"] = r20.cnn_heights(net, stats, patch, p, a)
            a.to_csv(f, index=False)
            d = (a.cth_cnn_km - a.cth_km).dropna()
            print(f"3. {p} {h} px: CNN height for {a.cth_cnn_km.notna().sum()}/{len(a)} AMVs; CNN - LightGBM "
                  f"mean {d.mean():.2f} km, median abs {d.abs().median():.2f} km; "
                  f"median CNN height by channel {a.groupby('channel').cth_cnn_km.median().round(2).to_dict()}",
                  flush=True)


if __name__ == "__main__":
    main()
