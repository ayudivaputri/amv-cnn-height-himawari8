# Export compact data sets for the manuscript figures (final configuration chosen on 2021).
#  paper/final_vectors.csv  : sonde-collocated equal-yield vectors, JMA and ours, all four sets
#  paper/cnn_val.csv        : 2021 validation profiles: CALIPSO top, CNN, LightGBM, category, BT13
#  paper/example_*.npz      : one Nanmadol slot for the method figure (B13, CNN height, cloud prob, AMVs)
#  paper/sites.csv          : radiosonde site positions
import os
os.environ["CNN_PATCH"] = "15"
import importlib
import numpy as np
import pandas as pd
import config as C

t26 = importlib.import_module("09_tune_midlevel")
t25, irw, r20, ts = t26.t25, t26.irw, t26.r20, t26.ts
H, B03_DZ = 24, 0.75
CHOICE = {"B08": ("max", 1.75, True, 6.0), "B13": ("max", 2.0, False, None)}
JMA_CH = {242: "B03", 250: "B08", 252: "B13"}
OUT = C.TEST / "output" / "paper"
OUT.mkdir(exist_ok=True)
COLS = ["set", "method", "channel", "time", "lat", "lon", "p", "u", "v", "u_raob", "v_raob", "sid", "dist_km",
        "vd", "spd_bias", "p_bestfit", "constrained", "dp", "layer"]


def main():
    old = pd.read_pickle(C.TUNE_ROOT / "tune_select_store.pkl")
    store = pd.read_pickle(C.TUNE_ROOT / "midlevel_store_dz3.pkl")
    allv, sites = [], []
    for s in t25.SETS:
        raob = pd.read_csv(C.INTER / f"raob_{s}.csv", parse_dates=["cycle", "launch"])
        r0 = raob[raob.cycle.dt.hour == 0]
        sites.append(r0.groupby("sid")[["lat", "lon"]].median().assign(set=s).reset_index())
        j = pd.read_csv(C.INTER / f"amv_jma_{s}.csv", parse_dates=["cycle", "time"])
        j = j[j.cycle.dt.hour == 0].assign(channel=lambda x: x.typ.map(JMA_CH))
        jev = irw.evaluate(j, raob, "JMA").dropna(subset=["vd"])
        n = jev.channel.value_counts().to_dict()
        ours = pd.concat([old[(s, H, "B03", B03_DZ)].head(n.get("B03", 0))]
                         + [t26.post(store[(s, ch, h, dz)], dm, T).head(n.get(ch, 0)) for ch, (h, dz, dm, T) in CHOICE.items()])
        for name, df in (("JMA", jev), ("ours", ours)):
            d = df.assign(set=s, method=name)
            allv.append(d[COLS])
        print(s, "done", flush=True)
    pd.concat(allv).to_csv(OUT / "final_vectors.csv", index=False)
    pd.concat(sites).to_csv(OUT / "sites.csv", index=False)

    # CNN validation (2021)
    ml = importlib.import_module("06_train_lightgbm")
    df = ml.load()
    va = df[df.split == "validation"][["idx", "cth_km", "category", "tbb_13", "lat", "lon", "time"]]
    for tag, col in (("p15", "pred_p15"), ("lgbm", None)):
        p = pd.read_csv(f"{ml.ML}/pred_val_{tag}.csv")
        c = [x for x in p.columns if x.startswith("pred")][0]
        va = va.merge(p[["idx", c]].rename(columns={c: f"pred_{tag}"}), on="idx", how="left")
    va.to_csv(OUT / "cnn_val.csv", index=False)
    print("cnn_val", len(va), df.split.value_counts().to_dict(), pd.to_datetime(df.time).dt.year.value_counts().sort_index().to_dict(), flush=True)

    # method example: Nanmadol 2022-09-17 00:30
    s, t = "Nanmadol2022", pd.Timestamp("2022-09-17 00:30")
    mp = np.load(f"{r20.CACHE}/{s}_{t:%Y%m%d}_{t:%H%M}.npz")["cth"].astype(np.float32)
    c = np.load(f"{ts.CACHE}/{s}_{t:%Y%m%d}_{t:%H%M}.npz")
    ds = importlib.import_module("height_tools").load_image(s, t)
    np.savez_compressed(OUT / "example_nanmadol.npz", cth=mp, pc=c["pc"].astype(np.float32), bt13=c["bt13"].astype(np.float32),
                        lat=ds.latitude.values, lon=ds.longitude.values, alb03=ds["albedo_03"].values.astype(np.float32))
    a = pd.read_csv(C.INTER / f"omb_era5_ours_{s}.csv", parse_dates=["time"])
    a[a.time.between(t - pd.Timedelta("1min"), t + pd.Timedelta("1min"))].to_csv(OUT / "example_amv.csv", index=False)
    a = pd.read_csv(C.INTER / f"amv_day_cnn_p15_{s}_{H}px.csv", parse_dates=["time"])
    a[a.time.between(t - pd.Timedelta("1min"), t + pd.Timedelta("1min"))].to_csv(OUT / "example_amv_raw.csv", index=False)
    print("example done", flush=True)


if __name__ == "__main__":
    main()
