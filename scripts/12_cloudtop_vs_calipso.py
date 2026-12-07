# Physical IR-window (IRW) cloud-top height at the 2021 CALIPSO validation pixels, for comparison with the
# B13 curve, LightGBM and the CNN (paper section 4.1). Same IRW rule as the AMV pipeline (irw_height.ir_window):
# pixel B13 brightness temperature matched to the MERRA-2 temperature profile (nearest grid point, linear in time
# between the 3-hourly fields), pressure converted to height with the MERRA-2 geopotential height (log-p).
# Only days with MERRA-2 on disk (2021 tuning periods). New output only: output/paper/irw_calipso_val.csv
import importlib
import numpy as np
import pandas as pd
import xarray as xr
import config as C

irw = importlib.import_module("irw_height")
OUT = C.TEST / "output" / "paper"
val = pd.read_csv(OUT / "intro_val.csv", parse_dates=["time"])
cnn = pd.read_csv(OUT / "cnn_val.csv")
assert np.allclose(val.cth_km, cnn.cth_km)
val["pred_lgbm"] = cnn.pred_lgbm.values
PER = {"Tune2021Jul": ("2021-06-30", "2021-07-07"), "Tune2021Sep": ("2021-09-12", "2021-09-19")}
rows = []
for case, (d0, d1) in PER.items():
    for d in pd.date_range(d0, d1):
        m = val.time.dt.normalize() == d
        if not m.any():
            continue
        f = C.merra2_file(case, d)
        if not f.exists():
            print("missing", f)
            continue
        ds = xr.open_dataset(f)
        ds = ds.sel(lev=ds.lev[(ds.lev >= irw.P_MIN) & (ds.lev <= irw.P_MAX)])
        a = val[m].copy()
        yi = np.abs(ds.lat.values[None, :] - a.lat.values[:, None]).argmin(1)
        xi = np.abs(ds.lon.values[None, :] - a.lon.values[:, None]).argmin(1)
        hrs = (a.time - d).dt.total_seconds().values / 3600.0
        k0 = np.clip(np.floor(hrs / 3).astype(int), 0, ds.time.size - 2)
        w = (hrs - 3 * k0) / 3.0
        T, H = ds["T"].values, ds["H"].values                        # (time, lev, lat, lon)
        tp = (1 - w[:, None]) * T[k0, :, yi, xi] + w[:, None] * T[k0 + 1, :, yi, xi]
        hp = (1 - w[:, None]) * H[k0, :, yi, xi] + w[:, None] * H[k0 + 1, :, yi, xi]
        lev = ds.lev.values.astype(float)
        p = irw.ir_window(a.tbb_13.values.astype(float), lev, tp)
        z = np.full(len(a), np.nan)
        for i in range(len(a)):
            ok = np.isfinite(hp[i])
            if np.isfinite(p[i]) and ok.sum() >= 5:
                o = np.argsort(np.log(lev[ok]))
                z[i] = np.interp(np.log(p[i]), np.log(lev[ok])[o], hp[i][ok][o]) / 1000.0
        a["p_irw"], a["z_irw"] = p, z
        rows.append(a)
        print(d.date(), len(a))
r = pd.concat(rows)
r.to_csv(OUT / "irw_calipso_val.csv", index=False)
print("n", len(r), "valid", np.isfinite(r.z_irw).sum())
for col in ["z_irw", "z_bt", "pred_lgbm", "z_cnn"]:
    e = r[col] - r.cth_km
    print(col, "MAE %.2f RMSE %.2f bias %+.2f w1 %.2f" % (e.abs().mean(), np.sqrt((e ** 2).mean()), e.mean(), (e.abs() <= 1).mean()))
    print("   ", r.assign(e=e).groupby("category").e.agg(lambda x: "%.2f/%+.2f/n=%d" % (x.abs().mean(), x.mean(), len(x))).to_dict())
