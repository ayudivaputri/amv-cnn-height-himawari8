# Module: image loading and height-to-pressure conversion.
#   load_image        : Himawari-8 image of a case or tuning period with the inputs of the height models
#   predict_map       : per-pixel LightGBM cloud-top height for one image
#   merra_height_to_p : cloud-top height (km) converted to pressure with the MERRA-2 geopotential height
import importlib
import os
import numpy as np
import pandas as pd
import xarray as xr
import config as C

irw = importlib.import_module("irw_height")
ml = importlib.import_module("06_train_lightgbm")


def load_image(case, t):
    d = C.DAY_DIRS[case] / f"{t:%Y%m%d}"
    f = sorted(d.glob(f"NC_H08_{t:%Y%m%d}_{t:%H%M}_*.nc"))[0]
    ds = xr.open_dataset(f, decode_timedelta=False)
    lat0, lat1 = C.CASES[case]["lat"]
    lon0, lon1 = C.CASES[case]["lon"]
    la = ds.latitude.values
    ds = ds.sel(latitude=slice(lat1, lat0) if la[0] > la[-1] else slice(lat0, lat1), longitude=slice(lon0, lon1))
    return ds.squeeze()


def predict_map(model, ds):
    lat2, _ = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
    cols = {b: ds[b].values.ravel() for b in ml.BANDS + ["SAZ", "SOZ"]}
    cols["lat"] = lat2.ravel()
    X = ml.features(pd.DataFrame(cols))
    return model.predict(X, num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 8))).reshape(lat2.shape).astype(np.float32)


def merra_height_to_p(case, times, lats, lons, z_km):
    """Pressure (hPa) at geometric height z_km using MERRA-2 H profiles (log-p interpolation)."""
    out = np.full(len(z_km), np.nan)
    t = pd.DatetimeIndex(times)
    for d in t.normalize().unique():
        ds = xr.open_dataset(C.merra2_file(case, d))
        ds = ds.sel(lev=ds.lev[(ds.lev >= irw.P_MIN) & (ds.lev <= irw.P_MAX)])
        m = np.where(t.normalize() == d)[0]
        w = ((t[m] - d).total_seconds() / 10800.0).values
        yi = np.abs(ds.lat.values[None, :] - lats[m][:, None]).argmin(1)
        xi = np.abs(ds.lon.values[None, :] - lons[m][:, None]).argmin(1)
        H = ((1 - w[:, None]) * ds.H.isel(time=0).values[:, yi, xi].T + w[:, None] * ds.H.isel(time=1).values[:, yi, xi].T)
        lev = ds.lev.values
        for k, i in enumerate(m):
            h = H[k] / 1000.0                     # m -> km (geopotential height ~ geometric below 20 km)
            ok = np.isfinite(h)
            if ok.sum() < 2 or not np.isfinite(z_km[i]):
                continue
            o = np.argsort(h[ok])
            out[i] = np.exp(np.interp(z_km[i], h[ok][o], np.log(lev[ok][o])))
    return out
