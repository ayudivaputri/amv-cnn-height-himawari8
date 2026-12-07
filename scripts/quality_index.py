# Module: quality index (QI) of the AMVs, following Holmlund (1998).
# Each consistency test is mapped to [0, 1] with 1 - tanh(difference / tolerance):
#   direction, speed, vector : forward (t -> t+10 min) vs backward (t-10 min -> t) displacement
#   spatial                  : vector vs its nearest neighbour (same channel and time)
#   forecast                 : vector vs MERRA-2 wind at the assigned pressure
# Weights 1, 1, 1, 2, 1 (direction, speed, vector, spatial, forecast).
#   quality_index : QI of every AMV of a case or tuning period
import importlib
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
import config as C

irw = importlib.import_module("irw_height")


def f(diff, tol):
    return 1.0 - np.tanh(diff / tol)


def merra_wind(case, times, lats, lons, p):
    """MERRA-2 u, v at pressure p (log-p interpolation, linear in time 00-03 UTC, nearest grid point)."""
    u = np.full(len(p), np.nan)
    v = np.full(len(p), np.nan)
    t = pd.DatetimeIndex(times)
    for d in t.normalize().unique():
        ds = xr.open_dataset(C.merra2_file(case, d))
        ds = ds.sel(lev=ds.lev[(ds.lev >= irw.P_MIN) & (ds.lev <= irw.P_MAX)])
        lev = np.log(ds.lev.values)
        m = np.where(t.normalize() == d)[0]
        w = ((t[m] - d).total_seconds() / 10800.0).values
        yi = np.abs(ds.lat.values[None, :] - lats[m][:, None]).argmin(1)
        xi = np.abs(ds.lon.values[None, :] - lons[m][:, None]).argmin(1)
        for var, out in (("U", u), ("V", v)):
            a = ds[var].isel(time=0).values[:, yi, xi].T
            b = ds[var].isel(time=1).values[:, yi, xi].T
            prof = (1 - w[:, None]) * a + w[:, None] * b
            for k, i in enumerate(m):
                ok = np.isfinite(prof[k])
                if ok.sum() >= 2 and np.isfinite(p[i]):
                    o = np.argsort(lev[ok])
                    out[i] = np.interp(np.log(p[i]), lev[ok][o], prof[k][ok][o])
    return u, v


def quality_index(a, case):
    s_fw, s_bw = np.hypot(a.u_fw, a.v_fw), np.hypot(a.u_bw, a.v_bw)
    s = 0.5 * (s_fw + s_bw)
    ddir = np.abs((np.degrees(np.arctan2(a.v_fw, a.u_fw) - np.arctan2(a.v_bw, a.u_bw)) + 180) % 360 - 180)
    qi_dir = f(ddir, 20.0 * np.exp(-s / 10.0) + 10.0)
    qi_spd = f(np.abs(s_fw - s_bw), np.maximum(0.2 * s, 1.0))
    qi_vec = f(np.hypot(a.u_fw - a.u_bw, a.v_fw - a.v_bw), np.maximum(0.2 * s, 1.0))
    qi_spa = np.full(len(a), np.nan)
    for _, g in a.groupby(["time", "channel"]):
        if len(g) < 2:
            continue
        xy = np.c_[g.row.values, g.col.values]
        d, j = cKDTree(xy).query(xy, k=2)
        nb = j[:, 1]
        near = d[:, 1] <= 1.5 * C.GRID_STEP_PX
        dv = np.hypot(g.u.values - g.u.values[nb], g.v.values - g.v.values[nb])
        q = f(dv, np.maximum(0.2 * g.speed.values, 1.0))
        q[~near] = 0.5                                   # isolated vector: neutral spatial score
        qi_spa[g.index.values] = q                       # a has a 0..n-1 index
    uf, vf = merra_wind(case, a.time.values, a.lat.values, a.lon.values, a.p.values)
    qi_fg = f(np.hypot(a.u - uf, a.v - vf), np.maximum(0.4 * s, 1.0))
    comps = np.c_[qi_dir, qi_spd, qi_vec, qi_spa, qi_fg]
    w = np.array([1, 1, 1, 2, 1], float)
    ok = np.isfinite(comps)
    return (np.nan_to_num(comps) * w).sum(1) / (ok * w).sum(1)
