# Module: AMV-radiosonde distance and best-fit pressure.
#   haversine_km     : great-circle distance between AMVs and radiosonde stations
#   profile_on_grid  : radiosonde wind profile interpolated to a 1-hPa pressure grid
#   best_fit         : best-fit pressure of an AMV (Velden & Bedka 2009; Salonen et al. 2015) with the
#                      constraints set in config.py (BF_*)
# Imported by irw_height.py and, through it, by the later processing steps.
import numpy as np

import config as C

GRID = np.arange(C.BF_P_TOP, C.BF_P_BOT + C.BF_DP, C.BF_DP)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def profile_on_grid(prof):
    """Interpolate sonde u, v to GRID (linear in ln p); NaN outside the profile or across gaps > BF_MAX_GAP."""
    prof = prof.groupby("p", as_index=False)[["u", "v"]].mean().sort_values("p")
    p, u, v = prof.p.values, prof.u.values, prof.v.values
    ug = np.full(GRID.size, np.nan)
    vg = np.full(GRID.size, np.nan)
    if p.size < 2:
        return ug, vg
    ok = (GRID >= p[0]) & (GRID <= p[-1])
    ug[ok] = np.interp(np.log(GRID[ok]), np.log(p), u)
    vg[ok] = np.interp(np.log(GRID[ok]), np.log(p), v)
    idx = np.searchsorted(p, GRID[ok])
    gap = p[np.clip(idx, 1, p.size - 1)] - p[np.clip(idx - 1, 0, p.size - 2)]
    bad = np.where(ok)[0][gap > C.BF_MAX_GAP]
    ug[bad] = vg[bad] = np.nan
    return ug, vg


def best_fit(u_amv, v_amv, ug, vg):
    vd = np.hypot(u_amv - ug, v_amv - vg)
    if np.all(np.isnan(vd)):
        return np.nan, np.nan, False
    i = np.nanargmin(vd)
    vmin, pbest = vd[i], GRID[i]
    outside = np.abs(GRID - pbest) > C.BF_UNIQUE_DP
    unique = np.all((vd[outside] > vmin + C.BF_UNIQUE_DVD) | np.isnan(vd[outside]))
    return pbest, vmin, bool(vmin < C.BF_MAX_VD and unique)
