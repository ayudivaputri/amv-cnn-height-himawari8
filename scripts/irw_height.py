# Module: IR-window (IRW) height assignment and radiosonde scoring.
#   ir_window : pressure where the MERRA-2 temperature profile equals the B13 brightness temperature of
#               the coldest 25 % of template pixels, searching downward from the tropopause (highest
#               crossing); brightness temperatures colder than the tropopause are set to the tropopause
#   evaluate  : collocates AMVs with radiosondes (config.MAX_DIST_KM, config.MAX_DT_H) and returns the
#               vector difference and the best-fit pressure of every pair
# IRW is the conventional, training-free reference height of the manuscript.
import importlib
import numpy as np
import pandas as pd
import config as C

bf = importlib.import_module("bestfit")
P_MIN, P_MAX = 70.0, 1000.0


def ir_window(bt, lev, prof):
    """Highest pressure-level crossing of T(p) = BT below the tropopause (log-p interpolation)."""
    order = np.argsort(lev)                      # top (low p) -> bottom
    p_all, T = lev[order], prof[:, order]
    out = np.full(bt.size, np.nan)
    for i in range(bt.size):
        ok = np.isfinite(T[i])                   # levels below the surface are missing in MERRA-2
        if ok.sum() < 5:
            continue
        p, ti = p_all[ok], T[i][ok]
        k_trop = np.argmin(np.where(p >= 80, ti, np.inf))        # coldest level below 80 hPa
        if bt[i] <= ti[k_trop]:
            out[i] = p[k_trop]
            continue
        for k in range(k_trop, p.size - 1):
            if (ti[k] - bt[i]) * (ti[k + 1] - bt[i]) <= 0:
                f = (bt[i] - ti[k]) / (ti[k + 1] - ti[k]) if ti[k + 1] != ti[k] else 0.0
                out[i] = np.exp(np.log(p[k]) + f * (np.log(p[k + 1]) - np.log(p[k])))
                break
        else:
            out[i] = p[-1]                                       # warmer than the whole profile
    return out


def evaluate(amv, raob, method):
    rows = []
    for (sid, cycle), prof in raob[raob.cycle.dt.hour == 0].groupby(["sid", "cycle"]):
        lat0, lon0, launch = prof.lat.median(), prof.lon.median(), prof.launch.min()
        dist = bf.haversine_km(lat0, lon0, amv.lat.values, amv.lon.values)
        dt = (amv.time - launch).dt.total_seconds().values / 3600
        m = (dist <= C.MAX_DIST_KM) & (np.abs(dt) <= C.MAX_DT_H) & np.isfinite(amv.p.values)
        if not m.any():
            continue
        ug, vg = bf.profile_on_grid(prof)
        for r, dk in zip(amv[m].itertuples(index=False), dist[m]):
            k = int(round((r.p - C.BF_P_TOP) / C.BF_DP))
            us, vs = (ug[k], vg[k]) if 0 <= k < bf.GRID.size else (np.nan, np.nan)
            pbest, vdmin, ok = bf.best_fit(r.u, r.v, ug, vg)
            rows.append(dict(method=method, channel=r.channel, time=r.time, lat=r.lat, lon=r.lon, p=r.p,
                             u=r.u, v=r.v, u_raob=us, v_raob=vs, dist_km=dk, sid=sid,
                             p_bestfit=pbest, constrained=ok))
    df = pd.DataFrame(rows).sort_values("dist_km").drop_duplicates(["method", "channel", "time", "lat", "lon", "p"])
    df["vd"] = np.hypot(df.u - df.u_raob, df.v - df.v_raob)
    df["spd_bias"] = np.hypot(df.u, df.v) - np.hypot(df.u_raob, df.v_raob)
    df["dp"] = df.p - df.p_bestfit
    df["layer"] = pd.cut(df.p, [0, 400, 700, 1100], labels=["high", "mid", "low"], right=False)
    return df
