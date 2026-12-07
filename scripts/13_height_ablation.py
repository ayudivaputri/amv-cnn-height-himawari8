# Pillar 1: isolate the effect of the height assignment (same vectors, same sondes, different heights).
# Exp A - OUR tracked vectors: every vector that passed the tracking checks and lies near a sonde site
#   (24 px, MERRA-2 first-guess search). No QI selection, no channel rule and no post filter, so the sample
#   does not depend on the height method. Heights (km, then minus an offset dz, then MERRA-2 -> hPa):
#     IRW    : IR window, BT13 of the coldest 25 % template pixels matched to the MERRA-2 temperature
#              profile (irw_height); B03: median BT13 of the cloudy pixels
#     LGBM   : template maximum of the per-pixel LightGBM height (B03: low-cloud rule)
#     CNNc25 : CNN p15, median of the coldest 25 % cloudy pixels (earlier rule; B03: low-cloud rule)
#     CNN    : CNN p15, template maximum (this study; B03: low-cloud rule)
#   Every method gets its own offset dz per channel (-1 ... 3 km, 0.25 km steps), chosen on Tune2021Jul +
#   Tune2021Sep pooled; the test cases are scored with these offsets.
# Exp B - JMA operational vectors (00:10 UTC; also 01:10 UTC for the cases, where that image exists):
#   JMA height versus IRW / LGBM / CNNc25 / CNN heights (offsets from Exp A, i.e. chosen on 2021 and on our
#   vectors, never on JMA vectors) on exactly the same vectors. Caveat: JMA vectors passed JMA quality
#   control, which includes consistency with the NWP forecast at the JMA height; the test favours JMA.
# Scores on identical vectors: RMSVD, speed bias, height error against the sonde best-fit level (identical
# for all methods), paired bootstrap over soundings (station + day) for CNN minus each other method.
# Strata: layer of the sonde best fit, split-window BTD (B13 - B15) of the coldest template pixels
# (semi-transparent cloud), template spread of the CNN height (q90 - q10), AMV speed, height disagreement.
# Output (new files only): intermediate/ablation_{ours,jma}_{set}.csv, tables/ablation_*.csv,
#   map cache {ML}/map_cache_ablation/ (maps at the JMA times)
import os
os.environ["CNN_PATCH"] = "15"
import importlib
import numpy as np
import pandas as pd
import xarray as xr
import lightgbm as lgb
import config as C

t25 = importlib.import_module("08_tune_select")       # registers the 2021 tuning periods as cases
app, irw, ts, fix, qi_mod = t25.app, t25.irw, t25.ts, t25.fix, t25.qi_mod
bf = irw.bf
r20 = importlib.import_module("cnn_inference")
base = importlib.import_module("06_train_lightgbm")
SETS, TUNE, TEST = t25.SETS, t25.TUNE, t25.TEST
H = 24
CH = ["B03", "B08", "B13"]
METHODS = ["IRW", "LGBM", "CNNc25", "CNN"]
DZ = np.round(np.arange(-1.0, 3.01, 0.25), 2)
FROZEN = {"B03": 0.75, "B08": 1.75, "B13": 2.0}       # frozen configuration of the manuscript
MCACHE = f"{base.ML}/map_cache_ablation"
PGRID = np.arange(70.0, 1000.5, 1.0)
NB = 1000
rng = np.random.default_rng(0)
TYP = {242: "B03", 250: "B08", 252: "B13"}


# ---------------------------------------------------------------- template statistics
def tpl_stats(maps, r, c, ch, h=H):
    cnn, lg, pc, b13, b15 = maps
    r0, c0 = r - h // 2, c - h // 2
    if r0 < 0 or c0 < 0 or r0 + h > b13.shape[0] or c0 + h > b13.shape[1]:
        return None
    sl = (slice(r0, r0 + h), slice(c0, c0 + h))
    bt, bt15 = b13[sl].ravel().astype(np.float32), b15[sl].ravel().astype(np.float32)
    zc, zl, p = cnn[sl].ravel().astype(np.float32), lg[sl].ravel().astype(np.float32), pc[sl].ravel().astype(np.float32)
    fin = np.isfinite(bt)
    if fin.sum() < 4:
        return None
    o = np.argsort(np.where(fin, bt, np.inf))[: max(1, fin.sum() // 4)]
    out = dict(bt_c25=float(bt[o].mean()), btd_c25=float(np.nanmean(bt[o] - bt15[o])))
    ok = fin & (p >= 0.5) & np.isfinite(zc) & np.isfinite(zl)
    out["cfrac"] = float(ok.mean())
    if ok.sum() < 4:
        return out
    zc, zl, btc = zc[ok], zl[ok], bt[ok]
    cold = np.argsort(btc)[: max(1, zc.size // 4)]
    out.update(cnn_max=float(zc.max()), lgb_max=float(zl.max()), cnn_q10=float(np.percentile(zc, 10)),
               cnn_q90=float(np.percentile(zc, 90)), cnn_c25=float(np.median(zc[cold])), bt_med=float(np.median(btc)))
    if ch == "B03":
        for k, z in (("cnn_low", zc), ("lgb_low", zl)):
            low = z[z < 4.0]
            out[k] = float(np.median(low) if low.size >= 0.1 * h * h else np.median(z))
    return out


def add_stats(a, rows):
    f = pd.DataFrame(rows).set_index("idx") if rows else pd.DataFrame(index=a.index)
    a = a.join(f)
    for k in ("bt_c25", "btd_c25", "cfrac", "cnn_max", "lgb_max", "cnn_q10", "cnn_q90", "cnn_c25", "bt_med", "cnn_low", "lgb_low"):
        if k not in a:
            a[k] = np.nan
    return a


# ---------------------------------------------------------------- MERRA-2 height <-> pressure on a 1-hPa grid
def hgrid(s, times, lats, lons):
    out = np.full((len(times), PGRID.size), np.nan, np.float32)
    t = pd.DatetimeIndex(times)
    for d in t.normalize().unique():
        ds = xr.open_dataset(C.merra2_file(s, d))
        ds = ds.sel(lev=ds.lev[(ds.lev >= irw.P_MIN) & (ds.lev <= irw.P_MAX)])
        m = np.where(t.normalize() == d)[0]
        w = ((t[m] - d).total_seconds() / 10800.0).values
        yi = np.abs(ds.lat.values[None, :] - lats[m][:, None]).argmin(1)
        xi = np.abs(ds.lon.values[None, :] - lons[m][:, None]).argmin(1)
        hh = ((1 - w[:, None]) * ds.H.isel(time=0).values[:, yi, xi].T + w[:, None] * ds.H.isel(time=1).values[:, yi, xi].T) / 1000.0
        ll = np.log(ds.lev.values)
        for k, i in enumerate(m):
            ok = np.isfinite(hh[k])
            if ok.sum() < 2:
                continue
            o = np.argsort(ll[ok])
            out[i] = np.interp(np.log(PGRID), ll[ok][o], hh[k][ok][o])
    return out


def z2p(hg, z):
    z = np.asarray(z, float)
    idx = (hg > z[:, None]).sum(1)                   # height decreases with pressure
    p = PGRID[np.clip(idx, 0, PGRID.size - 1)].astype(float)
    p[~np.isfinite(z) | np.isnan(hg).all(1)] = np.nan
    return p


def p2z(hg, p):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    k = np.clip(np.rint(np.where(ok, p, 70.0) - 70.0), 0, PGRID.size - 1).astype(int)
    z = hg[np.arange(len(p)), k].astype(float)
    z[~ok] = np.nan
    return z


def irw_pressure(s, a, bt):
    lev, prof = irw.merra_profiles(s, a.time.values, a.lat.values, a.lon.values)
    bt = np.asarray(bt, float)
    p = irw.ir_window(bt, lev, prof)
    p[~np.isfinite(bt)] = np.nan
    return p


# ---------------------------------------------------------------- sondes
def pair(a, raob):
    """Nearest 00 UTC sounding within 150 km / 1.5 h (as irw_height.evaluate); best fit per vector."""
    n = len(a)
    best, pid = np.full(n, np.inf), np.full(n, -1)
    UG, VG, SND, SID = [], [], [], []
    for (sid, cycle), prof in raob[raob.cycle.dt.hour == 0].groupby(["sid", "cycle"]):
        lat0, lon0, launch = prof.lat.median(), prof.lon.median(), prof.launch.min()
        dist = bf.haversine_km(lat0, lon0, a.lat.values, a.lon.values)
        dt = (a.time - launch).dt.total_seconds().values / 3600
        m = (dist <= C.MAX_DIST_KM) & (np.abs(dt) <= C.MAX_DT_H) & (dist < best)
        if not m.any():
            continue
        ug, vg = bf.profile_on_grid(prof)
        best[m], pid[m] = dist[m], len(UG)
        UG.append(ug)
        VG.append(vg)
        SND.append(f"{sid}_{cycle:%Y%m%d}")
        SID.append(sid)
    keep = pid >= 0
    a = a[keep].copy()
    a["pid"], a["dist_km"] = pid[keep], best[keep]
    a["snd"] = [SND[i] for i in a.pid]
    a["sid"] = [SID[i] for i in a.pid]
    UG, VG = np.array(UG, np.float32), np.array(VG, np.float32)
    pb, ok = np.full(len(a), np.nan), np.zeros(len(a), bool)
    for i, (u, v, k) in enumerate(zip(a.u.values, a.v.values, a.pid.values)):
        pb[i], _, ok[i] = bf.best_fit(u, v, UG[k], VG[k])
    a["p_bestfit"], a["constrained"] = pb, ok
    return a, keep, UG, VG


def vd_at(a, UG, VG, p):
    k = np.rint((np.asarray(p, float) - C.BF_P_TOP) / C.BF_DP)
    ok = np.isfinite(k) & (k >= 0) & (k < bf.GRID.size)
    ki = np.where(ok, k, 0).astype(int)
    us = np.where(ok, UG[a.pid.values, ki], np.nan)
    vs = np.where(ok, VG[a.pid.values, ki], np.nan)
    return np.hypot(a.u.values - us, a.v.values - vs), np.hypot(a.u.values, a.v.values) - np.hypot(us, vs)


# ---------------------------------------------------------------- scores
def score(d, methods, ref="CNN"):
    if len(d) < 30:
        return None
    u, inv = np.unique(d.snd.values, return_inverse=True)
    k = len(u)
    n = np.bincount(inv, minlength=k).astype(float)
    idx = rng.integers(0, k, (NB, k))
    cnt = n[idx].sum(1)
    out = dict(N=len(d), n_snd=k)
    bs = {}
    for m in methods:
        s2 = np.bincount(inv, d[f"vd_{m}"].values ** 2, k)
        out[f"RMSVD_{m}"] = float(np.sqrt(s2.sum() / n.sum()))
        bs[m] = np.sqrt(s2[idx].sum(1) / cnt)
    for m in methods:
        if m == ref:
            continue
        dd = bs[ref] - bs[m]
        out[f"d_{ref}-{m}"] = out[f"RMSVD_{ref}"] - out[f"RMSVD_{m}"]
        out[f"lo_{ref}-{m}"], out[f"hi_{ref}-{m}"] = np.percentile(dd, [2.5, 97.5])
        out[f"sig_{ref}-{m}"] = "better" if out[f"hi_{ref}-{m}"] < 0 else ("worse" if out[f"lo_{ref}-{m}"] > 0 else "n.s.")
    c = d[d.constrained.astype(bool)]
    out["N_bestfit"] = len(c)
    for m in methods:
        out[f"bias_{m}"] = float(d[f"bias_{m}"].mean())
        if len(c):
            e = (c[f"p_{m}"] - c.p_bestfit).abs()
            out[f"medabs_dp_{m}"] = float(e.median())
            out[f"f50_{m}"] = float((e <= 50).mean())
    return out


def strata(d, methods, other):
    """Method-independent classes (plus the disagreement between CNN and the reference method `other`)."""
    dzd = d.zf_CNN - d[f"zf_{other}"]
    spread = d.cnn_q90 - d.cnn_q10
    spd = np.hypot(d.u, d.v)
    c = d.constrained.astype(bool)
    S = [("all", "all", np.ones(len(d), bool)),
         ("sonde best-fit layer", "high (<400 hPa)", c & (d.p_bestfit < 400)),
         ("sonde best-fit layer", "mid (400-700)", c & (d.p_bestfit >= 400) & (d.p_bestfit <= 700)),
         ("sonde best-fit layer", "low (>700)", c & (d.p_bestfit > 700)),
         ("BTD13-15 coldest pixels", "<1 K (opaque)", d.btd_c25 < 1.0),
         ("BTD13-15 coldest pixels", "1-2.5 K", (d.btd_c25 >= 1.0) & (d.btd_c25 < 2.5)),
         ("BTD13-15 coldest pixels", ">=2.5 K (semi-transparent)", d.btd_c25 >= 2.5),
         ("CNN template spread", "<2 km (single layer)", spread < 2),
         ("CNN template spread", "2-4 km", (spread >= 2) & (spread < 4)),
         ("CNN template spread", ">=4 km (multilayer)", spread >= 4),
         ("AMV speed", "<10 m/s", spd < 10), ("AMV speed", "10-20", (spd >= 10) & (spd < 20)),
         ("AMV speed", "20-30", (spd >= 20) & (spd < 30)), ("AMV speed", ">=30", spd >= 30),
         (f"z CNN - z {other}", "< -1 km (CNN lower)", dzd < -1), (f"z CNN - z {other}", "-1..1 km (agree)", dzd.abs() <= 1),
         (f"z CNN - z {other}", "1-3 km (CNN higher)", (dzd > 1) & (dzd <= 3)),
         (f"z CNN - z {other}", ">3 km (CNN much higher)", dzd > 3)]
    rows = []
    for typ, cls, m in S:
        r = score(d[np.asarray(m, bool)], methods)
        if r:
            rows.append(dict(stratum=typ, cls=cls, **r))
    return rows


def report(tables, name, cols):
    t = pd.DataFrame(tables)
    t.round(3).to_csv(C.TABLES / f"{name}.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 500)
    keep = [c for c in t.columns if any(c.startswith(x) for x in cols)]
    print(f"\n== {name}\n", t[keep].round(2).to_string(index=False), flush=True)
    return t


# ---------------------------------------------------------------- Exp A
def load_ours(s, raob):
    a = t25.near_sondes(pd.read_csv(C.INTER / f"amv_day_cnn_p15_{s}_{H}px.csv", parse_dates=["time"]), raob)
    rows = []
    for t, g in a.groupby("time"):
        cnn = np.load(f"{r20.CACHE}/{s}_{t:%Y%m%d}_{t:%H%M}.npz")["cth"]
        c = np.load(f"{ts.CACHE}/{s}_{t:%Y%m%d}_{t:%H%M}.npz")
        b15 = app.load_image(s, t).tbb_15.values
        maps = (cnn, c["cth"], c["pc"], c["bt13"], b15)
        for k, r in zip(g.index, g.itertuples(index=False)):
            st = tpl_stats(maps, int(r.row), int(r.col), r.channel, int(r.tpl_px))
            if st:
                rows.append(dict(idx=k, **st))
    a = add_stats(a, rows)
    a["qi4"] = qi_mod.quality_index(a.assign(p=np.nan), s)      # QI without the forecast term
    return a


def raw_heights(s, a):
    b03 = (a.channel == "B03").values
    a["z_CNN"] = np.where(b03, a.cnn_low, a.cnn_max)
    a["z_LGBM"] = np.where(b03, a.lgb_low, a.lgb_max)
    a["z_CNNc25"] = np.where(b03, a.cnn_low, a.cnn_c25)
    hg = hgrid(s, a.time.values, a.lat.values, a.lon.values)
    a["p_IRW0"] = irw_pressure(s, a, np.where(b03, a.bt_med, a.bt_c25))
    a["z_IRW"] = p2z(hg, a.p_IRW0.values)
    return a, hg


def finalize(a, hg, UG, VG, dzc, methods):
    for m in methods:
        dz = a.channel.map(lambda ch: dzc[(m, ch)]).values.astype(float)
        a[f"dz_{m}"] = dz
        a[f"zf_{m}"] = a[f"z_{m}"] - dz
        a[f"p_{m}"] = z2p(hg, a[f"zf_{m}"].values)
        a[f"vd_{m}"], a[f"bias_{m}"] = vd_at(a, UG, VG, a[f"p_{m}"].values)
    return a


def main():
    os.makedirs(MCACHE, exist_ok=True)
    RA, D = {}, {}
    for s in SETS:
        RA[s] = pd.read_csv(C.INTER / f"raob_{s}.csv", parse_dates=["cycle", "launch"])
        a = load_ours(s, RA[s])
        a, hg = raw_heights(s, a)
        a, keep, UG, VG = pair(a, RA[s])
        hg = hg[keep]
        a = a.reset_index(drop=True)
        D[s] = (a, hg, UG, VG)
        print(f"A {s}: {len(a)} of our vectors paired with sondes {a.channel.value_counts().to_dict()}", flush=True)

    # offsets per method and channel, chosen on 2021 pooled
    curves = []
    for s in SETS:
        a, hg, UG, VG = D[s]
        allraw = np.all([np.isfinite(a[f"z_{m}"].values) for m in METHODS], 0)
        for m in METHODS:
            for dz in DZ:
                vd, _ = vd_at(a, UG, VG, z2p(hg, a[f"z_{m}"].values - dz))
                for ch in CH:
                    k = (a.channel == ch).values & allraw & np.isfinite(vd)
                    curves.append(dict(set=s, method=m, channel=ch, dz=dz, N=int(k.sum()), SSE=float((vd[k] ** 2).sum())))
    cv = pd.DataFrame(curves)
    cv["RMSVD"] = np.sqrt(cv.SSE / cv.N)
    pooled = cv[cv.set.isin(TUNE)].groupby(["method", "channel", "dz"])[["N", "SSE"]].sum().reset_index()
    pooled["RMSVD"] = np.sqrt(pooled.SSE / pooled.N)
    cv = pd.concat([cv, pooled.assign(set="tune pooled")])
    cv.round(3).to_csv(C.TABLES / "ablation_dz_curves.csv", index=False)
    dzc, sel = {}, []
    for (m, ch), g in pooled.groupby(["method", "channel"]):
        b = g.sort_values("RMSVD").iloc[0]
        dzc[(m, ch)] = float(b.dz)
        sel.append(dict(method=m, channel=ch, dz=b.dz, tune_RMSVD=b.RMSVD, N=b.N,
                        RMSVD_dz0=float(g[g.dz == 0].RMSVD.iloc[0]), edge=bool(b.dz in (DZ[0], DZ[-1]))))
    for ch in CH:
        dzc[("CNNfrozen", ch)] = FROZEN[ch]
    sel = pd.DataFrame(sel)
    sel.round(3).to_csv(C.TABLES / "ablation_dz_choice.csv", index=False)
    print("\n== offsets chosen on 2021 (pooled, our vectors)\n", sel.round(3).to_string(index=False), flush=True)

    # Exp A scores on identical vectors
    meths = METHODS
    summ, strat, pool = [], [], {"test pooled": [], "tune pooled": []}
    for s in SETS:
        a, hg, UG, VG = D[s]
        a = finalize(a, hg, UG, VG, dzc, METHODS)
        a = a[np.all([np.isfinite(a[f"vd_{m}"].values) for m in meths], 0)].reset_index(drop=True)
        a.drop(columns=["pid"]).to_csv(C.INTER / f"ablation_ours_{s}.csv", index=False)
        pool["tune pooled" if s in TUNE else "test pooled"].append(a.assign(set=s))
        D[s] = a
    groups = {s: D[s] for s in SETS}
    groups.update({k: pd.concat(v, ignore_index=True) for k, v in pool.items()})
    for s, a in groups.items():
        for ch, m in [("all", np.ones(len(a), bool)), ("B08+B13", a.channel.isin(["B08", "B13"]).values)] + \
                     [(c, (a.channel == c).values) for c in CH]:
            r = score(a[m], meths)
            if r:
                summ.append(dict(set=s, channel=ch, **r))
        if s in ("test pooled", "tune pooled", "Nanmadol2022", "Baiu2018"):
            for ch, m in [("B08+B13", a.channel.isin(["B08", "B13"]).values), ("B13", (a.channel == "B13").values),
                          ("B08", (a.channel == "B08").values)]:
                for r in strata(a[m].reset_index(drop=True), meths, "IRW"):
                    strat.append(dict(set=s, channel=ch, **r))
            hq = a.qi4 >= a.qi4.median()
            for lab, m in (("QI(no forecast) >= median", hq.values), ("QI(no forecast) < median", (~hq).values)):
                r = score(a[m & a.channel.isin(["B08", "B13"]).values], meths)
                if r:
                    strat.append(dict(set=s, channel="B08+B13", stratum="QI without forecast term", cls=lab, **r))
    cols = ["set", "channel", "stratum", "cls", "N", "RMSVD_", "sig_", "bias_CNN", "bias_IRW", "medabs_dp_", "f50_CNN", "f50_IRW"]
    report(summ, "ablation_ours_summary", cols)
    report(strat, "ablation_ours_strata", cols)

    # ---------------------------------------------------------------- Exp B: JMA vectors
    net, stats, patch = r20.load_net()
    reg = lgb.Booster(model_file=str(fix.MODELS / "lgbm_day.txt"))
    clf = fix.cloud_mask_model()
    mB = ["JMA"] + METHODS + ["CNNfrozen"]
    summ, strat, pool = [], [], {"test pooled": [], "tune pooled": []}
    for s in SETS:
        j = pd.read_csv(C.INTER / f"amv_jma_{s}.csv", parse_dates=["cycle", "time"])
        j = j[(j.cycle.dt.hour == 0) & j.time.dt.strftime("%H:%M").isin(["00:10", "01:10"])].copy()
        j["channel"] = j.typ.map(TYP)
        j = j.dropna(subset=["channel"]).reset_index(drop=True)
        rows, used = [], 0
        for t, g in j.groupby("time"):
            f = f"{MCACHE}/{s}_{t:%Y%m%d}_{t:%H%M}.npz"
            if not os.path.exists(f):
                try:
                    ds = app.load_image(s, t)
                except IndexError:
                    continue                                    # no image at this time (2021: no 01:10)
                cnn = r20.full_map(net, *r20.image_inputs(ds, stats), patch)
                lg = app.predict_map(reg, ds)
                lat2, _ = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
                cols_ = {b: ds[b].values.ravel() for b in base.BANDS + ["SAZ", "SOZ"]}
                cols_["lat"] = lat2.ravel()
                pc = clf.predict(base.features(pd.DataFrame(cols_)), num_threads=fix.NT).reshape(lat2.shape)
                np.savez_compressed(f, cnn=cnn.astype(np.float16), lgb=lg.astype(np.float16), pc=pc.astype(np.float16),
                                    bt13=ds.tbb_13.values.astype(np.float32), bt15=ds.tbb_15.values.astype(np.float32),
                                    lat=ds.latitude.values, lon=ds.longitude.values)
            z = np.load(f)
            lat, lon = z["lat"], z["lon"]
            maps = (z["cnn"], z["lgb"], z["pc"], z["bt13"], z["bt15"])
            rr = np.rint((g.lat.values - lat[0]) / (lat[1] - lat[0])).astype(int)
            cc = np.rint((g.lon.values - lon[0]) / (lon[1] - lon[0])).astype(int)
            used += 1
            for k, r_, c_, ch in zip(g.index, rr, cc, g.channel):
                st = tpl_stats(maps, r_, c_, ch)
                if st:
                    rows.append(dict(idx=k, **st))
        j = add_stats(j, rows)
        j = j[np.isfinite(j.bt_c25)].reset_index(drop=True)
        j, hg = raw_heights(s, j)
        j["z_JMA"] = p2z(hg, j.p.values)
        j, keep, UG, VG = pair(j, RA[s])
        hg = hg[keep]
        j = j.reset_index(drop=True)
        dzB = dict(dzc)
        dzB.update({("JMA", ch): 0.0 for ch in CH})
        j = finalize(j, hg, UG, VG, dzB, METHODS)
        # CNN with the frozen offsets of the manuscript, and the JMA height itself
        j["zf_CNNfrozen"] = j.z_CNN - j.channel.map(FROZEN).values
        j["p_CNNfrozen"] = z2p(hg, j.zf_CNNfrozen.values)
        j["zf_JMA"], j["p_JMA"] = j.z_JMA, j.p
        for m in ("CNNfrozen", "JMA"):
            j[f"vd_{m}"], j[f"bias_{m}"] = vd_at(j, UG, VG, j[f"p_{m}"].values)
        j = j[np.all([np.isfinite(j[f"vd_{m}"].values) for m in mB], 0)].reset_index(drop=True)
        j.drop(columns=["pid"]).to_csv(C.INTER / f"ablation_jma_{s}.csv", index=False)
        print(f"B {s}: {used} image times, {len(j)} JMA vectors with all heights and a sonde {j.channel.value_counts().to_dict()}", flush=True)
        pool["tune pooled" if s in TUNE else "test pooled"].append(j.assign(set=s))
        D[("jma", s)] = j
    groups = {s: D[("jma", s)] for s in SETS}
    groups.update({k: pd.concat(v, ignore_index=True) for k, v in pool.items()})
    for s, a in groups.items():
        for ch, m in [("all", np.ones(len(a), bool)), ("B08+B13", a.channel.isin(["B08", "B13"]).values)] + \
                     [(c, (a.channel == c).values) for c in CH]:
            r = score(a[m], mB)
            if r:
                summ.append(dict(set=s, channel=ch, **r))
        if s in ("test pooled", "tune pooled", "Nanmadol2022", "Baiu2018"):
            for ch, m in [("B08+B13", a.channel.isin(["B08", "B13"]).values), ("B13", (a.channel == "B13").values)]:
                for r in strata(a[m].reset_index(drop=True), mB, "JMA"):
                    strat.append(dict(set=s, channel=ch, **r))
    cols = ["set", "channel", "stratum", "cls", "N", "RMSVD_", "sig_CNN-JMA", "sig_CNN-IRW", "bias_CNN", "bias_JMA", "medabs_dp_", "f50_CNN", "f50_JMA"]
    report(summ, "ablation_jma_summary", cols)
    report(strat, "ablation_jma_strata", cols)
    print("\ndone", flush=True)


if __name__ == "__main__":
    main()
