# Mid-level (400-700 hPa) AMVs: diagnosis and fixes, chosen on the 2021 tuning periods, tested on the cases.
# Start: the frozen configuration of 08_tune_select.py (24 px, CNN p15, dz B03 0.75 / B08 1.25 / B13 1.25,
# JMA channel rules, per-channel equal yield with JMA). B03 stays as frozen; B08 and B13 are revised.
#  Template cloud-height statistics (cloudy pixels, CNN p15 map): q10, q50, q75, q90, max, cloud fraction;
#  layer spread = q90 - q10 (large -> multi-layer or semi-transparent cloud in the template).
#  Height variants : cur (median of the coldest 25 % of cloudy pixels), q75, q90, max,
#                    sw{T}: q90 where the spread exceeds T km (upper layer of a multi-layer template), else cur
#  Post filters    : none / drop mid-level vectors (400 <= p <= 700 hPa) / drop templates with spread > T
#  dz per channel  : 0 ... DZ_MAX km in 0.25 km steps (env DZ_MAX, default 3; first run used 2 -> tables
#                    without suffix), re-chosen together with the variant
# Selection per channel on Tune2021Jul + Tune2021Sep pooled (only options that reach JMA's pair count in
# both periods), then applied unchanged to Baiu 2018 and Nanmadol 2022.
# Output: tables/midlevel_diagnosis.csv, tables/midlevel_candidates.csv, tables/midlevel_final.csv
import os
os.environ["CNN_PATCH"] = "15"
import importlib
import itertools
from multiprocessing import Pool
import numpy as np
import pandas as pd
import config as C

t25 = importlib.import_module("08_tune_select")       # registers the tuning periods, shared helpers
app, qi_mod, irw, ts, r21 = t25.app, t25.qi_mod, t25.irw, t25.ts, t25.r21
r20 = importlib.import_module("cnn_inference")
fix = t25.fix
H = 24
FROZEN = {"B03": 0.75, "B08": 1.25, "B13": 1.25}
CHANNELS = ["B08", "B13"]
HEIGHTS = ["cur", "q75", "q90", "max"] + [f"sw{T}" for T in (1, 2, 3, 4)]
POSTS = [(dm, T) for dm in (False, True) for T in (None, 2, 3, 4, 6)]
KEY = t25.KEY
DATA, RAOB = t25.DATA, t25.RAOB
DZ = np.round(np.arange(0.0, float(os.environ.get("DZ_MAX", 3.0)) + 0.01, 0.25), 2)
SUF = "" if float(os.environ.get("DZ_MAX", 3.0)) == 2.0 else f"_dz{os.environ.get('DZ_MAX', '3')}"
FEAT = ["z_q10", "z_q50", "z_q75", "z_q90", "z_max", "cfrac"]


def template_features(s, a):
    out = np.full((len(a), len(FEAT)), np.nan)
    for t, g in a.groupby("time"):
        mp = np.load(f"{r20.CACHE}/{s}_{t:%Y%m%d}_{t:%H%M}.npz")["cth"].astype(np.float32)
        c = np.load(f"{ts.CACHE}/{s}_{t:%Y%m%d}_{t:%H%M}.npz")
        pc, bt = c["pc"].astype(np.float32), c["bt13"]
        for k, r in zip(g.index, g.itertuples(index=False)):
            h = int(r.tpl_px)
            sl = (slice(int(r.row) - h // 2, int(r.row) - h // 2 + h), slice(int(r.col) - h // 2, int(r.col) - h // 2 + h))
            z = mp[sl].ravel()
            ok = (pc[sl].ravel() >= 0.5) & np.isfinite(z) & np.isfinite(bt[sl].ravel())
            if ok.sum() < 4:
                continue
            out[k, :5] = np.percentile(z[ok], [10, 50, 75, 90, 100])
            out[k, 5] = ok.mean()
    return pd.DataFrame(out, columns=FEAT, index=a.index)


def height(b, hv):
    if hv == "cur":
        return b.cth_cnn_km.values
    if hv in ("q75", "q90"):
        return b[f"z_{hv}"].values
    if hv == "max":
        return b.z_max.values
    T = float(hv[2:])
    return np.where(b.spread.values > T, b.z_q90.values, b.cth_cnn_km.values)


def prep(args):
    s, ch, hv, dz = args
    a = DATA[(s, H)]
    b = a[a.channel == ch].reset_index(drop=True)
    b["p"] = app.merra_height_to_p(s, b.time.values, b.lat.values, b.lon.values, height(b, hv) - dz)
    b = b.dropna(subset=["p"]).reset_index(drop=True)
    b["qi"] = qi_mod.quality_index(b, s)
    ev = irw.evaluate(b, RAOB[s], hv).dropna(subset=["vd"])
    ev = ev.merge(b[KEY + ["qi", "p", "spread", "cfrac"]].rename(columns={"p": "p_amv"}), on=KEY, how="left")
    ev = ev[r21.rule(ch, ev.p_amv.values)]
    return (s, ch, hv, dz), ev.sort_values("qi", ascending=False)


def post(ev, dm, T):
    if dm:
        ev = ev[(ev.p_amv < 400) | (ev.p_amv > 700)]
    if T is not None:
        ev = ev[ev.spread <= T]
    return ev


def main():
    n_ch, jma = {}, {}
    for s in t25.SETS:
        RAOB[s] = pd.read_csv(C.INTER / f"raob_{s}.csv", parse_dates=["cycle", "launch"])
        j = pd.read_csv(C.INTER / f"amv_jma_{s}.csv", parse_dates=["cycle", "time"])
        j = j[j.cycle.dt.hour == 0].assign(channel=lambda x: x.typ.map({242: "B03", 250: "B08", 252: "B13"}))
        jma[s] = irw.evaluate(j, RAOB[s], "JMA").dropna(subset=["vd"])
        n_ch[s] = jma[s].channel.value_counts().to_dict()
        a = t25.near_sondes(pd.read_csv(C.INTER / f"amv_day_cnn_p15_{s}_{H}px.csv", parse_dates=["time"]), RAOB[s])
        a = pd.concat([a, template_features(s, a)], axis=1)
        a["spread"] = a.z_q90 - a.z_q10
        DATA[(s, H)] = a
        print(f"{s}: {len(a)} AMVs near sondes, template features done", flush=True)

    # ---- diagnosis of the frozen configuration on the tuning periods
    old = pd.read_pickle(C.TUNE_ROOT / "tune_select_store.pkl")
    diag = []
    for s in t25.SETS:
        top = pd.concat([old[(s, H, ch, FROZEN[ch])].head(n_ch[s].get(ch, 0)) for ch in FROZEN])
        top = top.merge(DATA[(s, H)][KEY + FEAT + ["spread"]], on=KEY, how="left")
        for ly, g in top.groupby("layer", observed=True):
            c = g[g.constrained]
            diag.append(dict(set=s, layer=ly, N=len(g), RMSVD=np.sqrt((g.vd ** 2).mean()), speed_bias=g.spd_bias.mean(),
                             share_B03=(g.channel == "B03").mean(), share_B08=(g.channel == "B08").mean(),
                             share_B13=(g.channel == "B13").mean(), N_bestfit=len(c),
                             median_p_amv=g.p.median(), median_p_bestfit=c.p_bestfit.median(),
                             bestfit_above_400=(c.p_bestfit < 400).mean(), median_dp=c.dp.median(),
                             median_spread_km=g.spread.median(), median_cfrac=g.cfrac.median(),
                             median_z_q90=g.z_q90.median()))
    diag = pd.DataFrame(diag).round(3)
    diag.to_csv(C.TABLES / f"midlevel_diagnosis{SUF}.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n== diagnosis (frozen configuration)\n", diag.to_string(index=False), flush=True)

    # ---- variants
    cache = C.TUNE_ROOT / f"midlevel_store{SUF}.pkl"
    if cache.exists():
        store = pd.read_pickle(cache)
    else:
        tasks = list(itertools.product(t25.SETS, CHANNELS, HEIGHTS, DZ))
        with Pool(fix.NT) as p:
            store = dict(p.map(prep, tasks))
        pd.to_pickle(store, cache)
    cand = []
    for (s, ch, hv, dz), ev in store.items():
        for dm, T in POSTS:
            top = post(ev, dm, T).head(n_ch[s].get(ch, 0))
            cand.append(dict(set=s, channel=ch, height=hv, dz=dz, drop_mid=dm, max_spread=T, N_target=n_ch[s].get(ch, 0),
                             SSE=float((top.vd ** 2).sum()), **ts.score(top)))
    cand = pd.DataFrame(cand)
    cand.round(3).to_csv(C.TABLES / f"midlevel_candidates{SUF}.csv", index=False)
    tc = cand[cand.set.isin(t25.TUNE)].assign(full=lambda x: x.N >= x.N_target).fillna({"max_spread": -1})
    pooled = tc.groupby(["channel", "height", "dz", "drop_mid", "max_spread"]).agg(
        N=("N", "sum"), SSE=("SSE", "sum"), full=("full", "all")).reset_index()
    pooled["RMSVD"] = np.sqrt(pooled.SSE / pooled.N)
    pooled = pooled[pooled.full]
    choice = {}
    for ch in CHANNELS:
        g = pooled[pooled.channel == ch].sort_values("RMSVD")
        ref = g[(g.height == "cur") & (g.dz == FROZEN[ch]) & (~g.drop_mid) & (g.max_spread == -1)]
        print(f"\n{ch}: frozen RMSVD on tuning {ref.RMSVD.iloc[0]:.3f}; best options:\n", g.head(8).round(3).to_string(index=False))
        for name, sub in (("height only", g[(~g.drop_mid) & (g.max_spread == -1)]), ("drop mid only", g[(g.height == "cur") & (g.max_spread == -1)]),
                          ("spread filter only", g[(g.height == "cur") & (~g.drop_mid)])):
            b = sub.iloc[0]
            print(f"   best {name:18s}: {b.height} dz {b.dz} drop_mid {b.drop_mid} max_spread {b.max_spread} -> {b.RMSVD:.3f}")
        b = g.iloc[0]
        choice[ch] = (b.height, float(b.dz), bool(b.drop_mid), None if b.max_spread == -1 else float(b.max_spread))
        # stability: RMSVD against dz for the chosen height and filters, pooled and per tuning period
        k = (tc.channel == ch) & (tc.height == b.height) & (tc.drop_mid == b.drop_mid) & (tc.max_spread == b.max_spread)
        curve = tc[k].pivot_table(index="dz", columns="set", values="RMSVD")
        curve["pooled"] = pooled[(pooled.channel == ch) & (pooled.height == b.height) & (pooled.drop_mid == b.drop_mid)
                                 & (pooled.max_spread == b.max_spread)].set_index("dz").RMSVD
        curve.round(3).to_csv(C.TABLES / f"midlevel_dz_curve_{ch}{SUF}.csv")
        print(f"   RMSVD vs dz ({b.height}, drop_mid {b.drop_mid}, max_spread {b.max_spread}):")
        print(curve.round(3).to_string())
        print("   optimum per period:", {c: float(curve[c].idxmin()) for c in curve.columns})
    lab = "; ".join(f"{ch}: {h}, dz {dz}, drop_mid {dm}, max_spread {T}" for ch, (h, dz, dm, T) in choice.items())
    print(f"\nCHOSEN ON 2021: {lab}\n", flush=True)

    final = []
    for s in t25.SETS:
        kind = "tuning (in-sample)" if s in t25.TUNE else "TEST"
        b03 = old[(s, H, "B03", FROZEN["B03"])].head(n_ch[s].get("B03", 0))
        frozen = pd.concat([b03] + [old[(s, H, ch, FROZEN[ch])].head(n_ch[s].get(ch, 0)) for ch in CHANNELS])
        new = pd.concat([b03] + [post(store[(s, ch, h, dz)], dm, T).head(n_ch[s].get(ch, 0)) for ch, (h, dz, dm, T) in choice.items()])
        for name, df in (("JMA operational", jma[s]), ("ours frozen (step 2)", frozen), ("ours + mid-level fix", new)):
            final.append(dict(set=s, kind=kind, method=name, **ts.score(df)))
            for ch in ("B08", "B13"):
                final.append(dict(set=s, kind=kind, method=f"    {name.split(' ')[0]} {ch}" if name.startswith("JMA") else f"    {name[5:]} {ch}",
                                  **ts.score(df[df.channel == ch])))
            for ly in ("high", "mid", "low"):
                final.append(dict(set=s, kind=kind, method=f"    {name[:12]} {ly}", **ts.score(df[df.layer == ly])))
    f = pd.DataFrame(final).round(2)
    f.to_csv(C.TABLES / f"midlevel_final{SUF}.csv", index=False)
    print("\n== FINAL (fix chosen on 2021; per-channel equal yield with JMA)\n", f.to_string(index=False))


if __name__ == "__main__":
    main()
