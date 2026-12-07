# Step 2 of the independent tuning: every AMV parameter is chosen on the 2021 tuning periods only, then the
# frozen configuration is applied to Baiu 2018 and Nanmadol 2022 (pure test cases).
# Chosen on Tune2021Jul + Tune2021Sep pooled (sum of squared vector differences against radiosondes):
#   template size       : 16 or 24 px
#   cloud-top -> AMV dz : one value per channel, 0 ... 2 km in 0.25 km steps (CNN p15 template heights)
# Fixed a priori (not tuned): MERRA-2 first-guess search (+-8 px; first-guess level = LightGBM height
#   - 0.75 km), JMA channel rules (B03 p >= 700 hPa, B08 p < 700 hPa, B13 all), QI ranking, and
#   per-channel equal yield with JMA (our top-QI AMVs cut to JMA's number of sonde pairs in every channel).
#   A dz is only eligible if it reaches JMA's pair count in every tuning period (fair comparison).
# The test cases are tracked again with exactly this chain (the earlier case files used a case-specific
# first-guess dz) for both template sizes.
# Speed: AMVs farther than 250 km from every radiosonde site are dropped before height/QI/scoring (the
# collocation radius is 150 km and the QI spatial neighbour lies within ~50 km, so scores are unchanged).
# Output: intermediate/amv_day_cnn_p15_{case}_{h}px.csv (test cases), tables/tune_candidates.csv,
#         tables/tune_selected.csv, tables/tune_final.csv
import os
os.environ["CNN_PATCH"] = "15"
import importlib
import itertools
from datetime import date, timedelta
from multiprocessing import Pool
import numpy as np
import pandas as pd
import config as C

TEST = list(C.CASES)
CASE_DAYS = dict(C.CASE_DAYS)
t24 = importlib.import_module("07_amv_tuning_2021")          # registers the tuning periods as cases
app = importlib.import_module("height_tools")
fix = importlib.import_module("cloud_mask")
qi_mod = importlib.import_module("quality_index")
irw = importlib.import_module("irw_height")
ts = importlib.import_module("tracking")
r21 = importlib.import_module("channel_rules")
TUNE = list(C.TUNE_CASES)
SETS = TUNE + TEST
TEMPLATES = t24.TEMPLATES
DZ = np.round(np.arange(0.0, 2.01, 0.25), 2)
CHANNELS = ["B03", "B08", "B13"]
KEY = ["time", "channel", "lat", "lon"]
NEAR_KM = 250.0
DATA, RAOB = {}, {}


def track_test_cases():
    r20 = importlib.import_module("cnn_inference")
    net, stats, patch = r20.load_net()
    for case in TEST:
        ts.DZ_CROSS[case] = t24.DZ_FG
        a, b = (date.fromisoformat(x) for x in CASE_DAYS[case])
        days = [a + timedelta(days=i) for i in range((b - a).days + 1)]
        for h in TEMPLATES:
            f = C.INTER / f"amv_day_cnn_p15_{case}_{h}px.csv"
            if f.exists():
                print("exists", f, flush=True)
                continue
            tasks = [(case, d, C.DAY_SLOTS[k - 1:k + 2], h, "fg") for d in days for k in range(1, len(C.DAY_SLOTS) - 1)]
            with Pool(fix.NT) as pool:
                res = pool.map(ts.track, tasks)
            amv = pd.DataFrame([r for rs in res for r in rs]).reset_index(drop=True)
            amv["tpl_px"] = h
            amv["cth_cnn_km"] = r20.cnn_heights(net, stats, patch, case, amv)
            amv.to_csv(f, index=False)
            print(f"{case} {h} px: {len(amv)} AMVs {amv.channel.value_counts().to_dict()}", flush=True)


def near_sondes(a, raob):
    sites = raob[raob.cycle.dt.hour == 0].groupby("sid")[["lat", "lon"]].median()
    d = np.min([irw.bf.haversine_km(la, lo, a.lat.values, a.lon.values) for la, lo in sites.values], axis=0)
    return a[d <= NEAR_KM].reset_index(drop=True)


def prep(args):
    s, h, ch, dz = args
    a = DATA[(s, h)]
    b = a[a.channel == ch].reset_index(drop=True)
    b["p"] = app.merra_height_to_p(s, b.time.values, b.lat.values, b.lon.values, b.cth_cnn_km.values - dz)
    b = b.dropna(subset=["p"]).reset_index(drop=True)
    b["qi"] = qi_mod.quality_index(b, s)
    ev = irw.evaluate(b, RAOB[s], f"{h}px").dropna(subset=["vd"])
    ev = ev.merge(b[KEY + ["qi", "p"]].rename(columns={"p": "p_amv"}), on=KEY, how="left")
    ev = ev[r21.rule(ch, ev.p_amv.values)]
    return (s, h, ch, dz), ev.sort_values("qi", ascending=False)


def main():
    track_test_cases()
    n_ch, jma = {}, {}
    for s in SETS:
        RAOB[s] = pd.read_csv(C.INTER / f"raob_{s}.csv", parse_dates=["cycle", "launch"])
        j = pd.read_csv(C.INTER / f"amv_jma_{s}.csv", parse_dates=["cycle", "time"])
        j = j[j.cycle.dt.hour == 0].assign(channel=lambda x: x.typ.map({242: "B03", 250: "B08", 252: "B13"}))
        jma[s] = irw.evaluate(j, RAOB[s], "JMA").dropna(subset=["vd"])
        n_ch[s] = jma[s].channel.value_counts().to_dict()
        for h in TEMPLATES:
            a = pd.read_csv(C.INTER / f"amv_day_cnn_p15_{s}_{h}px.csv", parse_dates=["time"])
            DATA[(s, h)] = near_sondes(a, RAOB[s])
        print(f"{s}: JMA sonde pairs per channel {n_ch[s]}; AMVs near sondes "
              f"{ {h: len(DATA[(s, h)]) for h in TEMPLATES} }", flush=True)
    cache = C.TUNE_ROOT / "tune_select_store.pkl"
    if cache.exists():
        store = pd.read_pickle(cache)
    else:
        tasks = list(itertools.product(SETS, TEMPLATES, CHANNELS, DZ))
        with Pool(fix.NT) as p:
            store = dict(p.map(prep, tasks))
        pd.to_pickle(store, cache)

    cand = []
    for (s, h, ch, dz), ev in store.items():
        n = n_ch[s].get(ch, 0)
        top = ev.head(n)
        cand.append(dict(set=s, template_px=h, channel=ch, dz=dz, N_target=n,
                         SSE=float((top.vd ** 2).sum()), **ts.score(top)))
    cand = pd.DataFrame(cand)
    cand.round(3).to_csv(C.TABLES / "tune_candidates.csv", index=False)

    # selection on the tuning periods only
    tc = cand[cand.set.isin(TUNE)].assign(full=lambda x: x.N >= x.N_target)
    pooled = tc.groupby(["template_px", "channel", "dz"]).agg(N=("N", "sum"), SSE=("SSE", "sum"), full=("full", "all")).reset_index()
    pooled["RMSVD"] = np.sqrt(pooled.SSE / pooled.N)
    sel, best_h = [], None
    for h in TEMPLATES:
        dzs, sse, n = {}, 0.0, 0
        for ch in CHANNELS:
            g = pooled[(pooled.template_px == h) & (pooled.channel == ch)]
            g = g[g.full] if g.full.any() else g
            b = g.sort_values("RMSVD").iloc[0]
            dzs[ch] = float(b.dz)
            sse, n = sse + b.SSE, n + b.N
            sel.append(dict(template_px=h, channel=ch, dz=b.dz, N=b.N, RMSVD=b.RMSVD, all_dz_reach_count=bool(g.full.all())))
        r = np.sqrt(sse / n)
        sel.append(dict(template_px=h, channel="all", dz=np.nan, N=n, RMSVD=r))
        print(f"tuning, {h} px: dz per channel {dzs}, pooled RMSVD {r:.3f}", flush=True)
        if best_h is None or r < best_h[1]:
            best_h = (h, r, dzs)
    sel = pd.DataFrame(sel)
    sel.round(3).to_csv(C.TABLES / "tune_selected.csv", index=False)
    h, _, dzs = best_h
    lab = f"{h} px, dz " + "/".join(f"{ch}:{dzs[ch]}" for ch in CHANNELS)
    print(f"\nFROZEN CONFIGURATION (chosen on 2021): {lab}\n", flush=True)

    final = []
    for s in SETS:
        kind = "tuning (in-sample)" if s in TUNE else "TEST"
        top = pd.concat([store[(s, h, ch, dzs[ch])].head(n_ch[s].get(ch, 0)) for ch in CHANNELS])
        final.append(dict(set=s, kind=kind, method="JMA operational", **ts.score(jma[s])))
        final.append(dict(set=s, kind=kind, method=f"ours ({lab})", **ts.score(top)))
        for ch in CHANNELS:
            final.append(dict(set=s, kind=kind, method=f"    JMA {ch}", **ts.score(jma[s][jma[s].channel == ch])))
            final.append(dict(set=s, kind=kind, method=f"    ours {ch}", **ts.score(top[top.channel == ch])))
        for ly in ("high", "mid", "low"):
            final.append(dict(set=s, kind=kind, method=f"    JMA {ly}", **ts.score(jma[s][jma[s].layer == ly])))
            final.append(dict(set=s, kind=kind, method=f"    ours {ly}", **ts.score(top[top.layer == ly])))
    f = pd.DataFrame(final).round(2)
    f.to_csv(C.TABLES / "tune_final.csv", index=False)
    pd.set_option("display.width", 200)
    print(sel.round(3).to_string(index=False))
    print("\n== FINAL: configuration chosen on 2021, per-channel equal yield with JMA\n", f.to_string(index=False))


if __name__ == "__main__":
    main()
