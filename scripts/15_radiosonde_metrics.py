# Full set of AMV validation metrics (IWWG / CGMS style) for the final method and JMA, on the same
# radiosonde-collocated, equal-yield sample as the RMSVD table (midlevel_final_dz3), all four sets.
#   MVD, RMSVD, SD = sqrt(RMSVD^2 - MVD^2), NRMSVD = RMSVD / mean sonde speed, speed bias, u/v bias,
#   mean |direction difference| (sonde speed >= 2.5 m/s), speed correlation, mean AMV/sonde speed,
#   height: best-fit pressure (Velden & Bedka 2009) -> fraction constrained, mean dp, median |dp|, RMS dp,
#   fraction |dp| <= 50 hPa.  Plus the same O-B metrics vs ERA5 for the test cases (full domain, from 27).
# Output: tables/metrics_sonde.csv, tables/metrics_era5.csv
import os
os.environ["CNN_PATCH"] = "15"
import importlib
import numpy as np
import pandas as pd
import config as C

t26 = importlib.import_module("09_tune_midlevel")
t25, irw = t26.t25, t26.irw
H, B03_DZ = 24, 0.75
CHOICE = {"B08": ("max", 1.75, True, 6.0), "B13": ("max", 2.0, False, None)}
JMA_CH = {242: "B03", 250: "B08", 252: "B13"}


def metrics(g, uo="u_raob", vo="v_raob"):
    g = g.dropna(subset=[uo, vo])
    if not len(g):
        return dict(N=0)
    vd = np.hypot(g.u - g[uo], g.v - g[vo])
    s, so = np.hypot(g.u, g.v), np.hypot(g[uo], g[vo])
    mvd, rms = vd.mean(), np.sqrt((vd ** 2).mean())
    dd = np.abs((np.degrees(np.arctan2(g.v, g.u) - np.arctan2(g[vo], g[uo])) + 180) % 360 - 180)
    d = dict(N=len(g), MVD=mvd, RMSVD=rms, SD=np.sqrt(max(rms ** 2 - mvd ** 2, 0)), NRMSVD=rms / so.mean(),
             spd_amv=s.mean(), spd_ref=so.mean(), speed_bias=(s - so).mean(), u_bias=(g.u - g[uo]).mean(),
             v_bias=(g.v - g[vo]).mean(), dir_diff=dd[so >= 2.5].mean(), r_speed=np.corrcoef(s, so)[0, 1])
    if "constrained" in g:
        c = g[g.constrained.astype(bool)]
        d.update(frac_constrained=len(c) / len(g), dp_mean=c.dp.mean(), dp_med_abs=c.dp.abs().median(),
                 dp_rms=np.sqrt((c.dp ** 2).mean()), frac_dp50=(c.dp.abs() <= 50).mean())
    return d


def rows_for(out, s, kind, name, df, **kw):
    out.append(dict(set=s, kind=kind, method=name, subset="all", **metrics(df, **kw)))
    for col, vals in (("channel", ("B03", "B08", "B13")), ("layer", ("high", "mid", "low"))):
        for v in vals:
            out.append(dict(set=s, kind=kind, method=name, subset=v, **metrics(df[df[col] == v], **kw)))


def main():
    old = pd.read_pickle(C.TUNE_ROOT / "tune_select_store.pkl")
    store = pd.read_pickle(C.TUNE_ROOT / "midlevel_store_dz3.pkl")
    out = []
    for s in t25.SETS:
        kind = "tuning (in-sample)" if s in t25.TUNE else "TEST"
        raob = pd.read_csv(C.INTER / f"raob_{s}.csv", parse_dates=["cycle", "launch"])
        j = pd.read_csv(C.INTER / f"amv_jma_{s}.csv", parse_dates=["cycle", "time"])
        j = j[j.cycle.dt.hour == 0].assign(channel=lambda x: x.typ.map(JMA_CH))
        jev = irw.evaluate(j, raob, "JMA").dropna(subset=["vd"])
        n = jev.channel.value_counts().to_dict()
        ours = pd.concat([old[(s, H, "B03", B03_DZ)].head(n.get("B03", 0))]
                         + [t26.post(store[(s, ch, h, dz)], dm, T).head(n.get(ch, 0)) for ch, (h, dz, dm, T) in CHOICE.items()])
        rows_for(out, s, kind, "JMA", jev)
        rows_for(out, s, kind, "ours", ours)
    m = pd.DataFrame(out).round(3)
    m.to_csv(C.TABLES / "metrics_sonde.csv", index=False)

    e = []
    for s in ("Baiu2018", "Nanmadol2022"):
        for name in ("jma", "ours"):
            df = pd.read_csv(C.INTER / f"omb_era5_{name}_{s}.csv")
            rows_for(e, s, "TEST", name.upper() if name == "jma" else name, df, uo="u_b", vo="v_b")
    e = pd.DataFrame(e).round(3)
    e.to_csv(C.TABLES / "metrics_era5.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print("== vs radiosondes\n", m.round(2).to_string(index=False))
    print("\n== vs ERA5 (full domain, equal yield)\n", e.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
