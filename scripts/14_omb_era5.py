# O-B against ERA5 for the final method (chosen on 2021) and JMA operational AMVs, test cases only.
# Background: ERA5 hourly u, v on 37 pressure levels (0.25 deg), interpolated linearly in time (between
# consecutive hours), in log p, and bilinearly in lat/lon to each AMV (time, lat, lon, assigned pressure).
# ERA5 case files hold 00-02 and 12-14 UTC; an AMV without a bracketing hour pair takes the nearest hour
# within 1 h (JMA 23:10 -> 00 UTC), otherwise it is skipped.
#  (A) sonde-collocated sample: exactly the AMVs of the RMSVD table (midlevel_final_dz3), so O-B and
#      O-sonde are on the same vectors.
#  (B) full domain: every AMV in the case box at 00-01 UTC. JMA: all 00:10 and 01:10 AMVs. Ours: final
#      method, JMA channel rules and B08 filters, ranked by QI, top N per channel = JMA's count (equal yield).
# Output: tables/omb_era5_sonde_sample.csv, tables/omb_era5_full_domain.csv
import os
os.environ["CNN_PATCH"] = "15"
import importlib
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
import config as C

t26 = importlib.import_module("09_tune_midlevel")
t25, irw, app, qi_mod, r21 = t26.t25, t26.irw, t26.app, t26.qi_mod, t26.r21
H = 24
B03_DZ = 0.75
CHOICE = {"B08": ("max", 1.75, True, 6.0), "B13": ("max", 2.0, False, None)}
ERA5 = str(C.SCRATCH / "ERA5" / "cases")
TEST = ["Baiu2018", "Nanmadol2022"]
JMA_CH = {242: "B03", 250: "B08", 252: "B13"}


class Era5:
    def __init__(self, case):
        files = sorted(f for f in os.listdir(f"{ERA5}/{case}") if f.startswith("era5_pl_") and f.endswith(".nc"))
        ds = xr.concat([xr.open_dataset(f"{ERA5}/{case}/{f}")[["u", "v"]] for f in files], "valid_time")
        ds = ds.sortby("valid_time").sortby("pressure_level").sortby("latitude")
        self.t = pd.DatetimeIndex(ds.valid_time.values)
        self.lp = np.log(ds.pressure_level.values)
        ax = (np.arange(len(self.t), dtype=float), self.lp, ds.latitude.values, ds.longitude.values)
        kw = dict(bounds_error=False, fill_value=np.nan)
        self.iu = RegularGridInterpolator(ax, ds.u.values.astype(np.float32), **kw)
        self.iv = RegularGridInterpolator(ax, ds.v.values.astype(np.float32), **kw)

    def tindex(self, times):
        """Fractional index into valid_time: linear between hours 1 h apart, else nearest hour within 1 h."""
        th = (pd.DatetimeIndex(times) - self.t[0]).total_seconds().values / 3600
        hh = (self.t - self.t[0]).total_seconds().values / 3600
        k = np.clip(np.searchsorted(hh, th, side="right") - 1, 0, len(hh) - 2)
        gap = hh[k + 1] - hh[k]
        frac = (th - hh[k]) / gap
        out = np.where((gap <= 1.0001) & (frac >= 0) & (frac <= 1), k + frac, np.nan)
        near = np.abs(hh[None, :] - th[:, None])
        j, dmin = near.argmin(1), near.min(1)
        return np.where(np.isnan(out) & (dmin <= 1.0001), j, out)

    def uv(self, times, lat, lon, p):
        x = np.c_[self.tindex(times), np.log(np.asarray(p, float)), lat, lon]
        return self.iu(x), self.iv(x)


def omb(df, e):
    df = df.copy()
    df["u_b"], df["v_b"] = e.uv(df.time.values, df.lat.values, df.lon.values, df.p.values)
    df["vd_b"] = np.hypot(df.u - df.u_b, df.v - df.v_b)
    df["spd_bias_b"] = np.hypot(df.u, df.v) - np.hypot(df.u_b, df.v_b)
    df["layer"] = pd.cut(df.p, [0, 400, 700, 1100], labels=["high", "mid", "low"], right=False)
    return df


def stats(g, sonde=True):
    w = g.dropna(subset=["vd_b"])
    d = dict(N=len(w), MVD_b=w.vd_b.mean(), RMSVD_b=np.sqrt((w.vd_b ** 2).mean()), speed_bias_b=w.spd_bias_b.mean())
    if sonde:
        d.update(RMSVD_sonde=np.sqrt((w.vd ** 2).mean()), speed_bias_sonde=w.spd_bias.mean())
    return d


def table(rows, s, df, method, sonde):
    rows.append(dict(set=s, method=method, subset="all", **stats(df, sonde)))
    for ch in ("B03", "B08", "B13"):
        rows.append(dict(set=s, method=method, subset=ch, **stats(df[df.channel == ch], sonde)))
    for ly in ("high", "mid", "low"):
        rows.append(dict(set=s, method=method, subset=ly, **stats(df[df.layer == ly], sonde)))


def ours_all(s, box):
    """Final method on every AMV of the case box (not only near sondes), with QI."""
    a = pd.read_csv(C.INTER / f"amv_day_cnn_p15_{s}_{H}px.csv", parse_dates=["time"])
    a = a[a.lat.between(*box["lat"]) & a.lon.between(*box["lon"])].reset_index(drop=True)
    out = []
    for ch in ("B03", "B08", "B13"):
        b = a[a.channel == ch].reset_index(drop=True)
        if ch == "B03":
            z = b.cth_cnn_km.values - B03_DZ
        else:
            b = pd.concat([b, t26.template_features(s, b)], axis=1)
            b["spread"] = b.z_q90 - b.z_q10
            hv, dz, dm, T = CHOICE[ch]
            z = t26.height(b, hv) - dz
        b["p"] = app.merra_height_to_p(s, b.time.values, b.lat.values, b.lon.values, z)
        b = b.dropna(subset=["p"]).reset_index(drop=True)
        b["qi"] = qi_mod.quality_index(b, s)
        b = b[r21.rule(ch, b.p.values)]
        if ch != "B03":
            if dm:
                b = b[(b.p < 400) | (b.p > 700)]
            if T is not None:
                b = b[b.spread <= T]
        out.append(b.sort_values("qi", ascending=False))
        print(f"  {s} {ch}: {len(b)} AMVs after height, rules and filters", flush=True)
    return out


def main():
    old = pd.read_pickle(C.TUNE_ROOT / "tune_select_store.pkl")
    store = pd.read_pickle(C.TUNE_ROOT / "midlevel_store_dz3.pkl")
    ra, rb = [], []
    for s in TEST:
        e = Era5(s)
        box = C.CASES[s]
        raob = pd.read_csv(C.INTER / f"raob_{s}.csv", parse_dates=["cycle", "launch"])
        j = pd.read_csv(C.INTER / f"amv_jma_{s}.csv", parse_dates=["cycle", "time"])
        j = j[j.cycle.dt.hour == 0].assign(channel=lambda x: x.typ.map(JMA_CH))

        # (A) sonde-collocated sample
        jev = irw.evaluate(j, raob, "JMA").dropna(subset=["vd"])
        n = jev.channel.value_counts().to_dict()
        ours = pd.concat([old[(s, H, "B03", B03_DZ)].head(n.get("B03", 0))]
                         + [t26.post(store[(s, ch, h, dz)], dm, T).head(n.get(ch, 0)) for ch, (h, dz, dm, T) in CHOICE.items()])
        for name, df in (("JMA operational", jev), ("ours final", ours)):
            d = omb(df, e)
            miss = d.vd_b.isna().sum()
            if miss:
                print(f"  {s} {name}: {miss} AMVs without ERA5 background", flush=True)
            table(ra, s, d, name, True)

        # (B) full domain, 00-01 UTC, equal yield per channel
        jb = j[(j.time.dt.hour.isin([0, 1])) & j.lat.between(*box["lat"]) & j.lon.between(*box["lon"])]
        jb = omb(jb, e).dropna(subset=["vd_b"])
        nb = jb.channel.value_counts().to_dict()
        oa = ours_all(s, box)
        ob = omb(pd.concat([g.head(nb.get(g.channel.iloc[0], 0)) for g in oa if len(g)]), e).dropna(subset=["vd_b"])
        print(f"  {s} full domain: JMA {nb}, ours {ob.channel.value_counts().to_dict()}", flush=True)
        table(rb, s, jb, "JMA operational", False)
        table(rb, s, ob, "ours final", False)
        ob.to_csv(C.INTER / f"omb_era5_ours_{s}.csv", index=False)
        jb.to_csv(C.INTER / f"omb_era5_jma_{s}.csv", index=False)

    pd.set_option("display.width", 250)
    A = pd.DataFrame(ra).round(2)
    B = pd.DataFrame(rb).round(2)
    A.to_csv(C.TABLES / "omb_era5_sonde_sample.csv", index=False)
    B.to_csv(C.TABLES / "omb_era5_full_domain.csv", index=False)
    print("\n== (A) sonde-collocated sample: O-B (ERA5) and O-sonde on the same AMVs\n", A.to_string(index=False))
    print("\n== (B) full domain 00-01 UTC, equal yield per channel: O-B (ERA5)\n", B.to_string(index=False))


if __name__ == "__main__":
    main()
