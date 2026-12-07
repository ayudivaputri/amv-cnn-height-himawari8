# Collocate CALIPSO 1 km cloud layers with daytime Himawari-8 training strips (ML training set).
#   label      : top of the highest cloud layer with CAD score >= 70 (manuscript: topmost layer)
#   parallax   : CALIPSO position is shifted to where AHI sees a cloud at that height (sub-satellite 140.7E)
#   time       : |CALIPSO time - AHI scan time of the pixel| <= 5 min (AHI "Hour" variable, per pixel)
#   aggregation: 1 km profiles falling in the same 0.02 deg pixel are merged (median height)
# Output (scratch): ML_day/colloc_day.csv (one row per AHI pixel) and ML_day/patches_day.npy
#                   (N, 16 bands, 15, 15) float16, row order identical to the CSV.
import glob
import os
from datetime import datetime
from multiprocessing import Pool
import numpy as np
import pandas as pd
import xarray as xr
from pyhdf.SD import SD, SDC
from config import ROOT, SCRATCH

TRAIN = ROOT / "DATA" / "Himawari" / "Himawari_train_day_calipso"
CALIPSO = ROOT / "DATA" / "CALIPSO" / "01kmCLay_V5"
OUT = str(SCRATCH / "ML_day")
BANDS = [f"albedo_0{i}" for i in range(1, 7)] + [f"tbb_{i:02d}" for i in range(7, 17)]
PATCH = 15
MAX_DT_MIN = 5.0
MIN_CAD = 70
MAX_SZA = 80.0
SAT_LON, R_EARTH, R_SAT = 140.7, 6371.0, 42164.0
BUFFERS = [("2022-09-10", "2022-09-23"), ("2018-06-25", "2018-07-12")]   # case windows, excluded


def xyz(lat, lon, r):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)], -1)


def parallax(lat, lon, h_km):
    """Apparent (lat, lon) on the surface where AHI sees a cloud at (lat, lon, h_km)."""
    s = xyz(0.0, SAT_LON, R_SAT)
    p = xyz(lat, lon, R_EARTH + h_km)
    d = p - s
    a = (d * d).sum(-1)
    b = 2 * (d * s).sum(-1)
    c = (s * s).sum() - R_EARTH ** 2
    t = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)       # first surface hit seen from the satellite
    x = s + t[:, None] * d
    return np.rad2deg(np.arcsin(x[:, 2] / R_EARTH)), np.rad2deg(np.arctan2(x[:, 1], x[:, 0]))


def read_calipso(path):
    sd = SD(path, SDC.READ)
    g = lambda n: sd.select(n)[:]
    d = dict(lat=g("Latitude")[:, 0], lon=g("Longitude")[:, 0], t=g("Profile_UTC_Time")[:, 0],
             sza=g("Solar_Zenith_Angle")[:, 0], nlay=g("Number_Layers_Found")[:, 0].astype(int),
             top=g("Layer_Top_Altitude"), base=g("Layer_Base_Altitude"), fcf=g("Feature_Classification_Flags"),
             cad=g("CAD_Score"), ptop=g("Layer_Top_Pressure"), ttop=g("Layer_Top_Temperature"),
             opq=g("Opacity_Flag"))
    sd.end()
    return d


def labels(c, idx):
    """Per profile: topmost confident cloud layer and multilayer information."""
    out = []
    for i in idx:
        n = c["nlay"][i]
        if n <= 0:
            out.append((0, np.nan, np.nan, np.nan, np.nan, 0, 0, np.nan, 0))
            continue
        ftype = c["fcf"][i, :n] & 7
        phase = (c["fcf"][i, :n] >> 5) & 3
        conf = (ftype == 2) & (c["cad"][i, :n] >= MIN_CAD)
        if not conf.any():
            out.append(None)                                  # only aerosol / low-confidence features
            continue
        k = int(np.argmax(conf))
        ks = np.where(conf)[0]
        second = c["top"][i, ks[1]] if len(ks) > 1 else np.nan
        out.append((1, c["top"][i, k], c["base"][i, k], c["ptop"][i, k], c["ttop"][i, k],
                    int(phase[k]), int(c["opq"][i, k]), second, len(ks)))
    return out


def process(fpath):
    name = os.path.basename(fpath)
    stamp = datetime.strptime(name[7:20], "%Y%m%d_%H%M")
    day = stamp.date()
    for a, b in BUFFERS:
        if pd.Timestamp(a) <= pd.Timestamp(day) <= pd.Timestamp(b):
            return None, None, f"{name}: in case buffer, skipped"
    grans = [g for g in glob.glob(str(CALIPSO / f"{day:%Y}" / f"*{day:%Y-%m-%d}T*ZD.hdf"))
             if abs((datetime.strptime(g[-25:-6], "%Y-%m-%dT%H-%M-%S") - stamp).total_seconds()) < 2.5 * 3600]
    if not grans:
        return None, None, f"{name}: no CALIPSO granule"
    ds = xr.open_dataset(fpath, decode_timedelta=False)
    lat, lon = ds.latitude.values, ds.longitude.values
    dlat, dlon = float(lat[1] - lat[0]), float(lon[1] - lon[0])
    img = np.stack([ds[b].values.squeeze() for b in BANDS]).astype(np.float32)
    hour = ds["Hour"].values.squeeze()
    geo = {v: ds[v].values.squeeze() for v in ("SAZ", "SAA", "SOZ", "SOA")}
    ny, nx = hour.shape
    rows = []
    for g in grans:
        c = read_calipso(g)
        m = ((c["lat"] >= lat.min()) & (c["lat"] <= lat.max()) & (c["lon"] >= lon.min()) &
             (c["lon"] <= lon.max()) & (c["sza"] < MAX_SZA))
        idx = np.where(m)[0]
        if idx.size == 0:
            continue
        lab = labels(c, idx)
        keep = [j for j, l in enumerate(lab) if l is not None]
        idx = idx[keep]
        lab = np.array([lab[j] for j in keep], dtype=float)
        if idx.size == 0:
            continue
        h = np.where(lab[:, 0] == 1, lab[:, 1], 0.0)
        alat, alon = parallax(c["lat"][idx], c["lon"][idx], h)
        r = np.rint((alat - lat[0]) / dlat).astype(int)
        cc = np.rint((alon - lon[0]) / dlon).astype(int)
        inside = (r >= 0) & (r < ny) & (cc >= 0) & (cc < nx)
        tday = np.floor(c["t"][idx])
        t_cal = (c["t"][idx] - tday) * 24.0
        dt = np.full(idx.size, np.inf)
        dt[inside] = (t_cal[inside] - hour[r[inside], cc[inside]]) * 60.0
        ok = inside & (np.abs(dt) <= MAX_DT_MIN)
        for j in np.where(ok)[0]:
            rows.append((r[j], cc[j], c["lat"][idx[j]], c["lon"][idx[j]], dt[j], *lab[j]))
    if not rows:
        return None, None, f"{name}: no matched profile"
    cols = ["row", "col", "lat_cal", "lon_cal", "dt_min", "cloudy", "cth_km", "cbh_km", "ctp_hpa", "ctt_c",
            "phase", "opaque", "second_top_km", "n_cloud_layers"]
    p = pd.DataFrame(rows, columns=cols)
    agg = p.groupby(["row", "col"]).agg(
        n_prof=("cloudy", "size"), cloud_frac=("cloudy", "mean"), cth_km=("cth_km", "median"),
        cth_std=("cth_km", "std"), cbh_km=("cbh_km", "median"), ctp_hpa=("ctp_hpa", "median"),
        ctt_c=("ctt_c", "median"), phase=("phase", lambda x: x[x > 0].mode().iloc[0] if (x > 0).any() else 0),
        opaque=("opaque", "max"), second_top_km=("second_top_km", "median"),
        n_cloud_layers=("n_cloud_layers", "max"), lat_cal=("lat_cal", "mean"), lon_cal=("lon_cal", "mean"),
        dt_min=("dt_min", "mean")).reset_index()
    rr, cl = agg.row.values, agg.col.values
    agg["lat"], agg["lon"] = lat[rr], lon[cl]
    for k, b in enumerate(BANDS):
        agg[b] = img[k, rr, cl]
    for v, a in geo.items():
        agg[v] = a[rr, cl]
    agg["time"] = pd.Timestamp(day) + pd.to_timedelta(hour[rr, cl], unit="h")
    agg["file"] = name
    half = PATCH // 2
    pad = np.pad(img, ((0, 0), (half, half), (half, half)), constant_values=np.nan)
    patches = np.stack([pad[:, i:i + PATCH, j:j + PATCH] for i, j in zip(rr, cl)]).astype(np.float16)
    return agg, patches, f"{name}: {len(agg)} pixels"


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(str(TRAIN / "*" / "*.nc")))
    if os.environ.get("TEST_N"):                       # quick test on a subset
        files = files[:: len(files) // int(os.environ["TEST_N"])]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        res = pool.map(process, files, chunksize=4)
    msgs = [m for _, _, m in res]
    tabs = [a for a, _, _ in res if a is not None]
    pats = [p for a, p, _ in res if a is not None]
    df = pd.concat(tabs, ignore_index=True)
    df["split"] = np.where(df.time.dt.year == 2021, "validation", "train")
    df.to_csv(f"{OUT}/colloc_day.csv", index=False)
    np.save(f"{OUT}/patches_day.npy", np.concatenate(pats))
    skipped = pd.Series([m.split(": ")[1] for m in msgs if not m.endswith("pixels")]).value_counts()
    print(f"{len(files)} files; skipped: {skipped.to_dict()}")
    print(f"{len(df)} pixels ({(df.cloud_frac == 1).sum()} fully cloudy, {(df.cloud_frac == 0).sum()} clear, "
          f"{((df.cloud_frac > 0) & (df.cloud_frac < 1)).sum()} mixed)")
    cloudy = df[df.cloud_frac == 1]
    print(cloudy.groupby("split").agg(N=("cth_km", "size"), cth_mean=("cth_km", "mean"),
                                      multilayer=("n_cloud_layers", lambda x: (x > 1).mean()),
                                      ice=("phase", lambda x: (x == 1).mean())).round(3))
    print("dt_min abs mean:", round(df.dt_min.abs().mean(), 2), " patches:", np.load(f"{OUT}/patches_day.npy", mmap_mode="r").shape)


if __name__ == "__main__":
    main()
