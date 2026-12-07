# Convert Himawari-8 AHI HSD segments (NOAA AWS archive) to the P-Tree 0.02 deg lat/lon layout:
# albedo_01-06 (reflectance factor, 0-1, no solar-zenith normalisation), tbb_07-16 (K), SAZ, SAA, SOZ, SOA
# (deg) and Hour (UTC hours, per-pixel scan time). Runs in the "sat" conda environment (satpy, pyorbital).
#   method "nearest"  : nearest native pixel for every band
#   method "agg2km"   : 0.5/1 km bands averaged to the 2 km grid first, then nearest
# Usage (validation and production): see validate_hsd.py and the download/convert driver.
import glob
import numpy as np
import pandas as pd
import xarray as xr
from pyresample.geometry import AreaDefinition
from pyorbital import astronomy
from pyorbital.orbital import get_observer_look
from satpy import Scene

BANDS = [f"B{i:02d}" for i in range(1, 17)]
NAMES = {b: (f"albedo_{i:02d}" if i <= 6 else f"tbb_{i:02d}") for i, b in enumerate(BANDS, 1)}
SAT_LON, SAT_ALT_KM = 140.7, 35786.0


def target_area(lats, lons):
    """AreaDefinition whose pixel centres are exactly the given (descending lat, ascending lon) grid."""
    dlat, dlon = abs(float(lats[1] - lats[0])), float(lons[1] - lons[0])
    ext = (float(lons[0]) - dlon / 2, float(lats.min()) - dlat / 2, float(lons[-1]) + dlon / 2, float(lats.max()) + dlat / 2)
    return AreaDefinition("ptree", "P-Tree 0.02 deg", "latlon", "EPSG:4326", len(lons), len(lats), ext)


def convert(files, lats, lons, method="agg2km"):
    scn = Scene(reader="ahi_hsd", filenames=files)
    scn.load([b for b in BANDS[:6]], calibration="reflectance")
    scn.load([b for b in BANDS[6:]], calibration="brightness_temperature")
    if method == "agg2km":
        scn = scn.resample(scn.coarsest_area(), resampler="native")
    area = target_area(lats, lons)
    out = scn.resample(area, resampler="nearest", radius_of_influence=5000)
    ds = xr.Dataset(coords={"latitude": ("latitude", lats.astype(np.float32)),
                            "longitude": ("longitude", lons.astype(np.float32))})
    for b in BANDS:
        v = out[b].values.astype(np.float32)
        if b in BANDS[:6]:
            v = v / 100.0                                   # percent -> reflectance factor
        ds[NAMES[b]] = (("latitude", "longitude"), v)
    lon2, lat2 = np.meshgrid(lons, lats)
    # scan time: each segment has its own observation start/end time; within a segment the time is taken
    # as linear in the full-disk scan line (2 km grid, 550 lines per segment)
    nat = scn[BANDS[12]].attrs["area"]
    _, row = nat.get_array_indices_from_lonlat(lon2.ravel(), lat2.ravel())   # returns (column, row)
    row = np.ma.filled(row.astype(float), np.nan)
    seg_rows, seg_t = [], []
    for f in sorted(f for f in files if "_B13_" in f):
        sc = Scene(reader="ahi_hsd", filenames=[f])
        sc.load(["B13"])
        tp = sc["B13"].attrs["time_parameters"]
        k = int(f.split("_S")[-1][:2])
        seg_rows += [(k - 1) * 550, k * 550]
        seg_t += [pd.Timestamp(tp["observation_start_time"]).value, pd.Timestamp(tp["observation_end_time"]).value]
    o = np.argsort(seg_rows)
    t_ns = np.interp(np.nan_to_num(row, nan=np.nanmedian(row)), np.array(seg_rows)[o], np.array(seg_t, float)[o])
    t0, t1 = pd.Timestamp(int(min(seg_t))), pd.Timestamp(int(max(seg_t)))
    tt = pd.to_datetime(t_ns.astype("int64"))
    tt = pd.DatetimeIndex(tt)
    ds["Hour"] = (("latitude", "longitude"),
                  (tt.hour + tt.minute / 60 + tt.second / 3600).values.reshape(lat2.shape).astype(np.float32))
    alt, az = astronomy.get_alt_az(tt.values, lon2.ravel(), lat2.ravel())
    ds["SOZ"] = (("latitude", "longitude"), (90.0 - np.degrees(alt)).reshape(lat2.shape).astype(np.float32))
    ds["SOA"] = (("latitude", "longitude"), (np.degrees(az) % 360).reshape(lat2.shape).astype(np.float32))
    saa, sel = get_observer_look(np.full(lon2.size, SAT_LON), np.zeros(lon2.size), np.full(lon2.size, SAT_ALT_KM),
                                 tt.values, lon2.ravel(), lat2.ravel(), np.zeros(lon2.size))
    ds["SAZ"] = (("latitude", "longitude"), (90.0 - sel).reshape(lat2.shape).astype(np.float32))
    ds["SAA"] = (("latitude", "longitude"), (saa % 360).reshape(lat2.shape).astype(np.float32))
    ds.attrs.update(source="Himawari-8 AHI HSD (NOAA AWS noaa-himawari8), converted to the P-Tree layout",
                    method=method, start_time=str(t0), end_time=str(t1))
    return ds


def hsd_files(folder):
    return sorted(glob.glob(f"{folder}/HS_H08_*_FLDK_*.DAT*"))
