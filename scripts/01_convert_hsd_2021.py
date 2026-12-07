# Convert the downloaded tuning-period HSD slots (tuning2021/hsd_raw/{YYYYMMDD}_{HHMM}/, 48 files each) to the
# P-Tree layout on the Nanmadol day grid (lat 42 -> 20, lon 128 -> 145, 0.02 deg; it contains the Baiu domain).
# Output: tuning2021/himawari/{YYYYMMDD}/NC_H08_{YYYYMMDD}_{HHMM}_R21_HSD.nc
# Waits for slots still being downloaded; stops once every expected slot is converted or the downloader has
# finished and no complete slot is left. Runs in the "sat" env. Raw files are kept (deleted later, after checks).
import glob
import os
import sys
import time
import numpy as np
import xarray as xr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hsd_to_ptree as H

T = os.path.join(os.environ.get("AMV_SCRATCH", "."), "tuning2021")
REF = (os.environ.get("AMV_ROOT", ".") + "/DATA/Himawari/Himawari_Nanmadol2022_day/20220917/"
       "NC_H08_20220917_0030_R21_CROP.nc")
EXPECTED = 84

ref = xr.open_dataset(REF, decode_timedelta=False)
lats, lons = ref.latitude.values, ref.longitude.values
enc = None
while True:
    done_any = False
    for folder in sorted(glob.glob(f"{T}/hsd_raw/*_*")):
        ymd, hhmm = os.path.basename(folder).split("_")
        out = f"{T}/himawari/{ymd}/NC_H08_{ymd}_{hhmm}_R21_HSD.nc"
        files = H.hsd_files(folder)
        if os.path.exists(out) or len(files) < 48 or glob.glob(f"{folder}/*.part"):
            continue
        t0 = time.time()
        try:
            ds = H.convert(files, lats, lons, "agg2km")
        except Exception as e:
            print(f"FAILED {ymd} {hhmm}: {e}", flush=True)
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
        ds.to_netcdf(out + ".tmp", encoding=enc)
        os.replace(out + ".tmp", out)
        nan = float(np.isnan(ds.tbb_13.values).mean())
        print(f"ok {ymd} {hhmm} ({time.time() - t0:.0f} s, tbb_13 NaN {nan:.3f}, "
              f"B13 mean {np.nanmean(ds.tbb_13.values):.1f} K)", flush=True)
        done_any = True
    n = len(glob.glob(f"{T}/himawari/*/*.nc"))
    # the downloader runs on the login node (not visible from a compute node): it writes "DONE hsd" when finished
    running = "DONE hsd" not in open(f"{T}/log_hsd.txt").read()
    if n >= EXPECTED or (not running and not done_any):
        print(f"DONE: {n} files", flush=True)
        break
    if not done_any:
        time.sleep(120)
