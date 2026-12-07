# Module: Himawari-8 image reader for AMV tracking.
#   load : reads one P-Tree NetCDF image (B03 albedo, B08 and B13 brightness temperature) of a case or a
#          2021 tuning period
# The tracker itself (template matching with a MERRA-2 first guess) is in tracking.py.
import numpy as np
import xarray as xr
from config import CASES, DAY_DIRS, TRACK_CHANNELS

R_EARTH = 6371.0e3


def load(case, d, hhmm):
    f = sorted((DAY_DIRS[case] / f"{d:%Y%m%d}").glob(f"NC_H08_{d:%Y%m%d}_{hhmm}_*.nc"))
    if not f:
        return None
    ds = xr.open_dataset(f[0], decode_timedelta=False)
    lat0, lat1 = CASES[case]["lat"]
    lon0, lon1 = CASES[case]["lon"]
    lats = ds.latitude.values
    ds = ds.sel(latitude=slice(lat1, lat0) if lats[0] > lats[-1] else slice(lat0, lat1),
                longitude=slice(lon0, lon1))
    out = {v: ds[v].values.squeeze().astype(np.float32) for v in list(TRACK_CHANNELS.values()) + ["tbb_13", "SOZ"]}
    out["lat"], out["lon"] = ds.latitude.values, ds.longitude.values
    return out
