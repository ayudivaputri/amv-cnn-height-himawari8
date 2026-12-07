# Data for the method figure (new file, read-only on inputs): image crops around one B13 AMV near Wajima,
# 14 Sep 2022 00:40 UTC (the example of the introduction), CNN cloud-top map and cloud probability.
# Output: output/paper/method_example.npz
import numpy as np
import xarray as xr
import config as C

ROW, COL, R = 216, 408, 110          # template centre (row, col on the case grid) and crop half-size
f = C.DAY_DIRS["Nanmadol2022"] / "20220914" / "NC_H08_20220914_0040_R21_CROP.nc"
ds = xr.open_dataset(f)
sl = (slice(ROW - R, ROW + R), slice(COL - R, COL + R))
bands = [f"albedo_0{i}" for i in range(1, 7)] + [f"tbb_{i:02d}" for i in range(7, 17)]
crop = np.stack([ds[b].values[sl] for b in bands]).astype("f4")
lat, lon = ds.latitude.values[sl[0]], ds.longitude.values[sl[1]]
ML = str(C.SCRATCH / "ML_day")
cnn = np.load(f"{ML}/map_cache_cnn_p15/Nanmadol2022_20220914_0040.npz")["cth"].astype("f4")[sl]
pc = np.load(f"{ML}/map_cache/Nanmadol2022_20220914_0040.npz")["pc"].astype("f4")[sl]
np.savez_compressed(C.TEST / "output" / "paper" / "method_example.npz", bands=crop, names=np.array(bands),
                    lat=lat, lon=lon, cnn=cnn, pc=pc, row0=ROW - R, col0=COL - R, R=R)
print(crop.shape, cnn.shape, np.nanmax(cnn), lat[[0, -1]], lon[[0, -1]])
