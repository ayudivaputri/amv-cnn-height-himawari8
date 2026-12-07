# Extract a CALIPSO L1B 532 nm attenuated-backscatter curtain for the intro figure (new file, read-only on inputs).
# Usage: python 17_calipso_curtain.py <l1b.hdf> <out.npz> <lat_min> <lat_max>
import sys
import numpy as np
from pyhdf.SD import SD, SDC
from pyhdf.HDF import HDF

f, out, la0, la1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
sd = SD(f, SDC.READ)
lat = sd.select("Latitude")[:, 0]
lon = sd.select("Longitude")[:, 0]
t = sd.select("Profile_UTC_Time")[:, 0]
m = (lat >= la0) & (lat <= la1)
i0, i1 = (int(x) for x in np.where(m)[0][[0, -1]])
b = sd.select("Total_Attenuated_Backscatter_532")[i0:i1 + 1, :].astype("f4")
h = HDF(f)
vs = h.vstart()
md = vs.attach("metadata")
names = [x[0] for x in md.fieldinfo()]
alt = np.array(md.read(1)[0][names.index("Lidar_Data_Altitudes")], dtype="f4")
md.detach(); vs.end(); h.close()
b[b < -0.5] = np.nan
n = 15                                   # average 15 profiles (~5 km along track)
k = (len(b) // n) * n
bb = np.nanmean(b[:k].reshape(-1, n, b.shape[1]), axis=1)
keep = alt <= 20.5
np.savez_compressed(out, beta=bb[:, keep], alt=alt[keep], lat=lat[i0:i0 + k].reshape(-1, n).mean(1),
                    lon=lon[i0:i0 + k].reshape(-1, n).mean(1), utc=t[i0:i0 + k].reshape(-1, n).mean(1))
print("profiles", i1 - i0 + 1, "->", bb.shape, "alt", alt[keep].min(), alt[keep].max(), "utc", t[i0], t[i1])
