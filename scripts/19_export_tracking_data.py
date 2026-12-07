# Data for the tracking illustration (new file, read-only on inputs): B13 crops at 00:30, 00:40, 00:50 UTC on
# 14 Sep 2022 around the example AMV near Wajima (template centre row 216, col 408, 24 px), the MERRA-2 first
# guess (LightGBM template height - 0.75 km, as in 07_amv_tuning_2021.py), and the forward/backward NCC surfaces.
# Output: output/paper/tracking_example.npz
import importlib
from datetime import date
import cv2
import numpy as np
import pandas as pd
import config as C

ts = importlib.import_module("tracking")
trk = importlib.import_module("himawari_image")
CASE, D, SLOTS = "Nanmadol2022", date(2022, 9, 14), ["0030", "0040", "0050"]
RC, CC, H, RAD, DZ_FG, CR = 216, 408, 24, 8, 0.75, 60
prev, mid, nxt = [trk.load(CASE, D, s) for s in SLOTS]
var = C.TRACK_CHANNELS["B13"]
r0, c0 = RC - H // 2, CC - H // 2
cache = np.load(f"{ts.CACHE}/{CASE}_{D:%Y%m%d}_0040.npz")
z = ts.tpl_height(cache["cth"], cache["pc"], cache["bt13"], r0, c0, H, "B13")
lat, lon = mid["lat"], mid["lon"]
t = pd.Timestamp("2022-09-14 00:40")
p_fg = ts.app.merra_height_to_p(CASE, np.array([t.to_datetime64()]), lat[[RC]], lon[[CC]], np.array([z - DZ_FG]))
ufg, vfg = ts.qi_mod.merra_wind(CASE, np.array([t.to_datetime64()]), lat[[RC]], lon[[CC]], p_fg)
dlat, dlon = float(lat[1] - lat[0]), float(lon[1] - lon[0])
kx = np.deg2rad(dlon) * trk.R_EARTH * np.cos(np.deg2rad(lat[RC])) / C.DT_S
ky = np.deg2rad(dlat) * trk.R_EARTH / C.DT_S
dr0, dc0 = int(round(vfg[0] / ky)), int(round(ufg[0] / kx))
tpl = mid[var][r0:r0 + H, c0:c0 + H]


def surface(img, sr, sc):
    rs, cs = r0 + sr - RAD, c0 + sc - RAD
    win = img[rs:rs + H + 2 * RAD, cs:cs + H + 2 * RAD]
    return cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)


ccf, ccb = surface(nxt[var], dr0, dc0), surface(prev[var], -dr0, -dc0)
fw = ts.match(nxt[var], tpl, r0, c0, dr0, dc0, RAD)
bw = ts.match(prev[var], tpl, r0, c0, -dr0, -dc0, RAD)
sl = (slice(RC - CR, RC + CR), slice(CC - CR, CC + CR))
np.savez_compressed(C.TEST / "output" / "paper" / "tracking_example.npz",
                    img=np.stack([prev[var][sl], mid[var][sl], nxt[var][sl]]), lat=lat[sl[0]], lon=lon[sl[1]],
                    cr=CR, h=H, rad=RAD, dr0=dr0, dc0=dc0, fw=np.array(fw), bw=np.array(bw), ccf=ccf, ccb=ccb,
                    z_fg=z - DZ_FG, p_fg=p_fg, u_fg=ufg, v_fg=vfg, kx=kx, ky=ky, std=tpl.std())
uf, vf, ub, vb = fw[1] * kx, fw[0] * ky, -bw[1] * kx, -bw[0] * ky
print("first guess", z - DZ_FG, p_fg, ufg, vfg, (dr0, dc0), "fw", fw, "bw", bw)
print("u,v", 0.5 * (uf + ub), 0.5 * (vf + vb), "fw", uf, vf, "bw", ub, vb, "std", tpl.std(), "sign dlat", dlat)
