# Extract JMA AMVs (SATWND, SAID 173) and JMA radiosonde wind profiles (ADPUPA TYP 220)
# from the 00 and 12 UTC PREPBUFR cycles of each case -> output/intermediate/*.csv
import struct
from datetime import datetime, timedelta
from multiprocessing import Pool

import ncepbufr
import numpy as np
import pandas as pd

import config as C


def values(arr):
    return np.ma.filled(np.ma.asarray(arr, dtype=float), np.nan)


def station_id(b):
    raw = np.ma.getdata(b.read_subset("SID"))[0, 0]
    return struct.pack("d", raw).decode("ascii", "ignore").strip("\x00 ")


def in_box(lat, lon, box):
    return box["lat"][0] <= lat <= box["lat"][1] and box["lon"][0] <= lon <= box["lon"][1]


def read_file(job):
    case, path, cycle_time = job
    box = C.CASES[case]
    amv, raob = [], []
    b = ncepbufr.open(str(path))
    while b.advance() == 0:
        if b.msg_type == "SATWND":
            while b.load_subset() == 0:
                said, typ, lon, lat, dhr = values(b.read_subset("SAID TYP XOB YOB DHR"))[:, 0]
                if said != C.JMA_SAID or int(typ) not in C.JMA_TYP or not in_box(lat, lon, box):
                    continue
                p, u, v, qm = values(b.read_subset("POB UOB VOB WQM"))[:, 0]
                if np.isnan(p) or np.isnan(u) or qm > C.GOOD_QM:
                    continue
                amv.append((case, cycle_time, cycle_time + timedelta(hours=float(dhr)),
                            int(typ), lat, lon, p, u, v, int(qm)))
        elif b.msg_type == "ADPUPA":
            while b.load_subset() == 0:
                typ, lon, lat, dhr = values(b.read_subset("TYP XOB YOB DHR"))[:, 0]
                if int(typ) != C.RAOB_TYP or not in_box(lat, lon, box):
                    continue
                sid = station_id(b)
                if not (sid.isdigit() and C.RAOB_SID_RANGE[0] <= int(sid) <= C.RAOB_SID_RANGE[1]):
                    continue
                lev = values(b.read_subset("POB UOB VOB WQM"))
                launch = cycle_time + timedelta(hours=float(dhr))
                for p, u, v, qm in lev.T:
                    if np.isnan(p) or np.isnan(u) or qm > C.GOOD_QM:
                        continue
                    raob.append((case, sid, cycle_time, launch, lat, lon, p, u, v, int(qm)))
    b.close()
    return amv, raob


def jobs():
    for case in C.CASES:
        for day_dir in sorted((C.PREPBUFR / case).glob("20*")):
            for hh in C.CYCLES:
                f = day_dir / f"prepbufr.gdas.{day_dir.name}.t{hh}z.nr"
                if f.exists():
                    yield case, f, datetime.strptime(day_dir.name + hh, "%Y%m%d%H")


if __name__ == "__main__":
    C.INTER.mkdir(parents=True, exist_ok=True)
    job_list = list(jobs())
    print(f"{len(job_list)} PREPBUFR files", flush=True)
    with Pool(min(8, len(job_list))) as pool:
        results = pool.map(read_file, job_list)
    amv = pd.DataFrame([r for a, _ in results for r in a],
                       columns=["case", "cycle", "time", "typ", "lat", "lon", "p", "u", "v", "qm"])
    raob = pd.DataFrame([r for _, s in results for r in s],
                        columns=["case", "sid", "cycle", "launch", "lat", "lon", "p", "u", "v", "qm"])
    for case in C.CASES:
        a, s = amv[amv.case == case], raob[raob.case == case]
        a.to_csv(C.INTER / f"amv_jma_{case}.csv", index=False)
        s.to_csv(C.INTER / f"raob_{case}.csv", index=False)
        print(f"{case}: {len(a)} JMA AMVs, {s.groupby(['sid', 'cycle']).ngroups} radiosonde profiles "
              f"from {s.sid.nunique()} stations {sorted(s.sid.unique())}", flush=True)
