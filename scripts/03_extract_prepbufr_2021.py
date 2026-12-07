# Extract JMA AMVs and JMA radiosonde winds for the 2021 tuning periods (same reader and criteria as
# 02_extract_prepbufr_cases.py) -> output/intermediate/amv_jma_{Tune...}.csv, raob_{Tune...}.csv
import importlib
from datetime import datetime
from multiprocessing import Pool
import pandas as pd
import config as C

ex = importlib.import_module("02_extract_prepbufr_cases")
C.CASES = C.TUNE_CASES          # read_file looks up the domain in C.CASES (inherited by the forked workers)


def jobs():
    for case in C.TUNE_CASES:
        for day_dir in sorted((C.TUNE_PREPBUFR / case).glob("20*")):
            for hh in C.CYCLES:
                f = day_dir / f"prepbufr.gdas.{day_dir.name}.t{hh}z.nr"
                if f.exists():
                    yield case, f, datetime.strptime(day_dir.name + hh, "%Y%m%d%H")


if __name__ == "__main__":
    job_list = list(jobs())
    print(f"{len(job_list)} PREPBUFR files", flush=True)
    with Pool(min(8, len(job_list))) as pool:
        results = pool.map(ex.read_file, job_list)
    amv = pd.DataFrame([r for a, _ in results for r in a],
                       columns=["case", "cycle", "time", "typ", "lat", "lon", "p", "u", "v", "qm"])
    raob = pd.DataFrame([r for _, s in results for r in s],
                        columns=["case", "sid", "cycle", "launch", "lat", "lon", "p", "u", "v", "qm"])
    for case in C.TUNE_CASES:
        a, s = amv[amv.case == case], raob[raob.case == case]
        a.to_csv(C.INTER / f"amv_jma_{case}.csv", index=False)
        s.to_csv(C.INTER / f"raob_{case}.csv", index=False)
        d = a[a.cycle.dt.hour == 0]
        print(f"{case}: {len(a)} JMA AMVs ({len(d)} in 00 UTC cycle: "
              f"{d.typ.map({242: 'B03', 250: 'B08', 252: 'B13'}).value_counts().to_dict()}), "
              f"{s.groupby(['sid', 'cycle']).ngroups} radiosonde profiles from {s.sid.nunique()} stations",
              flush=True)
