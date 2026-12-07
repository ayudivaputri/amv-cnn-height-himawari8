# Data for the Introduction figure (motivation): new files only, in output/paper/
#  intro_val.csv     : 2021 validation collocations with CALIPSO top/base/second-layer top, BT13 lookup
#                      height (window-channel-only reference of 06_train_lightgbm.py) and CNN p15 height
#  intro_amv.csv     : Nanmadol AMVs in semi-transparent cloud where IR-window and CNN heights disagree
#  intro_sondes.csv  : the radiosonde profiles of these AMVs
import numpy as np
import pandas as pd
import importlib
import config as C

ml = importlib.import_module("06_train_lightgbm")
OUT = C.TEST / "output" / "paper"


def main():
    df = ml.load()
    tr, va = df[df.split == "train"], df[df.split == "validation"].copy()
    q = np.quantile(tr.tbb_13, np.linspace(0, 1, 201))
    med = np.array([tr.cth_km[(tr.tbb_13 >= a) & (tr.tbb_13 <= b)].median() for a, b in zip(q[:-1], q[1:])])
    va["z_bt"] = np.interp(va.tbb_13, 0.5 * (q[:-1] + q[1:]), med)
    p = pd.read_csv(f"{ml.ML}/pred_val_p15.csv")
    c = [x for x in p.columns if x.startswith("pred")][0]
    va = va.merge(p[["idx", c]].rename(columns={c: "z_cnn"}), on="idx", how="left")
    cols = ["time", "file", "lat", "lon", "cth_km", "cbh_km", "second_top_km", "n_cloud_layers", "opaque",
            "category", "tbb_13", "tbb_15", "z_bt", "z_cnn"]
    va[cols].to_csv(OUT / "intro_val.csv", index=False)
    print("intro_val", len(va), flush=True)

    a = pd.read_csv(C.INTER / "ablation_ours_Nanmadol2022.csv", parse_dates=["time"])
    k = a.constrained.astype(bool) & (a.btd_c25 >= 2.5) & (a.channel.isin(["B13", "B08"])) & \
        ((a.p_IRW - a.p_bestfit) > 150) & ((a.p_CNN - a.p_bestfit).abs() < 40) & (a.vd_IRW > 8) & (a.vd_CNN < 4)
    a = a[k].sort_values("vd_IRW", ascending=False)
    a.to_csv(OUT / "intro_amv.csv", index=False)
    r = pd.read_csv(C.INTER / "raob_Nanmadol2022.csv", parse_dates=["cycle", "launch"])
    r["snd"] = r.sid.astype(str) + "_" + r.cycle.dt.strftime("%Y%m%d")
    r[r.snd.isin(a.snd.unique()) & (r.cycle.dt.hour == 0)].to_csv(OUT / "intro_sondes.csv", index=False)
    print("intro_amv", len(a), flush=True)


if __name__ == "__main__":
    main()
