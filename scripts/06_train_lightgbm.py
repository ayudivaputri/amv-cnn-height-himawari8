# Ablation step 1: per-pixel cloud-top height from AHI (daytime), LightGBM baseline.
# Training: CALIPSO-AHI collocations 2016-2022 minus 2021 and case buffers; early stopping on 2021.
# Only fully cloudy pixels (all CALIPSO profiles in the pixel cloudy) are used for the height target.
# Output: TEST1/output/models/lgbm_day.txt, tables/ml_day_scores.csv (appended), predictions on 2021.
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from config import TEST, TABLES, SCRATCH

ML = str(SCRATCH / "ML_day")
MODELS = TEST / "output" / "models"
BANDS = [f"albedo_0{i}" for i in range(1, 7)] + [f"tbb_{i:02d}" for i in range(7, 17)]


def features(df):
    X = df[BANDS + ["SAZ", "SOZ", "lat"]].copy()
    X["d13_15"] = df.tbb_13 - df.tbb_15      # split window: thin cirrus
    X["d08_13"] = df.tbb_08 - df.tbb_13      # WV - IR: high opaque cloud
    X["d11_13"] = df.tbb_11 - df.tbb_13      # phase
    X["d16_13"] = df.tbb_16 - df.tbb_13      # CO2 slicing
    X["d07_13"] = df.tbb_07 - df.tbb_13      # 3.9 um (solar-contaminated by day)
    return X


def load():
    df = pd.read_csv(f"{ML}/colloc_day.csv", parse_dates=["time"])
    df["idx"] = np.arange(len(df))           # row in patches_day.npy
    df = df[(df.cloud_frac == 1) & df.cth_km.notna()].reset_index(drop=True)
    df["category"] = np.select([df.n_cloud_layers > 1, df.opaque == 0], ["multilayer", "thin single"], "opaque single")
    return df


def scores(y, p, df, model):
    rows = []
    for cat, m in [("all", np.ones(len(y), bool))] + [(c, (df.category == c).values) for c in
                                                      ("opaque single", "thin single", "multilayer")]:
        e = p[m] - y[m]
        rows.append(dict(model=model, subset=cat, N=int(m.sum()), MAE_km=np.abs(e).mean(),
                         RMSE_km=np.sqrt((e ** 2).mean()), bias_km=e.mean(), R2=1 - (e ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()))
    return pd.DataFrame(rows)


def append_scores(t):
    f = TABLES / "ml_day_scores.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(old):
        old = old[~old.model.isin(t.model.unique())]
    pd.concat([old, t]).round(3).to_csv(f, index=False)


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    df = load()
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    Xtr, Xva = features(tr), features(va)
    print(f"train {len(tr)}, validation (2021) {len(va)}, features {Xtr.shape[1]}")

    # reference: height from BT13 alone (1-D monotone fit), i.e. what a window-channel-only method can do
    q = np.quantile(tr.tbb_13, np.linspace(0, 1, 201))
    med = np.array([tr.cth_km[(tr.tbb_13 >= a) & (tr.tbb_13 <= b)].median() for a, b in zip(q[:-1], q[1:])])
    p_bt = np.interp(va.tbb_13, 0.5 * (q[:-1] + q[1:]), med)
    t = [scores(va.cth_km.values, p_bt, va, "BT13 only (lookup)")]

    params = dict(objective="huber", alpha=1.0, learning_rate=0.05, num_leaves=255, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)), verbose=-1)
    dtr = lgb.Dataset(Xtr, tr.cth_km)
    dva = lgb.Dataset(Xva, va.cth_km, reference=dtr)
    model = lgb.train(params, dtr, 5000, valid_sets=[dva], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(250)])
    model.save_model(str(MODELS / "lgbm_day.txt"))
    p = model.predict(Xva, num_iteration=model.best_iteration)
    t.append(scores(va.cth_km.values, p, va, "LightGBM per-pixel"))
    t = pd.concat(t)
    append_scores(t)
    print(t.round(3).to_string(index=False))
    imp = pd.Series(model.feature_importance("gain"), Xtr.columns).sort_values(ascending=False)
    print("\nfeature importance (gain share):\n", (imp / imp.sum()).round(3).head(12).to_string())
    pd.DataFrame({"idx": va.idx, "cth_km": va.cth_km, "pred_lgbm": p}).to_csv(f"{ML}/pred_val_lgbm.csv", index=False)


if __name__ == "__main__":
    main()
