# Module: cloud mask for the template statistics.
#   cloud_mask_model : LightGBM classifier (cloudy vs clear) trained on the CALIPSO collocations. Only pixels
#                      with P(cloud) >= 0.5 enter the template height.
import importlib
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
import config as C

ml = importlib.import_module("06_train_lightgbm")
MODELS = C.TEST / "output" / "models"
OFFSETS = np.round(np.arange(0.0, 1.51, 0.25), 2)
NT = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))


def cloud_mask_model():
    f = MODELS / "lgbm_cloudmask_day.txt"
    if f.exists():
        return lgb.Booster(model_file=str(f))
    df = pd.read_csv(f"{ml.ML}/colloc_day.csv")
    df = df[df.cloud_frac.isin([0, 1])]
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    params = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, num_threads=NT, verbose=-1)
    m = lgb.train(params, lgb.Dataset(ml.features(tr), tr.cloud_frac),
                  3000, valid_sets=[lgb.Dataset(ml.features(va), va.cloud_frac)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    m.save_model(str(f))
    p = m.predict(ml.features(va), num_iteration=m.best_iteration) >= 0.5
    print(f"cloud mask (2021): accuracy {(p == va.cloud_frac).mean():.3f}, "
          f"hit rate {p[va.cloud_frac == 1].mean():.3f}, false alarm {p[va.cloud_frac == 0].mean():.3f}")
    return m
