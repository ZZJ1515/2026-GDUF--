"""训练 5 日收益预测模型（LightGBM）。

最终方案：35 个特征（25 原始 + 10 个 cs_ 排名特征），标签为 T+1 开盘买入、T+5 开盘卖出的
收益，训练前做 ±30% 缩尾。同时训练两种标签口径（demean=去周均值、rank=周内百分位）的模型，
每种口径用 N_AVG 个随机种子，共 6 个模型；predict.py 将各口径预测在周内排名后取平均（blend）。
模型文件保存到 models/，供 predict.py 加载。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import features as F

PARAMS = {
    "objective": "regression",
    "n_estimators": 500,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": 4,
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}
MIN_HISTORY = 120
LABEL_CLIP = float(os.environ.get("LABEL_CLIP", "0.30"))
MODES = ("demean", "rank")   # 最终方案的两种标签口径
N_AVG = 3                    # 每种口径的种子数
SEED_STEP = 1000             # 第 i 个种子 = random_state + SEED_STEP * i（与 backtest --avg 一致）


def training_frame(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    calendar = pd.DatetimeIndex(sorted(dataset["date"].unique()))
    dates = F.weekly_dates(calendar)
    frame = dataset[dataset["date"].isin(dates)]
    frame = frame[(frame["hist_days"] >= MIN_HISTORY) & frame[F.LABEL].notna()].copy()
    return frame, dates


def fit_model(frame: pd.DataFrame, overrides: dict | None = None,
              label_mode: str = "raw", label_col: str | None = None) -> lgb.LGBMRegressor:
    params = {**PARAMS, **(overrides or {})}
    col = label_col or F.LABEL
    raw = frame[col]
    y = raw.clip(-LABEL_CLIP, LABEL_CLIP)
    if label_mode == "demean":
        y = y - y.groupby(frame["date"]).transform("mean")
    elif label_mode == "rank":
        y = raw.groupby(frame["date"]).rank(pct=True) - 0.5
    elif label_mode != "raw":
        raise ValueError(f"unknown label_mode: {label_mode}")
    model = lgb.LGBMRegressor(**params)
    model.fit(frame[F.MODEL_FEATURES], y)
    return model


def model_name(mode: str, i: int) -> str:
    return f"lgb_{mode}_{i}.txt"


def train_ensemble(frame: pd.DataFrame, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for mode in MODES:
        for i in range(N_AVG):
            seed = PARAMS["random_state"] + SEED_STEP * i
            model = fit_model(frame, {"random_state": seed}, label_mode=mode)
            name = model_name(mode, i)
            model.booster_.save_model(str(out / name))
            entries.append({"file": name, "mode": mode, "seed": seed})
            print(f"trained {name} (seed={seed})", flush=True)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--models", default="models")
    args = parser.parse_args()

    dataset = F.build_dataset(args.data, cache=True)
    frame, _ = training_frame(dataset)
    out = Path(args.models)
    entries = train_ensemble(frame, out)

    (out / "features.json").write_text(
        json.dumps(F.MODEL_FEATURES, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta = {
        "label": F.LABEL,
        "label_clip": LABEL_CLIP,
        "min_history": MIN_HISTORY,
        "train_start": str(frame["date"].min().date()),
        "train_end": str(frame["date"].max().date()),
        "training_rows": int(len(frame)),
        "n_features": len(F.MODEL_FEATURES),
        "scheme": "blend(demean,rank) x seeds, rank-average",
        "models": entries,
        "params": PARAMS,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "params"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
