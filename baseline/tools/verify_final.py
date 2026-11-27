"""落地一致性检查：用磁盘上保存的 6 个模型 vs 内存里重新训练的同方案，选股必须一致。

用法（在项目根目录）：python tools/verify_final.py --data data
流程：以倒数第 6 个交易日前的数据训练 → 保存 → predict 加载 → 与内存训练对比 Top5。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

import features as F
import predict as P
import train as T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    assert len(F.MODEL_FEATURES) == 35, f"特征数应为 35，实际 {len(F.MODEL_FEATURES)}"
    assert abs(T.LABEL_CLIP - 0.30) < 1e-12, f"LABEL_CLIP 应为 0.30，实际 {T.LABEL_CLIP}"

    dataset = F.build_dataset(args.data, cache=True)
    frame, _ = T.training_frame(dataset)
    cal = pd.DatetimeIndex(sorted(dataset["date"].unique()))
    target = cal[-1]
    cutoff = cal[cal < target][-1 - 5]       # 留 5 个交易日 purge
    sub = frame[frame["date"] <= cutoff]
    print(f"train rows={len(sub)}, cutoff={cutoff.date()}, predict date={target.date()}")

    with tempfile.TemporaryDirectory() as d:
        entries = T.train_ensemble(sub, Path(d))
        models = [(e["mode"], __import__("lightgbm").Booster(model_file=str(Path(d) / e["file"])))
                  for e in entries]
    disk = P.predict_for_date(dataset, models, F.MODEL_FEATURES, str(target.date()))

    # 内存路径：直接用 fit_model 的 sklearn 对象
    mem_models = []
    for mode in T.MODES:
        for i in range(T.N_AVG):
            m = T.fit_model(sub, {"random_state": T.PARAMS["random_state"] + T.SEED_STEP * i}, label_mode=mode)
            mem_models.append((mode, m.booster_))
    mem = P.predict_for_date(dataset, mem_models, F.MODEL_FEATURES, str(target.date()))

    print("saved-models Top5:", list(disk["stock_id"]))
    print("in-memory    Top5:", list(mem["stock_id"]))
    assert list(disk["stock_id"]) == list(mem["stock_id"]), "保存/加载路径与内存路径选股不一致！"
    assert len(disk) == 5 and abs(disk["weight"].sum() - 1) < 1e-8
    print("OK: 一致，5 行，权重合计 1")


if __name__ == "__main__":
    main()
