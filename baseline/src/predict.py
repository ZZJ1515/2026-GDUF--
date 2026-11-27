"""加载模型，在指定交易日选出 Top5 股票并等权配置。

最终方案：各标签口径（demean / rank）下取种子平均预测 → 当日横截面百分位排名 → 口径间平均。
输出 output/result.csv，列为 stock_id,weight，共 5 行、权重合计为 1。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import features as F

TOP_N = 5


def blend_scores(frame: pd.DataFrame, models: list[tuple[str, lgb.Booster]],
                 features: list[str]) -> np.ndarray:
    """models: [(mode, booster), ...]。返回与 frame 行对齐的综合得分。"""
    X = frame[features]
    by_mode: dict[str, list[np.ndarray]] = {}
    for mode, booster in models:
        by_mode.setdefault(mode, []).append(booster.predict(X))
    ranks = []
    for mode in sorted(by_mode):
        pred = np.mean(by_mode[mode], axis=0)
        ranks.append(pd.Series(pred).rank(pct=True).to_numpy())
    return np.mean(ranks, axis=0)


def predict_for_date(
    dataset: pd.DataFrame,
    models: list[tuple[str, lgb.Booster]],
    features: list[str],
    date: str,
    top_n: int = TOP_N,
) -> pd.DataFrame:
    target = pd.Timestamp(date)
    frame = dataset[(dataset["date"] == target) & (dataset["hist_days"] >= 120)].copy()
    if frame.empty:
        available = dataset["date"].max().date()
        raise SystemExit(f"{date} 无可用特征；数据快照最新日期为 {available}")
    frame = frame.reset_index(drop=True)
    frame["score"] = blend_scores(frame, models, features)
    frame = frame.dropna(subset=["score"])
    if len(frame) < top_n:
        raise SystemExit(f"{date} 可评分股票仅 {len(frame)} 只，不足 {top_n} 只")

    top = frame.sort_values(["score", "code"], ascending=[False, True]).head(top_n)
    return pd.DataFrame(
        {
            "stock_id": top["code"].astype(str).str.zfill(6).to_numpy(),
            "weight": np.full(len(top), 1.0 / top_n),
        }
    )


def load_models(model_dir: Path, meta: dict) -> list[tuple[str, lgb.Booster]]:
    return [
        (e["mode"], lgb.Booster(model_file=str(model_dir / e["file"])))
        for e in meta["models"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--models", default="models")
    parser.add_argument("--date", default=None, help="预测日，默认数据快照最新交易日")
    parser.add_argument("--out", default="output/result.csv")
    args = parser.parse_args()

    dataset = F.build_dataset(args.data, cache=True)
    target = args.date or str(dataset["date"].max().date())
    model_dir = Path(args.models)
    features = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))

    meta_path = model_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit("models/meta.json 不存在，请先运行 train.py")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    train_end = pd.Timestamp(meta["train_end"])
    if train_end >= pd.Timestamp(target):
        raise SystemExit(
            f"模型训练截止 {train_end.date()} 不早于预测日 {target}：训练标签已用到预测日之后的价格。"
            "请用冻结到 T 的数据重新运行 train.py"
        )
    models = load_models(model_dir, meta)

    result = predict_for_date(dataset, models, features, target)
    if len(result) != TOP_N:
        raise SystemExit(f"预测结果应为 {TOP_N} 行，实际 {len(result)} 行")
    if result["stock_id"].duplicated().any():
        raise SystemExit("预测结果存在重复股票代码")
    weight_sum = float(result["weight"].sum())
    if abs(weight_sum - 1.0) > 1e-8:
        raise SystemExit(f"权重合计应为 1，实际为 {weight_sum}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False, encoding="utf-8")
    print(
        f"saved {len(result)} rows to {out} (date={target}, "
        f"weight_sum={weight_sum:.4f}, top={','.join(result['stock_id'])}, "
        f"n_models={len(models)})"
    )


if __name__ == "__main__":
    main()
