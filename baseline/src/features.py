"""特征工程：把日线面板转换为 (date, code) 的横截面样本。

官方快照支持 train.csv.gz（stock_code/date/OHLCV）或旧版 prices.csv.gz。
所有特征只使用当日及之前的数据；标签为 T+1 开盘到 T+5 开盘的收益。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60", "ret_120",
    "vol_20", "vol_60",
    "ma_gap_5", "ma_gap_10", "ma_gap_20", "ma_gap_60",
    "rsi_14", "range_pos_20", "dd_60",
    "high_52w_gap", "low_52w_gap",
    "volume_ratio", "amount_ratio", "turnover_20", "log_amount_20",
    "beta_60", "corr_60", "skew_20", "kurt_20",
    "idx_ret_5", "idx_ret_20", "idx_ret_60", "idx_vol_20",
    "breadth", "dispersion",
    # v2 新增：隔夜/日内收益拆分、流动性、彩票效应、下偏波动、量价背离
    "gap_5", "intraday_5", "ret_20_skip1", "illiq_20", "max_ret_20",
    "dvol_20", "vol_ratio", "turnover_ratio", "corr_vp_20", "range_pos_60",
    # v3 新增：规模、成交额集中度、换手不稳、涨停次数、特质动量
    "log_mktcap", "amt_conc_20", "turnover_cv_20", "limit_up_20", "idiosyn_mom_20",
]
LABEL = "fwd_ret_5"
LABEL_10 = "fwd_ret_10"       # 辅助标签：T+1 开盘到 T+10 开盘，仅用于多周期集成
LABEL_20 = "fwd_ret_20"       # 辅助标签：T+1 开盘到 T+20 开盘
LABEL_RANK = "xs_rank"        # 当日横截面百分位（-1..1），只保留相对强弱
LABEL_DEMEAN = "xs_demean"    # 当日横截面去均值收益，剥离市场共同涨跌
MARKET_FEATURES = ["idx_ret_5", "idx_ret_20", "idx_ret_60", "idx_vol_20", "breadth", "dispersion"]
CS_BASE = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60", "ret_20_skip1",
    "vol_20", "vol_60", "vol_ratio",
    "rsi_14", "log_amount_20", "turnover_20", "turnover_ratio", "illiq_20",
    "range_pos_20", "range_pos_60", "dd_60", "high_52w_gap", "low_52w_gap",
    "beta_60", "skew_20", "kurt_20", "max_ret_20", "gap_5", "intraday_5",
    "amount_ratio", "corr_vp_20",
    "log_mktcap", "amt_conc_20", "turnover_cv_20", "limit_up_20", "idiosyn_mom_20",
]
MODEL_FEATURES = [f for f in FEATURES if f not in MARKET_FEATURES] + [f"cs_{name}" for name in CS_BASE]

# v1（原始 35 维）保留一份，便于回测脚本做同口径对照；新增特征按上方列表追加。
MODEL_FEATURES_V1 = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60", "ret_120", "vol_20", "vol_60",
    "ma_gap_5", "ma_gap_10", "ma_gap_20", "ma_gap_60", "rsi_14", "range_pos_20", "dd_60",
    "high_52w_gap", "low_52w_gap", "volume_ratio", "amount_ratio", "turnover_20",
    "log_amount_20", "beta_60", "corr_60", "skew_20", "kurt_20",
] + [
    "cs_ret_1", "cs_ret_5", "cs_ret_20", "cs_ret_60", "cs_vol_20", "cs_rsi_14",
    "cs_log_amount_20", "cs_turnover_20", "cs_range_pos_20", "cs_dd_60",
]
MODEL_FEATURES = MODEL_FEATURES_V1
ALIASES = {
    "stock_code": "code", "股票代码": "code",
    "date": "date", "日期": "date",
    "open": "open", "开盘": "open",
    "close": "close", "收盘": "close",
    "high": "high", "最高": "high",
    "low": "low", "最低": "low",
    "volume": "volume", "成交量": "volume",
    "amount": "amount", "成交额": "amount",
    "turnover": "turnover", "换手率": "turnover",
    "stock_name": "name", "名称": "name",
}


def _first_existing(data_dir: Path, names: list[str]) -> Path:
    for name in names:
        path = data_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"{data_dir} 下缺少数据文件，尝试过 {names}")


def _clean_code(series: pd.Series) -> pd.Series:
    """统一成 6 位数字代码，兼容整数、浮点与带交易所后缀的写法。"""
    text = series.astype(str).str.strip()
    text = text.str.replace(r"\.0+$", "", regex=True)
    text = text.str.replace(r"\.(SZ|SH|BJ)$", "", regex=True, case=False)
    return text.str.zfill(6)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={col: ALIASES.get(col, col) for col in df.columns})
    if "code" in df.columns:
        df["code"] = _clean_code(df["code"])
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_data(data_dir: str | Path = "data") -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    universe = _normalize(pd.read_csv(_first_existing(data_dir, ["universe.csv"])))
    if "name" not in universe.columns:
        universe["name"] = universe["code"]
    universe = universe.drop_duplicates(subset="code").reset_index(drop=True)

    prices = _normalize(
        pd.read_csv(
            _first_existing(data_dir, ["train.csv.gz", "train.csv", "prices.csv.gz", "prices.csv"]),
            dtype={"code": str, "stock_code": str},
        )
    )
    # 题目规定股票池以 universe.csv 为准，池外代码不参与训练与选股。
    prices = prices[prices["code"].isin(set(universe["code"]))].copy()
    if prices.empty:
        raise ValueError("行情文件中没有与 universe.csv 匹配的股票代码，请检查代码格式（应为 6 位）")
    prices = (
        prices.drop_duplicates(subset=["date", "code"], keep="last")
        .sort_values(["code", "date"])
        .reset_index(drop=True)
    )

    try:
        index = _normalize(pd.read_csv(_first_existing(data_dir, ["index.csv"])))
    except FileNotFoundError:
        # 没有指数文件时，用全池等权收益合成一条市场基准，仅用于 Beta/相关性
        ret = prices.groupby("code", sort=False)["close"].pct_change(fill_method=None)
        synthetic = ret.groupby(prices["date"]).mean().fillna(0.0).add(1.0).cumprod() * 1000.0
        index = pd.DataFrame({"date": synthetic.index, "close": synthetic.values})

    try:
        calendar = pd.read_csv(data_dir / "calendar.csv")
        date_col = "trade_date" if "trade_date" in calendar.columns else "date"
        calendar["trade_date"] = pd.to_datetime(calendar[date_col])
    except FileNotFoundError:
        calendar = pd.DataFrame({"trade_date": sorted(index["date"].unique())})
    return {"universe": universe, "prices": prices, "index": index, "calendar": calendar}


def to_wide(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    out = {}
    for col in ["open", "close", "high", "low", "volume", "amount", "turnover"]:
        wide = (
            prices.pivot(index="date", columns="code", values=col)
            .reindex(calendar)
            .sort_index()
        )
        out[col] = wide
    raw_close = out["close"].copy()
    out["close"] = out["close"].ffill()
    listed = raw_close.notna().cummax()
    for col in ["volume", "amount", "turnover"]:
        out[col] = out[col].fillna(0.0).where(listed)
    out["listed"] = listed
    out["hist_days"] = raw_close.notna().cumsum()
    return out


def build_features(wide: dict[str, pd.DataFrame], index: pd.DataFrame) -> pd.DataFrame:
    close, high, low = wide["close"], wide["high"], wide["low"]
    open_px = wide["open"].where(wide["open"] > 0)
    volume, amount, turnover = wide["volume"], wide["amount"], wide["turnover"]
    ret = close.pct_change(fill_method=None)
    feats: dict[str, pd.DataFrame] = {}

    for n in [1, 5, 10, 20, 60, 120]:
        feats[f"ret_{n}"] = close.pct_change(n, fill_method=None)
    for n in [20, 60]:
        feats[f"vol_{n}"] = ret.rolling(n).std()
    for n in [5, 10, 20, 60]:
        feats[f"ma_gap_{n}"] = close / close.rolling(n).mean() - 1.0

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    feats["rsi_14"] = 100.0 - 100.0 / (1.0 + rs)

    low20, high20 = low.rolling(20).min(), high.rolling(20).max()
    feats["range_pos_20"] = (close - low20) / (high20 - low20).replace(0, np.nan)
    feats["dd_60"] = close / close.rolling(60).max() - 1.0
    feats["high_52w_gap"] = close / close.rolling(252).max() - 1.0
    feats["low_52w_gap"] = close / close.rolling(252).min() - 1.0

    feats["volume_ratio"] = volume.rolling(5).mean() / volume.rolling(20).mean().replace(0, np.nan)
    feats["amount_ratio"] = amount.rolling(5).mean() / amount.rolling(20).mean().replace(0, np.nan)
    feats["turnover_20"] = turnover.rolling(20).mean()
    feats["log_amount_20"] = np.log1p(amount.rolling(20).mean())

    # --- v2 特征：把日收益拆成隔夜与日内两段，二者在 A 股方向往往相反 ---
    prev_close = close.shift(1)
    gap = open_px / prev_close - 1.0
    intraday = close / open_px - 1.0
    feats["gap_5"] = gap.rolling(5).mean()
    feats["intraday_5"] = intraday.rolling(5).mean()
    # 跳过最近 1 日的 20 日动量，避开短期反转对动量的污染
    feats["ret_20_skip1"] = close.shift(1) / close.shift(20) - 1.0
    # Amihud 非流动性：单位成交额带来的价格冲击，小盘/流动性差的股票此值更高
    feats["illiq_20"] = (ret.abs() / amount.replace(0, np.nan)).rolling(20).mean() * 1e9
    # 彩票偏好：近 20 日单日最大涨幅，抬升过快的股票其后 5 日往往偏弱
    feats["max_ret_20"] = ret.rolling(20).max()
    feats["dvol_20"] = ret.clip(upper=0).rolling(20).std()
    feats["vol_ratio"] = ret.rolling(20).std() / ret.rolling(60).std().replace(0, np.nan)
    feats["turnover_ratio"] = turnover.rolling(5).mean() / turnover.rolling(20).mean().replace(0, np.nan)
    vol_chg = volume.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    feats["corr_vp_20"] = ret.rolling(20).corr(vol_chg)
    low60, high60 = low.rolling(60).min(), high.rolling(60).max()
    feats["range_pos_60"] = (close - low60) / (high60 - low60).replace(0, np.nan)

    idx_close = index.set_index("date")["close"].reindex(close.index).astype(float)
    idx_ret = idx_close.pct_change(fill_method=None)
    win = 60
    cov = ret.mul(idx_ret, axis=0).rolling(win).mean() - ret.rolling(win).mean().mul(
        idx_ret.rolling(win).mean(), axis=0
    )
    feats["beta_60"] = cov.div(idx_ret.rolling(win).var(), axis=0)
    feats["corr_60"] = ret.rolling(60).corr(idx_ret)
    feats["skew_20"] = ret.rolling(20).skew()
    feats["kurt_20"] = ret.rolling(20).kurt()

    # --- v3 特征：规模、成交额结构、换手稳定性、涨停、特质动量 ---
    # 数据里没有市值，但 成交额 / 换手率 = 流通市值（元），取 20 日中位数压掉异常值
    mktcap = (amount / turnover.where(turnover > 0)).where(close.notna())
    feats["log_mktcap"] = np.log(mktcap.rolling(20, min_periods=10).median())
    # 成交额集中度：20 日内最大单日成交额占比，越高说明"一天把量放完"
    amount_20 = amount.rolling(20, min_periods=10)
    feats["amt_conc_20"] = amount_20.max() / amount_20.sum().replace(0, np.nan)
    # 换手率不稳：20 日换手率的变异系数
    turnover_20 = turnover.rolling(20, min_periods=10)
    feats["turnover_cv_20"] = turnover_20.std() / turnover_20.mean().replace(0, np.nan)
    # 近 20 日涨停次数，涨跌停幅度按板块区分（创业板/科创板 20%，其余 10%）
    limit = pd.Series(
        [0.195 if str(c)[:2] in ("30", "68") else 0.095 for c in close.columns],
        index=close.columns,
    )
    feats["limit_up_20"] = ret.ge(limit - 0.005).rolling(20, min_periods=10).sum()
    # 特质动量：20 日收益扣掉 beta 传导的市场部分
    feats["idiosyn_mom_20"] = close.pct_change(20, fill_method=None) - feats["beta_60"].mul(
        idx_ret.rolling(20, min_periods=10).sum(), axis=0
    )

    # 横截面排名在宽表上按行计算，等价于按日 groupby.rank，但快一个数量级。
    # 排名把"当期市场水位"消掉，只留下同一时点股票之间的相对位置。
    for name in CS_BASE:
        feats[f"cs_{name}"] = feats[name].rank(axis=1, pct=True)

    stack = pd.concat(feats, axis=1)
    stack.columns = pd.MultiIndex.from_product([list(feats), close.columns], names=["feature", "code"])
    long = (
        stack.stack(level="code", future_stack=True)
        .rename_axis(index=["date", "code"])
        .reset_index()
    )

    market = pd.DataFrame({
        "idx_ret_5": idx_close.pct_change(5, fill_method=None),
        "idx_ret_20": idx_close.pct_change(20, fill_method=None),
        "idx_ret_60": idx_close.pct_change(60, fill_method=None),
        "idx_vol_20": idx_ret.rolling(20).std(),
        "breadth": (close > close.rolling(20).mean()).mean(axis=1),
        "dispersion": feats["ret_5"].std(axis=1),
    }, index=close.index)
    market.index.name = "date"
    long = long.merge(market.reset_index(), on="date", how="left")

    fwd = open_px.shift(-5) / open_px.shift(-1) - 1.0
    label = fwd.stack(future_stack=True).rename(LABEL).reset_index()
    label.columns = ["date", "code", LABEL]
    long = long.merge(label, on=["date", "code"], how="left")
    for horizon, name in ((10, LABEL_10), (20, LABEL_20)):
        aux = (open_px.shift(-horizon) / open_px.shift(-1) - 1.0)
        aux = aux.stack(future_stack=True).rename(name).reset_index()
        aux.columns = ["date", "code", name]
        long = long.merge(aux, on=["date", "code"], how="left")

    hist = wide["hist_days"].stack(future_stack=True).rename("hist_days").reset_index()
    hist.columns = ["date", "code", "hist_days"]
    long = long.merge(hist, on=["date", "code"], how="left")
    # 选股只比较同一时点的相对强弱，把标签里的市场共同涨跌去掉可以少学一半噪声。
    long[LABEL_DEMEAN] = long[LABEL] - long.groupby("date")[LABEL].transform("mean")
    long[LABEL_RANK] = long.groupby("date")[LABEL].rank(pct=True) * 2.0 - 1.0
    keep = FEATURES + [f"cs_{name}" for name in CS_BASE] + [
        LABEL, LABEL_10, LABEL_20, LABEL_DEMEAN, LABEL_RANK,
    ]
    for col in keep:
        long[col] = pd.to_numeric(long[col], errors="coerce").astype("float32")
    return long


DATA_FILES = [
    "universe.csv",
    "index.csv",
    "calendar.csv",
    "train.csv.gz",
    "train.csv",
    "prices.csv.gz",
    "prices.csv",
]


def _cache_is_fresh(data_dir: Path, cache_path: Path) -> bool:
    """缓存早于任一原始文件时失效，避免换了快照却读到旧特征。"""
    if not cache_path.exists():
        return False
    sources = [data_dir / name for name in DATA_FILES if (data_dir / name).exists()]
    if not sources:
        return False
    newest = max(src.stat().st_mtime for src in sources)
    return cache_path.stat().st_mtime >= newest


# 缓存文件同时记录了特征清单指纹：改了特征代码而原始行情没变时，旧缓存也必须重建。
CACHE_VERSION = "v3-" + hashlib.md5(
    "|".join(MODEL_FEATURES + [LABEL, LABEL_10, LABEL_20, LABEL_DEMEAN, LABEL_RANK]).encode("utf-8")
).hexdigest()[:8]


def _read_cache(cache_path: Path) -> pd.DataFrame | None:
    if not cache_path.exists():
        return None
    try:
        obj = pd.read_pickle(cache_path)
    except Exception:  # 缓存损坏或来自旧格式，直接重建
        return None
    if isinstance(obj, dict) and obj.get("version") == CACHE_VERSION:
        return obj["data"]
    return None


def build_dataset(data_dir: str | Path = "data", cache: bool = True) -> pd.DataFrame:
    data_dir = Path(data_dir)
    cache_path = data_dir / "dataset.pkl"
    if cache and _cache_is_fresh(data_dir, cache_path):
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached
        print("dataset cache was built by another feature version, rebuilding")
    raw = load_data(data_dir)
    last_date = raw["prices"]["date"].max()
    calendar = pd.DatetimeIndex(raw["calendar"]["trade_date"].sort_values().unique())
    # 快照冻结在 T 日：交易日列表若带出 T 之后日期，也不能凭前值填充生成"假"行情。
    calendar = calendar[calendar <= last_date]
    if len(calendar) == 0:
        calendar = pd.DatetimeIndex(sorted(raw["prices"]["date"].unique()))
    wide = to_wide(raw["prices"], calendar)
    long = build_features(wide, raw["index"])
    long = long.sort_values(["date", "code"]).reset_index(drop=True)
    if cache:
        try:
            pd.to_pickle({"version": CACHE_VERSION, "data": long}, cache_path)
        except OSError:
            print(f"warning: {cache_path} 不可写，跳过特征缓存（不影响本次运行）")
    return long


def weekly_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(pd.DatetimeIndex(calendar))
    return pd.DatetimeIndex(s.groupby(s.dt.to_period("W")).max().sort_values().values)


def make_model_frame(dataset: pd.DataFrame, dates: pd.DatetimeIndex, min_history: int = 120) -> pd.DataFrame:
    df = dataset[dataset["date"].isin(dates)].copy()
    df = df[df["hist_days"] >= min_history]
    return df
