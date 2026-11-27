import json, sys, statistics as st

prefix = sys.argv[1]            # 例如 reports_seed 或 reports_reg
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
seeds = range(1, n + 1)
rows = [json.load(open(f"{prefix}{s}/backtest_metrics.json")) for s in seeds]

def get(r, key):
    return r["overall"]["lightgbm"][key]

def yr(r, y):
    return r["by_year"][f"lightgbm_{y}"]["avg_excess"]

ex = [get(r, "avg_excess") * 100 for r in rows]
ic = [get(r, "avg_rank_ic") for r in rows]
print(f"平均超额均值 {st.mean(ex):.3f}%  范围 {min(ex):.3f}~{max(ex):.3f}%")
print(f"RankIC均值 {st.mean(ic):.4f}")
for y in range(2019, 2027):
    v = [yr(r, y) * 100 for r in rows]
    print(f"{y}: {st.mean(v):+.2f}%")