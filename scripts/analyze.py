import pandas as pd

results = pd.read_csv("data/backtest.csv")

results["z"] = (results["stock_bps"] + results["hedge_bps"]) / results["premium_bps"]
print(results["z"].std())
print(results["z"].between(-1, 1).mean())

print(
    results.sort_values("z").head(10)[["trade_date", "premium_bps", "stock_bps", "hedge_bps", "z"]]
)

results["group"] = pd.qcut(results["premium_bps"], 4, labels=["lowest", "low", "high", "highest"])
print(results.groupby("group", observed=True)["z"].agg(["count", "std", "min"]).round(2))
