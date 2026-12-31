import pandas as pd

results = pd.read_csv("data/backtest.csv")

results["z"] = (results["stock_bps"] + results["hedge_bps"]) / results["premium_bps"]
print(results["z"].std())
print(results["z"].between(-1, 1).mean())
