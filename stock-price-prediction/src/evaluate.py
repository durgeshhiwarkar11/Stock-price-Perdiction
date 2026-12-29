"""Model comparison metrics and plots."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(data, split, preds, out):
    test = data.iloc[split:]
    close, y = test["Close"].values, test["target"].values
    actual = close * (1 + y)
    rows = []
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(test["Date"], actual, label="Actual", color="black")
    for name, ret in preds.items():
        price = close * (1 + ret)
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(actual, price),
            "RMSE": np.sqrt(mean_squared_error(actual, price)),
            "R2_price": r2_score(actual, price),
            "R2_return": r2_score(y, ret),
            # not defined for the no-change baseline
            "Direction_acc_%": np.nan if not ret.any()
            else np.mean((ret > 0) == (y > 0)) * 100,
        })
        ax.plot(test["Date"], price, label=name, linewidth=0.8)
    ax.set_title("Next-day closing price: actual vs predicted (test period)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "predictions.png", dpi=120)
    plt.close(fig)
    results = pd.DataFrame(rows).sort_values("RMSE")
    results.to_csv(out / "model_comparison.csv", index=False)
    return results
