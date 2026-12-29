"""Exploratory data analysis: summary statistics and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import FEATURES


def run_eda(df, data, out):
    df.describe().to_csv(out / "summary_statistics.csv")
    data[FEATURES + ["target"]].corr().to_csv(out / "correlations.csv")

    fig, ax = plt.subplots(3, 1, figsize=(11, 10))
    ax[0].plot(df["Date"], df["Close"], label="Close")
    for w in (20, 50):
        ax[0].plot(df["Date"], df["Close"].rolling(w).mean(), label=f"{w}-day MA")
    ax[0].set_title("Closing price and moving averages")
    ax[0].legend()
    ax[1].hist(data["return_1d"], bins=60)
    ax[1].set_title("Distribution of daily returns")
    ax[2].plot(data["Date"], data["volatility_10"])
    ax[2].set_title("10-day rolling volatility")
    fig.tight_layout()
    fig.savefig(out / "eda.png", dpi=120)
    plt.close(fig)
