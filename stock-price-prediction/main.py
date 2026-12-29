"""Run the full pipeline: data -> EDA -> models -> comparison -> sentiment."""
import argparse
from pathlib import Path

from src.data import add_features, load_data
from src.eda import run_eda
from src.evaluate import evaluate
from src.models import predict_all
from src.sentiment import run_sentiment

ROOT = Path(__file__).parent


def main():
    p = argparse.ArgumentParser(description="Stock Price Prediction System")
    p.add_argument("--csv", help="CSV with Date,Open,High,Low,Close,Volume")
    p.add_argument("--ticker", help="Yahoo Finance symbol, e.g. RELIANCE.NS")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--no-lstm", action="store_true")
    args = p.parse_args()

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)

    df = load_data(args.csv, args.ticker)
    data = add_features(df)
    if len(data) < 200:
        raise SystemExit("Need at least 250 rows of price data.")
    run_eda(df, data, out)

    split = int(len(data) * 0.8)  # chronological split, no shuffling
    preds = predict_all(data, split, args.epochs, not args.no_lstm)
    print("\nModel comparison (test period)")
    print(evaluate(data, split, preds, out).to_string(index=False, float_format="%.4f"))

    model, report = run_sentiment(ROOT / "data" / "headlines.csv", out)
    print("\nNaive Bayes sentiment\n" + report)
    for text in ["Company shares surge on record profit",
                 "Stock tumbles after weak results"]:
        print(f"{text!r} -> {model.predict([text])[0]}")
    print(f"\nResults saved in {out}")


if __name__ == "__main__":
    main()
