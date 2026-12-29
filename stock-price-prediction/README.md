# Stock Price Prediction System

**Tech:** Python, Pandas, NumPy, Scikit-learn, TensorFlow/Keras (LSTM), NLP

## Features
- Preprocessing and exploratory analysis of historical OHLCV data
- Next-day price prediction with Linear Regression, Random Forest and LSTM
- Naive Bayes sentiment analysis of market headlines (TF-IDF features)
- Model comparison against a "no change" baseline

## Run
    pip install -r requirements.txt
    python main.py                        # synthetic data, works offline
    python main.py --ticker RELIANCE.NS   # real data, needs internet
    python main.py --csv data/mystock.csv

## Structure
    main.py            pipeline entry point
    src/data.py        loading, cleaning, features
    src/eda.py         analysis and plots
    src/models.py      baseline, LR, Random Forest, LSTM
    src/evaluate.py    metrics and comparison
    src/sentiment.py   Naive Bayes classifier
    data/headlines.csv small hand-made demo dataset
    outputs/           created when you run it

## Design choices
- Models predict the next-day **return**, then convert it to a price.
- Train/test split is chronological, and the scaler is fit on training data only.
- A high price R² is misleading, because tomorrow's price is close to today's.
  Compare RMSE with the naive baseline, and look at return R² and direction accuracy.

## Limitations
- The default data is random, so no model can learn a real signal from it.
- The headline set has only 40 examples; use a larger labelled dataset for real work.
- Sentiment is explored separately and is not an input to the price models.
- For learning only, not financial advice.
