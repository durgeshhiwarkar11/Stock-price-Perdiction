"""Baseline, Linear Regression, Random Forest and LSTM forecasting."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from .data import FEATURES

LOOKBACK = 30


def predict_all(data, split, epochs=20, use_lstm=True):
    """Train on rows before `split`, predict next-day returns for the rest."""
    X, y = data[FEATURES].values, data["target"].values
    scaler = StandardScaler().fit(X[:split])  # fit on training data only
    X = scaler.transform(X)

    preds = {"Naive (no change)": np.zeros(len(y) - split)}
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=10,
            random_state=42, n_jobs=-1),
    }
    for name, model in models.items():
        preds[name] = model.fit(X[:split], y[:split]).predict(X[split:])

    if use_lstm:
        try:
            preds["LSTM"] = _lstm(X, y, split, epochs)
        except ImportError:
            print("TensorFlow not installed: skipping LSTM.")
    return preds


def _lstm(X, y, split, epochs):
    import tensorflow as tf
    from tensorflow.keras import layers
    tf.keras.utils.set_random_seed(42)

    # Window ending at day t predicts the return from t to t+1
    seq = np.array([X[i - LOOKBACK + 1:i + 1] for i in range(LOOKBACK - 1, len(X))])
    target = y[LOOKBACK - 1:]
    cut = split - LOOKBACK + 1
    scale = y[:split].std()

    model = tf.keras.Sequential([
        layers.Input((LOOKBACK, X.shape[1])),
        layers.LSTM(32),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    stop = tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)
    # validation_split takes the last 10% of the training period
    model.fit(seq[:cut], target[:cut] / scale, validation_split=0.1,
              epochs=epochs, batch_size=32, callbacks=[stop], verbose=0)
    return model.predict(seq[cut:], verbose=0).ravel() * scale
