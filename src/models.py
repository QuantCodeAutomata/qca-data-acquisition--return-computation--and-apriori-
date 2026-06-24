"""Price prediction models: Att-BiLSTM, LSTM, GRU, BiLSTM, Holt-Winters, ARIMA, HMM, XGBoost."""
import os
import random
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

os.environ["PYTHONHASHSEED"] = "42"
random.seed(42)
np.random.seed(42)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, MAPE, R-squared prediction metrics.

    Parameters
    ----------
    y_true : Ground truth values
    y_pred : Predicted values

    Returns
    -------
    dict with RMSE, MAE, MAPE, R2
    """
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))
    mape = float(np.mean(np.abs((y_pred - y_true) / y_true)) * 100)
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


# ─── Deep Learning Models ────────────────────────────────────────────────────

def _get_dot_product_attention_class():
    """Return DotProductAttention Keras Layer class.

    Custom — Context7 found no library equivalent (paper attention formula).
    S(x_i, q) = x_i^T * q, a_i = softmax(S), att(q, x) = sum(a_i * x_i)
    """
    import tensorflow as tf

    class DotProductAttention(tf.keras.layers.Layer):
        """Dot-product attention implementing paper's attention mechanism."""

        def build(self, input_shape):
            self.q = self.add_weight(
                name="query",
                shape=(input_shape[-1],),
                initializer="glorot_uniform",
                trainable=True,
            )
            super().build(input_shape)

        def call(self, h):
            # h: (batch, seq_len, hidden_dim)
            scores = tf.einsum("bij,j->bi", h, self.q)     # (batch, seq_len)
            weights = tf.nn.softmax(scores, axis=-1)        # (batch, seq_len)
            context = tf.einsum("bi,bij->bj", weights, h)  # (batch, hidden_dim)
            return context

        def get_config(self):
            return super().get_config()

    return DotProductAttention


def build_att_bilstm(seq_len: int = 100, hidden_units: int = 64, dropout_rate: float = 0.20):
    """Build Att-BiLSTM: two BiLSTM layers + dropout + dot-product attention + Dense(1).

    Architecture matches paper: BiLSTM(64)*2 -> Dropout(0.2) -> Attention -> Dense(1).
    Compiled with RMSprop optimizer and MAE loss per paper methodology.
    # Using Keras Bidirectional LSTM — Context7 confirmed
    """
    import tensorflow as tf
    tf.random.set_seed(42)

    DotProductAttention = _get_dot_product_attention_class()

    inputs = tf.keras.Input(shape=(seq_len, 1))
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(hidden_units, return_sequences=True)
    )(inputs)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(hidden_units, return_sequences=True)
    )(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    context = DotProductAttention()(x)
    outputs = tf.keras.layers.Dense(1)(context)

    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="rmsprop", loss="mae")
    return model


def build_lstm(seq_len: int = 100, hidden_units: int = 64, dropout_rate: float = 0.20):
    """Build two-layer LSTM model (forward only, no attention)."""
    import tensorflow as tf
    tf.random.set_seed(42)

    inputs = tf.keras.Input(shape=(seq_len, 1))
    x = tf.keras.layers.LSTM(hidden_units, return_sequences=True)(inputs)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.LSTM(hidden_units, return_sequences=False)(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="rmsprop", loss="mae")
    return model


def build_gru(seq_len: int = 100, hidden_units: int = 64, dropout_rate: float = 0.20):
    """Build two-layer GRU model."""
    import tensorflow as tf
    tf.random.set_seed(42)

    inputs = tf.keras.Input(shape=(seq_len, 1))
    x = tf.keras.layers.GRU(hidden_units, return_sequences=True)(inputs)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.GRU(hidden_units, return_sequences=False)(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="rmsprop", loss="mae")
    return model


def build_bilstm(seq_len: int = 100, hidden_units: int = 64, dropout_rate: float = 0.20):
    """Build BiLSTM without attention — GlobalAveragePooling collapses time dimension."""
    import tensorflow as tf
    tf.random.set_seed(42)

    inputs = tf.keras.Input(shape=(seq_len, 1))
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(hidden_units, return_sequences=True)
    )(inputs)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(hidden_units, return_sequences=True)
    )(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="rmsprop", loss="mae")
    return model


def train_deep_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 50,
    batch_size: int = 128,
    patience: int = 10,
    verbose: int = 0,
):
    """Train Keras model with early stopping and learning-rate reduction callbacks."""
    import tensorflow as tf

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=patience, restore_best_weights=True, monitor="val_loss"
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.5, patience=7, monitor="val_loss"
        ),
    ]
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=verbose,
    )
    return history


# ─── Holt-Winters ────────────────────────────────────────────────────────────

def fit_holt_winters(train_prices: np.ndarray, n_forecast: int) -> np.ndarray:
    """Fit Holt-Winters ExponentialSmoothing and forecast n_forecast steps ahead.

    # Using statsmodels ExponentialSmoothing — Context7 confirmed

    Parameters
    ----------
    train_prices : Training price series (1D array)
    n_forecast : Number of periods to forecast

    Returns
    -------
    np.ndarray of forecasted prices
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    model = ExponentialSmoothing(
        train_prices, trend="add", seasonal=None, initialization_method="estimated"
    ).fit(optimized=True)
    return np.array(model.forecast(n_forecast))


# ─── ARIMA ───────────────────────────────────────────────────────────────────

def fit_arima_rolling(
    train_prices: np.ndarray, test_prices: np.ndarray
) -> np.ndarray:
    """Rolling one-step-ahead ARIMA forecasts using pmdarima's update method.

    # Using pmdarima auto_arima — Context7 confirmed
    Order is detected once via auto_arima on training data; rolling predictions
    are produced by calling model.predict(1) then model.update([actual]) per step.
    statsmodels ARIMA.append() was removed in 0.14.x so pmdarima update is used.

    Parameters
    ----------
    train_prices : Training price series
    test_prices : Test price series (each value appended after forecasting)

    Returns
    -------
    np.ndarray of one-step-ahead predictions for each test period
    """
    from pmdarima import auto_arima

    am = auto_arima(
        train_prices,
        max_p=5,
        max_q=5,
        d=1,
        suppress_warnings=True,
        error_action="ignore",
        stepwise=True,
    )

    predictions = []
    for actual in test_prices:
        yhat = float(am.predict(n_periods=1)[0])
        predictions.append(yhat)
        am.update([actual])

    return np.array(predictions)


# ─── HMM ─────────────────────────────────────────────────────────────────────

def fit_hmm_predict(
    train_prices: np.ndarray,
    test_prices: np.ndarray,
    n_components: int = 3,
) -> np.ndarray:
    """Fit GaussianHMM on M_i returns; predict next-day price from current regime.

    # Using hmmlearn GaussianHMM — Context7 confirmed
    Prediction: p_next = p_current / (1 - mean_return_in_current_state)

    Parameters
    ----------
    train_prices : Training price series
    test_prices : Test price series
    n_components : Number of hidden regimes (default: 3 = bear/neutral/bull)

    Returns
    -------
    np.ndarray of predicted prices for test period
    """
    from hmmlearn.hmm import GaussianHMM

    train_returns = (train_prices[1:] - train_prices[:-1]) / train_prices[1:]
    obs = train_returns.reshape(-1, 1)

    mdl = GaussianHMM(
        n_components=n_components,
        covariance_type="full",
        n_iter=100,
        random_state=42,
    )
    mdl.fit(obs)
    state_means = mdl.means_.flatten()

    predictions = []
    all_prices = np.concatenate([train_prices, test_prices])
    n_train = len(train_prices)
    # Cap Viterbi window to last 252 observations to keep O(1) per step
    viterbi_window = 252

    for i in range(len(test_prices)):
        current_price = all_prices[n_train + i - 1]
        start = max(0, n_train + i - viterbi_window)
        window_prices = all_prices[start: n_train + i]
        if len(window_prices) < 2:
            predictions.append(current_price)
            continue
        rets = (window_prices[1:] - window_prices[:-1]) / window_prices[1:]
        state_seq = mdl.predict(rets.reshape(-1, 1))
        current_state = int(state_seq[-1])
        mean_return = float(state_means[current_state])
        # M_i formula: p_next = p_current / (1 - M_i)
        predicted = current_price / (1.0 - mean_return)
        predictions.append(predicted)

    return np.array(predictions)


# ─── XGBoost ─────────────────────────────────────────────────────────────────

def fit_xgboost(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> np.ndarray:
    """Fit XGBoost regressor on flattened sliding-window features.

    # Using xgboost XGBRegressor — Context7 confirmed

    Parameters
    ----------
    X_train : Training windows (n_train, window_size)
    y_train : Training labels (n_train,)
    X_test : Test windows (n_test, window_size)

    Returns
    -------
    np.ndarray of test predictions (n_test,)
    """
    from xgboost import XGBRegressor

    mdl = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        random_state=42,
        verbosity=0,
    )
    mdl.fit(X_train, y_train)
    return mdl.predict(X_test)
