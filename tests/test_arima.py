"""
Unit Tests für das ARIMA-Modell.
"""

import pytest
import pandas as pd
import numpy as np
import os
from time_series.models.arima.ARIMA import ARIMAModel


@pytest.fixture
def sample_data():
    """Creates Example Data for tests."""
    np.random.seed(42)
    n = 50
    t = np.arange(n)
    close_prices = 100 + 0.5 * t + np.random.normal(0, 1, n)
    
    df = pd.DataFrame({
        'close': close_prices,
        'timestamp': pd.date_range('2024-01-01', periods=n, freq='D')
    })
    df.set_index('timestamp', inplace=True)
    return df


def test_arima_initialization():
    """Test: Model-Initialising."""
    model = ARIMAModel(order=(1, 1, 1), target_col="close")
    
    assert model.order == (1, 1, 1)
    assert model.target_col == "close"
    assert model.model is None
    assert model.model_fit is None


def test_arima_fit(sample_data):
    """Test: Model-Training."""
    model = ARIMAModel(order=(1, 1, 1))
    X = sample_data[["close"]]
    y = sample_data["close"].shift(-1).dropna()
    X = X.iloc[:-1]

    model.fit(X, y)

    assert model.model_fit is not None
    assert model.last_values is not None


def test_arima_predict(sample_data):
    """Test: Prediction."""
    train_data = sample_data.iloc[:40]
    test_data = sample_data.iloc[40:]
    
    model = ARIMAModel(order=(1, 1, 1))
    X_train = train_data[["close"]]
    y_train = train_data["close"].shift(-1).dropna()
    X_train = X_train.iloc[:-1]

    model.fit(X_train, y_train)

    predictions = model.predict(test_data[["close"]])
        
    assert len(predictions) == len(test_data)
    assert not predictions.isna().any()


def test_arima_save_load(sample_data, tmp_path):
    """Test: saving Model  and loading."""
    model = ARIMAModel(order=(2, 1, 2))
    X = sample_data[["close"]]
    y = sample_data["close"].shift(-1).dropna()
    X = X.iloc[:-1]

    model.fit(X, y)
    

    save_path = os.path.join(tmp_path, "test_arima")
    model.save(save_path)
    

    assert os.path.exists(save_path + "_params.json")
    assert os.path.exists(save_path + ".pkl")
    

    loaded_model = ARIMAModel()
    loaded_model.load(save_path)
    

    assert loaded_model.order == model.order
    assert loaded_model.target_col == model.target_col
    

    test_data = sample_data.iloc[-5:]
    pred1 = model.predict(test_data)
    pred2 = loaded_model.predict(test_data)
    
    assert np.allclose(pred1.values, pred2.values)


def test_arima_missing_target_col():
    """Test: Error at missing Target column."""
    df = pd.DataFrame({'other_col': [1, 2, 3]})
    model = ARIMAModel(target_col="close")

    with pytest.raises(ValueError, match="Target variable missing"):
        model.fit(df, None)


def test_arima_insufficient_data():
    """Test: Error with too few data points.."""
    df = pd.DataFrame({
        'close': [100, 101, 102],
        'timestamp': pd.date_range('2024-01-01', periods=3)
    })
    df.set_index('timestamp', inplace=True)
    
    model = ARIMAModel()
    
    X = df[["close"]]
    y = df["close"].shift(-1).dropna()
    X = X.iloc[:-1]

    with pytest.raises(ValueError, match="Zu wenige Datenpunkte"):
        model.fit(X, y)

def test_arima_predict_without_fit():
    """Test: Error at Prediction without Fit."""
    df = pd.DataFrame({
        'close': [100, 101],
        'timestamp': pd.date_range('2024-01-01', periods=2)
    })
    df.set_index('timestamp', inplace=True)
    
    model = ARIMAModel()
    
    with pytest.raises(ValueError, match="not trained"):
        model.predict(df)

def test_arima_different_orders(sample_data):
    """Test: Diffrent ARIMA-Orders."""
    orders = [(1, 1, 0), (0, 1, 1), (2, 1, 2)]
    
    for order in orders:
        model = ARIMAModel(order=order)
        X = sample_data[["close"]]
        y = sample_data["close"].shift(-1).dropna()
        X = X.iloc[:-1]

        model.fit(X, y)
        predictions = model.predict(sample_data[["close"]].iloc[-5:])
        
        assert len(predictions) == 5
        assert not predictions.isna().any()
