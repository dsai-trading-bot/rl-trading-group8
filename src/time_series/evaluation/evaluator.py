import numpy as np


class BasicEvaluator:
    """
    Calculates error measures for regression models.

    Supported metrics:
    - MAE: Mean Absolute Error
    - RMSE: Root Mean Squared Error
    """

    @staticmethod
    def mae(y_true, y_pred):
        """
        Calculates the mean absolute error.

        Parameters
        ----------
        y_true : array-like
            True target values
        y_pred : array-like
            Predicted values.

        Returns
        -------
        float
            MAE-Value.
        """
        return np.mean(np.abs(y_true - y_pred))

    @staticmethod
    def rmse(y_true, y_pred):
        """
        Calculates the Root Mean Squared Error.

        Returns
        -------
        float
            RMSE-Value.
        """
        return np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    @staticmethod
    def mse(y_true, y_pred):
        """Calculates the Mean Squared Error."""
        return np.mean((y_true - y_pred) ** 2)
    @staticmethod
    def nrmse(y_true, y_pred):
        """
        Calculates the Normalized RMSE (scaled to the range of the data).
        Indicates the error in relation to the fluctuation range (0 to 1+).
        """
        rmse_val = np.sqrt(np.mean((y_true - y_pred) ** 2))
        data_range = np.max(y_true) - np.min(y_true)
        
        if data_range == 0:
            return 0.0
        return rmse_val / data_range
    @staticmethod
    def directional_accuracy(y_true, y_pred, y_current):
        """
        Measures how often the direction of the price was correctly predicted.
        y_current is the price at the time of prediction (t).
        """
        actual_diff = y_true - y_current
        pred_diff = y_pred - y_current

        correct_direction = np.sign(actual_diff) == np.sign(pred_diff)
        return np.mean(correct_direction)

    @staticmethod
    def sharpe_short(y_true, y_pred, y_current, risk_free_rate=0):
        """
        Simulates a long-only strategy: invest when y_pred > y_current.
        Calculates the Sharpe ratio of the resulting returns.
        """

        asset_returns = (y_true - y_current) / y_current
        

        position = (y_pred > y_current).astype(int)
        

        strategy_returns = position * asset_returns
        
        if np.std(strategy_returns) == 0:
            return 0.0
            
        excess_return = np.mean(strategy_returns) - risk_free_rate
        return excess_return / np.std(strategy_returns) * np.sqrt(252) # Annualisiert für Daily Data
    @staticmethod
    def sharpe_long_short(y_true, y_pred, y_current):
        """
        Calculates the Sharpe ratio based on a long/short strategy.
        This is fairer because it measures predictive power in both directions.
        """
        market_returns = (y_true - y_current) / y_current

        signals = np.where(y_pred > y_current, 1, -1)

        strategy_returns = signals * market_returns
        
        if np.std(strategy_returns) < 1e-9:
            return 0.0

        return (np.mean(strategy_returns) / np.std(strategy_returns)) * np.sqrt(252)
    
    @staticmethod
    def mase(y_true, y_pred, y_train):
        """
        Calculates the Mean Absolute Scaled Error.
        y_train is needed to calculate the Naive Baseline error.
        """
        mae_model = np.mean(np.abs(y_true - y_pred))
        
        naive_mae_train = np.mean(np.abs(np.diff(y_train)))
        
        if naive_mae_train == 0:
            return np.nan
            
        return mae_model / naive_mae_train
    @classmethod
    def evaluate(cls, y_true, y_pred, X_test=None, y_train=None):
        """
        Advanced evaluation. Requires X_test['close'] to get the
        To determine direction relative to the current price.
        """
        metrics = {
            "mae": cls.mae(y_true, y_pred),
            "mse": cls.mse(y_true, y_pred),
            "rmse": cls.rmse(y_true, y_pred),
            "nrmse": cls.nrmse(y_true.values, y_pred.values)
        }

        if X_test is not None and "close" in X_test.columns:
            y_current = X_test["close"].values
            metrics["directional_accuracy"] = cls.directional_accuracy(y_true.values, y_pred.values, y_current)
            metrics["sharpe_long"] = cls.sharpe_short(y_true.values, y_pred.values, y_current)
            metrics["sharpe_long_short"] = cls.sharpe_long_short(y_true.values, y_pred.values, y_current)
            metrics["mase"] = cls.mase(y_true.values, y_pred.values, y_train.values)
        return metrics