import json
import pandas as pd
from time_series.models.BaseModel import BaseModel


class NaiveModel(BaseModel):
    """
    simple Baseline-Model for TimeSeries:

    Prediction:
        y_hat[t] = y[t-1]

    Only the previous value is returned.
    """

    def __init__(self, target_col="close"):
        self.target_col = target_col
        self.last_value = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Saves the last known Value for Target column.

        Parameters
        ----------
        X : pd.DataFrame
            input-Features.
        y : pd.Series
            Target variable (not used here).
        """
        if not y.empty:
            self.last_value = y.iloc[-1]

    def predict(self, X: pd.DataFrame, prediction_length: int = 1) -> pd.Series:
        """
        Returns the naive forecast for a given horizon.
        Prediction[t + h] = Price[t]
        """
        if self.target_col not in X.columns:
            raise ValueError(f"{self.target_col}not in the data")


        last_known_value = X[self.target_col].iloc[-1]


        preds = [last_known_value] * prediction_length
        
        return pd.Series(preds)
    def update(self, X: pd.DataFrame, y : pd.Series) -> None:
        """ Updates the model parameters.
         Without an update, predictions would continue to be based solely on the y values present at the time of fit().

        Simply mirrors fit().

        Parameters:
        X : pd.DataFrame
            Input features (used for target_col).
        y : pd.Series
            Target variable (optional, if target_col is present in X).

        """

        self.fit(X = X, y = y)
        
    def _save(self, path: str):
        """
        Saves Model parameter as JSON-File.

        Parameters:

        path : str
            Basic-Path without ending.
            file saved as `<path>.json`.

        Examples:

        >>> model = NaiveModel("close")
        >>> model.last_value = 123.4
        >>> model.save("results/time_series/models/naive_aapl")
        """
        params = {
            "target_col": self.target_col,
            "last_value": self.last_value,
        }

        with open(path + ".json", "w") as f:
            json.dump(params, f, indent=4)
            
    def load(self, path: str):
        """
        LoadsModel parameter from JSON-File.


        Parameters:

        path : str
             Basic-Path without ending.

        Beispiele:

        >>> model = NaiveModel()
        >>> model.load("results/time_series/models/naive_aapl")
        >>> print(model.last_value)
        """
        with open(path + ".json", "r") as f:
            params = json.load(f)
        self.target_col = params["target_col"]
        self.last_value = params["last_value"]