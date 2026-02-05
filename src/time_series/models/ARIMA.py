import json
import pickle
import itertools
import warnings
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA as StatsARIMA
from time_series.models.BaseModel import BaseModel

class ARIMAModel(BaseModel):
    """
    Represents an ARIMA-based time series forecasting model.

    The class provides functionality for training, updating, predicting, saving,
    and loading ARIMA models optimized for time series forecasting. It includes
    support for optimizing model parameters through grid search and using the Akaike
    Information Criterion (AIC). This implementation is designed to handle historical
    data and continuously incorporate updates for improved forecasting.

    Attributes
    ----------
    order : tuple
        The (p, d, q) parameters of the ARIMA model, where 'p' is the number
        of lag observations in the model, 'd' is the degree of differencing,
        and 'q' is the size of the moving average window.
    target_col : str
        Name of the target column in the dataset to be modeled.
    model_fit : StatsARIMA or None
        Holds the fitted ARIMA model after training. Initially set to None.
    history : list or None
        Historical time series data of the target variable. Initially set
        to None.
    last_values : numpy.ndarray or None
        Stores the most recent observations for forecast updates. Initially
        set to None.
    """
    def __init__(self, order=(1, 1, 1), target_col="close"):
        self.order = order
        self.target_col = target_col
        self.model_fit = None
        self.history = None
        self.last_values = None

    def fit(self, X: pd.DataFrame, y: pd.Series):

        self.history = X[self.target_col].tolist()
        model = StatsARIMA(self.history, order=self.order)
        self.model_fit = model.fit()

    def update(self, X: pd.DataFrame, y: pd.Series):

        new_val = X[self.target_col].iloc[-1]
        self.history.append(new_val)

        self.model_fit = self.model_fit.append([new_val], refit=False)

    def predict(self, X: pd.DataFrame, prediction_length: int = 1) -> pd.Series:
        if self.model_fit is None:
            raise ValueError("Model not trained.")
        

        forecast = self.model_fit.forecast(steps=prediction_length)
        return pd.Series(forecast)

   
    def update(self, X: pd.DataFrame, y : pd.Series) -> None: 
        """ Updates the model parameters.
        Without an update, predictions would continuously be based solely on the y values present at fit() time.

        Essentially mirrors fit().

        Parameters:
            X : pd.DataFrame
                Input features (used to identify the target_col).
            y : pd.Series
                Target variable (optional, if target_col is already present in X).

        """

        self.fit(X = X, y = y)
    def _save(self, path: str):
        """ Saves model parameters as a pickle file.

        Parameters:
            path : str
            Base path without file extension. Files are saved as <path>_params.json and <path>_fit.pkl.

        Examples:
            >>> model = ARIMAModel(order=(2, 1, 2), target_col="close")
            >>> model.fit(train_data, None)
            >>> model.save("results/time_series/models/arima_aapl")

        """
        if self.model_fit is None:
            raise ValueError("Model has not yet been trained. Nothing to save.")


        params = {
            "order": self.order,
            "target_col": self.target_col,
            "last_values": self.last_values.tolist() if self.last_values is not None else None,
        }

        with open(path + "_params.json", "w") as f:
            json.dump(params, f, indent=4)

        with open(path + ".pkl", "wb") as f:
            pickle.dump(self.model_fit, f)

    def load(self, path: str):
        """
        Loads model parameters from files.

        Parameters
        ----------
        path : str
            Basic path without ending.

        Examples:
              >>> model = ARIMAModel()
              >>> model.load("results/time_series/models/arima_aapl")
              >>> predictions = model.predict(test_data)
        """
        # Parameter laden
        with open(path + "_params.json", "r") as f:
            params = json.load(f)

        self.order = tuple(params["order"])
        self.target_col = params["target_col"]
        self.last_values = np.array(params["last_values"]) if params["last_values"] else None


        with open(path + ".pkl", "rb") as f:
            self.model_fit = pickle.load(f)
        
    def optimize_parameters(self, X: pd.DataFrame, p_range=range(0, 6), d_range=range(0, 3), q_range=range(0, 6)):
        """
        Optimiert die ARIMA-Parameter (p, d, q) basierend auf dem AIC-Wert (Akaike Information Criterion).

        Das AIC bewertet die Qualität des Modells im Verhältnis zur Komplexität.
        Ein niedrigerer AIC-Wert deutet auf ein besseres Modell hin, das weniger zum Overfitting neigt.

        Parameters
        ----------
        X : pd.DataFrame
            Eingangsdaten, die die Zielspalte enthalten.
        p_range : range
            Bereich für den Autoregressiven Anteil (p).
        d_range : range
            Bereich für den Integrierten Anteil (d, Differenzierung).
        q_range : range
            Bereich für den Moving-Average Anteil (q).
        """
        """ Optimizes the ARIMA parameters (p, d, q) based on the AIC (Akaike Information Criterion) value.

        The AIC evaluates the model quality relative to its complexity. 
        A lower AIC value indicates a better model that is less prone to overfitting.

        Parameters:
        X : pd.DataFrame
            Input data containing the target column. 
        p_range : range 
            Range for the Autoregressive component (p). 
        d_range : range 
            Range for the Integrated component (d, differencing). 
        q_range : range 
            Range for the Moving-Average component (q). 
            
        """

        if self.target_col not in X.columns:
            raise ValueError(f"{self.target_col} not included in data")

        ts_data = X[self.target_col].dropna()

        best_aic = float("inf")
        best_order = self.order

        print(f"Start grid search for ARIMA parameters (without pure random walk)...")


        for p, d, q in itertools.product(p_range, d_range, q_range):
            order = (p, d, q)


            if order == (0, 1, 0):
                continue
            try:

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")


                    model = StatsARIMA(ts_data, order=order)
                    model_fit = model.fit()

                    if model_fit.aic < best_aic:
                        best_aic = model_fit.aic
                        best_order = order

            except Exception:
                continue

        self.order = best_order
        print(f"Optimization completed. Best parameters: {self.order} with AIC: {best_aic:.2f}")
        

        self.fit(X, None)
