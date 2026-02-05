from abc import ABC, abstractmethod
import os
import pandas as pd


class BaseModel(ABC):
    """ Abstract parent class for time-series models.

    Every model must implement at least the following methods:

    fit()

    predict()

    _save() (NOT save()!)

    load()

    The save and load methods are intentionally kept abstract
    so that each model can decide its own storage format (e.g., JSON, pickle, joblib, torch.save).

    Refer to the docstrings of save() and load() for implementation examples.
    """

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Trains the model. Each model individually decides whether to use both X and y, or only y.
         Models may ignore X, but they must NOT ignore y.
         For example, machine learning models typically utilize X, whereas statistical models usually do not.

        Parameters:

        X : pd.DataFrame
            X contains all features.
        y : pd.Series
            Is always the time series that the model is intended to learn.

        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame):
        """
      Returns predictions for X.

        Parameters:
        X : pd.DataFrame

        Returns:

        pd.Series
            Model prediction.
        """
        pass
    
    @abstractmethod 
    def update(self, X: pd.DataFrame, y : pd.Series): 
        """
        Updated the model parameters.
        Important for models like ARIMA, which are not based on X but on previous y.
        
        Must be implemented by every model.
        For models whose prediction is based on X, `pass` can be called.
        """
        pass 
        
    def save(self, path: str):
        """
        This method is called from outside. It is NOT implemented by the child classes.
        
        Handled directory creation. Then calls _save(), which is implemented by the children.
        """
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        self._save(path)

        print(f"Model saved at: {path}")
    @abstractmethod
    def _save(self, path : str): 
        """ Saves model parameters or states to disk.

    This method must be overridden in every concrete model implementation.

    Parameters:
        path : str
            Storage path WITHOUT file extension.
            The model independently decides whether to use extensions such as .json, .pkl, .pt, or others.

    Notes:
        Common storage strategies:

        JSON for simple parameters:

        params = {"last_value": 123.4} with open(path + ".json", "w") as f: ... json.dump(params, f)

        pickle/joblib for sklearn models:

        import joblib joblib.dump(self.model, path + ".pkl")

        torch.save for neural networks:

        torch.save(self.network.state_dict(), path + ".pt")

        The specific implementation depends on the model architecture.

    """
        pass

    @abstractmethod
    def load(self, path: str):
        """ Loads model parameters or states from disk.

        This method must be overridden in every concrete model implementation.

        Parameters:
        path : str Path WITHOUT file extension to the previously saved model.

        Notes:
        Examples of typical loading strategies:

        Loading JSON:

        >>> with open(path + ".json") as f: ... params = json.load(f) self.last_value = params["last_value"]

        pickle/joblib:

        >>> self.model = joblib.load(path + ".pkl")

        PyTorch:

        >>> state = torch.load(path + ".pt")
        >>> self.network.load_state_dict(state) """
        pass