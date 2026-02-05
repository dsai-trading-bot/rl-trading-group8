from abc import ABC, abstractmethod
import pandas as pd


class FeatureTransformer(ABC):
    """ Abstract base class for all feature transformers.

    A feature transformer takes a raw DataFrame as input and generates new features or target variables from it.

    Methods:
    transform(df : pd.DataFrame) -> pd.DataFrame Applies the transformation to the provided DataFrame.
    """

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """ Transforms the provided DataFrame.

        Parameters:
        df : pd.DataFrame Raw data, typically OHLCV time series.

        Returns:
        pd.DataFrame Transformed data containing new feature columns. """
        pass
