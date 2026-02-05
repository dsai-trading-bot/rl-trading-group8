import pandas as pd

class NextCloseFeatureTransformer():
    """ Creates the target variable as the "next closing price."

    A new column is created containing the close value of the subsequent row. Example:

    target[t] = close[t+1]

    Attributes:
    target_col : str Name of the generated target column (default: "target"). """

    def __init__(self, target_col: str = "target"):
        self.target_col = target_col

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """ Adds a column for the next closing price.
        Parameters:

        df : pd.DataFrame
            Time-series DataFrame containing at least a "close" column.

        Returns:
            pd.DataFrame A copy of the DataFrame including the additional target column.
        """
        df = df.copy()
        df[self.target_col] = df["close"].shift(-1)
        return df
