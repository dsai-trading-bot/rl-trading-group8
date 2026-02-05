import pandas as pd


class DataPipeline:
    """ Pipeline for generating training/validation/test splits.

        The pipeline:

        Applies a FeatureTransformer.

        Removes NaN rows.

        Creates time-based splits.

        Separates features (X) and the target variable (y).

    Parameters:
        feature_transformer : FeatureTransformer Transformer that generates features and the target variable.

        train_size : float, optional Proportion of the training data (0–1).

        val_size : float, optional Proportion of the validation data (0–1). The remainder is used as the test set.

    """

    def __init__(self, feature_transformer, train_size: float = 0.7, val_size: float = 0.15):
        self.feature_transformer = feature_transformer
        self.train_size = train_size
        self.val_size = val_size

    def prepare(self, df: pd.DataFrame):
        """
        Performs full data preparation.

        Parameters:
            df : pd.DataFrame
               Raw time series with index = timestamp

        Returns:
            dict
                A Dictionary with these Keys:
                - "train": (X_train, y_train)
                - "val":   (X_val, y_val)
                - "test":  (X_test, y_test)
        """

        df = self.feature_transformer.transform(df)


        df = df.dropna()


        end_of_train = int(len(df) * self.train_size)
        end_of_val = int(len(df) * (self.train_size + self.val_size))


        df_train = df.iloc[:end_of_train]
        df_val = df.iloc[end_of_train:end_of_val]
        df_test = df.iloc[end_of_val:]


        def split(full_df):
            X = full_df.drop(columns=[self.feature_transformer.target_col])
            y = full_df[self.feature_transformer.target_col]
            return X, y

        X_train, y_train = split(df_train)
        X_val, y_val = split(df_val)
        X_test, y_test = split(df_test)

        return {
            "train": (X_train, y_train),
            "val": (X_val, y_val),
            "test": (X_test, y_test),
        }
