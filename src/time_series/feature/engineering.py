import numpy as np
import pandas as pd

class FeatureEngineering:

    @classmethod
    def build(cls, original, preds, active_groups=['sig', 'ctx', "sent"]):
        """
        Builds a processed DataFrame by aligning, preprocessing, and augmenting the
        original data with predictions and contextual features.

        This method ensures that the data is aligned with the timestamps and
        predictions, calculates the horizons, and augments the original DataFrame
        based on the specified active groups. Features derived from signal,
        context, and sentiment are added conditionally and processed to ensure
        stability, followed by imputation for missing values. The resulting DataFrame
        is prepared for further use without normalization to avoid data leakage during
        testing.

        Parameters
        ----------
        original : pandas.DataFrame
            The original DataFrame containing time series data.
        preds : pandas.DataFrame
            DataFrame of predictions including the forecast horizons, timestamps,
            and associated quantile values.
        active_groups : list of str, optional
            A list of feature groups to be activated for augmentation, where each
            group corresponds to a specific set of processing rules. Defaults to
            ['sig', 'ctx', 'sent'].

        Returns
        -------
        pandas.DataFrame
            A processed and feature-augmented DataFrame with forward and backward
            imputation for stability. Contains only the relevant feature columns
            with additional metadata columns like 'close' and 'symbol' if present
            in the original DataFrame.
        """
        df = original.copy()
        p = preds.copy()

        df.index = pd.to_datetime(df.index)
        p['last_available_day'] = pd.to_datetime(p['last_available_day'])
        p['timestamp'] = pd.to_datetime(p['timestamp'])
        p['horizon'] = (p['timestamp'] - p['last_available_day']).dt.days

        p_h1 = p[p['horizon'] == 1].set_index('last_available_day')
        

        quantile_cols = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
        df = df.join(p_h1[['predictions'] + quantile_cols], rsuffix='_p1')

        if 'sig' in active_groups:
            df = cls._add_signal_features(df, p_h1, quantile_cols)
        if 'ctx' in active_groups:
            df = cls._add_context_features(df)
        if 'sent' in active_groups:
            df = cls._add_sentiment_features(df)

        feature_cols = [c for c in df.columns if "__" in c]
        

        df[feature_cols] = df[feature_cols].ffill().bfill()
        

        final_df = df[feature_cols].copy()
        

        for col in ['close', 'symbol']:
            if col in df.columns:
                final_df[col] = df[col]
            
        return final_df.dropna()

    @staticmethod
    def _add_sentiment_features(df):
        """
        Processes the raw sentiment data.
        """
        if "sentiment_score" not in df.columns:
            df["sent__score"] = 0.0
            df["sent__trend"] = 0.0
            return df


        temp_sent = df['sentiment_score'].ffill().fillna(0.0)

        df['sent__score'] = temp_sent
        

        df['sent__trend'] = temp_sent.rolling(window=3, min_periods=1).mean()
        
        return df

    @staticmethod
    def _add_signal_features(df, p_h1, quantile_cols):
        """Signal Features (Alpha)"""

        df['sig__return'] = np.log(df['predictions'] / df['close'])
        

        df['sig__prob_up'] = (p_h1[quantile_cols].gt(df['close'], axis=0)).sum(axis=1) / len(quantile_cols)
        

        roll = df['sig__return'].rolling(window=20, min_periods=1)
        df['sig__zscore'] = (df['sig__return'] - roll.mean()) / (roll.std() + 1e-8)
        
        return df

    @staticmethod
    def _add_context_features(df):
        """Risk & Regime Features"""

        df['ctx__uncertainty'] = (df['0.9'] - df['0.1']) / df['close']
        

        df['ctx__downside'] = (df['0.1'] - df['close']) / df['close']
        

        df['ctx__hist_vol'] = df['close'].pct_change().rolling(window=14, min_periods=1).std()
        

        sma50 = df['close'].rolling(window=50, min_periods=1).mean()
        df['ctx__sma_dist'] = (df['close'] - sma50) / sma50
        
        return df

    # using this is lookahead bias
    """@staticmethod
    def normalize_for_ppo(df):
        
        normalized_df = df.copy()
        for col in df.columns:
            mu = normalized_df[col].mean()
            sigma = normalized_df[col].std() + 1e-8
            normalized_df[col] = ((normalized_df[col] - mu) / sigma).clip(-3, 3)
        return normalized_df"""