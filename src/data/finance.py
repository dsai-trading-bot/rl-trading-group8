from alpaca.data.timeframe import TimeFrame
import pandas as pd
from dotenv import load_dotenv
import os
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest


class FinanceData:
    """Service class for retrieving and processing historical price data via the Alpaca Data API."""

    FREQUENCY_MAP = {
        "Minute": TimeFrame.Minute,
        "Hour": TimeFrame.Hour,
        "Day": TimeFrame.Day
    }

    @staticmethod
    def get_historical_data(
        symbol: str,
        start_date: str,
        end_date: str,
        frequency: str = "Day",
        forward_fill: bool = True
    ) -> pd.DataFrame:
        """ Loads historical price data (OHLCV) from Alpaca for a SINGLE specified symbol within the given timeframe and returns it as a pandas DataFrame.

        Parameters:

        symbol : str
            Stock ticker symbol, e.g., "AAPL".
        start_date : str
            Start date in "YYYY-MM-DD" format.
        end_date : str
            End date in "YYYY-MM-DD" format.
        frequency : str
          Time resolution of the data. Allowed values: "Minute", "Hour", "Day". For "Day",
          data is internally resampled to business days.

        forward_fill : bool
            If True, the data index is expanded to full business days and missing values
            are forward-filled. Additionally, an "is_trading_day" column is added to mark actual trading days.

        Returns:

        pd.DataFrame
            A DataFrame containing OHLCV data, the frequency specification, and the "is_trading_day" column.

        """
        if frequency not in FinanceData.FREQUENCY_MAP:
            raise ValueError(
                f"[FinanceData] Invalid  frequency. Permitted are: {list(FinanceData.FREQUENCY_MAP.keys())}"
            )
        elif frequency in ["Hour", "Minute"]:
            raise Warning(f"[FinanceData] {frequency} is implemented but not tested yet!")

        api_dict = FinanceData._get_api_keys()
        API_KEY = api_dict["API_KEY"]
        SECRET_KEY = api_dict["SECRET_KEY"]

        print(f"[FinanceData] Load Data for {symbol}...")

        try:
            timeframe = FinanceData.FREQUENCY_MAP[frequency]


            request_params = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=timeframe,
                start=pd.to_datetime(start_date).isoformat(),
                end=pd.to_datetime(end_date).isoformat()
            )

            
            data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
            bars = data_client.get_stock_bars(request_params)

            df = bars.df.reset_index()

            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df = df.set_index("timestamp")

            print(f"[FinanceData] {len(df)} Lines fetched")


            if forward_fill:
                df = FinanceData._forward_fill(df, frequency, start_date, end_date)
            else:

                df["is_trading_day"] = True


            freq_str = FinanceData._get_pandas_freq(frequency)
            try:
                df.index.freq = pd.tseries.frequencies.to_offset(freq_str)
            except Exception:
                df.index.freq = None
            print(f"[FinanceData] Time frequency set to: {df.index.freq}")

            return df

        except Exception as e:
            print(f"[FinanceData] Error retrieving data from Alpaca: {e}")
            return None

    @staticmethod
    def _forward_fill(
        df: pd.DataFrame,
        frequency: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:


        """ Performs a complete reindexing to the desired frequency and marks actual vs. imputed trading days.

        For daily data ("Day"), only business days are used. Since Alpaca timestamps include time information,
        they are first normalized to date-only values.

        Parameters:
        df : pd.DataFrame
            The original, incomplete price data DataFrame.
        frequency : str
            "Minute", "Hour", or "Day".
        start_date : str
            Start date for the complete timeline/axis.
        end_date : str
            End date for the complete timeline/axis.

        Returns:
        pd.DataFrame Reassigned, forward-filled dataset including markers for actual trading days. """


        df = df.copy()
        freq_str = FinanceData._get_pandas_freq(frequency)


        if frequency == "Day":

            idx = df.index

            if idx.tz is not None:
                idx = idx.tz_convert(None)

            idx = idx.normalize()
            df.index = idx
        original_indices = df.index.copy()


        full_range = pd.date_range(
            start=pd.to_datetime(start_date),
            end=pd.to_datetime(end_date),
            freq=freq_str
        )


        df = df.reindex(full_range)


        df["is_trading_day"] = df.index.isin(original_indices)

        ohlcv_cols = ["open", "high", "low", "close", "volume", "trade_count", "vwap"]
        existing_cols = [c for c in ohlcv_cols if c in df.columns]

        df[existing_cols] = df[existing_cols].ffill()


        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].ffill()


        if existing_cols:
            all_nan_mask = df[existing_cols].isna().all(axis=1)
            df = df[~all_nan_mask]

        print(f"[FinanceData] Imputed trading days: {(~df['is_trading_day']).sum()}")

        return df

    @staticmethod
    def _get_pandas_freq(frequency: str) -> str:
        """
        Translates the  frequency information into a Pandas frequency string.

        "Day" → "B" (Business Days)
        "Hour" → "H"
        "Minute" → "T"
        """

        freq_map = {
            "Minute": "T",
            "Hour": "H",
            "Day": "B"
        }

        if frequency not in freq_map:
            raise ValueError(
                f"[FinanceData] Invalid  frequency: {frequency}. Allowed are: {list(freq_map.keys())}"
            )

        return freq_map[frequency]

    @staticmethod
    def _get_api_keys() -> dict:
        """
        Loads API credentials from an .env file.

        Returns:
        ---------
        dict with keys "API_KEY" and "SECRET_KEY".
        """
        load_dotenv()
        return {
            "API_KEY": os.getenv("APCA_API_KEY_ID"),
            "SECRET_KEY": os.getenv("APCA_API_SECRET_KEY")
        }


if __name__ == "__main__":
    df = FinanceData.get_historical_data(
        "AAPL",
        "2020-01-01",
        "2021-01-01",
        frequency="Day",
        forward_fill=True
    )

    print("\nDataFrame-Info:")
    print(f"Form: {df.shape}")
    print(f"Frequency: {df.index.freq}")
    print(f"Real trading days: {df['is_trading_day'].sum()}")
    print(f"Imputed days: {(~df['is_trading_day']).sum()}")
    print(df.head(10))

    