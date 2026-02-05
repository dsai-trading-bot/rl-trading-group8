import os
import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from data_acquisition.utils import get_api_keys
from shared.paths import TIMESERIES_DIR


def get_historical_data(symbol : str,
                        start_date : str,
                        end_date : str,
                        timeframe : TimeFrame =TimeFrame.Hour,
                        save_format : str = None) -> pd.DataFrame:
    """
    Fetches historical bar data from Alpaca and returns it as a pandas DataFrame.
    Parameters:
    - symbol (str): The stock ticker symbol (e.g., "AAPL").
    - start_date (str): The start date in "YYYY-MM-DD" format.
    - end_date (str): The end date in "YYYY-MM-DD" format.
    - timeframe (TimeFrame): The data resolution (e.g., TimeFrame.Hour, TimeFrame.Day).

    Returns:
    - pd.DataFrame: A DataFrame containing the OHLCV data, or None if an error occurs.
    """

    # fetch api keys
    api_dict = get_api_keys(data_type="finance")
    API_KEY = api_dict["API_KEY"]
    SECRET_KEY = api_dict["SECRET_KEY"]
    
    print(f"Fetching data for {symbol} from {start_date} to {end_date}...")
    try:
        request_params = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=timeframe,
            start=pd.to_datetime(start_date).isoformat(),
            end=pd.to_datetime(end_date).isoformat()
        )
        data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
        bars = data_client.get_stock_bars(request_params)

        df = bars.df
        df = df.reset_index()

        print(f"Successfully fetched {len(df)} data points.")
        if save_format != None: 
            save_finance_data(df=df,
                            symbol=symbol,
                            start_date=start_date,
                            end_date=end_date,
                            timeframe=timeframe,
                            save_format=save_format)
        return df

    except Exception as e:
        print(f"An error occurred while fetching historical data: {e}")
        return None


def save_finance_data(df : pd.DataFrame,
                    symbol : str,
                    start_date : str,
                    end_date : str,
                    timeframe : TimeFrame,
                    save_format : str = "parquet") -> None:
    """
    Saves the DataFrame to a local file.

    Parameters:
    - df (pd.DataFrame): The data to save.
    - symbol (str): The ticker symbol, used for the filename.
    - start_date (str): The start date in "YYYY-MM-DD" format.
    - end_date (str): The end date in "YYYY-MM-DD" format.
    - timeframe (TimeFrame): The data resolution (e.g., TimeFrame.Hour, TimeFrame.Day).
    - save_format (str): "parquet" (recommended) or "csv".
    """

    if df is None or df.empty:
        print("No data to save.")
        return

    filename = os.path.join(TIMESERIES_DIR,
                            f"{symbol}_{start_date}_{end_date}_{timeframe.value}")
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    if save_format == "parquet":
        filepath = f"{filename}.parquet"
        df.to_parquet(filepath, index=False)
        print(f"Data saved to {filepath}")
    
    elif save_format == "csv":
        filepath = f"{filename}.csv"
        df.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")

    else:
        print(f"Unknown format: {save_format}. Data not saved.")

def load_finance_data(symbol : str,
                    start_date : str,
                    end_date : str,
                    timeframe : TimeFrame,
                    save_format : str = "parquet") -> pd.DataFrame:
    """
    Loads time series data frame.
    Uses params to construct save path

    Params
    ------
    Parameters:
    - symbol (str): The stock ticker symbol (e.g., "AAPL").
    - start_date (str): The start date in "YYYY-MM-DD" format.
    - end_date (str): The end date in "YYYY-MM-DD" format.
    - timeframe (TimeFrame): The data resolution (e.g., TimeFrame.Hour, TimeFrame.Day).
    - save_format: "parquet" or "str". 

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the OHLCV data.
    """
    filename = os.path.join(TIMESERIES_DIR,
                            f"{symbol}_{start_date}_{end_date}_{timeframe.value}")

    try:
        if save_format == "parquet":
            return pd.read_parquet(f"{filename}.parquet")
        elif save_format == "csv":
            return pd.read_csv(f"{filename}.csv")
    except Exception as e: 
        raise Exception(f"Data not found or invalid {save_format}. {e}")
    
    

if __name__ == "__main__":

    # --- Scope ---
    SYMBOL_TO_TEST = "AAPL"
    START_DATE = "2024-01-01"
    END_DATE = "2024-12-31"
    TIME_INTERVAL = TimeFrame.Day


    aapl_data = get_historical_data(
        SYMBOL_TO_TEST,
        START_DATE,
        END_DATE,
        TIME_INTERVAL,
        save_format="csv"
    )

    df = load_finance_data(SYMBOL_TO_TEST,
                           START_DATE,
                           END_DATE,
                           TIME_INTERVAL,
                           save_format="csv")