import math
import os
import glob
import time
from alpaca.data.requests import NewsRequest
from alpaca.data.historical import NewsClient
from datetime import datetime, timedelta
import pandas as pd

from data_acquisition.utils import get_api_keys
from shared.paths import NEWSDATA_DIR

api_dict = get_api_keys(data_type="finance")
API_KEY_ID = api_dict["API_KEY"]
API_SECRET_KEY = api_dict["SECRET_KEY"]


def save_data(df: pd.DataFrame, symbol: str, save_format: str, save_dir: str = None):
    """
   Saves the Data

    Args:
        df (pd.DataFrame): the Dataframe to be saved.
        symbol (str): The Symbol of which data was collected.
        save_format (str): 'parquet' or 'csv'.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")


    target_dir = save_dir if save_dir else NEWSDATA_DIR

    filename = os.path.join(target_dir, f"{symbol}_newsAlpaca_{timestamp}")
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    if df.empty:
        print(" DataFrame is empty. No existing data to save.")
        return

    try:
        if save_format.lower() == "parquet":
            filename_with_ext = f"{filename}.parquet"
            df.to_parquet(filename_with_ext, index=False)
            print(f" Data saved as Parquet: {filename_with_ext}")

        elif save_format.lower() == "csv":
            filename_with_ext = f"{filename}.csv"
            df.to_csv(filename_with_ext, index=False, encoding='utf-8')
            print(f" Data saved as CSV: {filename_with_ext}")

        else:
            print(f" Not supported format '{save_format}'.Choose 'parquet' or 'csv'.")

    except Exception as e:
        print(f" Error while saving File: {e}")


def fetch_alpaca_news(symbol: str, limit: int = 15, days_lookback: int = 7, save_format: str = "parquet", end_date: str = "", force_fetch: bool = False, save_dir : str = None):
    """
    Gets the newest articles associated with a Symbol, distributed over the lookback period, and saves it.

    Args:
        symbol (str):  The Symbol of which data was collected.
        limit (int): the maximum amount of articles
        days_lookback (int): timespan of time in the past
        save_format (str): 'parquet' or 'csv'.
        end_date (str): The end date for the query in 'YYYY-MM-DD' format. Defaults to now.
    """
    target_dir = save_dir if save_dir else NEWSDATA_DIR
    print(f"Start News-API-Call for {symbol} (Total Limit: {limit}, Look Back: {days_lookback} Days)...")

    if not force_fetch:
        try:
            ext = "csv" if save_format.lower() == "csv" else "parquet"
            
            pattern = os.path.join(target_dir, f"{symbol}_newsAlpaca_*.{ext}")
            files = glob.glob(pattern)
            
            if files:
                files.sort(key=os.path.getmtime, reverse=True)
                latest_file = files[0]
                print(f" Found local cache ({ext}). Loading: {latest_file}")
                
                if ext == "parquet":
                    return pd.read_parquet(latest_file)
                else:
                    return pd.read_csv(latest_file, parse_dates=["Created"])
                    
        except Exception as e:
            print(f" Error checking cache: {e}")
    # -----------------------------

    news_client = NewsClient(API_KEY_ID, API_SECRET_KEY)

    if end_date:
        end_time = pd.to_datetime(end_date)
    else:
        end_time = datetime.now()
        
    start_time = end_time - timedelta(days=days_lookback)
    
    all_articles = []
    days_diff = (end_time - start_time).days
    CHUNK_SIZE_DAYS = 30
    
    if days_diff > 2:
        print(f"Distributing fetch over {days_diff} days in {CHUNK_SIZE_DAYS}-day chunks...")
        avg_per_day = limit / days_diff
        limit_per_chunk = math.ceil(avg_per_day * CHUNK_SIZE_DAYS)
        limit_per_chunk = max(limit_per_chunk, 50) 
        
        current_start = start_time
        processed_count = 0
        total_chunks = math.ceil(days_diff / CHUNK_SIZE_DAYS)
        
        while current_start < end_time:
             current_end = min(current_start + timedelta(days=CHUNK_SIZE_DAYS), end_time)
             time.sleep(0.4) 
             print(f"Fetching chunk {processed_count+1}/{total_chunks}: {current_start.date()} to {current_end.date()}...")
             try:
                request = NewsRequest(
                    symbol=symbol,
                    start=current_start.isoformat(),
                    end=current_end.isoformat(),
                    limit=limit_per_chunk,
                    sort='desc'
                )
                response = news_client.get_news(request)
                if response.data and 'news' in response.data:
                    all_articles.extend(response.data['news'])
             except Exception as e:
                 print(f" Error fetching chunk {current_start.date()}: {e}")

             current_start = current_end
             processed_count += 1
    else:
        try:
            request = NewsRequest(symbol=symbol, start=start_time.isoformat(), end=end_time.isoformat(), limit=limit, sort='desc')
            response = news_client.get_news(request)
            if response.data and 'news' in response.data:
                all_articles.extend(response.data['news'])
        except Exception as e:
            print(f" Error fetching news: {e}")

    if not all_articles:
        print(" No articles found.")
        return pd.DataFrame()

    extracted_data = []
    for article in all_articles:
        extracted_data.append({
            "Symbol": symbol,
            "Created": article.created_at,
            "Source": article.source,
            "Headline": article.headline,
            "Summary": article.summary,
            "URL": article.url
        })

    df = pd.DataFrame(extracted_data)
    df = df.drop_duplicates(subset=["URL"])
    
    if "Created" in df.columns:
        df["Created"] = pd.to_datetime(df["Created"])
        df = df.sort_values(by="Created")

    print(f" Request completed. {len(df)} unique articles found.")

    save_data(df, symbol, save_format, save_dir=target_dir)

    return df


if __name__ == "__main__":


    SYMBOL = 'AAPL'
    SAVE_FORMAT = "csv"

    news_df = fetch_alpaca_news(
        symbol=SYMBOL,
        limit=1000,
        days_lookback=30,
        save_format=SAVE_FORMAT
    )

    if not news_df.empty:
        print("\n--- Head of the Data ---")