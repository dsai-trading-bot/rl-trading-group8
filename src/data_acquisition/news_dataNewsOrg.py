import requests
import pandas as pd
import os
from datetime import datetime, timedelta

from shared.paths import NEWSDATA_DIR
from data_acquisition.utils import get_api_keys

# fetch api keys
api_dict = get_api_keys(data_type="news")
API_KEY = api_dict["NEWSAPI_ORG_KEY"]


def save_data(df: pd.DataFrame, symbol: str, save_format: str):
    """
    Saves Dataframe to file.
    Matches the signature and logic of the Alpaca script.
    """
    clean_symbol = "".join(c for c in symbol if c.isalnum())
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = os.path.join(NEWSDATA_DIR,
                            f"{clean_symbol}_newsOrg_{timestamp}")
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    if df.empty:
        print(" DataFrame is empty. No existing data to save.")
        return

    try:
        if save_format.lower() == "parquet":
            # Note: You might want to append .parquet extension here in both scripts
            df.to_parquet(filename, index=False)
            print(f" Data saved as Parquet: {filename}")
        elif save_format.lower() == "csv":
            df.to_csv(filename, index=False, encoding='utf-8')
            print(f" Data saved as CSV: {filename}")
        else:
            print(f" Not supported format '{save_format}'.Choose 'parquet' or 'csv'.")
    except Exception as e:
        print(f" Error while saving File: {e}")


def fetch_from_newsapi(symbol: str, days_lookback: int = 1, save_format: str = "parquet"):
    """
    Retrieves articles from NewsAPI.org and saves them.
    Adjusted to match Alpaca columns.
    """

    today = datetime.now()
    from_date = (today - timedelta(days=days_lookback)).strftime('%Y-%m-%d')
    to_date = today.strftime('%Y-%m-%d')

    print(f"Start News-API-Call for '{symbol}' from {from_date} till {to_date}...")

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": symbol,
        "from": from_date,
        "to": to_date,
        "sortBy": "popularity",
        "apiKey": API_KEY,
        "language": "en"
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()

        if data.get("status") != "ok":
            print(f"❌ API Error: {data.get('message', 'Unknown Error')}")
            return pd.DataFrame()

        articles = data.get("articles", [])
        extracted_data = []

        for article in articles:
            source_info = article.get("source", {})


            raw_headline = article.get("title") or ""
            raw_summary = article.get("description") or ""

            clean_headline = raw_headline.replace("\n", " ").replace("\r", " ").strip()
            clean_summary = raw_summary.replace("\n", " ").replace("\r", " ").strip()

            row = {
                "Symbol": symbol,
                "Created": article.get("publishedAt"),
                "Source": source_info.get("name"),
                "Headline": clean_headline,
                "Summary": clean_summary,
                "URL": article.get("url")
            }

            extracted_data.append(row)

        df = pd.DataFrame(extracted_data)
        print(f" Request completed. {len(df)} Articles found.")

        save_data(df, symbol, save_format)
        return df

    except Exception as e:
        print(f" Error while saving File: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    SYMBOL = "Apple"
    SAVE_FORMAT = "csv"

    df_newsapi = fetch_from_newsapi(symbol=SYMBOL, days_lookback=1, save_format=SAVE_FORMAT)

    if not df_newsapi.empty:
        print("\n--- Preview ---")
        print(df_newsapi[['Created', 'Source', 'Headline']].head())