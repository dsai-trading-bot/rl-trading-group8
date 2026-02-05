import os
import warnings
import pandas as pd

# Local imports
from data_acquisition.time_series import get_historical_data, save_finance_data, load_finance_data
from time_series.scripts.configs.PATHS import *
from time_series.pipelines.backtesting import BacktestingPipeline
from time_series.backtesting.params import BacktestParams, FeeParams
from time_series.pipelines.data import DataPipeline
from time_series.utils.logger import log_generic
from time_series.utils.factories import FeatureBuilderFactory, ModelFactory
from time_series.scripts.configs.dev_config import (
    BASE_DIR,
    DATA_PARAMS,
    TRAINING_PARAMS,
    FEE_PARAMS,
    BACKTEST_PARAMS,
)
from sentiment_analysis.sentiment import SentimentAnalyzer
from data_acquisition.news_dataAlpaca import fetch_alpaca_news
import numpy as np

warnings.filterwarnings("ignore")


if __name__ == "__main__":
    """ Phase 2 — Backtesting Pipeline

    For every Model + FeatureBuilder combination, this script:
         1. Loads the time-series data. 
         2. Loads the previously trained model (from Phase 1). 
         . Prepares the data via the DataPipeline. 
         4. Executes the BacktestingPipeline run. 
         5. Logs the results as a CSV file.

    The backtest simulates real-world trading: 
         - Capital management
         - Fees, slippage, and spread 
         - Rule-based BUY/SELL/HOLD strategy 
         - Step-by-step predictions on unseen test data

    Configurable via: 
        - dev_config.py (Data, models, fees, thresholds) 
        - PATHS.py (Storage locations) 
        
    """

    df = load_finance_data(
        symbol=DATA_PARAMS["symbol"],
        start_date=DATA_PARAMS["start_date"],
        end_date=DATA_PARAMS["end_date"],
        timeframe=DATA_PARAMS["timeframe"],
    )


    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
    

    print("--- Initializing Sentiment Analyzer ---")
    analyzer = SentimentAnalyzer() # This downloads model if needed
    
    print("--- Fetching/Generating Sentiment Data ---")
    try:
        symbol = DATA_PARAMS["symbol"]
        

        data_end = pd.to_datetime(DATA_PARAMS["end_date"])
        data_start = pd.to_datetime(DATA_PARAMS["start_date"])
        
        days_diff = (data_end - data_start).days
        lookback = days_diff + 30 # Buffer 
        
        print(f"Fetching Alpaca news for {symbol} with lookback {lookback} days from {data_end.date()}...")

        news_df = fetch_alpaca_news(symbol=symbol, limit=20000, days_lookback=lookback, end_date=DATA_PARAMS["end_date"])
        
        if not news_df.empty and "Headline" in news_df.columns:
            print(f"Analyzing sentiment for {len(news_df)} articles...")
            
            sent_df = analyzer.predict(texts=news_df["Headline"].tolist())
            
            sent_df["date"] = pd.to_datetime(news_df["Created"], utc=True).dt.tz_convert(None).dt.normalize()
            
            daily_sentiment = sent_df.groupby("date")["sentiment_score"].mean()
            
            df_dates = pd.to_datetime(df.index, utc=True).tz_convert(None).normalize()
            
            sentiment_series = pd.Series(df_dates, index=df.index).map(daily_sentiment).fillna(0.0)
            sentiment_series.name = "sentiment_score"
            print(f" Computed Sentiment Series. Mean score: {sentiment_series.mean():.4f}")
            sent_df.to_parquet(os.path.join(BASE_DIR, "sentiment_data", f"{symbol}_sentiment.parquet"))
        else:
            print(" No news found or empty result. Using neutral sentiment.")
            sentiment_series = pd.Series(0.0, index=df.index, name="sentiment_score")

    except Exception as e:
        print(f"️ Error fetching sentiment: {e}. Using neutral sentiment.")
        sentiment_series = pd.Series(0.0, index=df.index, name="sentiment_score")


    fee_params = FeeParams(
        spread=FEE_PARAMS["spread"],
        fee_fixed=FEE_PARAMS["fee_fixed"],
        fee_percent=FEE_PARAMS["fee_percent"],
        slippage=FEE_PARAMS["slippage"],
    )

    backtest_params = BacktestParams(
        initial_capital=BACKTEST_PARAMS["initial_capital"],
        buy_threshold=BACKTEST_PARAMS["buy_threshold"],
        sell_threshold=BACKTEST_PARAMS["sell_threshold"],
        risk_factor=BACKTEST_PARAMS["risk_factor"]
    )


    for feature_builder_dict in TRAINING_PARAMS["feature_builders"]:
        for model_dict in TRAINING_PARAMS["models"]:


            feature_builder = FeatureBuilderFactory.create(
                feature_builder_name=feature_builder_dict["name"],
                target_col=feature_builder_dict["target_col"],
            )

            model = ModelFactory.create(
                model_name=model_dict["name"],
                params=model_dict["params"],
            )


            model_path = TIMESERIES_MODEL_PATH.format(
                base_dir=BASE_DIR,
                model=model_dict["name"],
                feature_builder=feature_builder_dict["name"],
                symbol=DATA_PARAMS["symbol"],
            )

            model.load(path=model_path)


            pipeline = DataPipeline(feature_builder)

            backtester = BacktestingPipeline(
                data_pipeline=pipeline,
                model=model,
                backtest_params=backtest_params,
                fee_params=fee_params,
                sentiment_series=sentiment_series
            )

            results = backtester.run(df=df)

            log_path = BACKTESTING_RESULTS_PATH.format(
                base_dir=BASE_DIR,
                model=model_dict["name"],
                feature_builder=feature_builder_dict["name"],
            )

            log_generic(path=log_path, **results)
