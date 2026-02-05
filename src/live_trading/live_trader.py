import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest

from alpacaConnector.data_logging import log_portfolio_snapshot, log_trade
from data.finance import FinanceData
from data_acquisition.news_dataAlpaca import fetch_alpaca_news
from data_acquisition.utils import get_api_keys
from sentiment_analysis.sentiment import SentimentAnalyzer
from time_series.feature.engineering import FeatureEngineering
from time_series.feature.transformers import NextCloseFeatureTransformer
from time_series.models.Chronos import Chronos


@dataclass
class LiveTradeResult:
    action: str
    qty: float
    price: float
    prediction: Optional[float]
    filled_price: Optional[float]


def _get_latest_price(symbol: str, data_client: StockHistoricalDataClient) -> Optional[float]:
    """
    Fetches the latest price for a given stock symbol using the provided data client.

    This function leverages the `StockHistoricalDataClient` to retrieve the
    latest trade price for a specified stock symbol. If the price is unavailable
    or an error occurs during the process, it gracefully returns `None` after
    logging the failure.

    Parameters
    ----------
    symbol : str
        The stock symbol for which the latest price is to be retrieved.
    data_client : StockHistoricalDataClient
        A client instance used to fetch historical or real-time stock data.

    Returns
    -------
    Optional[float]
        The latest trade price of the given stock symbol as a float, or None if
        the price data is unavailable or if an error occurs during retrieval.
    """
    try:
        request = StockLatestTradeRequest(symbol_or_symbols=symbol)
        trades = data_client.get_stock_latest_trade(request)
        trade = trades.get(symbol)
        if trade is None:
            return None
        return float(trade.price)
    except Exception as exc:
        print(f"[Live] Failed to fetch latest price: {exc}")
        return None


def _get_sentiment_series(symbol: str, df_index: pd.DatetimeIndex, save_dir: str) -> pd.Series:
    """
    Gets or computes the sentiment series for the given symbol and date index. If a cached sentiment file is
    already present, the method loads and processes it to compute daily sentiment scores. If the
    cache is unavailable, it fetches relevant news data, computes sentiment scores, and saves them
    for future use.

    Parameters
    ----------
    symbol : str
        The stock symbol for which the sentiment series will be generated.
    df_index : pd.DatetimeIndex
        The index of the DataFrame representing the dates for which sentiment data is required.
    save_dir : str
        The directory where sentiment and news data will be stored or loaded from.

    Returns
    -------
    pd.Series
        A pandas Series containing sentiment scores aligned with the provided date index. Missing
        sentiment scores are filled with a default value of 0.0.
    """
    sentiment_dir = os.path.join(save_dir, "sentiment_data")
    news_dir = os.path.join(save_dir, "news_data")
    os.makedirs(sentiment_dir, exist_ok=True)
    os.makedirs(news_dir, exist_ok=True)

    file_path = os.path.join(sentiment_dir, f"{symbol}_sentiment.parquet")

    if os.path.exists(file_path):
        try:
            sent_df = pd.read_parquet(file_path)
            if "date" in sent_df.columns:
                daily_sentiment = sent_df.groupby("date")["sentiment_score"].mean()
            else:
                daily_sentiment = sent_df["sentiment_score"]

            df_dates = pd.to_datetime(df_index, utc=True).tz_convert(None).normalize()
            series = pd.Series(df_dates, index=df_index).map(daily_sentiment).fillna(0.0)
            series.name = "sentiment_score"
            return series
        except Exception as exc:
            print(f"[Live] Failed to load sentiment cache: {exc}. Recomputing.")

    analyzer = SentimentAnalyzer()

    start_date = df_index.min()
    end_date = df_index.max()
    days_diff = (end_date - start_date).days
    lookback = days_diff + 30
    dynamic_limit = max(int(days_diff * 50), 500)

    try:
        news_df = fetch_alpaca_news(
            symbol=symbol,
            limit=dynamic_limit,
            days_lookback=lookback,
            end_date=end_date.strftime("%Y-%m-%d"),
            save_dir=news_dir,
            save_format="parquet",
        )

        if not news_df.empty and "Headline" in news_df.columns:
            sent_df = analyzer.predict(texts=news_df["Headline"].tolist())
            sent_df["date"] = pd.to_datetime(news_df["Created"], utc=True).dt.tz_convert(None).dt.normalize()
            sent_df.to_parquet(file_path)

            daily_sentiment = sent_df.groupby("date")["sentiment_score"].mean()
            df_dates = pd.to_datetime(df_index, utc=True).tz_convert(None).normalize()
            series = pd.Series(df_dates, index=df_index).map(daily_sentiment).fillna(0.0)
        else:
            series = pd.Series(0.0, index=df_index)
    except Exception as exc:
        print(f"[Live] Sentiment error: {exc}. Using neutral sentiment.")
        series = pd.Series(0.0, index=df_index)

    series.name = "sentiment_score"
    return series


def _build_features(
    symbol: str,
    df: pd.DataFrame,
    prediction_length: int,
    prediction_window: int,
    use_sentiment: bool,
    data_dir: str,
) -> Tuple[pd.DataFrame, Optional[float]]:
    """
    Builds features for time-series forecasting using historical data and optional external
    sentiment data. The method builds and transforms the data into suitable forms for model
    input, applies predictive modeling, and produces feature-rich outputs ready for further
    downstream tasks.

    Parameters
    ----------
    symbol : str
        The ticker or identifier for the given time-series data.

    df : pandas.DataFrame
        The input dataframe containing time-series data. The index must be of type
        DatetimeIndex or convertible to it.

    prediction_length : int
        The number of future time steps for which predictions are generated.

    prediction_window : int
        The number of recent time steps used to generate live features.

    use_sentiment : bool
        If True, includes an external sentiment analysis score as part of the feature set.

    data_dir : str
        Path to the directory containing resources required for sentiment analysis.

    Returns
    -------
    tuple of (pandas.DataFrame, float or None)
        The first element is a DataFrame containing the generated features. The second element
        is the latest prediction price for horizon 1, or None if not available.
    """
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    if use_sentiment:
        df["sentiment_score"] = _get_sentiment_series(symbol, df.index, data_dir)
    else:
        df["sentiment_score"] = 0.0

    feature_builder = NextCloseFeatureTransformer(target_col="target")
    df = feature_builder.transform(df).dropna()

    X = df.drop(columns=["target"])
    y = df["target"]

    X_window = X.tail(prediction_window)
    y_window = y.loc[X_window.index]

    if len(X_window) < 5:
        raise ValueError("Not enough data points to build live features.")

    chronos_cols = [c for c in X_window.columns if c != "sentiment_score"]
    model = Chronos(predictions_only=False)

    predictions = []
    for t in range(len(X_window)):
        if t < 2:
            continue
        X_hist = X_window.iloc[: t + 1]
        y_hist = y_window.iloc[: t + 1]
        y_preds = model.predict(X=X_hist[chronos_cols], y=y_hist, prediction_length=prediction_length)
        y_preds["last_available_day"] = X_hist.index[-1]
        predictions.append(y_preds)

    if not predictions:
        raise ValueError("Chronos produced no predictions for live features.")

    preds_df = pd.concat(predictions)
    feature_df = FeatureEngineering.build(original=X_window, preds=preds_df)

    latest_pred = None
    try:
        preds_df = preds_df.copy()
        preds_df["last_available_day"] = pd.to_datetime(preds_df["last_available_day"])
        preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"])
        preds_df["horizon"] = (preds_df["timestamp"] - preds_df["last_available_day"]).dt.days
        p_h1 = preds_df[preds_df["horizon"] == 1].set_index("last_available_day")
        if not p_h1.empty:
            latest_pred = float(p_h1["predictions"].iloc[-1])
    except Exception as exc:
        print(f"[Live] Failed to extract prediction price: {exc}")

    return feature_df, latest_pred


def _build_observation(
    feature_df: pd.DataFrame,
    features: list[str],
    scaler,
    position_pct: float,
) -> np.ndarray:
    """
    Builds an observation array for the input features and position percentage.

    This function extracts the specified features from the provided DataFrame,
    ensures the inclusion of the "close" column, and applies scaling to the feature
    values. It then appends the `position_pct` to form the final observation array.

    Parameters
    ----------
    feature_df : pd.DataFrame
        The DataFrame containing the feature columns.
    features : list of str
        A list of feature column names to be included in the observation.
    scaler
        A pre-fitted scaler object used to transform the feature values.
    position_pct : float
        A floating-point value representing the current position percentage
        to be appended to the observation.

    Returns
    -------
    np.ndarray
        The observation array consisting of the scaled feature values and the
        position percentage.
    """
    feature_cols = list(features)
    if "close" not in feature_cols:
        feature_cols.append("close")

    latest_features = feature_df[feature_cols].iloc[-1:].to_numpy(dtype=np.float32)
    scaled = scaler.transform(latest_features).astype(np.float32)
    obs = np.concatenate([scaled[0], np.array([position_pct], dtype=np.float32)])
    return obs


def _submit_order(
    client: TradingClient,
    symbol: str,
    qty: float,
    side: OrderSide,
) -> Optional[LiveTradeResult]:
    """
    Submits a market order and monitors its status to provide relevant trade results.

    Attempts to execute a market order using a trading client and checks the
    order status periodically to determine if it has been filled. If the order
    fails, is canceled, or expires, None is returned. Upon a successful fill,
    the filled price is used to create a `LiveTradeResult` object.

    Parameters
    ----------
    client : TradingClient
        The trading client used to submit and monitor the order.
    symbol : str
        The trading symbol for the instrument (e.g., a stock ticker or cryptocurrency pair).
    qty : float
        The quantity of the instrument to trade.
    side : OrderSide
        The side of the order, indicating whether it is a buy or a sell.

    Returns
    -------
    Optional[LiveTradeResult]
        Contains details of the executed trade, including the action (buy/sell),
        quantity, filled price, and any additional prediction details. Returns
        None if the order fails to fill within the monitoring period or is otherwise
        canceled, rejected, or expired.
    """
    request = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=side,
        time_in_force=TimeInForce.DAY,
    )
    order = client.submit_order(request)
    fill_price = None

    for _ in range(10):
        time.sleep(1)
        try:
            try:
                updated = client.get_order_by_id(order.id)
            except AttributeError:
                updated = client.get_order(order.id)
        except Exception:
            continue
        if updated.status == "filled" and updated.filled_avg_price:
            fill_price = float(updated.filled_avg_price)
            break
        if updated.status in {"canceled", "rejected", "expired"}:
            return None

    return LiveTradeResult(
        action=side.value,
        qty=qty,
        price=fill_price or 0.0,
        prediction=None,
        filled_price=fill_price,
    )


def run_live_once(cfg, force_trade: bool = False) -> None:
    """
    Executes a single live trading iteration using the specified configurations.

    The function integrates real-time market data with a reinforcement learning
    model to predict and execute trading actions. It performs checks such as market
    status, daily loss limits, and minimum cash requirements for the trading process.
    The method monitors and logs the current portfolio state, calculates feature
    sets for model inference, and places buy or sell orders as per the model's
    predicted action.

    Parameters
    ----------
    cfg : object
        Configuration object containing all necessary parameters for live trading.
        This includes attributes like `SYMBOL`, `MAX_POSITION_PCT`, `MIN_CASH_PCT`,
        `PAPER_TRADING`, `LOOKBACK_DAYS`, `PREDICTION_LENGTH`, etc.
    force_trade : bool, optional
        A flag to override certain conditions such as market close or daily loss
        limits to execute trades regardless, by default False.
    """
    api_dict = get_api_keys(data_type="finance")
    api_key = api_dict["API_KEY"]
    api_secret = api_dict["SECRET_KEY"]

    if not api_key or not api_secret:
        raise RuntimeError("Missing Alpaca API keys. Ensure APCA_API_KEY_ID and APCA_API_SECRET_KEY are set.")

    trading_client = TradingClient(api_key, api_secret, paper=cfg.PAPER_TRADING)
    data_client = StockHistoricalDataClient(api_key, api_secret)

    clock = trading_client.get_clock()
    account = trading_client.get_account()
    equity = float(account.equity)
    cash = float(account.cash)
    last_equity = float(account.last_equity) if account.last_equity else None

    if not clock.is_open and not force_trade:
        print("[Live] Market is closed. Logging snapshot only.")
        positions = trading_client.get_all_positions()
        positions_count = sum(1 for p in positions if float(p.qty) > 0)
        log_portfolio_snapshot(
            equity=equity,
            capital=cash,
            positions=positions_count,
            current_price=None,
            daily_return=(equity - last_equity) / last_equity if last_equity else None,
        )
        return
    elif not clock.is_open and force_trade:
        print("[Live] Market is closed but force_trade is enabled. Proceeding.")

    if last_equity and last_equity > 0:
        daily_return = (equity - last_equity) / last_equity
        if daily_return <= -cfg.MAX_DAILY_LOSS_PCT and not force_trade:
            print("[Live] Daily loss limit reached. Skipping trade.")
            positions = trading_client.get_all_positions()
            positions_count = sum(1 for p in positions if float(p.qty) > 0)
            log_portfolio_snapshot(
                equity=equity,
                capital=cash,
                positions=positions_count,
                current_price=None,
                daily_return=daily_return,
            )
            return
        elif daily_return <= -cfg.MAX_DAILY_LOSS_PCT and force_trade:
            print("[Live] Daily loss limit hit but force_trade is enabled. Proceeding.")

    positions = trading_client.get_all_positions()
    position = next((p for p in positions if p.symbol == cfg.SYMBOL), None)
    current_shares = float(position.qty) if position else 0.0
    position_value = float(position.market_value) if position else 0.0
    current_position_pct = position_value / equity if equity > 0 else 0.0

    start_date = (datetime.utcnow() - timedelta(days=cfg.LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    end_date = datetime.utcnow().strftime("%Y-%m-%d")

    df = FinanceData.get_historical_data(
        symbol=cfg.SYMBOL,
        start_date=start_date,
        end_date=end_date,
        frequency="Day",
        forward_fill=True,
    )

    if df is None or df.empty:
        raise RuntimeError("Failed to load historical data for live trading.")

    feature_df, latest_prediction = _build_features(
        symbol=cfg.SYMBOL,
        df=df,
        prediction_length=cfg.PREDICTION_LENGTH,
        prediction_window=cfg.PREDICTION_WINDOW,
        use_sentiment=cfg.USE_SENTIMENT,
        data_dir=cfg.DATA_DIR,
    )

    scaler = joblib.load(os.path.join(cfg.RL_MODEL_DIR, "scaler.pkl"))
    features = joblib.load(os.path.join(cfg.RL_MODEL_DIR, "features.pkl"))

    from stable_baselines3 import PPO

    model = PPO.load(os.path.join(cfg.RL_MODEL_DIR, "ppo_model.zip"), device="cpu")

    obs = _build_observation(feature_df, features, scaler, current_position_pct)
    action, _ = model.predict(obs, deterministic=True)

    action = int(action)
    action_label = "HOLD"
    if action == 1:
        action_label = "BUY"
    elif action == 2:
        action_label = "SELL"

    target_position_pct = current_position_pct
    if action == 1:
        target_position_pct += cfg.STEP_SIZE
    elif action == 2:
        target_position_pct -= cfg.STEP_SIZE

    target_position_pct = max(0.0, min(cfg.MAX_POSITION_PCT, target_position_pct))
    delta_pct = target_position_pct - current_position_pct

    latest_price = _get_latest_price(cfg.SYMBOL, data_client) or float(df["close"].iloc[-1])

    trade_executed = None
    if abs(delta_pct) > 0 and latest_price > 0:
        notional = abs(delta_pct) * equity

        if notional >= cfg.MIN_ORDER_NOTIONAL:
            if delta_pct > 0:
                if cash / equity < cfg.MIN_CASH_PCT:
                    print("[Live] Cash buffer too low. Skipping buy.")
                else:
                    qty = round(notional / latest_price, 6)
                    trade_executed = _submit_order(
                        trading_client,
                        cfg.SYMBOL,
                        qty=qty,
                        side=OrderSide.BUY,
                    )
                    action_label = "BUY"
            else:
                qty = min(round(abs(delta_pct) * equity / latest_price, 6), current_shares)
                if qty > 0:
                    trade_executed = _submit_order(
                        trading_client,
                        cfg.SYMBOL,
                        qty=qty,
                        side=OrderSide.SELL,
                    )
                    action_label = "SELL"
        else:
            print("[Live] Order notional below minimum. Skipping.")
    else:
        print("[Live] No position change required.")

    if trade_executed and trade_executed.filled_price:
        log_trade(
            symbol=cfg.SYMBOL,
            action=action_label,
            price=trade_executed.filled_price,
            quantity=trade_executed.qty,
            model_prediction=latest_prediction,
            actual_price=trade_executed.filled_price,
        )

    account = trading_client.get_account()
    equity = float(account.equity)
    cash = float(account.cash)
    positions = trading_client.get_all_positions()
    position = next((p for p in positions if p.symbol == cfg.SYMBOL), None)
    positions_count = 1 if position and float(position.qty) > 0 else 0

    log_portfolio_snapshot(
        equity=equity,
        capital=cash,
        positions=positions_count,
        current_price=latest_price,
        daily_return=(equity - last_equity) / last_equity if last_equity else None,
    )

    print(f"[Live] Run completed. Action: {action_label}.")
