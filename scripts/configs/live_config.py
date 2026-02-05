import os

SYMBOL = "NVDA"
PAPER_TRADING = True

BASE_DIR = "results/time_series/report/"
DATA_DIR = os.path.join(BASE_DIR, "data/")
RL_MODEL_DIR = os.path.join(BASE_DIR, "rl_models", "with_sentiment", "profit", SYMBOL)

PREDICTION_LENGTH = 7
PREDICTION_WINDOW = 120
LOOKBACK_DAYS = 365
USE_SENTIMENT = True

STEP_SIZE = 0.1
MAX_POSITION_PCT = 0.3
MAX_DAILY_LOSS_PCT = 0.03
MIN_CASH_PCT = 0.05
MIN_ORDER_NOTIONAL = 10
