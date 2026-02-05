import os
from alpaca.data.timeframe import TimeFrame
SEED = 1234567890
# --- BASE PATHS ---
# Base directory for all outputs
BASE_DIR = "results/time_series/report/"

# Shared Raw Data (Prices, News, Sentiment Parquet)
DATA_DIR = os.path.join(BASE_DIR, "data/")

# RL Features (Intermediate CSVs with all columns)
RL_DATA_DIR = os.path.join(BASE_DIR, "rl_data/")

# RL Models & Results (Where the 6 variants will go)
RL_RESULTS_DIR = os.path.join(BASE_DIR, "rl_models/")

COMPARE_MODELS = os.path.join(BASE_DIR, "compare_models")
DATA_PARAMS = {
    "symbol" : "invalid", # Wir loopen über symbols
    "start_date" : "2016-01-01",
    "end_date" : "2025-12-31",
    "data_sizes" : {"train_size" : 0.6, "val_size" : 0.2},
}
HORIZONS = [1,3,7,14,31]
SYMBOLS = [
    "KO", # low volatile defensive stock
    "MSFT", # market-like large gap (baseline)
    "NVDA", # high votality growth stock
    "T", # (AT&T) mean-reverting
    "BA", # (Boeing) crisis-sensitive
    "GLD", # safe asset gold 
    "MSTR" # crpyto (BTC) proxy
]


TRAINING_PARAMS = {
    "models" : [
        {
            "name": "naive",
            "params": {}
        },
        {
            "name" : "chronos",
            "params" : {"predictions_only" : True}
        },
        {
            "name": "arima",
            "params": {
                "order": (1,1,1)
            }
        },
        {
            "name": "lstm",
            "params": {
                "seq_length": 64,
                "hidden_size": 128,
                "num_layers": 2,
                "dropout": 0.2,
                "learning_rate": 1e-3,
                "batch_size": 128,
                "epochs": 50,
            },
        },

    ],

    "feature_builders" : [
        {"name":"next-close", "target_col":"target"}
    ], 
}

EXPERIMENT_CONFIG = {
    "sentiment_options": [True, False],     # Compare influence of sentiment
    "reward_metrics": ["profit", "sharpe", "sortino"] # Compare objectives
}
PREDICTION_LENGTH = 7
TIMESTEPS = 500000
TEST_CAPITALS = [100000]
# optuna
N_TRIALS = 25
OPTUNA_TIMESTEPS = 100000
OPTUNA_SEED = 12345
OPTUNA_VAL_SIZE = 0.2 