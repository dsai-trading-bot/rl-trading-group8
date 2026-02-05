
import os
from alpaca.data.timeframe import TimeFrame

# --- BASE PATHS ---
# Base directory for all outputs
BASE_DIR = "results/time_series/dev/"

# Shared Raw Data (Prices, News, Sentiment Parquet)
DATA_DIR = os.path.join(BASE_DIR, "data/")

# RL Features (Intermediate CSVs with all columns)
RL_DATA_DIR = os.path.join(BASE_DIR, "rl_data/")

# RL Models & Results (Where the 6 variants will go)
RL_RESULTS_DIR = os.path.join(BASE_DIR, "rl_models/")

COMPARE_MODELS = os.path.join(BASE_DIR, "compare_models")
DATA_PARAMS = {
    "symbol" : "invalid", # Wir loopen über symbols
    "start_date" : "2024-01-01",
    "end_date" : "2024-12-31",
    "data_sizes" : {"train_size" : 0.6, "val_size" : 0.2},
}
HORIZONS = [1,2]
SYMBOLS = [
    "KO", # low volatile defensive stock
    "MSFT", # market-like large gap (baseline)
    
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
      

    ],

    "feature_builders" : [
        {"name":"next-close", "target_col":"target"}
    ], 
}
EXPERIMENT_CONFIG = {
    "sentiment_options": [True, False],     # Compare influence of sentiment
    "reward_metrics": ["profit", "sharpe", "sortino"] # Compare objectives
}

PREDICTION_LENGTH = 3
TIMESTEPS = 10000
TEST_CAPITALS = [100000]
# optuna
N_TRIALS = 2
OPTUNA_TIMESTEPS = 1000
OPTUNA_SEED = 1
OPTUNA_VAL_SIZE = 0.2 
