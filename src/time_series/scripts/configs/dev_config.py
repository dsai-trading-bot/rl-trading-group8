from alpaca.data.timeframe import TimeFrame

BASE_DIR = "results/time_series/dev"
DATA_PARAMS = {
    "symbol" : "AAPL",
    "start_date" : "2020-01-01",
    "end_date" : "2024-12-31",
    "timeframe" : TimeFrame.Day,

    "data_sizes" : {"train_size" : 0.7, "val_size" : 0.15},
}

TRAINING_PARAMS = {
    "models" : [
        {
            "name": "naive",
            "params": {}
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

FEE_PARAMS = {
    "spread" : 0.0002,
    "fee_fixed" : 0, 
    "fee_percent" : 0.0001,
    "slippage" : 0.0001
}
BACKTEST_PARAMS = {
    "initial_capital" : 10000,
    "buy_threshold" : 1.02,
    "sell_threshold" : 0.98,
    "risk_factor" : 0.5
}