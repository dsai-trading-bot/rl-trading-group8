from alpaca.data.timeframe import TimeFrame

data_cfg = {
    "symbol" : "AAPL",
    "start_date" : "2020-01-01",
    "end_date" : "2024-12-31",
    "timeframe" : TimeFrame.Day
}

training_cfg = {
"models" : [
        {
            "name":"naive", "params":{}
        },
        {
            "name": "arima", "params": {"order":(1,1,1)}
        }
    ],

"data_sizes" : {"train_size" : 0.7, "val_size" : 0.15},

"feature_builders" : [{"name":"next-close", "target_col":"target"}], 

"base_dir" : "results/time_series/test/"
}