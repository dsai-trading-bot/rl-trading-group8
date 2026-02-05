# Hybrid Forecasting and Sentiment-Driven Reinforcement Learning Agent for Stock Trading 
For a comprehensive description of the reproducibility pipeline, see `reproducibility.md`.

We assume you have installed the package following the installation instructions for the reproducibility pipeline. 

We additionally assume you have downloaded the data. See chapter `Download the Data`.
## **Installation**

The recommend installation approach is via a `python virtual environment`.

### **Step 1:**

Clone the repository

```bash
git clone git@github.com:dsai-trading-bot/rl-trading-group8.git
```

For all subsequent steps, it is important you are within the project's root folder to prevent pathing issues 
```bash
cd rl-trading-group8
```

Make sure `ls` shows these directories: 
```bash
scripts/
src/
tests/
web/
```

### **Step 2:**

Create a virtual environment

```bash
python3 -m venv .venv
```

Activate the environment

```bash
# Linux/MacOS
source .venv/bin/activate

# Windows
rl-trading-group8\Scripts\activate
```

To install the dependencies, you can use the `pyproject.toml`

```bash
# upgrade pip to ensure compatibility
python3 -m pip install --upgrade pip

# install dependencies
pip install -e . 
```

## Download the Data

Since git restrict available file size, all results and data is available as a separate download.
Go to `https://drive.google.com/drive/folders/1Qnv_eczTEEl7_S8cCOQ4xdGF7kQ8sOqz?usp=sharing`

Unpack the zip and drop it into the project. The structure should be as follows: 

```bash
results/
    time_series/
        report/ 
            ....
scripts/
src/
...
```
 

## **How to use**

### **Preparation**

Some words on the environment, the script uses.
#### **Dotenv**

To be able to load data using the Alpaca-API you need to specify your Alpaca keys in the `.env` file. 

```python
APCA_API_KEY_ID = "SOMESTRING"
APCA_API_SECRET_KEY = "ANTOHERSTRING"
```

### **Configs** 

The configs specify the parameters, which are used upon a script call. Two configs are shipped with the project. 
- `dev_config.py` for development parameters. 
- `report_config.py` for parameters used for the final report. 

#### Alter the configs

If you want to specify custom parameters, you can alter the config. 
```bash
# Paths 
BASE_DIR = "results/time_series/dev/" # alter the "/dev/" part if you want to specify your own directory.

DATA_PARAMS = {
	"symbol" : "invalid", # don't alter
	"start_date" : "2024-01-01", # first date which is used for training/evaluation
	"end_date" : "2024-12-31", # end date which is used for training/evaluation
	"date_sizes" : {"train_size" : 0.6, "val_size" : 0.2} # train/val/test sizes. 
}

HORIZONS = [1,2] # forecasting horizons (1 day, 2 days) to evaluate during compare_models.py
SYMBOLS = [ # stocks to evaluate
    "KO", # Coca-Cola
    "MSFT", # Microsoft
    "specify_your_symbol_here"
]

TRAINING_PARAMS = {
    "models" : [ # models to evaluate during compare_models.py
        {
            "name": "naive", 
            "params": {}
        },
        {
            "name" : "chronos",
            "params" : {"predictions_only" : True} # do not change this line when using chronos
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

    "feature_builders" : [ # do not alter.
        {"name":"next-close", "target_col":"target"}
    ], 
}
EXPERIMENT_CONFIG = { # which combinations of sentiment and reward metric to evaluate during reinforcement.py
    "sentiment_options": [True, False],     # Compare influence of sentiment
    "reward_metrics": ["profit", "sharpe", "sortino"] # Compare objectives
}

PREDICTION_LENGTH = 3 # forecasting horizon used for RL feature creating
TIMESTEPS = 10000 # timesteps for RL
TEST_CAPITALS = [100000] # capital used for RL evaluation
# optuna parameters
N_TRIALS = 2
OPTUNA_TIMESTEPS = 1000
OPTUNA_SEED = 1
OPTUNA_VAL_SIZE = 0.2 

```

### **Running the scripts**

The `scripts/` directory  contains all entry points. The code is only supposed to be ran from these files. 

```bash
scripts/
	configs/
		dev_config.py # parameters used during developement
		report_config.py # parameters used for the final report
        live_config.py # parameters used for live paper trading
	compare_models.py # entry point
	reinforcement.py # entry point
    live_trading.py # live paper trading entry point
	utils.py
``` 

### **Live Trading (Paper)**

This runs the trained RL agent against Alpaca paper trading and logs live snapshots for the dashboard.

```bash
python3 scripts/live_trading.py --config ./scripts/configs/live_config.py
```

To run continuously (daily cadence):

```bash
python3 scripts/live_trading.py --config ./scripts/configs/live_config.py --loop --interval 86400
```

#### Environment variables

```
APCA_API_KEY_ID=...
APCA_API_SECRET_KEY=...
TRADING_BOT_DB_PATH=/absolute/path/to/data/trading_bot.db
LIVE_SYMBOL=NVDA
CHRONOS_DEVICE=cpu
SENTIMENT_DEVICE=-1
```

Notes:
- The web dashboard reads from the same SQLite database as the live trader.
- For CPU-only deployments, set `CHRONOS_DEVICE=cpu` and `SENTIMENT_DEVICE=-1`.


### **Compare Models**

The `compare_models.py` script is used to compare time-series-forecasting models. 

The goal is to deduct the time-series model, which will be used to create reinforcement learning features. 

#### Run

The script can be run through a simple terminal prompt. 
**Note:** This uses default arguments. The optional arguments are explained below.

```bash
python3 scripts/compare_models.py 
```

#### Arguments

- `--config` to specify the config (parameters) which will be used
	- defaults to `./scripts/configs/report_config.py`
- `--create_dfs` to specify whether data should be created, or loaded
	- defaults to `False`
- `--print` to specify whether evaluation metrics should be printed. 
	- defaults to `True`
- `--reprod` to run a reproducibility check.
    - defaults to `False`

For a fresh run,
- using dev parameters
- creating all dataframes (loading finance data)
- printing the evaluation metrics
run:

```bash
python3 scripts/compare_models.py --config ./scripts/configs/dev_config.py --create_dfs True --print True
```


### **Reinforcement Learning**

The `reinforcement.py` script is used to:
- create reinforcement learning features
- optimize the RL parameters
- train RL agents
- evaluate RL agents

#### Run

The script can be run through a simple terminal prompt. 
**Note:** This uses default arguments. The optional arguments are explained below.

```bash
python3 scripts/reinforcement.py 
```

#### Arguments

- `--config` to specify the config (parameters) which will be used
	- defaults to `./scripts/configs/report_config.py`
- `--create_dfs` to specify whether data should be created, or loaded
	- defaults to `False`
- `--optuna` to specify whether evaluation metrics should be printed. 
	- defaults to `False`
- `--reprod_inference`to run a reference reproducibility check.
    - defaults to `False`
- `--reprod_train`to run a single sample training reproducibility check
    - defaults to `False`

##### `create_dfs`

Setting this to `False` enables the creating of the RL feature dataframes. This takes a long time, particularly for the report configuration. 

You should thus download the results and use the created dataframes, by setting `--create_dfs False`. 

Otherwise, the script will
- load sentiment data
- run sentiment analysis
- run time-series-forecasting
- create features
which takes a long time. 

##### `optuna`

Setting this to `True` enables the RL parameter optimization via optuna. This takes a long time, particularly for the report configuration.

You should thus download the results and use the already optimized parameters, by setting `--create_dfs True`

Note that optuna is not recommended. If set to `False` and no optimized parameters are found, the script defaults to default RL parameters.
##### Recommended script call

The call below uses the created dataframes and optimized parameters to train the RL agents and evaluate them, using the `report_config`.

```bash
python3 scripts/reinforcement.py 
```

##### Script call from scratch

To run everything from scratch using the default config, run 

```bash
python3 scripts/compare_models.py --config ./scripts/configs/dev_config.py --create_dfs True --optuna True
```
