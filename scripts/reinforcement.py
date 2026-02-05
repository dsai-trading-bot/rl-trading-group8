import argparse
import os
import random
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Tuple, Any, Optional

import joblib
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

# Pipeline Imports
from time_series.feature.engineering import FeatureEngineering
from time_series.models.Chronos import Chronos
from time_series.reinforcement.optimization import load_best_params, optimize_hyperparameters
from time_series.utils.factories import FeatureBuilderFactory
from time_series.pipelines import DataPipeline
from time_series.reinforcement.environment import financeEnv

# Sentiment Imports
from sentiment_analysis.sentiment import SentimentAnalyzer
from data_acquisition.news_dataAlpaca import fetch_alpaca_news

# Utils
from utils import _load_from_dir, load_config


# =============================================================================
# 1. SETUP & DETERMINISM
# =============================================================================

def make_deterministic(seed: int) -> None:
    """
    Sets all random seeds and engine settings for absolute reproducibility.

    This function covers Python, NumPy, PyTorch (CPU/GPU), and Stable Baselines 3.
    It also restricts CPU threading to 1 to avoid rounding errors in RL agents 
    over long trajectories.

    Parameters
    ----------
    seed : int
        The seed value to apply to all random number generators.
    """
    # Python & OS environment
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # Numerical engines (NumPy)
    np.random.seed(seed)
    
    # Deep Learning (PyTorch)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Reinforcement Learning (Stable Baselines 3)
    set_random_seed(seed)
    
    # Threading control: Different thread counts can lead to tiny rounding 
    # differences that cause RL agents to diverge after 1000+ steps.
    torch.set_num_threads(1)


# =============================================================================
# 2. MAIN ORCHESTRATION
# =============================================================================

def main() -> None:
    """
    Main entry point for the RL training and evaluation pipeline.

    Orchestrates the creation/loading of features and runs the 6-iteration 
    experiment loop (2 Sentiment options * 3 Reward Metrics). 
    Supports hyperparameter optimization (Optuna) and various 
    reproducibility checks.
    """
    parser = argparse.ArgumentParser(description="Reinforcement Learning Trading Pipeline")
    parser.add_argument("--config", default="./scripts/configs/report_config.py")
    parser.add_argument("--create_dfs", default=False, type=bool, help="Generate fresh features including sentiment")
    parser.add_argument("--optuna", default=False, type=bool, help="Run hyperparameter optimization")
    parser.add_argument("--reprod_inference", default=False, type=bool, help="Run inference-only reproducibility check")
    parser.add_argument("--reprod_train", default=False, type=bool, help="Run training reproducibility check (MSTR focus)")
    
    args = parser.parse_args()
    cfg = load_config(args.config)
    
    # Ensure all runs are repeatable
    make_deterministic(cfg.SEED)

    # 1. CREATE / LOAD FEATURES (MASTER SET)
    # Generate or load the base dataset containing all technical and sentiment signals.
    if args.create_dfs: 
        print("--- Generating Master Feature DFs (Signal + Context + Sentiment) ---")
        train_dfs, test_dfs = _create_feature_dfs(cfg=cfg)
    else: 
        print(f"--- Loading Master Feature DFs from {cfg.RL_DATA_DIR} ---")
        train_dfs, test_dfs = _load_feature_dfs(load_dir=cfg.RL_DATA_DIR, symbols_to_run=cfg.SYMBOLS)

    # 2. EXPERIMENT LOOP (6 Iterations)
    # Iterates through Sentiment (Integration/Ablation) and Metrics (Profit/Sharpe/Sortino)
    results = [] 
    sent_options = cfg.EXPERIMENT_CONFIG["sentiment_options"]
    metrics = cfg.EXPERIMENT_CONFIG["reward_metrics"]

    for use_sentiment in sent_options:
        for metric in metrics:
            # Special Case: Training Reproducibility Check
            if args.reprod_train:
                train_reprod(cfg, train_dfs=train_dfs, test_dfs=test_dfs)
                return
            
            # Setup path: e.g. results/rl_models/with_sentiment/sharpe/
            mode_name = "with_sentiment" if use_sentiment else "no_sentiment"
            experiment_dir = os.path.join(cfg.RL_RESULTS_DIR, mode_name, metric)
            os.makedirs(experiment_dir, exist_ok=True)

            print(f"\n>>> STARTING EXPERIMENT: {mode_name.upper()} | METRIC: {metric.upper()} <<<")
            print(f"    Saving to: {experiment_dir}")

            # 3. HYPERPARAMETER OPTIMIZATION (Per Experiment)
            current_best_params = None
            if not args.reprod_inference:
                if args.optuna:
                    print(f"    Running Optuna for {metric} ({mode_name})...")
                    optuna_dfs = {s: _filter_cols(df, use_sentiment) for s, df in train_dfs.items()}
                    
                    current_best_params = optimize_hyperparameters(
                        train_dfs=optuna_dfs,
                        n_trials=cfg.N_TRIALS,
                        val_size=cfg.OPTUNA_VAL_SIZE,
                        total_timesteps=cfg.OPTUNA_TIMESTEPS,
                        save_dir=experiment_dir, 
                        reward_metric=metric,
                        sampler_seed=cfg.OPTUNA_SEED  
                    )
                else:
                    # Fallback: Load previously saved optimal parameters
                    current_best_params = load_best_params(experiment_dir)
            else:
                print("skipping training for reprod check")  
            if not args.optuna:
                # 4. TRAIN & TEST (Per Symbol)
                for symbol in train_dfs.keys():
                    # Prepare Data: Filter columns based on sentiment ablation setting
                    df_train_exp = _filter_cols(train_dfs[symbol], use_sentiment)
                    df_test_exp = _filter_cols(test_dfs[symbol], use_sentiment)
                    
                    features = [c for c in df_train_exp.columns if c not in ["symbol", "target"]]

                    # Training Phase
                    print(f"    Training {symbol}...")
                    if not args.reprod_inference:
                        _rl_train(
                            cfg=cfg,
                            df_train=df_train_exp, 
                            features=features, 
                            ppo_params=current_best_params,
                            save_dir=os.path.join(experiment_dir, symbol),
                            reward_metric=metric
                        )
                    
                    # Backtesting Phase
                    print(f"    Testing {symbol}...")
                    for test_capital in cfg.TEST_CAPITALS: 
                        res = _rl_test(
                            df_test=df_test_exp, 
                            test_capital=test_capital, 
                            load_dir=os.path.join(experiment_dir, symbol)
                        )
                        
                        # Store results with metadata for the summary table
                        res.update({
                            "Sentiment": use_sentiment,
                            "Metric": metric,
                            "Model Path": experiment_dir
                        })
                        results.append(res)
            
    # 5. SUMMARY & EXPORT
    if not args.optuna:
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values(by=["Metric", "Sentiment", "Symbol", "Return %"], ascending=False)
        
        print("\n=== FINAL CROSS-EXPERIMENT RESULTS ===")
        print(results_df)

        # Save and verify against reference if in reprod mode
        if args.reprod_inference: 
            created_csv = os.path.join(cfg.BASE_DIR, "final_comparison_results.csv")
            results_df.to_csv(created_csv, index=False)
            assert_reproducibility(
                reference_path=os.path.join(cfg.BASE_DIR, "final_comparison_results_reference.csv"),
                created_path=created_csv
            )
        else: 
            results_df.to_csv(os.path.join(cfg.BASE_DIR, "final_comparison_results_reference.csv"), index=False)


# =============================================================================
# 3. EXPERIMENT LOGIC
# =============================================================================

def train_reprod(cfg: ModuleType, train_dfs: Dict[str, pd.DataFrame], test_dfs: Dict[str, pd.DataFrame]) -> None:
    """
    Executes a specific training run to verify results are reproducible.

    Focuses on the 'MSTR' symbol using 'profit' metric without sentiment integration.
    Compares the newly trained model's performance against a reference CSV.

    Parameters:

    cfg : ModuleType
        The loaded configuration object.
    train_dfs : Dict[str, pd.DataFrame]
        The dictionary of training datasets.
    test_dfs : Dict[str, pd.DataFrame]
        The dictionary of test datasets.
    """
    print("\n!!! RUNNING REPRODUCIBILITY TRAINING (MSTR | NO-SENT | PROFIT) !!!")
    symbol = "MSTR"
    use_sentiment = False
    metric = "profit"
    
    if symbol not in train_dfs:
        raise ValueError(f"Symbol {symbol} not found in loaded data.")

    experiment_dir = os.path.join(cfg.RL_RESULTS_DIR, "no_sentiment", metric)
    os.makedirs(experiment_dir, exist_ok=True)

    # Load optimized parameters for this specific setup
    current_best_params = load_best_params(experiment_dir)
    
    # Filter and prepare data
    df_train_exp = _filter_cols(train_dfs[symbol], use_sentiment)
    df_test_exp = _filter_cols(test_dfs[symbol], use_sentiment)
    features = [c for c in df_train_exp.columns if c not in ["symbol", "target"]]

    # Run Training
    _rl_train(
        cfg=cfg,
        df_train=df_train_exp, 
        features=features, 
        ppo_params=current_best_params,
        save_dir=os.path.join(experiment_dir, symbol),
        reward_metric=metric
    )

    # Run Evaluation
    results = []
    for test_capital in cfg.TEST_CAPITALS:
        res = _rl_test(df_test_exp, test_capital, os.path.join(experiment_dir, symbol))
        res.update({"Sentiment": use_sentiment, "Metric": metric, "Model Path": experiment_dir})
        results.append(res)

    # Save temporary results and compare
    new_df = pd.DataFrame(results)
    created_path = os.path.join(cfg.BASE_DIR, "reprod_train_temp.csv")
    new_df.to_csv(created_path, index=False)
    
    print("\n--- Verifying against reference.csv ---")
    assert_reproducibility(
        reference_path=os.path.join(cfg.BASE_DIR, "final_comparison_results_reference.csv"),
        created_path=created_path
    )


# =============================================================================
# 4. REINFORCEMENT LEARNING CORE
# =============================================================================

def _rl_train(cfg: ModuleType, df_train: pd.DataFrame, features: List[str], 
              ppo_params: Dict[str, Any], save_dir: str, reward_metric: str) -> None: 
    """
    Initializes and trains a PPO agent within the Finance Environment.

    Parameters:

    cfg : ModuleType
        Configuration module.
    df_train : pd.DataFrame
        Training data.
    features : List[str]
        List of column names to be used as state observations.
    ppo_params : Dict[str, Any]
        Hyperparameters for the PPO agent.
    save_dir : str
        Directory to save the trained model, scaler, and logs.
    reward_metric : str
        The metric to optimize ('profit', 'sharpe', or 'sortino').
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize Environment
    env = financeEnv(
        df=df_train, 
        feature_columns=features, 
        render_mode="none", 
        episode_length=2048, 
        starting_seed=0, 
        step_size=0.1,
        reward_metric=reward_metric,
        impute_method="drop", 
        normalize_method="standardize", 
        mode="training",
        log_dir=save_dir
    )

    # Initialize Model
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=0,
        seed=0,
        n_epochs=10,
        device="cpu",
        **ppo_params,
    )
    
    # Training
    model.learn(progress_bar=True, total_timesteps=cfg.TIMESTEPS)
    
    # Persistence: Save model weights, observation normalizer, and feature list
    model.save(os.path.join(save_dir, "ppo_model.zip"))
    joblib.dump(env.get_normalizer(), os.path.join(save_dir, "scaler.pkl"))
    joblib.dump(features, os.path.join(save_dir, "features.pkl"))


def _rl_test(df_test: pd.DataFrame, test_capital: float, load_dir: str) -> Dict[str, Any]:
    """
    Loads a trained model and runs a deterministic backtest on unseen data.

    Parameters:

    df_test : pd.DataFrame
        Backtesting data.
    test_capital : float
        Starting cash.
    load_dir : str
        Directory containing the 'ppo_model.zip', 'scaler.pkl', and 'features.pkl'.

    Returns:

    Dict[str, Any]
        Dictionary of performance metrics (Symbol, Return, Equity, etc.).
    """
    symbol = df_test["symbol"].iloc[0]
    
    # Load prerequisites
    scaler = joblib.load(os.path.join(load_dir, "scaler.pkl"))
    features = joblib.load(os.path.join(load_dir, "features.pkl"))
    
    # Setup Backtest Environment
    env = financeEnv(
        df_test, 
        feature_columns=features,
        mode="backtest", 
        normalize_method="standardize", 
        normalizer=scaler, 
        render_mode="none", 
        episode_length=None, 
        initial_capital=test_capital,
        log_dir=load_dir
    )

    model = PPO.load(os.path.join(load_dir, "ppo_model.zip"), device="cpu")
    obs, _ = env.reset(options={"start_step": 0, "random_start": False})

    done = False
    equity_curve = [env.equity]

    # Deterministic simulation
    while not done: 
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated 
        equity_curve.append(info["equity"])
        
    final_equity = equity_curve[-1]
    ret = (final_equity / test_capital) - 1.0 
    
    # Console summary
    print(f"Symbol: {symbol} | Capital: {test_capital} | Return: {round(ret * 100, 2)}%")
    
    return {
        "Symbol": symbol,
        "Start Capital": test_capital,
        "Return %": round(ret * 100, 2),
        "Final Equity": round(final_equity, 2),
        "PnL": round(final_equity - test_capital, 2)
    }


# =============================================================================
# 5. DATA & FEATURE PROCESSING
# =============================================================================

def _create_feature_dfs(cfg: ModuleType) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]: 
    """
    Processes raw price data into feature-rich dataframes for RL training.

    Steps:
    1. Loads raw CSVs.
    2. Fetches and attaches sentiment scores.
    3. Splits data into Train (+Val) and Test.
    4. Generates technical features and forecast signals using Chronos.

    Returns:

    Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]
        Two dictionaries containing train and test dataframes per symbol.
    """
    dataframes = _load_from_dir(save_dir=cfg.DATA_DIR)
    os.makedirs(cfg.RL_DATA_DIR, exist_ok=True)

    train_dfs = {}
    test_dfs = {}

    # Initialize Chronos (foundation model for zero-shot time series)
    model = Chronos() 

    # Loop through each configured Feature Builder (usually just 'next-close')
    for feature_builder_dict in cfg.TRAINING_PARAMS["feature_builders"]: 
        feature_builder = FeatureBuilderFactory.create(
            feature_builder_name=feature_builder_dict["name"],
            target_col=feature_builder_dict["target_col"],
        )
        
        # Standardize train/val/test splits
        data_pipeline = DataPipeline(
            feature_transformer=feature_builder,
            train_size=cfg.DATA_PARAMS["data_sizes"]["train_size"],
            val_size=cfg.DATA_PARAMS["data_sizes"]["val_size"]
        )

        for symbol, df in dataframes.items():
            print(f"\nProcessing {symbol}...")
            
            # Clean Datetime Index
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)

            # Attachment of Sentiment (The 'Master' data)
            sent_series = _get_or_create_sentiment(symbol, df.index, cfg.DATA_DIR)
            df["sentiment_score"] = sent_series
            
            # Split data
            splits = data_pipeline.prepare(df)
            X_train, y_train = splits["train"]
            X_val, y_val = splits["val"]
            X_test, y_test = splits["test"]
            
            # Merge Train and Val for RL training buffer
            X_train = pd.concat([X_train, X_val], axis=0)
            y_train = pd.concat([y_train, y_val], axis=0)
            
            # Heavy Lifting: Generate signals and technical indicators
            print(f"Building Features for {symbol}...")
            fe_train = _create_rl_features(X=X_train, y=y_train, model=model, prediction_length=cfg.PREDICTION_LENGTH)
            fe_test = _create_rl_features(X=X_test, y=y_test, model=model, prediction_length=cfg.PREDICTION_LENGTH)
            
            train_dfs[symbol] = fe_train
            test_dfs[symbol] = fe_test
            
            # Persistence: Save processed CSVs to avoid re-calculating Chronos forecasts
            fe_train.to_csv(os.path.join(cfg.RL_DATA_DIR, f"{symbol}_train.csv"))
            fe_test.to_csv(os.path.join(cfg.RL_DATA_DIR, f"{symbol}_test.csv"))
            
    return train_dfs, test_dfs


def _create_rl_features(X: pd.DataFrame, y: pd.Series, model: Chronos, prediction_length: int) -> pd.DataFrame: 
    """
    Generates time-series features using a rolling Chronos model.

    Parameters:

    X : pd.DataFrame
        Input technical data.
    y : pd.Series
        Target price data.
    model : Chronos
        Pre-trained foundation model for time series.
    prediction_length : int
        Horizon for Chronos forecasts.

    Returns:

    pd.DataFrame
        Dataframe containing raw features merged with forecast signals.
    """
    predictions = []
    # Note: Chronos is blind to sentiment (pure technical signal)
    chronos_cols = [c for c in X.columns if c != "sentiment_score"]

    # Rolling forecast loop
    for t in range(len(X)): 
        if t < 2: continue 
        X_hist = X.iloc[:t+1] 
        y_hist = y.iloc[:t+1]
        
        # Chronos prediction on clean numerical data
        y_preds = model.predict(X=X_hist[chronos_cols], y=y_hist, prediction_length=prediction_length)
        y_preds["last_available_day"] = X_hist.index[-1]
        predictions.append(y_preds)

    # Feature Engineering (Combines Price + Forecast + Sentiment)
    fe_df = FeatureEngineering.build(original=X, preds=pd.concat(predictions))
    return fe_df


def _filter_cols(df: pd.DataFrame, use_sentiment: bool) -> pd.DataFrame:
    """
    Helper to drop sentiment-related features for ablation studies.

    Parameters:

    df : pd.DataFrame
        Full dataset containing technical and sentiment features.
    use_sentiment : bool
        If False, columns starting with 'sent__' are removed.

    Returns:

    pd.DataFrame
        Filtered dataframe.
    """
    df_copy = df.copy()
    if not use_sentiment:
        cols_to_drop = [c for c in df_copy.columns if c.startswith("sent__")]
        df_copy = df_copy.drop(columns=cols_to_drop)
    return df_copy


def _get_or_create_sentiment(symbol: str, df_index: pd.Index, save_dir: str) -> pd.Series:
    """
    Retrieves existing sentiment parquet or fetches/analyzes news headlines.

    Aligns sentiment scores to the frequency of the input dataframe index.

    Parameters:

    symbol : str
        Stock ticker symbol.
    df_index : pd.Index
        The Datetime index of the price dataframe to align sentiment to.
    save_dir : str
        Root data directory.

    Returns:

    pd.Series
        Daily aggregated sentiment scores.
    """
    sentiment_dir = os.path.join(save_dir, "sentiment_data")
    news_dir = os.path.join(save_dir, "news_data")
    
    os.makedirs(sentiment_dir, exist_ok=True)
    os.makedirs(news_dir, exist_ok=True)
    
    file_path = os.path.join(sentiment_dir, f"{symbol}_sentiment.parquet")

    # 1. Attempt to load existing pre-calculated sentiment
    if os.path.exists(file_path):
        try:
            sent_df = pd.read_parquet(file_path )
            if "date" in sent_df.columns:
                daily_sentiment = sent_df.groupby("date")["sentiment_score"].mean()
            else:
                daily_sentiment = sent_df["sentiment_score"]
            
            # Align to input index
            df_dates = pd.to_datetime(df_index, utc=True).tz_convert(None).normalize()
            return pd.Series(df_dates, index=df_index).map(daily_sentiment).fillna(0.0)
        except Exception as e:
            print(f"Error loading sentiment: {e}. Recreating...")

    # 2. News Pipeline: Fetch -> Predict Sentiment
    print(f"--- Fetching & Analysing News for {symbol} ---")
    analyzer = SentimentAnalyzer() 

    start_date = df_index.min()
    end_date = df_index.max()
    days_diff = (end_date - start_date).days
    
    # Logic for news limits
    dynamic_limit = max(int(days_diff * 50), 500)
    
    try:
        news_df = fetch_alpaca_news(
            symbol=symbol, 
            limit=dynamic_limit, 
            days_lookback=days_diff + 30, 
            end_date=end_date.strftime("%Y-%m-%d"),
            save_dir=news_dir,
            save_format="parquet"  
        )
        
        if not news_df.empty and "Headline" in news_df.columns:
            # Predict scores using Transformer model
            sent_df = analyzer.predict(texts=news_df["Headline"].tolist())
            sent_df["date"] = pd.to_datetime(news_df["Created"], utc=True).dt.tz_convert(None).dt.normalize()
            sent_df.to_parquet(file_path)
            
            # Resample and Align
            daily_sentiment = sent_df.groupby("date")["sentiment_score"].mean()
            df_dates = pd.to_datetime(df_index, utc=True).tz_convert(None).normalize()
            sentiment_series = pd.Series(df_dates, index=df_index).map(daily_sentiment).fillna(0.0)
        else:
            sentiment_series = pd.Series(0.0, index=df_index)
            
    except Exception as e:
        print(f"Sentiment pipeline failed: {e}. Using neutral 0.0.")
        sentiment_series = pd.Series(0.0, index=df_index)

    sentiment_series.name = "sentiment_score"
    return sentiment_series


def _load_feature_dfs(load_dir: str, symbols_to_run: List[str]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]: 
    """
    Loads pre-calculated RL feature dataframes from the local file system.

    Parameters:

    load_dir : str
        Directory containing the CSVs.
    symbols_to_run : List[str]
        List of tickers to load.

    Returns:

    Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]
        Loaded train and test dictionaries.
    """
    train_dfs = {}
    test_dfs = {}
    for file in sorted(os.listdir(load_dir)):
        file_path = os.path.join(load_dir, file)
        if os.path.isfile(file_path) and file_path.endswith(".csv"):
            df = pd.read_csv(file_path, index_col=0)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
                
            symbol = file.split("_")[0]
            if symbol not in symbols_to_run:
                continue
            if "train" in file:
                train_dfs[symbol] = df 
            elif "test" in file: 
                test_dfs[symbol] = df
    return train_dfs, test_dfs


# =============================================================================
# 6. UTILITIES
# =============================================================================

def assert_reproducibility(reference_path: str, created_path: str, atol: float = 1e-6) -> None:
    """
    Validates that a new run matches the reference data within numerical tolerances.

    Parameters:

    reference_path : str
        Path to the reference CSV.
    created_path : str
        Path to the results generated in the current run.
    atol : float, optional
        Absolute tolerance for floating point comparisons.

    Raises:

    ValueError
        If categorical matches fail or numerical differences exceed tolerance.
    AssertionError
        If data shapes do not match.
    """
    if not os.path.exists(reference_path):
        print(f"No reference file found at {reference_path}. Skipping check.")
        return

    ref = pd.read_csv(reference_path)
    new = pd.read_csv(created_path)

    # 1. Filter reference to match only current experiment scope
    keys = ["Symbol", "Sentiment", "Metric"]
    new_combinations = new[keys].drop_duplicates()
    ref = ref.merge(new_combinations, on=keys, how='inner')

    if ref.empty:
        print("No matching experiments found between reference and new results.")
        return

    # 2. Align Structure
    cols = sorted(new.columns.tolist())
    ref = ref[cols]
    new = new[cols]

    # 3. Deterministic Sort
    ref = ref.sort_values(by=keys).reset_index(drop=True)
    new = new.sort_values(by=keys).reset_index(drop=True)

    # 4. Integrity Checks
    assert ref.shape == new.shape, f"SHAPE MISMATCH: Ref {ref.shape}, New {new.shape}"

    for col in cols:
        if new[col].dtype.kind in "fc":  # float/complex
            diff = (ref[col] - new[col]).abs()
            if not diff.le(atol).all():
                raise ValueError(f"NUMERICAL MISMATCH in '{col}'. Max diff: {diff.max()}")
        else:
            if not (ref[col] == new[col]).all():
                raise ValueError(f"CATEGORICAL MISMATCH in '{col}'")

    print(f" Reproducibility check passed for {len(new)} experiment rows!")


if __name__ == "__main__": 
    main()