import argparse
import os
import random
from pathlib import Path
from types import ModuleType
from typing import List, Dict, Any, Union

import numpy as np
import pandas as pd
import torch
from pandas.testing import assert_frame_equal

# Internal Project Imports
from data.finance import FinanceData
from time_series.pipelines import DataPipeline, TrainingPipeline
from time_series.utils.factories import FeatureBuilderFactory, ModelFactory
from utils import _load_from_dir, load_config


def set_seeds(seed: int) -> None:
    """
    Sets random seeds across all libraries to ensure reproducible results.

    This function configures the seed for Python's built-in random module, 
    NumPy, and PyTorch (both CPU and CUDA). It also sets deterministic 
    behavior for CuDNN and provides a fixed environment variable for 
    hashing and CuBLAS.

    Parameters:

    seed : int
        The seed value to use for all random number generators.
    """
    # Standard Python and NumPy seeding
    np.random.seed(seed)
    random.seed(seed)

    # PyTorch seeding and deterministic flags
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Environment variables for absolute determinism in deep learning operations
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def _load_from_alpaca(
    symbols: List[str], 
    data_params: Dict[str, Any], 
    save_dir: Union[str, Path] = None
) -> Dict[str, pd.DataFrame]:
    """
    Fetches historical financial data for a list of symbols from the Alpaca API.

    This method iterates through the provided symbols, retrieves their 
    historical data using the FinanceData utility, and optionally saves 
    each result as a CSV file in the specified directory.

    Parameters:

    symbols : List[str]
        A list of ticker symbols (e.g., ['AAPL', 'MSFT']) to fetch.
    data_params : Dict[str, Any]
        Dictionary containing 'start_date' and 'end_date' for the data range.
    save_dir : Union[str, Path], optional
        The directory path where downloaded CSV files should be stored. 
        If None, data is not saved to disk.

    Returns:

    Dict[str, pd.DataFrame]
        A dictionary where keys are symbols and values are the corresponding 
        DataFrames containing historical price data.
    """
    dataframes = {}
    
    # Create directory if saving is enabled
    if save_dir is not None:
        os.makedirs(os.path.dirname(save_dir), exist_ok=True)
        
    # Iterate through all requested symbols
    for symbol in symbols:
        # Fetch data via Alpaca
        df = FinanceData.get_historical_data(
            symbol=symbol, 
            start_date=data_params["start_date"],
            end_date=data_params["end_date"],
        )
        dataframes[symbol] = df

        # Save to disk if directory is provided
        if save_dir is not None:
            filename = f"{symbol}_{data_params['start_date']}_{data_params['end_date']}.csv"
            df.to_csv(os.path.join(save_dir, filename))

    return dataframes


def _save_metrics(
    results: List[Dict[str, Any]], 
    reprod: bool, 
    print_metrics: bool, 
    save_dir: Union[str, Path]
) -> None:
    """
    Processes, prints, and saves evaluation metrics from model runs.

    This function flattens the nested results dictionary into a tabular format, 
    renames specific metrics for clarity (e.g., directional_accuracy to DA), 
    and saves the output to a CSV file.

    Parameters:

    results : List[Dict[str, Any]]
        A list of result dictionaries, each containing 'symbol', 
        'model_name', and a 'metrics' dictionary.
    reprod : bool
        If True, saves the file as 'model_comparison.csv' (active test). 
        Otherwise, saves it as 'model_comparison_reference.csv'.
    print_metrics : bool
        Whether to print the final summary table to the console.
    save_dir : Union[str, Path]
        The directory where the results CSV should be stored.
    """
    assert save_dir is not None, "Please pass save_dir."
    
    rows = [] 
    for result in results: 
        symbol = result["symbol"]
        model = result["model_name"]

        # Flatten metrics per horizon (H)
        for horizon, metrics in result["metrics"].items():
            row = {
                "Symbol": symbol,
                "Model": model,
                "H": horizon,
                **{ 
                    # Rename directional_accuracy to DA and format as percentage
                    (k if k != "directional_accuracy" else "DA"): (
                        f"{v:.2%}" if k == "directional_accuracy" else round(v, 4)
                    ) 
                    for k, v in metrics.items()
                }
            }
            rows.append(row)
    
    # Create DataFrame and ensure output directory exists
    df = pd.DataFrame(rows)
    os.makedirs(save_dir, exist_ok=True)
    
    # Determine save path based on reproducibility flag
    if reprod: 
        target_path = os.path.join(save_dir, "model_comparison.csv")
        print(f"Saved new model comparison file to: {target_path}")
        df.to_csv(target_path)
    else:
        df.to_csv(os.path.join(save_dir, "model_comparison_reference.csv"))
    
    # Optional console output
    if print_metrics:
        print("\n" + "="*20)
        print(" MODELLVERGLEICH PRO HORIZONT")
        print("-" * 20)
        print(df.to_string(index=False))
        print("-" * 20 + "\n")


def assert_reproducability(
    reference_path: Union[str, Path], 
    created_path: Union[str, Path], 
    atol: float = 1e-6
) -> None:
    """
    Compares a newly generated results file against a reference file.

    Both files are loaded, sorted deterministically, and compared using 
    Pandas testing utilities to ensure numerical and structural consistency.

    Parameters:

    reference_path : Union[str, Path]
        Path to the existing 'ground truth' CSV file.
    created_path : Union[str, Path]
        Path to the newly generated CSV file to be verified.
    atol : float, optional
        Absolute tolerance for numerical comparisons.

    Raises:

    AssertionError
        If the dataframes differ beyond the specified tolerance.
    """
    ref = pd.read_csv(reference_path)
    new = pd.read_csv(created_path)

    # 1. Align column order
    cols = sorted(ref.columns.tolist())
    ref = ref[cols]
    new = new[cols]

    # 2. Sort rows deterministically to ensure 1:1 comparison
    ref = ref.sort_values(by=cols).reset_index(drop=True)
    new = new.sort_values(by=cols).reset_index(drop=True)
 
    print("Reference head:\n", ref.head())
    print("New head:\n", new.head())
    
    # Deep comparison using pandas testing
    try:
        
        assert_frame_equal(ref, new, atol=atol, check_like=True)
        
        print("\n" + "Check Result:".ljust(20) + "PASSED")
        print(f"The results are reproducible within an atol of {atol}.")
        print("="*40 + "\n")
        
    except AssertionError as e:
        print("\n" + "Check Result:".ljust(20) + "FAILED")
        print(f"Numerical deviations detected exceeding atol={atol}.")
        print("-" * 40)
        
        print(str(e)[:500] + "...") 
        print("-" * 40 + "\n")
    
        raise

def run_model_comparison() -> None:
    """
    Orchestrates the model comparison pipeline.

    This function performs the following steps:
    1. Parses CLI arguments and loads configuration.
    2. Sets seeds for reproducibility.
    3. Loads data (either from disk or via Alpaca API).
    4. Iterates through all combinations of Symbols, Feature Builders, 
       and Models.
    5. Runs training/evaluation pipelines for specified horizons.
    6. Saves and optionally verifies the results.
    """
    # CLI Argument Parsing
    parser = argparse.ArgumentParser(description="Run comparison across multiple time-series models.")
    parser.add_argument("--config", default="./scripts/configs/report_config.py", help="Path to config file.")
    parser.add_argument("--create_dfs", action="store_true", default=False, help="Fetch new data from Alpaca.")
    parser.add_argument("--print", type=bool, default=True, help="Print summary table.")
    parser.add_argument("--reprod", type=bool, default=False, help="Run in reproducibility mode.")
    parser.add_argument("--atol", type=float, default=1e-9, help="Tolerance for reprod check.")
    
    args = parser.parse_args()
    
    # Load configuration module and set seeds
    cfg = load_config(args.config)
    set_seeds(100000)

    # Data Acquisition: Load existing local CSVs or fetch fresh data
    if args.create_dfs:
        dataframes = _load_from_alpaca(
            symbols=cfg.SYMBOLS, 
            data_params=cfg.DATA_PARAMS,
            save_dir=cfg.DATA_DIR
        )
    else: 
        dataframes = _load_from_dir(save_dir=cfg.DATA_DIR)

    results = [] 

    # --- Core Evaluation Loop ---
    # Iterate through every symbol defined in config
    for symbol, df in dataframes.items():
        # Iterate through every feature engineering strategy
        for feature_builder_dict in cfg.TRAINING_PARAMS["feature_builders"]:
            # Iterate through every model architecture
            for model_dict in cfg.TRAINING_PARAMS["models"]: 
                
                print(f"\nRunning: Symbol-{symbol}, " 
                      f"FeatureBuilder-{feature_builder_dict['name']}, "
                      f"Model-{model_dict['name']}")

                # 1. Initialize Feature Builder
                feature_builder = FeatureBuilderFactory.create(
                    feature_builder_name=feature_builder_dict["name"],
                    target_col=feature_builder_dict["target_col"],
                )
                
                # 2. Initialize Model
                model = ModelFactory.create(
                    model_name=model_dict["name"],
                    params=model_dict["params"],
                )
                
                # 3. Setup Data Split (Train/Val/Test)
                pipeline = DataPipeline(
                    feature_transformer=feature_builder, 
                    train_size=cfg.DATA_PARAMS["data_sizes"]["train_size"],
                    val_size=cfg.DATA_PARAMS["data_sizes"]["val_size"]
                )
                
                # 4. Run Training and Evaluation
                trainer = TrainingPipeline(
                    data_pipeline=pipeline,
                    model=model,
                )
                
                # eval_res contains metrics for each horizon (H)
                eval_res = trainer.run(df=df, horizons=cfg.HORIZONS)

                # Collect results for later processing
                results.append({
                    "symbol": symbol,
                    "model_name": model_dict["name"],
                    "metrics": eval_res["metrics"]
                })

    # Save results to disk and print to console
    _save_metrics(
        results=results, 
        reprod=args.reprod, 
        print_metrics=args.print, 
        save_dir=cfg.COMPARE_MODELS
    )

    # Perform reproducibility check if requested
    if args.reprod: 
        assert_reproducability(
            reference_path=os.path.join(cfg.COMPARE_MODELS, "model_comparison.csv"),
            created_path=os.path.join(cfg.COMPARE_MODELS, "model_comparison_reference.csv"),
            atol=args.atol
        )


if __name__ == "__main__": 
    run_model_comparison()