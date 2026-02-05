# Reproducibility

We assume you have installed the package following the installation instructions (`README.md`) for the reproducibility pipeline. 

--- 

# Important note:

In order to achieve reproducibility, the following measures are implemented: 
- Global Seeding: Fixed seeds for `numpy`, `random`, and `torch`.
- CuDNN Determinism: `torch.backends.cudnn.deterministic = True` to prevent non-deterministic GPU optimizations.
- Thread Control: `torch.set_num_threads(1)` is used during RL to avoid floating-point drift caused by parallel CPU operations.
- Environment: `PYTHONHASHSEED` is fixed to ensure dictionary and set iterations remain consistent.

Running the scripts on different hardware, or using alternative CUDA and torch versions can result in minor numerical deviations despite these measures. This effect can accumulate deviations, particularly across > 500000 reinforcement learning iterations, potentially resulting in moderate numerical differences. 

To reduce the influence of these effects, please use the specified library versions of the `pyproject.toml` by following the installation instructions of the `README.md`. 

We further integrated an absolute tolerance, so the reproducibility check passes despite numerical difference of `atol` (1e-6 to 1e-9 depending on the experiment). 

The provided checks will yield clear command line outputs, reporting whether the check passed or failed. 

--- 

# Setup

We assume, you are in the project's root folder, i.e. 
```bash
cd rl-trading-group8
```
Listing subdirectories should list, among others:
```bash
results/
scripts/
```
# Time-Series Forecasting Reproducibility

To assert time-series forecasting reproducibility run: 
```bash
python3 scripts/compare_models.py --reprod True --atol 1e-9
```

This computes a new set of results and compares it against `results/time_series/report/compare_models/model_comparison_reference.csv`

## Flags

- `--atol` specifies the absolute tolerance of difference per value during csv comparison. 


# Reinforcement Learning Reproducibility

The RL pipeline tests PPO agents under different reward metrics (Profit, Sharpe, Sortino) and sentiment conditions. Due to the stochastic nature of RL, we enforce determinism through fixed seeds and single-threaded CPU execution.

Two reproducibility checks are provided:
- inference reproducibility
- training reproducibility

## Inference Reproducibility

Verifies that existing trained models produce identical trading actions and returns on the test set:

```bash
python scripts/reinforcement.py --reprod_inference True
```
This computes a new set of results and compares it against `results/time_series/report/final_comparison_results_reference.csv`. 

## Training Reproducibility

Verifies that re-training a model from scratch yields the same weights and performance:

```bash
python scripts/reinforcement.py --reprod_train True
```

This uses the following configuration:
- *Asset*: MSTR
- *Reward*: Profit
- *Sentiment*: Not integrated

You can alter which model to evaluate in the `train_reprod(...)` method of `scripts/reinforcement.py`

```python
symbol = "MSTR"
use_sentiment = False
metric = "profit"
```

Since training is slow and hardware dependent, the reproducibility check's primary focus is inference reproducibility. 

## Full Loop Reproducibility

You can theoretically check the reproducibility of the the entire pipeline. This is not recommended, as this call will take, depending on hardware, 16-32 hours to complete. We strongly recommend asserting reproducibility by using the provided dataframes and optuna parameters, instead of creating them. 

```python 
python3 scripts/reinforcement.py --create_dfs True --optuna True && python3 scripts/reinforcement.py --reprod_train True && python3 scripts/reinforcement.py --reprod_inference True
```

This script call assumes you have specified your Alpaca-API keys. Please reference the `README.md` for instructions. 