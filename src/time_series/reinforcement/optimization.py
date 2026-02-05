import json
import optuna
from optuna.samplers import TPESampler
import numpy as np
import pandas as pd
import os
import torch
import random
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from .environment import financeEnv


def optimize_hyperparameters(train_dfs, n_trials, val_size, total_timesteps, save_dir, reward_metric, sampler_seed = None):
    """
        Performs hyperparameter optimization and saves history and best params.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    
    def objective(trial):

        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        gamma = trial.suggest_float("gamma", 0.9, 0.9999)
        gae_lambda = trial.suggest_float("gae_lambda", 0.8, 1.0)
        ent_coef = trial.suggest_float("ent_coef", 0.0, 0.01)
        batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
        n_steps = trial.suggest_categorical("n_steps", [1024, 2048, 4096])
        

        if n_steps % batch_size != 0:
            batch_size = 64 # Fallback
            
        net_arch_type = trial.suggest_categorical("net_arch", ["small", "medium"])
        if net_arch_type == "small":
            net_arch = dict(pi=[64, 64], vf=[64, 64])
        else:
            net_arch = dict(pi=[128, 128], vf=[128, 128])


        scores = []
        for symbol, df in train_dfs.items():

            features = [c for c in df.columns if c not in ["symbol", "target", "date"]]
            

            env = financeEnv(
                df=df,
                feature_columns=features,
                reward_metric=reward_metric,
                mode="training",
                normalize_method="standardize"
            )
            
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=learning_rate,
                gamma=gamma,
                gae_lambda=gae_lambda,
                ent_coef=ent_coef,
                batch_size=batch_size,
                seed=sampler_seed,
                n_steps=n_steps,
                policy_kwargs=dict(net_arch=net_arch),
                verbose=0,
                device="cpu" # or "cuda"
            )
            

            try:
                model.learn(total_timesteps=total_timesteps)
                

                current_score = -9999
                

                if hasattr(env, "episode_reward_history") and len(env.episode_reward_history) > 0:
                    current_score = np.mean(env.episode_reward_history)
                    

                elif hasattr(env, "reward"):
                    current_score = env.reward
                
                scores.append(current_score)
                
            except Exception as e:
                print(f"Trial fehlgeschlagen für {symbol}: {e}")
                scores.append(-9999)
                
        return sum(scores) / len(scores) if scores else -9999
    if sampler_seed is not None:
        sampler = TPESampler(seed=sampler_seed)
    else:
        sampler = TPESampler()

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)


    print(f"Optimization finished. Best Params: {study.best_params}")
    

    best_params = study.best_params.copy()
    if "net_arch" in best_params:
        arch_type = best_params.pop("net_arch")
        if arch_type == "small":
            best_params["policy_kwargs"] = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]))
        else:
            best_params["policy_kwargs"] = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
            
    with open(os.path.join(save_dir, "best_params.json"), "w") as f:
        json.dump(best_params, f, indent=4)
        

    try:
        df_history = study.trials_dataframe()
        csv_path = os.path.join(save_dir, "optuna_history.csv")
        df_history.to_csv(csv_path, index=False)
        print(f"Optuna History saved at: {csv_path}")
    except Exception as e:
        print(f"Couldn't save Optuna history: {e}")

    return best_params

def load_best_params(save_dir):
    """Loads saved parameters from a JSON file."""
    params_path = os.path.join(save_dir, "best_params.json")
    if os.path.exists(params_path):
        with open(params_path, "r") as f:
            print(f"Load best parameter from {params_path}")
            return json.load(f)
    else:
        print(f"No parameter-File found at {save_dir}. Use Defaults.")
        return {}