
import os
from typing import List, Optional
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from sklearn.preprocessing import Normalizer, StandardScaler
from time_series.utils.logger import log_generic
from tqdm import tqdm
class financeEnv(gym.Env): 

    def __init__(self,
                 df : pd.DataFrame,
                 feature_columns: List[str],
                 impute_method : str = "drop",
                 render_mode : str = "none",
                 step_size : float = 0.2,
                 normalize_method : str = "standardize",
                 mode : str = "training", 
                 normalizer : Optional[StandardScaler] = None,
                 starting_seed : int = 0,
                 episode_length: Optional[int] = None,
                 spread : float = 0.0002, 
                 slippage : float = 0.0001,
                fee_fixed : float = 0.0,
                fee_percent : float = 0.0001,
                initial_capital : float = 10000.0,
                reward_metric : str = "sharpe",
                risk_penalty : float = 0.5,
                 log_dir : Optional[str] = None): 
        
        super().__init__()
        self.reward_metric = reward_metric 
        self.risk_penalty = risk_penalty
        self.logging = log_dir is not None 
        self.episode_reward_history = []
        if self.logging:
            self.results_dir = log_dir
            os.makedirs(log_dir, exist_ok=True)
            self.train_logging_csv = os.path.join(log_dir, f"train_log_{mode}.csv")
            self.daily_logging_csv = os.path.join(log_dir, f"daily_log_{mode}.csv")
        if "close" not in feature_columns:
            feature_columns.append("close")
        self.df = df.reset_index(drop=True).copy()
        self.feature_columns = list(feature_columns)
        self.impute_method = impute_method
        self.df = self._impute_df(self.df)
        self.closes = self.df["close"].to_numpy(dtype=np.float32) 
        self.n_steps = len(self.closes) 
        self.initial_price = float(self.closes[0])
        self._normalizer = normalizer
        self.features = self.df[feature_columns].to_numpy(dtype=np.float32)
        self.normalize_method = normalize_method
        self.mode = mode
        if self.normalize_method == "standardize": 
            if mode == "training": 
                if self._normalizer is None: 
                    self._normalizer = StandardScaler()
                    self._normalizer.fit(self.features)
            if mode == "backtest":
                if self._normalizer is None: 
                    raise ValueError(f"[Env] Backtest needs fitted Normalizer.")
          
            self.features = self._normalizer.transform(self.features).astype(np.float32)
        elif self.normalize_method == None: 
            pass 
        else: 
            raise ValueError(f"[Env] Desired normalization methode {self.normalize_method} has not yet been implemented.")

        #  0 = Hold, 1 = Buy, 2 = Sell
        self.action_space = spaces.Discrete(3)

        self.render_mode = render_mode
        self.step_size = step_size

        
        self.max_pos = 1.0
        self.min_pos = 0.0  

        num_observations = self.features.shape[1] + 1

        self.observation_space = spaces.Box(low = -np.inf, high = np.inf, shape = (num_observations,), dtype=np.float32)

        # internals 
        self.current_step = None 
        self.num_positions = None 
        self.reward = 0.0 
        
        self.base_seed = int(starting_seed)
        self.episode_count = 0
        if episode_length is None:
            self.episode_length = self.n_steps - 1
        else:
            self.episode_length = int(episode_length)
        self.episode_length = max(1, min(self.episode_length, self.n_steps - 1))
        self.start_step = 0
        self.end_step = min(self.start_step + self.episode_length, self.n_steps - 1)
        self.initial_capital = float(initial_capital)
        self.equity = float(initial_capital)
        # fees 
        self.spread = spread 
        self.slippage = slippage 
        self.fee_fixed = fee_fixed
        self.fee_percent = fee_percent
        self.total_cost = 0.0
        self.daily_logs = []

       
    def get_normalizer(self): 
        return self._normalizer
    
    def _get_obs(self): 

        """
            Environment mandatory method. Returns the current state.
        """


        feat = self.features[self.current_step]

        return np.concatenate([feat, np.array([self.num_positions], dtype=np.float32)])

    def reset(self,*, seed=None, options=None):
        options = options or {}

        # reproducible across episodes if SB3 passes seed=None
        if seed is None:
            seed = self.base_seed + self.episode_count
        super().reset(seed=seed)

        # default behavior by mode
        random_start_default = (self.mode == "training")
        random_start = bool(options.get("random_start", random_start_default))

        start_step_opt = options.get("start_step", None)

        max_start = (self.n_steps - 1) - self.episode_length
        max_start = max(0, max_start)

        if start_step_opt is not None:
            start = int(np.clip(int(start_step_opt), 0, self.n_steps - 2))
        elif random_start:
            start = int(self.np_random.integers(0, max_start + 1))
            start = int(np.clip(start, 0, self.n_steps - 2))
        else:
            start = 0

        self.start_step = start
        self.end_step = min(self.start_step + self.episode_length, self.n_steps - 1)

        self.current_step = self.start_step
        self.num_positions = 0.0
        self.reward = 0.0
        self.total_cost = 0.0
        self.cash = float(self.initial_capital)
        self.shares = 0.0
        self.num_trades = 0
        self.equity = float(self.initial_capital)
        self.episode_count += 1
        self.daily_logs = []
        return self._get_obs(), {}

    def step(self, action):
        assert self.current_step < self.end_step, "[Env] step() called on terminated episode."

        action = int(action)
        assert self.action_space.contains(action)

        t = self.current_step
        current_price = float(self.closes[t])

        # =========================
        # Portfolio before action
        # =========================
        equity_before = self.cash + self.shares * current_price
        if equity_before <= 0:
            terminated = True
            truncated = False
            return self._get_obs(), 0.0, terminated, truncated, {}

        pos_before = (self.shares * current_price) / equity_before if equity_before > 0 else 0.0

        # =========================
        # Action → target exposure
        # =========================
        target_pos = pos_before
        if action == 1:        # BUY
            target_pos += self.step_size
        elif action == 2:      # SELL
            target_pos -= self.step_size
        elif action == 0:      # HOLD
            pass
        else:
            raise ValueError(f"[Environment] action={action} unexpected.")

        target_pos = float(np.clip(target_pos, self.min_pos, self.max_pos))

        # =========================
        # Rebalancing
        # =========================
        target_shares = (target_pos * equity_before) / current_price if current_price > 0 else 0.0
        delta_shares = target_shares - self.shares

        executed_shares = 0.0
        transaction_cost = 0.0

        # ---------- BUY ----------
        if delta_shares > 0:
            exec_price = current_price * (1.0 + self.spread / 2.0 + self.slippage)
            notional = delta_shares * exec_price
            fee = self.fee_fixed + self.fee_percent * notional
            total_cost = notional + fee


            if total_cost > self.cash:
                max_notional = max(0.0, self.cash - self.fee_fixed)
                notional = max_notional / (1.0 + self.fee_percent) if max_notional > 0 else 0.0
                delta_shares = notional / exec_price if exec_price > 0 else 0.0
                fee = self.fee_fixed + self.fee_percent * notional if delta_shares > 0 else 0.0
                total_cost = notional + fee

            if delta_shares > 0:
                self.cash -= total_cost
                self.shares += delta_shares
                executed_shares = delta_shares
                transaction_cost = fee + (exec_price - current_price) * delta_shares
                self.num_trades += 1

        # ---------- SELL ----------
        elif delta_shares < 0:
            sell_shares = min(-delta_shares, self.shares)
            if sell_shares > 0:
                exec_price = current_price * (1.0 - self.spread / 2.0 - self.slippage)
                proceeds = sell_shares * exec_price
                fee = self.fee_fixed + self.fee_percent * proceeds

                self.cash += (proceeds - fee)
                self.shares -= sell_shares
                executed_shares = -sell_shares
                transaction_cost = fee + (current_price - exec_price) * sell_shares
                self.num_trades += 1

        self.total_cost += transaction_cost

        # =========================
        # Advance time
        # =========================
        next_step = self.current_step + 1
        terminated = next_step >= self.end_step
        if terminated:
            next_step = self.end_step

        self.current_step = next_step
        next_price = float(self.closes[self.current_step])


        # =========================
        # Reward Calculation
        # =========================
        equity_after = self.cash + self.shares * next_price
        

        step_return = float(equity_after / equity_before - 1.0)

        if self.reward_metric == "profit":

            reward = step_return
            
        elif self.reward_metric == "sharpe":

            reward = step_return - self.risk_penalty * (step_return ** 2)
            
        elif self.reward_metric == "sortino":

            downside = min(0, step_return)
            reward = step_return - self.risk_penalty * (downside ** 2)

        else:
            reward = step_return

        self.equity = equity_after
        self.reward += reward # Accumulate total reward (sum of step rewards)

        truncated = False
        obs = self._get_obs()

        # =========================
        # Info dict (SB3-friendly)
        # =========================
        info = {
            "episode_start_step": int(self.start_step),
            "episode_end_step": int(self.end_step),
            "current_step": int(self.current_step),

            "action": int(action),
            "executed_shares": float(executed_shares),

            "current_price": float(current_price),
            "next_price": float(next_price),

            "position": float(target_pos),
            "cash": float(self.cash),
            "shares": float(self.shares),

            "transaction_cost": float(transaction_cost),
            "total_cost": float(self.total_cost),

            "reward": float(reward),
            "total_reward": float(self.reward),

            "equity": float(self.equity),
        }

        # =========================
        # Daily logs (CSV)
        # =========================
        if self.logging:
            self.daily_logs.append({
                "day": t,
                "action": int(action),
                "price": current_price,
                "next_price": next_price,
                "position": target_pos,
                "cash": self.cash,
                "shares": self.shares,
                "executed_shares": executed_shares,
                "transaction_cost": transaction_cost,
                "total_cost": self.total_cost,
                "equity": self.equity,
            })

            if terminated:
                self.episode_reward_history.append(self.reward)
                if self.logging:
                    self._write_logs_to_csv()

        # =========================
        # Training logs
        # =========================
        if self.render_mode == "none" and self.logging:
            log_generic(
                path=self.train_logging_csv,
                step=self.current_step,
                episode_start=self.start_step,
                episode_end=self.end_step,
                price=current_price,
                next_price=next_price,
                daily_return=reward,
                positions=target_pos,
                delta_positions=executed_shares,
                transaction_cost=transaction_cost,
                total_cost=self.total_cost,
                total_reward=self.reward,
            )

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info



    def _write_logs_to_csv(self):
        """Write daily logs to CSV."""
        if not self.daily_logs:
            return
        os.makedirs(os.path.dirname(self.daily_logging_csv), exist_ok=True)
        df = pd.DataFrame(self.daily_logs)
        write_header = not os.path.exists(self.daily_logging_csv)
        df.to_csv(self.daily_logging_csv, mode='a', index=False, header=write_header)
    def _impute_df(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self.feature_columns
        out = df.copy()

        if self.impute_method == "drop":
            out = out.dropna(subset=cols)
        else:
            raise ValueError(f"[Environment] {self.impute_method} not defined.")

        return out.reset_index(drop=True)

    def render(self):
        print(
            f"Step: {self.current_step}, "
            f"Price: {self.closes[self.current_step]:.2f}, "
            f"Pos: {self.num_positions:.2f}, "
            f"Total Reward: {self.reward:.5f}"
        )


