import json
import pickle
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from time_series.models.BaseModel import BaseModel

@dataclass
class _TrainingConfig:
    batch_size: int
    epochs: int
    learning_rate: float


class _LSTMRegressor(nn.Module):
    """Small LSTM regression network with a linear readout."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.fc(last_hidden).squeeze(-1)


class LSTMModel(BaseModel):
    """
    Sequential LSTM model for financial time series.

    The input consists of a sliding window over all features.
    The targets correspond to the next expression of `target_col`.
    """

    def __init__(
        self,
        target_col: str = "close",
        seq_length: int = 32,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        epochs: int = 30,
        device: Optional[str] = None,
    ):
        if seq_length < 2:
            raise ValueError("seq_length must be >= 2 ")

        self.target_col = target_col
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.training_cfg = _TrainingConfig(
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
        )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model: Optional[_LSTMRegressor] = None
        self.feature_scaler: Optional[StandardScaler] = None
        self.target_scaler: Optional[StandardScaler] = None
        self.loss_history: list[float] = []
        self.input_size: Optional[int] = None
        self.feature_columns: Optional[list[str]] = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _ensure_trained(self):
        if self.model is None or self.feature_scaler is None or self.target_scaler is None:
            raise ValueError("Model not trained yet")

    def _build_sequences(self, feature_array: np.ndarray) -> np.ndarray:
        if feature_array.ndim != 2:
            raise ValueError("feature_array must be 2D ")
        num_samples, num_features = feature_array.shape
        if num_samples < 1:
            raise ValueError("Not Data available for Sequence ")

        if self.seq_length > 1:
            pad = np.repeat(feature_array[0:1], self.seq_length - 1, axis=0)
            padded = np.vstack([pad, feature_array])
        else:
            padded = feature_array

        sequences = [padded[i : i + self.seq_length] for i in range(num_samples)]
        return np.stack(sequences)

    def _prepare_tensors(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        if y is not None:
            numeric_X = X.select_dtypes(include=[np.number])
            if numeric_X.empty:
                raise ValueError("LSTM needs at least one numerical Feature-column")

            dropped = sorted(set(X.columns) - set(numeric_X.columns))
            if dropped:
                warnings.warn(
                    f"Ignores non numerical Columns for LSTM: {', '.join(dropped)}",
                    stacklevel=2,
                )

            self.feature_columns = numeric_X.columns.tolist()
        else:
            if not self.feature_columns:
                raise ValueError("Model not trained yet: feature_columns missing")

            missing = [col for col in self.feature_columns if col not in X.columns]
            if missing:
                raise ValueError(
                    "The following feature columns are missing for LSTM prediction: " + ", ".join(missing)
                )

            numeric_X = X[self.feature_columns]

        feature_values = numeric_X.astype(np.float32).values
        self.feature_scaler = self.feature_scaler or StandardScaler()
        features_scaled = (
            self.feature_scaler.fit_transform(feature_values)
            if y is not None
            else self.feature_scaler.transform(feature_values)
        )
        sequences = self._build_sequences(features_scaled)
        X_tensor = torch.tensor(sequences, dtype=torch.float32)

        if y is None:
            return X_tensor

        targets = y.astype(np.float32).values.reshape(-1, 1)
        self.target_scaler = self.target_scaler or StandardScaler()

        targets_scaled = self.target_scaler.fit_transform(targets).squeeze(-1)
        y_tensor = torch.tensor(targets_scaled, dtype=torch.float32)
        return X_tensor, y_tensor

    # ------------------------------------------------------------------
    # BaseModel overrides
    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if y is None:
            raise ValueError("Target variable missing")
        if len(X) != len(y):
            raise ValueError("X and y have to be same length ")
        if len(X) < self.seq_length:
            raise ValueError("Too few samples for the selected oneseq_length")

        tensors = self._prepare_tensors(X, y)
        X_tensor, y_tensor = tensors
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(
            dataset,
            batch_size=self.training_cfg.batch_size,
            shuffle=True,
            drop_last=False,
        )

        self.input_size = X_tensor.shape[-1]
        self.model = _LSTMRegressor(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.training_cfg.learning_rate)
        self.loss_history.clear()

        for _ in range(self.training_cfg.epochs):
            epoch_loss = 0.0
            self.model.train()
            for batch_x, batch_y in dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                preds = self.model(batch_x)
                loss = criterion(preds, batch_y)
                loss.backward()

                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss += loss.item() * len(batch_x)

            epoch_loss /= len(dataset)
            self.loss_history.append(epoch_loss)

        self.model.eval()

    def predict(self, X: pd.DataFrame, prediction_length: int = 1) -> pd.Series:
        self._ensure_trained()
        self.model.eval()
        

        full_X_tensor = self._prepare_tensors(X) 

        current_window = full_X_tensor[-1:].to(self.device)
        
        predictions_scaled = []
        

        target_idx = list(self.feature_columns).index(self.target_col)

        with torch.no_grad():
            for _ in range(prediction_length):

                y_pred_scaled = self.model(current_window)
                val = y_pred_scaled.item()
                predictions_scaled.append(val)
                

                next_window = current_window.clone()
                
                next_window[0, :-1, :] = current_window[0, 1:, :]
                
                next_window[0, -1, target_idx] = val
                
                current_window = next_window

        preds_array = np.array(predictions_scaled).reshape(-1, 1)
        preds_unscaled = self.target_scaler.inverse_transform(preds_array).flatten()
        
        return pd.Series(preds_unscaled)

    def update(self, X: pd.DataFrame, y: pd.Series):

        pass

    def _save(self, path: str):
        self._ensure_trained()

        params = {
            "target_col": self.target_col,
            "seq_length": self.seq_length,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "batch_size": self.training_cfg.batch_size,
            "epochs": self.training_cfg.epochs,
            "learning_rate": self.training_cfg.learning_rate,
            "input_size": self.input_size,
            "loss_history": self.loss_history,
            "device": self.device,
            "feature_columns": self.feature_columns,
        }

        with open(path + "_params.json", "w") as f:
            json.dump(params, f, indent=4)

        with open(path + "_scalers.pkl", "wb") as f:
            pickle.dump(
                {
                    "feature_scaler": self.feature_scaler,
                    "target_scaler": self.target_scaler,
                },
                f,
            )

        torch.save(self.model.state_dict(), path + ".pt")

    def load(self, path: str):
        with open(path + "_params.json", "r") as f:
            params = json.load(f)

        self.target_col = params["target_col"]
        self.seq_length = params["seq_length"]
        self.hidden_size = params["hidden_size"]
        self.num_layers = params["num_layers"]
        self.dropout = params["dropout"]
        self.training_cfg = _TrainingConfig(
            batch_size=params["batch_size"],
            epochs=params["epochs"],
            learning_rate=params["learning_rate"],
        )
        self.input_size = params["input_size"]
        self.loss_history = params.get("loss_history", [])
        self.device = params.get("device") or self.device
        self.feature_columns = params.get("feature_columns")

        with open(path + "_scalers.pkl", "rb") as f:
            scalers = pickle.load(f)
            self.feature_scaler = scalers["feature_scaler"]
            self.target_scaler = scalers["target_scaler"]

        self.model = _LSTMRegressor(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )
        state_dict = torch.load(path + ".pt", map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
