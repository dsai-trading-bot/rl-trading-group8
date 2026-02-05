

import os
import pandas as pd
import torch
from time_series.models.BaseModel import BaseModel
from chronos import BaseChronosPipeline, Chronos2Pipeline

class Chronos(BaseModel): 
    # Chronos-2 Modell 
    def __init__(self, predictions_only = False, device_map: str | None = None):

        if device_map is None:
            device_map = os.getenv("CHRONOS_DEVICE")
        if not device_map:
            device_map = "cuda" if torch.cuda.is_available() else "cpu"

        self.pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=device_map)
        self.history_X = None 
        self.history_y = None 
        self.predictions_only = predictions_only
    def _transform_df(self,df):
        if not "timestamp" in df.columns:
            df["timestamp"] = df.index
        return df
    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.history_X = X.copy()
        self.history_y = y.copy()
    def update(self, X:pd.DataFrame, y:pd.Series):
        if self.history_X is None: 
            self.history_X = X.copy()
            self.history_y = y.copy()
        else:
            self.history_X = pd.concat([self.history_X, X])
            self.history_y = pd.concat([self.history_y, y])
    def predict(self, X : pd.DataFrame, y : pd.Series = None, prediction_length = None):
        if prediction_length is None: 
            prediction_length = len(X)
        if y is not None: 
            X = X.loc[y.index]
            y = y 
        else: 
            if self.history_X is None or self.history_y is None: 
                raise ValueError("Chronos 2 not yet fitted")
            X = self.history_X 
            y = self.history_y
        
        df = X.copy()
        df["target"] = y.values 
        df = self._transform_df(df)
       
        preds = self.pipeline.predict_df(
            df=df,
            target="target",
            id_column="symbol",
            prediction_length=prediction_length
        )

        if self.predictions_only:
            
            return preds["predictions"]
        
        
        return preds

    def _save(self, path:str):
        raise NotImplementedError("[Chronos-2] only implements .predict()")

    def load(self, path:str):
        raise NotImplementedError("[Chronos-2] only implements .predict()")