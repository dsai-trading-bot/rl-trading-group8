import os
import pandas as pd
import torch
from transformers import pipeline

class SentimentAnalyzer:
    """
    Analyzer that uses FinBERT to predict sentiment from financial text.
    Uses transformers pipeline for simplified inference.
    """
    def __init__(self, model_name: str = "ProsusAI/finbert", device: int | None = None):
        if device is None:
            env_device = os.getenv("SENTIMENT_DEVICE")
            if env_device is not None and env_device != "":
                device = int(env_device)
            else:
                device = 0 if torch.cuda.is_available() else -1

        print(f"Loading Sentiment Model {model_name} on device {device}...")
        self.pipe = pipeline("text-classification", model=model_name, top_k=None, device=device)
        print("Model successfully loaded.")

    def predict(self, texts: list[str]) -> pd.DataFrame:
        """
        Predicts sentiment for a list of texts.
        Returns a DataFrame with columns: [positive, negative, neutral, sentiment_score]
        
        sentiment_score is a composite score: positive - negative
        """
        if not texts:
            return pd.DataFrame(columns=["positive", "negative", "neutral", "sentiment_score"])

        results = self.pipe(texts)
        data = []
        for res in results:
            row = {item['label']: item['score'] for item in res} 
            data.append(row)
            
        df_probs = pd.DataFrame(data)
        
        for col in ["positive", "negative", "neutral"]:
            if col not in df_probs.columns:
                df_probs[col] = 0.0

        df_probs["sentiment_score"] = df_probs["positive"] - df_probs["negative"]
        
        return df_probs
