import os
import json
import warnings
import pandas as pd

# Local imports
from data_acquisition.time_series import get_historical_data, save_finance_data, load_finance_data
from time_series.scripts.configs.PATHS import *
from time_series.pipelines.data import DataPipeline
from time_series.utils.factories import FeatureBuilderFactory, ModelFactory
from time_series.pipelines.training import TrainingPipeline
from time_series.scripts.configs.dev_config import (
    BASE_DIR,
    DATA_PARAMS,
    TRAINING_PARAMS,
)

warnings.filterwarnings("ignore")


if __name__ == "__main__":
    """ 
        Phase 1 — Model Training Script
        
        This script executes the entire training pipeline:
        
        0. Download & save financial data (local cache).
        1. Load and prepare data (Datetime + Index).
        2. For each Model + FeatureBuilder combination:
            - Create FeatureBuilder.
            - Instantiate the model.
            - Set up the DataPipeline.
            - Run the TrainingPipeline.
            - Save the model.
        Configuration is managed via:
              - dev_config.py (Data, models, timeframes).
              - PATHS.py (Storage locations for models). 
              - FACTORY classes (Dynamically generate FB + models).
            
        Objective: To train and validate models, 
            then save them in a serialized format so they can be reloaded in Phase 2 (Backtesting). 
        
    """

    data = get_historical_data(
        symbol=DATA_PARAMS["symbol"],
        start_date=DATA_PARAMS["start_date"],
        end_date=DATA_PARAMS["end_date"],
        timeframe=DATA_PARAMS["timeframe"],
    )

    save_finance_data(
        df=data,
        symbol=DATA_PARAMS["symbol"],
        start_date=DATA_PARAMS["start_date"],
        end_date=DATA_PARAMS["end_date"],
        timeframe=DATA_PARAMS["timeframe"],
    )


    df = load_finance_data(
        symbol=DATA_PARAMS["symbol"],
        start_date=DATA_PARAMS["start_date"],
        end_date=DATA_PARAMS["end_date"],
        timeframe=DATA_PARAMS["timeframe"],
    )


    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")


    for feature_builder_dict in TRAINING_PARAMS["feature_builders"]:
        for model_dict in TRAINING_PARAMS["models"]:


            feature_builder = FeatureBuilderFactory.create(
                feature_builder_name=feature_builder_dict["name"],
                target_col=feature_builder_dict["target_col"],
            )


            model = ModelFactory.create(
                model_name=model_dict["name"],
                params=model_dict["params"],
            )


            pipeline = DataPipeline(feature_builder)
            trainer = TrainingPipeline(
                data_pipeline=pipeline,
                model=model,
            )


            result = trainer.run(df)


            model_path = TIMESERIES_MODEL_PATH.format(
                base_dir=BASE_DIR,
                model=model_dict["name"],
                feature_builder=feature_builder_dict["name"],
                symbol=DATA_PARAMS["symbol"],
            )

            model.save(model_path)
