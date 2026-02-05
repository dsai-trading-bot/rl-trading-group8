import pandas as pd
from time_series.evaluation.evaluator import BasicEvaluator


class TrainingPipeline:
    """ Orchestrates the model training process.

        Steps:

            Prepare data (DataPipeline)

            Train the model

            Generate predictions

            Calculate metrics

        Parameters:
            data_pipeline : DataPipeline Responsible for X/y generation and data splits.

            model : BaseModel The model to be trained.

            evaluator : Evaluator, optional Evaluator instance for error calculation.

    """

    def __init__(self, data_pipeline, model, evaluator=BasicEvaluator()):
        self.data_pipeline = data_pipeline
        self.model = model
        self.evaluator = evaluator 

    def run(self, df, horizons=[1]):
        splits = self.data_pipeline.prepare(df)
        X_train, y_train = splits["train"]
        
        X_val, y_val = splits["val"]

        self.model.fit(X_train, y_train)


        all_preds = {h: [] for h in horizons}
        max_h = max(horizons)


        for t in range(len(X_val) - max_h + 1): 
            X_t = X_val.iloc[[t]]
            

            y_pred_multi = self.model.predict(X_t, prediction_length=max_h)
            
            for h in horizons:

                all_preds[h].append(y_pred_multi.iloc[h-1])
                
            self.model.update(X_t, y_val.iloc[[t]])


        test_metrics = {}
        for h in horizons:

            y_true_h = y_val.iloc[h-1 : len(X_val) - max_h + h]
            y_pred_h = pd.Series(all_preds[h], index=y_true_h.index)
            

            y_current_h = X_val["close"].iloc[0 : len(X_val) - max_h + 1].values
            

            test_metrics[h] = self.evaluator.evaluate(
                y_true_h, 
                y_pred_h, 
                X_test=X_val.loc[y_true_h.index], # Synchronisiert
                y_train=y_train
            )
        
        return {"metrics": test_metrics, "splits": splits}