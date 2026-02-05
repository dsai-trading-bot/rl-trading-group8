import pandas as pd
from time_series.backtesting.portfolio import Portfolio
from time_series.backtesting.strategy import Strategy
import tqdm

class BacktestingPipeline():
    """ Executes a complete backtest for a model and feature builder combination.

    Process:
        DataPipeline.prepare(df) generates:

        Training data

        Validation data

        Test data (future window)

        The model is NOT retrained — it was saved during Phase 1. Instead, the script loads the pre-trained model and calls model.predict() and model.update() for each time step.

        For each test timestamp:

            y_pred = Model prediction

            y_true = Actual price

            Action = BUY, SELL, HOLD (Strategy rule)

            Portfolio executes the trade (accounting for fees)

            Returns the complete backtesting history for logging.

        At the conclusion:

            Calculation of Net Profit

            ROI (Return on Investment)

            Returns the full log (for subsequent metric analysis)

    Parameters:
        data_pipeline : DataPipeline Responsible for feature generation and the Train/Val/Test split.

        model : BaseModel A loaded model from Phase 1 (e.g., ARIMA, Naive).

        backtest_params : BacktestParams Parameters such as initial_capital, buy_threshold, sell_threshold.

        fee_params : FeeParams Trading fees, spread, and slippage.

    Returns:
        dict A dictionary containing lists of equal length: - y_true - y_pred - action - portfolio_capital - portfolio_equity - portfolio_positions - date This log serves as the basis for later evaluation by the Evaluator.

    Notes:
        The pipeline is generic and works with all feature builders.

        model.update() is critical for stateful models like ARIMA.
    """
    def __init__(self, data_pipeline, model, backtest_params, fee_params, sentiment_series=None):
        self.data_pipeline = data_pipeline
        self.model = model 
        self.initial_capital = backtest_params.initial_capital
        self.buy_threshold = backtest_params.buy_threshold
        self.sell_threshold = backtest_params.sell_threshold
        self.risk_factor = backtest_params.risk_factor
        self.fee_params = fee_params
        self.sentiment_series = sentiment_series
        self.history_log = self._init_history_log()

    def _init_history_log(self): 
        return {
            "date" : [], 
            "y_true" : [],
            "y_pred" : [],
            "action" : [],
            "quantity" : [],
            "portfolio_num_positions" : [],
            "portfolio_equity" : [],
            "portfolio_equity" : [],
            "portfolio_capital" : [],
            "sentiment": []
        }
    def _update_history_log(self, date, y_true, y_pred, action, quantity, portfolio_num_positions, portfolio_equity, portfolio_capital, sentiment=0.0):
        self.history_log["date"].append(date) 
        self.history_log["y_true"].append(y_true) 
        self.history_log["y_pred"].append(y_pred) 
        self.history_log["action"].append(action) 
        self.history_log["quantity"].append(quantity)
        self.history_log["portfolio_num_positions"].append(portfolio_num_positions) 
        self.history_log["portfolio_equity"].append(portfolio_equity) 
        self.history_log["portfolio_capital"].append(portfolio_capital)
        self.history_log["sentiment"].append(sentiment) 

    def run(self, df): 
        

        splits = self.data_pipeline.prepare(df)
        X_train, y_train = splits["train"]
        X_val, y_val = splits["val"]
        X_test, y_test = splits["test"]

        X_history = pd.concat([X_train, X_val])
        y_history = pd.concat([y_train, y_val])

        last_value = y_history.iloc[-1]
        portfolio = Portfolio(capital=self.initial_capital, fee_cfg=self.fee_params)
        print(f"Running backtest evaluation for {self.model}")
        for t in tqdm.tqdm(range(len(X_test))): # TODO range(len(X_test))

            X = X_test.iloc[t:t+1]
            y_true = y_test.iloc[t]

            y_pred = self.model.predict(X).iloc[0]

            self.model.update(X, pd.concat([y_history, y_test.iloc[:t]]))
            

            current_capital = portfolio.get_capital()

            if self.sentiment_series is not None:

                current_date = X_test.index[t]

                try:


                    if current_date in self.sentiment_series.index:
                        s_score = self.sentiment_series.loc[current_date]

                        if isinstance(s_score, pd.Series):
                            s_score = s_score.mean() # Aggregate if multiple
                        s_score = float(s_score)
                    else:
                        s_score = 0.0
                except Exception as e:
                    s_score = 0.0

                strat = Strategy.compare_with_sentiment(
                    y_pred=y_pred,
                    last_value=last_value,
                    buy_threshold=self.buy_threshold,
                    sell_threshold=self.sell_threshold,
                    sentiment_score=s_score, # pyright: ignore[reportArgumentType]
                    current_capital=current_capital,
                    risk_factor=self.risk_factor
                )
            else:
                strat = Strategy.compare_to_last_quantity_one(y_pred=y_pred,
                                        last_value=last_value,
                                        buy_threshold = self.buy_threshold,
                                        sell_threshold = self.sell_threshold,
                                        current_capital=current_capital,
                                        risk_factor=self.risk_factor)
                
            if strat["action"] == "BUY":        
                portfolio.buy(price=y_true,quantity=strat["quantity"] )
            elif strat["action"] == "SELL":
                portfolio.sell(price=y_true,quantity=strat["quantity"])
            elif strat["action"] == "HOLD":
                portfolio.hold(price=y_true, quantity=strat["quantity"])
            
            self._update_history_log(date=X_test.index[t],
                                     y_true = y_true,
                                     y_pred=y_pred,
                                     action=strat["action"],
                                     quantity=strat["quantity"], 
                                     portfolio_num_positions=portfolio.get_num_positions(),
                                     portfolio_capital=portfolio.get_capital(),
                                     portfolio_equity=portfolio.get_equity(current_price = y_true),
                                     sentiment=s_score if self.sentiment_series is not None else 0.0)
            
            last_value = y_true


        final_value = portfolio.get_equity(current_price=y_test.iloc[-1])
        net_profit = final_value - self.initial_capital
        roi = net_profit / self.initial_capital

        print(f"{type(self.model)} achieved: {net_profit:.2f} net profit, and {roi:.2f} ROI")
        
        return self.history_log