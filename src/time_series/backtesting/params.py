from dataclasses import dataclass


@dataclass
class FeeParams:
    """ Configuration of trading fees for backtesting.

    Parameters:
    spread : float Difference between Bid and Ask (e.g., 0.0002 = 0.02%).

    fee_fixed : float Fixed fee per trade in currency units.

    fee_percent : float Percentage-based fee per trade (e.g., 0.0001 = 0.01%).

    slippage : float Price distortion during order execution (e.g., 0.0001 = 0.01%).
    """

    spread : float =0.0002         # 0.02%
    fee_fixed  : float = 0.0  # 0€ pro trade
    fee_percent : float = 0.0001    # 0.01% pro Trade
    slippage: float =0.0001       # 0.01%
 
@dataclass 
class BacktestParams:
    """ Parameters for controlling the backtest.

    Parameters:
    initial_capital : float Starting capital of the portfolio.

    buy_threshold : float Multiplier used to trigger a buy signal.

    sell_threshold : float Multiplier used to trigger a sell signal.
    """
    initial_capital : int = 10000 
    buy_threshold : float = 1.02 
    sell_threshold : float = 0.98 
    risk_factor : float = 0.1