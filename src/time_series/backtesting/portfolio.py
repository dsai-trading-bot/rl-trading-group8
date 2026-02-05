class Portfolio:
    """ Simulates a trading portfolio for a backtest.

    Supported functions:
    BUY : Purchase 1 unit (if sufficient capital is available)

    SELL : Sale of 1 unit (if a position exists)

    HOLD : No action

    The portfolio accounts for realistic trading costs: - Slippage - Spread - Percentage-based fees per trade -
        Fixed fees per trade

    Attributes:
    capital : float Available capital (cash balance).

    positions : int Number of units held.

    fee_cfg : FeeParams Fee configuration settings.

    Important Methods:
    buy(price) → executes a buy order sell(price) → executes a sell order hold(price)
        → logs the action only get_equity() → capital + position value

    Example:
    portfolio = Portfolio(10000, fee_cfg) portfolio.buy(price=150) portfolio.sell(price=160)
        equity = portfolio.get_equity(current_price=165)
    """
    def __init__(self, capital, fee_cfg): 
        self.capital = capital
        self.positions = 0 
        
        # TODO: validate fee config input
        self.fee_cfg = fee_cfg

        self.slippage = fee_cfg.slippage
        self.fee_fixed = fee_cfg.fee_fixed
        self.fee_percent = fee_cfg.fee_percent
        self.spread = fee_cfg.spread
    def buy(self, price,quantity):
        """
        Buys a specified quantity of assets at the given price. The price is adjusted
        for each purchase, ensuring that it reflects changes due to internal pricing
        logic. Assets are purchased only if sufficient capital is available.

        Parameters
        ----------
        price : float
            The starting price of the asset to purchase. The price may be adjusted
            internally for each asset bought.
        quantity : int
            The number of assets to buy. Purchases are made iteratively for the
            specified quantity.

        """
        for _ in range(quantity):
            price = self._get_buy_price(price) 
            if self.capital >= price: 
                self.positions +=1 # eine gekauft 
                self.capital -= price # Kapital reduziern
                
                
    def _get_buy_price(self, price): 
        """
            Adjust price based on fees
        """
       
        new_price = price * (1+self.slippage)
        new_price = new_price * (1 + self.spread/2)
        new_price = new_price * (1+self.fee_percent)
        new_price = new_price + self.fee_fixed
        return new_price
    def _get_sell_price(self, price):
        new_price = price * (1-self.slippage)
        new_price = new_price * (1 - self.spread/2)
        new_price = new_price * (1-self.fee_percent)
        new_price = new_price - self.fee_fixed
        return new_price
    def sell(self, price, quantity): 
        for _ in range(quantity):
            price = self._get_sell_price(price)
            if self.positions > 0: 
                self.positions -= 1
                self.capital += price
                
                
    
    def hold(self, price, quantity): 
        pass
        
    
    def get_equity(self, current_price): 
        return self.capital + self.positions * current_price
    
    def get_capital(self):
        return self.capital 
    
    def get_num_positions(self):
        return self.positions