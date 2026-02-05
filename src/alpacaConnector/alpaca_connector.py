import alpaca_trade_api as tradeapi
from alpaca_trade_api.rest import APIError
import time  # <--- Added this to allow waiting

from alpacaConnector.data_logging import log_trade
from src.data_acquisition.utils import get_api_keys

api_dict = get_api_keys(data_type="finance")
API_KEY_ID = api_dict["API_KEY"]
API_SECRET_KEY = api_dict["SECRET_KEY"]


class AlpacaConnector:
    def __init__(self, api_key, api_secret, base_url):
        """
        Initialize the connection to the Alpaca API.
        """
        try:
            self.api = tradeapi.REST(api_key, api_secret, base_url, api_version='v2')
            self.account = self.api.get_account()
            print("Connected to Alpaca successfully!")
        except Exception as e:
            print(f"Error connecting to Alpaca: {e}")

    def check_balance(self):
        """
        Checks the current account balance and buying power.
        """
        self.account = self.api.get_account()
        cash = float(self.account.cash)
        equity = float(self.account.equity)
        buying_power = float(self.account.buying_power)

        print("\n--- Account Status ---")
        print(f"Cash: ${cash:,.2f}")
        print(f"Portfolio Value (Equity): ${equity:,.2f}")
        print(f"Buying Power: ${buying_power:,.2f}")
        return cash, equity

    def get_positions(self):
        """
        Lists all stocks currently held in the portfolio.
        """
        positions = self.api.list_positions()

        print("\n--- Current Positions ---")
        if not positions:
            print("No positions held.")

        for pos in positions:
            print(
                f"{pos.symbol}: {pos.qty} shares @ ${pos.current_price} (P/L: {pos.unrealized_pl} / {pos.unrealized_plpc}%)")

        return positions

    def submit_order(self, symbol, qty, side, order_type='market', time_in_force='gtc'):
        """
        Places an order and WAITS for it to fill to get the price.
        """
        try:
            order = self.api.submit_order(
                symbol=symbol,
                qty=qty,
                side=side,
                type=order_type,
                time_in_force=time_in_force
            )
            print(f"\n>>> {side.upper()} Order submitted for {qty} shares of {symbol}. Waiting for fill...")

            max_retries = 10
            while max_retries > 0:

                order = self.api.get_order(order.id)

                if order.status == 'filled':

                    fill_price = float(order.filled_avg_price)
                    print(f" Order Filled at ${fill_price:.2f}")

                    log_trade(symbol, side, fill_price, qty)
                    return order

                elif order.status in ['canceled', 'rejected', 'expired']:
                    print(f" Order was {order.status}.")
                    return None


                time.sleep(1)
                max_retries -= 1

            print(" Order timed out or is still pending. Trade not logged yet.")
            return order

        except APIError as e:
            print(f"\n!!! Error submitting order: {e}")
            return None





BASE_URL = "https://paper-api.alpaca.markets"


if __name__ == "__main__":

    connector = AlpacaConnector(API_KEY_ID, API_SECRET_KEY, BASE_URL)


    connector.check_balance()

   # connector.submit_order(symbol='AAPL', qty=1, side='buy')

    connector.get_positions()
    # bot.submit_order(symbol='AAPL', qty=1, side='sell')