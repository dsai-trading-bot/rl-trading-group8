""" Class containing static methods to define buy/sell strategies.

A method should always (?) have three outputs:

Buy => return {BUY, VALUE}

Hold => return {HOLD, VALUE} (VALUE is 0 in this case)

Sell => return {SELL, VALUE}

VALUE indicates the quantity to be bought or sold. The method defines the conditions for each action.
Inputs: y_pred and y_true as floats.
    (If multiple future values need to be considered, this will need to be refactored).

    """



def _expected_return(y_pred : float, last_value : float): 

    return (y_pred-last_value) -1 

class Strategy:
    """ Provides simple rule-based trading logic.

    compare_to_last(y_pred, last_value, buy_threshold, sell_threshold)

    Rules:
    BUY : if y_pred > last_value * buy_threshold

    SELL : if y_pred < last_value * sell_threshold

    HOLD : otherwise

    This is a trend-following strategy: - strong positive expectation → Long - strong negative expectation → Short/Exit

    Return Value:
    str : "BUY", "SELL", "HOLD"
    """
    @staticmethod
    def compare_to_last_quantity_one(y_pred: float, last_value: float, buy_threshold : float, sell_threshold : float, current_capital: float = 0.0, risk_factor: float = 0.0):
        """
        Original logic updated to optional dynamic sizing if current_capital > 0 provided.
        """

        quantity = 1
        if current_capital > 0 and risk_factor > 0:

            invest_amount = current_capital * risk_factor
            

            signal_strength = (y_pred - last_value) / last_value

            modifier = 1.0 + (abs(signal_strength) * 5) # e.g. 1% move -> 1.05 modifier
            target_amount = invest_amount * modifier

            if last_value > 0:
                quantity = int(target_amount / last_value)
                if quantity < 1: quantity = 1 # Minimum 1
                
        if y_pred > last_value * buy_threshold:
            return {
                "action" : "BUY",
                "quantity" : quantity
            }
        elif y_pred < last_value * sell_threshold:
            return {
                "action" : "SELL",
                "quantity" : quantity
            }
        
        return {
            "action" : "HOLD",
            "quantity" : 0
        }

    @staticmethod
    def compare_with_sentiment(y_pred: float, last_value: float, buy_threshold: float, sell_threshold: float, sentiment_score: float, sentiment_threshold: float = 0.1, current_capital: float = 0.0, risk_factor: float = 0.0):
        """
        Advanced strategy that takes sentiment into account with dynamic sizing.
        Improved 3.0: Threshold 0.1, very aggressive threshold shifts.
        """
        
        weighted_buy_threshold = buy_threshold
        weighted_sell_threshold = sell_threshold
        
        # Calculate adjustment
        # If score is 0.2: excess=0.1.
        # shift threshold by e.g. 0.03 (1.02 -> 0.99)
        # adjustment = 0.01 + (excess * 0.2)
        adjustment = 0.0
        if abs(sentiment_score) > sentiment_threshold:
             excess = abs(sentiment_score) - sentiment_threshold
             adjustment = 0.02 + (excess * 0.2) 
        
        if sentiment_score > sentiment_threshold:
            weighted_buy_threshold -= adjustment 
        elif sentiment_score < -sentiment_threshold:
            weighted_sell_threshold += adjustment 


        quantity = 1
        if current_capital > 0 and risk_factor > 0:
            invest_amount = current_capital * risk_factor
            

            sent_signal = abs(sentiment_score) * 3.0
            

            price_signal = (y_pred - last_value) / last_value
            
            modifier = 1.0 + (abs(price_signal) * 5) + sent_signal
            
            target_amount = invest_amount * modifier
             
            if last_value > 0:
                quantity = int(target_amount / last_value)
                if quantity < 1: quantity = 1

        if y_pred > last_value * weighted_buy_threshold:
             return {
                "action" : "BUY",
                "quantity" : quantity
            }
        elif y_pred < last_value * weighted_sell_threshold:
             return {
                "action" : "SELL",
                "quantity" : quantity
            }
        

        if sentiment_score < -sentiment_threshold:

             return {
                "action" : "SELL",
                "quantity" : quantity
             }

        return {
            "action" : "HOLD",
            "quantity" : 0
        }
