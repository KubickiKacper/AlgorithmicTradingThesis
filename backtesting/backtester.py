import numpy as np
import pandas as pd


class Backtester:
    def __init__(
            self,
            data: pd.DataFrame,
            strategy,
            initial_capital: float = 10_000,
            transaction_cost: float = 0.0
    ):
        self.data = data.reset_index(drop=True)
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost

        self.position = 0  # -1 short, 0 hold, 1 long
        self.equity_curve = []
        self.returns = []
        self.positions = []

    def _get_state(self, t: int):
        return {
            "price": float(self.data.iloc[t]["close"]),
            "t": t
        }

    def run(self):
        prices = self.data["close"].values

        prev_equity = self.initial_capital
        self.equity_curve = [prev_equity]
        self.returns = []
        self.positions = [self.position]
        for t in range(1, len(prices)):
            state = self._get_state(t - 1)
            action = self.strategy.predict(state)
            trade_cost = abs(action - self.position) * self.transaction_cost
            self.position = action
            price_return = (prices[t] - prices[t - 1]) / prices[t - 1]
            portfolio_return = self.position * price_return

            equity = prev_equity * (1 + portfolio_return) - trade_cost
            period_return = (equity - prev_equity) / prev_equity

            self.equity_curve.append(equity)
            self.returns.append(period_return)
            self.positions.append(self.position)

            prev_equity = equity

        self.equity_curve = np.array(self.equity_curve)
        self.returns = np.array(self.returns)
        self.positions = np.array(self.positions)

        return self.results()

    def results(self):
        return {
            "equity_curve": self.equity_curve,
            "returns": self.returns,
            "positions": self.positions,
        }
