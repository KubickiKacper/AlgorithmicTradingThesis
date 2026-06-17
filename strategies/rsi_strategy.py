import numpy as np
import pandas as pd
from strategies.utils import compute_rsi

class RSIStrategy:
    def __init__(
        self,
        data: pd.DataFrame,
        period: int = 14,
        lower_threshold: float = 30,
        upper_threshold: float = 70,
        exit_long_threshold: float = 55,
        exit_short_threshold: float = 45,
        allow_short: bool = False
    ):
        self.data = data.reset_index(drop=True).copy()
        self.period = period
        self.lower = lower_threshold
        self.upper = upper_threshold
        self.exit_long = exit_long_threshold
        self.exit_short = exit_short_threshold
        self.allow_short = allow_short
        self.current_position = 0

        self.data["rsi"] = compute_rsi(self.data["close"], period)

    def predict(self, state):
        t = state["t"]
        if t < self.period:
            return 0

        rsi = self.data.iloc[t]["rsi"]
        prev_rsi = self.data.iloc[t - 1]["rsi"]

        if np.isnan(rsi) or np.isnan(prev_rsi):
            return self.current_position
        if self.current_position == 0:
            rising = rsi > prev_rsi
            if (rsi < self.lower) and rising:
                self.current_position = 1
            elif self.allow_short and (rsi > self.upper) and (rsi < prev_rsi):
                self.current_position = -1
        if self.current_position == 1 and rsi > self.exit_long:
            self.current_position = 0
        elif self.current_position == -1 and rsi < self.exit_short:
            self.current_position = 0
        return self.current_position
