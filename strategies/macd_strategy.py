import pandas as pd
import numpy as np
from strategies.utils import compute_macd


class MACDStrategy:
    def __init__(self, data: pd.DataFrame, allow_short: bool = False, band: float = 0.0, trend_filter: int = 0):
        self.data = data.reset_index(drop=True).copy()
        self.allow_short = allow_short
        self.band = band

        macd, signal, _ = compute_macd(self.data["close"])
        self.data["macd"] = macd
        self.data["macd_signal"] = signal
        self.trend_filter = trend_filter
        if trend_filter > 0:
            self.data["ema_trend"] = self.data["close"].ewm(span=trend_filter, adjust=False).mean()

    def predict(self, state):
        t = state["t"]
        macd = self.data.iloc[t]["macd"]
        signal = self.data.iloc[t]["macd_signal"]

        if np.isnan(macd) or np.isnan(signal):
            return 0

        diff = macd - signal
        if self.trend_filter > 0:
            price = self.data.iloc[t]["close"]
            ema = self.data.iloc[t]["ema_trend"]
            if np.isnan(ema):
                return 0
            if diff > self.band and price > ema:
                return 1
            if self.allow_short and diff < -self.band and price < ema:
                return -1
            return 0

        if diff > self.band:
            return 1
        if self.allow_short and diff < -self.band:
            return -1
        return 0
