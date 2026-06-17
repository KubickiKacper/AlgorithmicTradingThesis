import numpy as np


class SVMStrategy:
    def __init__(
        self,
        model,
        data,
        lookback: int,
        threshold: float = 0.55,
        long_threshold: float | None = None,
        short_threshold: float | None = None,
        exit_long_threshold: float | None = None,
        exit_short_threshold: float | None = None,
        max_holding_bars: int = 20,
        cooldown_bars: int = 3,
        allow_short: bool = False,
    ):
        self.model = model
        self.data = data.reset_index(drop=True)
        self.lookback = lookback
        self.allow_short = allow_short
        self.long_threshold = threshold if long_threshold is None else long_threshold
        self.short_threshold = (1 - threshold) if short_threshold is None else short_threshold
        self.exit_long_threshold = (
            (self.long_threshold + 0.5) / 2
            if exit_long_threshold is None
            else exit_long_threshold
        )
        self.exit_short_threshold = (
            (self.short_threshold + 0.5) / 2
            if exit_short_threshold is None
            else exit_short_threshold
        )
        self.max_holding_bars = max_holding_bars
        self.cooldown_bars = cooldown_bars
        if self.short_threshold > self.long_threshold:
            raise ValueError("short_threshold cannot be greater than long_threshold")
        self.current_position = 0
        self.holding_bars = 0
        self.cooldown_remaining = 0

    def predict(self, state):
        t = state["t"]

        if t < self.lookback:
            return self.current_position

        window = self.data.iloc[t - self.lookback:t]["log_return"].values.astype(np.float32)

        proba = self.model.predict_proba(window.reshape(1, -1))[0][1]

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        if self.current_position == 0:
            if self.cooldown_remaining == 0 and proba >= self.long_threshold:
                self.current_position = 1
                self.holding_bars = 0
            elif self.cooldown_remaining == 0 and self.allow_short and proba <= self.short_threshold:
                self.current_position = -1
                self.holding_bars = 0
        elif self.current_position == 1:
            self.holding_bars += 1
            if proba <= self.exit_long_threshold or self.holding_bars >= self.max_holding_bars:
                self.current_position = 0
                self.holding_bars = 0
                self.cooldown_remaining = self.cooldown_bars
        else:  # self.current_position == -1
            self.holding_bars += 1
            if proba >= self.exit_short_threshold or self.holding_bars >= self.max_holding_bars:
                self.current_position = 0
                self.holding_bars = 0
                self.cooldown_remaining = self.cooldown_bars

        return self.current_position
