import torch


class LSTMStrategy:
    def __init__(
        self,
        model,
        data,
        lookback,
        threshold=0.0,
        exit_threshold=None,
        max_holding_bars=20,
        cooldown_bars=2,
        allow_short=False,
    ):
        self.model = model
        self.data = data.reset_index(drop=True)
        self.lookback = lookback
        self.threshold = threshold
        self.exit_threshold = (threshold * 0.5) if exit_threshold is None else exit_threshold
        self.max_holding_bars = max_holding_bars
        self.cooldown_bars = cooldown_bars
        self.allow_short = allow_short
        self.current_position = 0
        self.holding_bars = 0
        self.cooldown_remaining = 0
        self.model.eval()

    def predict(self, state):
        t = state["t"]

        if t < self.lookback:
            return self.current_position

        window = self.data.iloc[t - self.lookback:t]["log_return"].values
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)

        with torch.no_grad():
            pred = self.model(x).item()

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        if self.current_position == 0:
            if self.cooldown_remaining == 0:
                if pred > self.threshold:
                    self.current_position = 1
                    self.holding_bars = 0
                elif self.allow_short and pred < -self.threshold:
                    self.current_position = -1
                    self.holding_bars = 0
        elif self.current_position == 1:
            self.holding_bars += 1
            if pred < self.exit_threshold or self.holding_bars >= self.max_holding_bars:
                self.current_position = 0
                self.holding_bars = 0
                self.cooldown_remaining = self.cooldown_bars
        else:  # self.current_position == -1
            self.holding_bars += 1
            if pred > -self.exit_threshold or self.holding_bars >= self.max_holding_bars:
                self.current_position = 0
                self.holding_bars = 0
                self.cooldown_remaining = self.cooldown_bars

        return self.current_position
