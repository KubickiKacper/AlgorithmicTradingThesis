class A2CStrategy:
    def __init__(self, agent, data, lookback: int, allow_short: bool = False):
        self.agent = agent
        self.data = data.reset_index(drop=True)
        self.lookback = lookback
        self.allow_short = allow_short
        self.action_map = {0: 0, 1: 1} if not allow_short else {0: 0, 1: 1, 2: -1}

    def predict(self, state):
        t = state["t"]
        if t < self.lookback:
            return 0

        window = self.data.iloc[t - self.lookback:t]["log_return"].values.astype("float32")
        std = window.std() + 1e-8
        window = (window - window.mean()) / std

        action, _, _ = self.agent.select_action(window)
        return self.action_map[action]
