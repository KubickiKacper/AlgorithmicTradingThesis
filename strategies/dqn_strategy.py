class DQNStrategy:
    def __init__(self, agent, data, lookback, allow_short=False):
        self.agent = agent
        self.data = data.reset_index(drop=True)
        self.lookback = lookback
        self.allow_short = allow_short
        self.action_map = {0: 0, 1: 1} if not allow_short else {0: 0, 1: 1, 2: -1}

    def predict(self, state):
        t = state["t"]

        if t < self.lookback:
            return 0

        window = self.data.iloc[
            t - self.lookback:t
        ]["log_return"].values.astype("float32")
        std = window.std() + 1e-8
        window = (window - window.mean()) / std

        action = self.agent.select_action(
            window,
            epsilon=0.0
        )

        return self.action_map[action]
