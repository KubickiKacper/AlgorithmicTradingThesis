import numpy as np
import random

class TradingEnv:
    def __init__(self, data, lookback=10, allow_short=False, random_start=True, seed=None):
        self.data = data.reset_index(drop=True)
        self.lookback = lookback
        self.allow_short = allow_short
        self.random_start = random_start
        self.rng = random.Random(seed) if seed is not None else random
        self.action_map = {0: 0, 1: 1} if not allow_short else {0: 0, 1: 1, 2: -1}
        self.action_size = len(self.action_map)

        self.current_step = lookback
        self.position = 0

    def reset(self):
        if self.random_start:
            self.current_step = self.rng.randint(self.lookback, len(self.data) - 2)
        else:
            self.current_step = self.lookback

        self.position = 0
        return self._get_state()

    def _get_state(self):
        window = self.data.iloc[
            self.current_step - self.lookback:self.current_step
        ]["log_return"].values.astype(np.float32)
        std = window.std() + 1e-8
        return (window - window.mean()) / std

    def step(self, action):
        self.position = self.action_map[action]

        reward = self.position * self.data.iloc[self.current_step]["log_return"]

        self.current_step += 1
        done = self.current_step >= len(self.data) - 1

        next_state = None if done else self._get_state()

        return next_state, reward, done
