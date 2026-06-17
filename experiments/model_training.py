from models.lstm import LSTMModel
from training.train_lstm import train_lstm, LSTMDataset
from training.train_svm import train_svm_model
from training.train_ppo import train_ppo
from agents.ppo_agent import PPOAgent
from training.train_a2c import train_a2c
from agents.a2c_agent import A2CAgent

from envs.trading_env import TradingEnv
from agents.dqn_agent import DQNAgent
from training.train_dqn import train_dqn

import random
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return zip(*batch)

    def __len__(self):
        return len(self.buffer)


def train_lstm_model(train_df, lookback=20, epochs=20, batch_size=64):
    dataset = LSTMDataset(
        train_df["log_return"].values,
        lookback=lookback
    )

    model = LSTMModel()
    train_lstm(model, dataset, epochs=epochs, batch_size=batch_size)

    return model


def train_dqn_model(train_df, lookback=10, allow_short=False,
                    episodes=200, batch_size=64, warmup=500, epsilon_decay=0.997, seed=None):
    env = TradingEnv(train_df, lookback=lookback, allow_short=allow_short, seed=seed)
    agent = DQNAgent(state_size=lookback, action_size=env.action_size)
    buffer = ReplayBuffer()

    train_dqn(
        env,
        agent,
        buffer,
        episodes=episodes,
        batch_size=batch_size,
        warmup=warmup,
        epsilon_decay=epsilon_decay
    )

    return agent


def train_svm_trader(train_df, lookback=20, C=1.0, kernel="rbf", threshold=0.55):
    model, threshold = train_svm_model(
        train_df,
        lookback=lookback,
        C=C,
        kernel=kernel,
        threshold=threshold
    )
    return model, threshold


def train_ppo_trader(train_df, lookback=10, allow_short=False,
                     rollouts=100, steps_per_rollout=256, update_epochs=4, batch_size=64, seed=None):
    env = TradingEnv(train_df, lookback=lookback, allow_short=allow_short, seed=seed)
    agent = PPOAgent(state_size=lookback, action_size=env.action_size)
    train_ppo(
        env,
        agent,
        rollouts=rollouts,
        steps_per_rollout=steps_per_rollout,
        update_epochs=update_epochs,
        batch_size=batch_size,
    )
    return agent


def train_a2c_trader(train_df, lookback=10, allow_short=False,
                     rollouts=200, rollout_len=128, seed=None):
    env = TradingEnv(train_df, lookback=lookback, allow_short=allow_short, seed=seed)
    agent = A2CAgent(state_size=lookback, action_size=env.action_size)
    train_a2c(
        env,
        agent,
        rollouts=rollouts,
        rollout_len=rollout_len,
    )
    return agent
