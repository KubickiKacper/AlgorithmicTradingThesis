import numpy as np
from agents.a2c_agent import A2CAgent


def collect_rollout(env, agent, rollout_len):
    states, actions, rewards, values, dones = [], [], [], [], []
    state = env.reset()
    for _ in range(rollout_len):
        action, _, value = agent.select_action(state)
        next_state, reward, done = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        values.append(value)
        dones.append(float(done))

        state = env.reset() if done else next_state
    _, _, last_value = agent.select_action(state)
    values.append(last_value)

    returns = []
    gae = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + agent.gamma * values[t + 1] * (1 - dones[t]) - values[t]
        gae = delta + agent.gamma * 0.95 * (1 - dones[t]) * gae
        returns.insert(0, gae + values[t])

    advantages = [r - v for r, v in zip(returns, values[:-1])]

    return {
        "states": states,
        "actions": actions,
        "returns": returns,
        "advantages": advantages,
    }


def train_a2c(
    env,
    agent: A2CAgent,
    rollouts: int = 200,
    rollout_len: int = 128,
):
    for _ in range(rollouts):
        batch = collect_rollout(env, agent, rollout_len)
        adv = np.array(batch["advantages"])
        batch["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)
        agent.update(batch)

    return agent
