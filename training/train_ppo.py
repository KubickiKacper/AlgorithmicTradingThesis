import numpy as np
from agents.ppo_agent import PPOAgent, compute_gae


def collect_trajectory(env, agent, steps_per_rollout):
    states, actions, rewards, dones, log_probs, values = [], [], [], [], [], []
    state = env.reset()
    for _ in range(steps_per_rollout):
        action, log_p, value = agent.select_action(state)
        next_state, reward, done = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        dones.append(float(done))
        log_probs.append(log_p)
        values.append(value)

        state = env.reset() if done else next_state

    adv, ret = compute_gae(rewards, values, dones, agent.gamma, agent.lam)

    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
        "log_probs": log_probs,
        "values": values,
        "advantages": adv,
        "returns": ret,
    }


def train_ppo(
    env,
    agent: PPOAgent,
    rollouts: int = 100,
    steps_per_rollout: int = 256,
    update_epochs: int = 4,
    batch_size: int = 64,
):
    for _ in range(rollouts):
        traj = collect_trajectory(env, agent, steps_per_rollout)
        adv = np.array(traj["advantages"])
        traj["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)
        agent.update(traj, epochs=update_epochs, batch_size=batch_size)

    return agent
