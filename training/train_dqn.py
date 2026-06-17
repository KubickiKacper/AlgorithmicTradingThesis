def train_dqn(env, agent, buffer,
              episodes=200,
              batch_size=64,
              warmup=500,
              epsilon_decay=0.997):

    epsilon = 1.0
    epsilon_min = 0.05

    for ep in range(episodes):

        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, done = env.step(action)

            buffer.push(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if len(buffer) > max(batch_size, warmup):
                batch = buffer.sample(batch_size)
                agent.update(batch)

        agent.update_target()

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        print(f"Episode {ep+1}, Reward: {total_reward:.4f}")
