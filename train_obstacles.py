import numpy as np
import os
import torch
from environment import GridEnvironment
from agent_DQN import DQNAgent


def get_combined_state(env, pos=None):
    if pos is None:
        pos = env.agent_pos

    local_grid = env.get_local_grid(pos, view_size=5)

    dy = (env.goal[0] - pos[0]) / env.height
    dx = (env.goal[1] - pos[1]) / env.width

    goal_vec = np.array([dy, dx], dtype=np.float32)

    # Add last action to state (one-hot encoding)
    last_action_vec = np.zeros(4, dtype=np.float32)
    if env.last_action is not None:
        last_action_vec[env.last_action] = 1.0

    return np.concatenate((local_grid, goal_vec, last_action_vec))


import argparse


def train_random_obstacles(resume=False, n_episodes=4000):
    print("=" * 70)
    print("DQN 随机障碍物训练 (Full Grid 5x5 View)")
    print("=" * 70)

    width = 10
    height = 10
    env = GridEnvironment(width=width, height=height)

    state_dim = 31

    agent = DQNAgent(
        state_dim=state_dim,
        n_actions=4,
        hidden_dims=[128, 64],
        learning_rate=0.0001,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.1,
        epsilon_decay=0.9995,
        buffer_size=50000,
        target_update_freq=50,
        batch_size=64,
        grid_size=(width, height),
        use_one_hot=False,
    )

    save_path = "checkpoints/dqn_random_obstacles.pth"
    start_episode = 0

    if resume and os.path.exists(save_path):
        print(f"Loading checkpoint from {save_path}...")
        agent.load(save_path)
        start_episode = agent.training_stats["episodes"]
        print(f"Resuming from episode {start_episode}")
    elif resume:
        print(f"Checkpoint {save_path} not found. Starting from scratch.")

    print(f"\n智能体配置: {agent}")

    if not os.path.exists("checkpoints"):
        os.makedirs("checkpoints")

    print("\n" + "=" * 70)
    print(f"开始训练 (Episodes {start_episode} -> {start_episode + n_episodes})...")
    print("=" * 70)

    max_steps = 200

    for episode_idx in range(n_episodes):
        episode = start_episode + episode_idx

        env.generate_random_obstacles(density=0.2)
        state_pos = env.reset()
        state = get_combined_state(env, state_pos)

        episode_reward = 0

        for step in range(max_steps):
            action = agent.choose_action(state, training=True)

            next_pos, reward, done, info = env.step(action)

            next_state = get_combined_state(env, next_pos)

            agent.store_transition(state, action, reward, next_state, done)

            if step % 4 == 0:
                loss = agent.learn()

            episode_reward += reward
            state = next_state

            if done:
                break

        agent.update_stats(episode_reward, step + 1)
        agent.decay_epsilon()

        if (episode + 1) % agent.target_update_freq == 0:
            agent.update_target_network()

        if (episode + 1) % 100 == 0:
            stats = agent.get_stats_summary(last_n=100)
            print(
                f"Episode {episode + 1}: "
                f"Avg Reward={stats.get('avg_reward_last_100', 0):.1f}, "
                f"Avg Steps={stats.get('avg_steps_last_100', 0):.1f}, "
                f"Epsilon={agent.epsilon:.4f}, "
                f"Loss={stats.get('avg_loss_last_100', 0):.4f}"
            )

        if (episode + 1) % 500 == 0:
            agent.save(save_path)

    print("\n训练完成！")
    agent.save(save_path)

    print("\n" + "=" * 70)
    print("验证演示 (新随机地图)")
    print("=" * 70)

    test_agent = DQNAgent(
        state_dim=state_dim, n_actions=4, hidden_dims=[128, 64], use_one_hot=False
    )
    test_agent.load(save_path)

    for i in range(3):
        print(f"\n测试地图 {i+1}:")
        env.generate_random_obstacles(density=0.2)
        state_pos = env.reset()
        env.render()

        state = get_combined_state(env, state_pos)
        path = [state_pos]

        for step in range(30):
            valid_actions = env.get_valid_actions()
            action = test_agent.choose_action(
                state, valid_actions=valid_actions, training=False
            )
            next_pos, reward, done, info = env.step(action)
            next_state = get_combined_state(env, next_pos)

            print(f"[{env.ACTION_NAMES[action]}] -> {next_pos}", end=" ")
            path.append(next_pos)

            if done:
                print("\n到达终点！")
                break
            state = next_state

        print("\n最终路径:")
        env.render(path=path)
        print("")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument(
        "--episodes", type=int, default=4000, help="Number of episodes to train"
    )
    args = parser.parse_args()

    train_random_obstacles(resume=args.resume, n_episodes=args.episodes)
