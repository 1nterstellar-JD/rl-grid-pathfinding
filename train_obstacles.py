"""
DQN 随机障碍物训练脚本
"""

import numpy as np
import os
import torch
from environment import GridEnvironment
from agent_DQN import DQNAgent


def get_combined_state(env, pos=None):
    """
    组合状态: [x_norm, y_norm, ...flattened_grid (0/1)...]
    维度: 2 + width*height
    """
    if pos is None:
        pos = env.agent_pos

    # 归一化坐标
    norm_x = pos[0] / env.height
    norm_y = pos[1] / env.width

    # 包含整个地图信息 (0=Empty/Start/Goal, 1=Obstacle)
    # 我们不仅需要知道哪里有障碍物，还需要知道整个布局
    grid_flat = np.zeros(env.width * env.height, dtype=np.float32)

    for x in range(env.height):
        for y in range(env.width):
            if (x, y) in env.obstacles:
                index = x * env.width + y
                grid_flat[index] = 1.0

    return np.array([norm_x, norm_y] + grid_flat.tolist(), dtype=np.float32)


def train_random_obstacles():
    print("=" * 70)
    print("DQN 随机障碍物训练 (Full Grid)")
    print("=" * 70)

    width = 10
    height = 10
    env = GridEnvironment(width=width, height=height)

    # State dim = 2 (pos) + 100 (grid) = 102
    state_dim = 2 + width * height

    # 2. 创建智能体
    agent = DQNAgent(
        state_dim=state_dim,
        n_actions=4,
        hidden_dims=[256, 128],  # 增大网络以处理Grid输入
        learning_rate=0.0005,  # 稍微降低学习率
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.1,
        epsilon_decay=0.998,
        buffer_size=50000,
        batch_size=64,
        target_update_freq=50,  # 甚至可以更低频率
        grid_size=(width, height),
        use_one_hot=False,
    )

    print(f"\n智能体配置: {agent}")

    if not os.path.exists("checkpoints"):
        os.makedirs("checkpoints")

    # 3. 训练循环
    print("\n" + "=" * 70)
    print("开始训练...")
    print("=" * 70)

    n_episodes = 4000
    max_steps = 200

    for episode in range(n_episodes):
        env.generate_random_obstacles(density=0.2)

        state_pos = env.reset()
        state = get_combined_state(env, state_pos)

        episode_reward = 0

        for step in range(max_steps):
            action = agent.choose_action(state, training=True)

            next_pos, reward, done, info = env.step(action)

            next_state = get_combined_state(env, next_pos)

            agent.store_transition(state, action, reward, next_state, done)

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

    print("\n训练完成！")
    save_path = "checkpoints/dqn_random_obstacles.pth"
    agent.save(save_path)

    # 5. 验证演示
    print("\n" + "=" * 70)
    print("验证演示 (新随机地图)")
    print("=" * 70)

    test_agent = DQNAgent(
        state_dim=state_dim, n_actions=4, hidden_dims=[256, 128], use_one_hot=False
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
            action = test_agent.choose_action(state, training=False)
            next_pos, reward, done, info = env.step(action)
            next_state = get_combined_state(env, next_pos)

            print(f"[{env.ACTION_NAMES[action]}] -> {next_pos}", end=" ")
            path.append(next_pos)

            if done:
                print("\n到达终点！")
                break
            state = next_state
        print("")


if __name__ == "__main__":
    train_random_obstacles()
