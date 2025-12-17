"""
PPO 随机障碍物训练脚本
"""

import numpy as np
import os
import torch
from environment import GridEnvironment
from agent_PPO import PPOAgent, Memory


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

    # 包含整个地图信息
    grid_flat = np.zeros(env.width * env.height, dtype=np.float32)

    for x in range(env.height):
        for y in range(env.width):
            if (x, y) in env.obstacles:
                index = x * env.width + y
                grid_flat[index] = 1.0

    return np.array([norm_x, norm_y] + grid_flat.tolist(), dtype=np.float32)


def train_ppo():
    print("=" * 70)
    print("PPO 随机障碍物训练")
    print("=" * 70)

    width = 10
    height = 10

    # Hyperparameters
    state_dim = 2 + width * height
    action_dim = 4
    lr_actor = 0.0003
    lr_critic = 0.001
    gamma = 0.99
    K_epochs = 4
    eps_clip = 0.2
    max_episodes = 5000
    max_steps = 200
    update_timestep = 2000  # update policy every n timesteps

    env = GridEnvironment(width=width, height=height)
    agent = PPOAgent(
        state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip
    )
    memory = Memory()

    print("PPO Agent 初始化完成")

    if not os.path.exists("checkpoints"):
        os.makedirs("checkpoints")

    timestep = 0
    running_reward = 0
    avg_length = 0

    # Logging
    log_interval = 20  # print avg reward in the interval

    for i_episode in range(1, max_episodes + 1):
        env.generate_random_obstacles(density=0.2)
        state_pos = env.reset()
        state = get_combined_state(env, state_pos)

        episode_reward = 0

        for t in range(max_steps):
            timestep += 1

            # Running policy_old:
            action, action_logprob, state_val = agent.select_action(state)

            # Storing to memory:
            memory.states.append(state)
            memory.actions.append(action)
            memory.logprobs.append(action_logprob)
            memory.state_values.append(state_val)

            # Step
            next_pos, reward, done, info = env.step(action)

            # Save reward and is_terminals
            memory.rewards.append(reward)
            memory.is_terminals.append(done)

            state = get_combined_state(env, next_pos)
            episode_reward += reward

            # Update if its time
            if timestep % update_timestep == 0:
                agent.update(memory)
                memory.clear_memory()
                timestep = 0

            if done:
                break

        running_reward += episode_reward
        avg_length += t

        # Logging
        if i_episode % log_interval == 0:
            avg_reward = running_reward / log_interval
            avg_len = avg_length / log_interval

            print(
                f"Episode {i_episode} \t Avg Reward: {avg_reward:.2f} \t Avg Length: {avg_len:.2f}"
            )

            running_reward = 0
            avg_length = 0

    print("\n训练完成！")
    save_path = "checkpoints/ppo_random_obstacles.pth"
    agent.save(save_path)

    # Verification
    print("\n" + "=" * 70)
    print("验证演示")
    print("=" * 70)

    # Load agent
    test_agent = PPOAgent(state_dim, action_dim)
    test_agent.load(save_path)

    for i in range(3):
        print(f"\n测试地图 {i+1}:")
        env.generate_random_obstacles(density=0.2)
        state_pos = env.reset()
        # env.render() # 暂时不渲染初始地图，最后一起渲染路径

        state = get_combined_state(env, state_pos)
        path = [state_pos]

        for step in range(30):
            action, _, _ = test_agent.select_action(state)
            next_pos, reward, done, info = env.step(action)
            state = get_combined_state(env, next_pos)

            # print(f"[{env.ACTION_NAMES[action]}] -> {next_pos}", end=" ")
            path.append(next_pos)

            if done:
                print(f"到达终点！(步数: {step+1})")
                break

        # 可视化路径
        grid_display = np.array([["·"] * width for _ in range(height)])

        # 标记障碍物
        for obs in env.obstacles:
            grid_display[obs[0]][obs[1]] = "█"

        # 标记起点终点
        grid_display[env.start[0]][env.start[1]] = "S"
        grid_display[env.goal[0]][env.goal[1]] = "G"

        # 标记路径
        for p in path[1:-1]:
            if p not in env.obstacles:
                grid_display[p[0]][p[1]] = "*"

        # 如果最后一步是在终点，确保显示G
        if path[-1] == env.goal:
            grid_display[env.goal[0]][env.goal[1]] = "G"

        # 打印
        print("┌" + "─" * (width * 2 + 1) + "┐")
        for row in grid_display:
            print("│ " + " ".join(row) + " │")
        print("└" + "─" * (width * 2 + 1) + "┘")


if __name__ == "__main__":
    train_ppo()
