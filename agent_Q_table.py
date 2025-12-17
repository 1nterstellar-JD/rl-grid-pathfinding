"""
Q-Learning 智能体类
用于学习网格世界中的最优路径
"""

import numpy as np
import pickle
from typing import Tuple, List, Optional, Dict
from collections import defaultdict


class QLearningAgent:
    """
    Q-Learning 智能体

    核心算法:
    Q(s,a) ← Q(s,a) + α * [r + γ * max Q(s',a') - Q(s,a)]

    其中:
    - α (alpha): 学习率
    - γ (gamma): 折扣因子
    - ε (epsilon): 探索率
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
    ):
        """
        初始化智能体

        Args:
            n_states: 状态空间大小
            n_actions: 动作空间大小
            learning_rate: 学习率 α，控制新信息的接受程度
            discount_factor: 折扣因子 γ，控制对未来奖励的重视程度
            epsilon: 初始探索率 ε
            epsilon_min: 最小探索率
            epsilon_decay: 探索率衰减系数
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # 初始化 Q 表，使用字典支持坐标作为状态
        # Q[state][action] = value
        self.q_table = defaultdict(lambda: np.zeros(n_actions))

        # 训练统计
        self.training_stats = {
            "episodes": 0,
            "total_steps": 0,
            "episode_rewards": [],
            "episode_steps": [],
        }

    def choose_action(
        self,
        state: Tuple[int, int],
        valid_actions: List[int] = None,
        training: bool = True,
    ) -> int:
        """
        根据 ε-greedy 策略选择动作

        Args:
            state: 当前状态
            valid_actions: 有效动作列表（可选，用于避免无效动作）
            training: 是否处于训练模式

        Returns:
            选择的动作
        """
        # 如果没有指定有效动作，则所有动作都有效
        if valid_actions is None:
            valid_actions = list(range(self.n_actions))

        # ε-greedy 策略
        if training and np.random.random() < self.epsilon:
            # 探索：随机选择一个有效动作
            return np.random.choice(valid_actions)
        else:
            # 利用：选择 Q 值最大的有效动作
            q_values = self.q_table[state]

            # 只在有效动作中选择
            valid_q_values = {a: q_values[a] for a in valid_actions}
            max_q = max(valid_q_values.values())

            # 如果有多个动作具有相同的最大Q值，随机选择一个
            best_actions = [a for a, q in valid_q_values.items() if q == max_q]
            return np.random.choice(best_actions)

    def learn(
        self,
        state: Tuple[int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int],
        done: bool,
    ) -> float:
        """
        Q-Learning 更新

        Q(s,a) ← Q(s,a) + α * [r + γ * max Q(s',a') - Q(s,a)]

        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束

        Returns:
            TD误差 (用于监控学习过程)
        """
        # 当前 Q 值
        current_q = self.q_table[state][action]

        # 计算目标 Q 值
        if done:
            # 终止状态没有未来奖励
            target_q = reward
        else:
            # Bellman 方程: r + γ * max Q(s', a')
            max_next_q = np.max(self.q_table[next_state])
            target_q = reward + self.gamma * max_next_q

        # TD 误差
        td_error = target_q - current_q

        # 更新 Q 值
        self.q_table[state][action] = current_q + self.lr * td_error

        return td_error

    def decay_epsilon(self):
        """衰减探索率"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_policy(self) -> Dict[Tuple[int, int], int]:
        """
        获取当前学到的策略

        Returns:
            字典 {状态: 最优动作}
        """
        policy = {}
        for state in self.q_table:
            policy[state] = np.argmax(self.q_table[state])
        return policy

    def get_q_values(self, state: Tuple[int, int]) -> np.ndarray:
        """获取某状态的所有 Q 值"""
        return self.q_table[state].copy()

    def get_best_action(self, state: Tuple[int, int]) -> int:
        """获取某状态的最优动作"""
        return np.argmax(self.q_table[state])

    def get_state_value(self, state: Tuple[int, int]) -> float:
        """获取状态价值 V(s) = max Q(s, a)"""
        return np.max(self.q_table[state])

    def update_stats(self, episode_reward: float, episode_steps: int):
        """更新训练统计信息"""
        self.training_stats["episodes"] += 1
        self.training_stats["total_steps"] += episode_steps
        self.training_stats["episode_rewards"].append(episode_reward)
        self.training_stats["episode_steps"].append(episode_steps)

    def get_stats_summary(self, last_n: int = 100) -> Dict:
        """
        获取训练统计摘要

        Args:
            last_n: 计算最近n个episode的平均值

        Returns:
            统计摘要字典
        """
        rewards = self.training_stats["episode_rewards"]
        steps = self.training_stats["episode_steps"]

        summary = {
            "total_episodes": self.training_stats["episodes"],
            "total_steps": self.training_stats["total_steps"],
            "current_epsilon": self.epsilon,
        }

        if rewards:
            summary["avg_reward_all"] = np.mean(rewards)
            summary["avg_steps_all"] = np.mean(steps)

            if len(rewards) >= last_n:
                summary[f"avg_reward_last_{last_n}"] = np.mean(rewards[-last_n:])
                summary[f"avg_steps_last_{last_n}"] = np.mean(steps[-last_n:])

        return summary

    def save(self, filepath: str):
        """
        保存模型到文件

        Args:
            filepath: 文件路径
        """
        data = {
            "q_table": dict(self.q_table),
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "training_stats": self.training_stats,
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        print(f"模型已保存到: {filepath}")

    def load(self, filepath: str):
        """
        从文件加载模型

        Args:
            filepath: 文件路径
        """
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        # 恢复 Q 表
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions))
        for state, values in data["q_table"].items():
            self.q_table[state] = values

        # 恢复参数
        self.n_states = data["n_states"]
        self.n_actions = data["n_actions"]
        self.lr = data["lr"]
        self.gamma = data["gamma"]
        self.epsilon = data["epsilon"]
        self.epsilon_min = data["epsilon_min"]
        self.epsilon_decay = data["epsilon_decay"]
        self.training_stats = data["training_stats"]

        print(f"模型已从 {filepath} 加载")

    def reset(self):
        """重置智能体（清空Q表和统计信息）"""
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions))
        self.epsilon = 1.0
        self.training_stats = {
            "episodes": 0,
            "total_steps": 0,
            "episode_rewards": [],
            "episode_steps": [],
        }

    def print_q_table(self, env=None):
        """
        打印 Q 表（用于调试）

        Args:
            env: 环境对象（用于获取动作名称）
        """
        action_names = env.ACTION_NAMES if env else ["上", "下", "左", "右"]

        print("\nQ 表:")
        print("-" * 60)
        print(f"{'状态':<12} | " + " | ".join(f"{name:>8}" for name in action_names))
        print("-" * 60)

        for state in sorted(self.q_table.keys()):
            q_values = self.q_table[state]
            values_str = " | ".join(f"{v:>8.2f}" for v in q_values)
            print(f"{str(state):<12} | {values_str}")

    def __str__(self) -> str:
        return (
            f"QLearningAgent(lr={self.lr}, gamma={self.gamma}, "
            f"epsilon={self.epsilon:.4f}, states_learned={len(self.q_table)})"
        )

    def __repr__(self) -> str:
        return self.__str__()


# ============ 测试代码 ============
if __name__ == "__main__":
    from environment import GridEnvironment

    print("=" * 60)
    print("测试1: 创建智能体并与环境交互")
    print("=" * 60)

    # 创建环境和智能体
    env = GridEnvironment(width=4, height=4)
    agent = QLearningAgent(
        n_states=env.n_states,
        n_actions=env.n_actions,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
    )

    print(f"环境: {env}")
    print(f"智能体: {agent}")

    print("\n" + "=" * 60)
    print("测试2: 运行一个 episode")
    print("=" * 60)

    state = env.reset()
    total_reward = 0
    steps = 0
    max_steps = 50

    print(f"初始状态: {state}")
    env.render()

    while steps < max_steps:
        # 选择动作
        valid_actions = env.get_valid_actions()
        action = agent.choose_action(state, valid_actions, training=True)

        # 执行动作
        next_state, reward, done, info = env.step(action)

        # 学习
        td_error = agent.learn(state, action, reward, next_state, done)

        total_reward += reward
        steps += 1

        print(
            f"步骤 {steps}: {state} --[{env.ACTION_NAMES[action]}]--> {next_state}, "
            f"奖励={reward:.1f}, TD误差={td_error:.2f}"
        )

        if done:
            print(f"\n到达终点！总奖励: {total_reward:.1f}, 步数: {steps}")
            break

        state = next_state

    print("\n最终状态:")
    env.render()

    print("\n" + "=" * 60)
    print("测试3: 简单训练循环")
    print("=" * 60)

    # 重置智能体
    agent.reset()

    # 训练参数
    n_episodes = 500
    max_steps_per_episode = 100

    print(f"开始训练 {n_episodes} 个 episodes...")

    for episode in range(n_episodes):
        state = env.reset()
        episode_reward = 0

        for step in range(max_steps_per_episode):
            # 选择动作
            valid_actions = env.get_valid_actions()
            action = agent.choose_action(state, valid_actions, training=True)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            # 学习
            agent.learn(state, action, reward, next_state, done)

            episode_reward += reward
            state = next_state

            if done:
                break

        # 更新统计和衰减探索率
        agent.update_stats(episode_reward, step + 1)
        agent.decay_epsilon()

        # 每100个episode打印进度
        if (episode + 1) % 100 == 0:
            stats = agent.get_stats_summary(last_n=100)
            print(
                f"Episode {episode + 1}: "
                f"平均奖励={stats.get('avg_reward_last_100', 0):.1f}, "
                f"平均步数={stats.get('avg_steps_last_100', 0):.1f}, "
                f"ε={agent.epsilon:.4f}"
            )

    print("\n训练完成！")

    print("\n" + "=" * 60)
    print("测试4: 使用学到的策略")
    print("=" * 60)

    state = env.reset()
    print("使用学到的策略从起点到终点:")
    env.render()

    path = [state]
    for step in range(20):
        action = agent.choose_action(state, training=False)  # 不探索，只利用
        next_state, reward, done, info = env.step(action)
        path.append(next_state)

        print(f"{state} --[{env.ACTION_NAMES[action]}]--> {next_state}")

        if done:
            print(f"\n成功到达终点！步数: {step + 1}")
            break
        state = next_state

    print("\n最终路径:")
    env.render()

    print("\n" + "=" * 60)
    print("测试5: 查看 Q 表")
    print("=" * 60)
    agent.print_q_table(env)

    print("\n" + "=" * 60)
    print("测试6: 保存和加载模型")
    print("=" * 60)

    agent.save("checkpoints/test_model.pkl")

    # 创建新智能体并加载
    new_agent = QLearningAgent(n_states=env.n_states, n_actions=env.n_actions)
    new_agent.load("checkpoints/test_model.pkl")
    print(f"加载后的智能体: {new_agent}")
