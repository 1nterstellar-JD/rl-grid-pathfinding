"""
网格世界环境类
用于强化学习路径寻找任务
"""

import numpy as np
import random
from typing import Tuple, List, Optional


class GridEnvironment:
    """
    网格世界环境

    状态: 智能体当前位置 (x, y)
    动作: 0=上, 1=下, 2=左, 3=右
    """

    # 动作定义
    ACTION_UP = 0
    ACTION_DOWN = 1
    ACTION_LEFT = 2
    ACTION_RIGHT = 3

    # 动作名称（用于显示）
    ACTION_NAMES = ["上", "下", "左", "右"]

    # 动作对应的坐标变化 (dx, dy)
    ACTION_EFFECTS = {
        0: (-1, 0),  # 上: x减少
        1: (1, 0),  # 下: x增加
        2: (0, -1),  # 左: y减少
        3: (0, 1),  # 右: y增加
    }

    # 格子类型
    CELL_EMPTY = 0  # 空地
    CELL_OBSTACLE = 1  # 障碍物
    CELL_START = 2  # 起点
    CELL_GOAL = 3  # 终点

    def __init__(
        self,
        width: int = 5,
        height: int = 5,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = None,
        obstacles: List[Tuple[int, int]] = None,
    ):
        """
        初始化网格环境

        Args:
            width: 网格宽度 (y方向)
            height: 网格高度 (x方向)
            start: 起点坐标 (x, y)
            goal: 终点坐标 (x, y)，默认为右下角
            obstacles: 障碍物坐标列表
        """
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal if goal is not None else (height - 1, width - 1)
        self.obstacles = set(obstacles) if obstacles else set()

        # 验证参数
        self._validate_params()

        # 动作空间和状态空间
        self.n_actions = 4
        self.n_states = width * height

        # 当前智能体位置
        self.agent_pos = None

        # 创建网格
        self.grid = self._create_grid()

        # 重置环境
        self.reset()

    def _validate_params(self):
        """验证参数合法性"""
        # 检查起点终点是否在网格内
        if not self._is_valid_pos(self.start):
            raise ValueError(f"起点 {self.start} 超出网格范围")
        if not self._is_valid_pos(self.goal):
            raise ValueError(f"终点 {self.goal} 超出网格范围")

        # 检查起点终点不能是障碍物
        if self.start in self.obstacles:
            raise ValueError("起点不能是障碍物")
        if self.goal in self.obstacles:
            raise ValueError("终点不能是障碍物")

        # 检查起点终点不能相同
        if self.start == self.goal:
            raise ValueError("起点和终点不能相同")

    def _is_valid_pos(self, pos: Tuple[int, int]) -> bool:
        """检查位置是否在网格内"""
        x, y = pos
        return 0 <= x < self.height and 0 <= y < self.width

    def _create_grid(self) -> np.ndarray:
        """创建网格"""
        grid = np.zeros((self.height, self.width), dtype=np.int32)

        # 放置障碍物
        for obs in self.obstacles:
            grid[obs[0], obs[1]] = self.CELL_OBSTACLE

        # 标记起点和终点
        grid[self.start[0], self.start[1]] = self.CELL_START
        grid[self.goal[0], self.goal[1]] = self.CELL_GOAL

        return grid

    def reset(self) -> Tuple[int, int]:
        """
        重置环境

        Returns:
            初始状态（智能体位置）
        """
        self.agent_pos = self.start
        self.steps = 0
        return self.agent_pos

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, dict]:
        """
        执行一步动作

        Args:
            action: 动作编号 (0=上, 1=下, 2=左, 3=右)

        Returns:
            next_state: 新状态（位置）
            reward: 奖励
            done: 是否结束
            info: 额外信息
        """
        if action not in self.ACTION_EFFECTS:
            raise ValueError(f"无效动作: {action}")

        self.steps += 1

        # 计算新位置
        dx, dy = self.ACTION_EFFECTS[action]
        new_x = self.agent_pos[0] + dx
        new_y = self.agent_pos[1] + dy
        new_pos = (new_x, new_y)

        # 默认信息
        info = {"action": self.ACTION_NAMES[action]}

        # 检查是否撞墙（出界）
        if not self._is_valid_pos(new_pos):
            reward = -5.0
            info["event"] = "hit_wall"
            return self.agent_pos, reward, False, info

        # 检查是否撞到障碍物
        if new_pos in self.obstacles:
            reward = -10.0
            info["event"] = "hit_obstacle"
            return self.agent_pos, reward, False, info

        # 移动到新位置
        self.agent_pos = new_pos

        # 检查是否到达终点
        if self.agent_pos == self.goal:
            reward = 100.0
            info["event"] = "reach_goal"
            info["total_steps"] = self.steps
            return self.agent_pos, reward, True, info

        # 普通移动，给予小的负奖励以鼓励最短路径
        reward = -1.0
        info["event"] = "move"

        return self.agent_pos, reward, False, info

    def get_valid_actions(self, pos: Tuple[int, int] = None) -> List[int]:
        """
        获取某位置的有效动作（不会撞墙或障碍物）

        Args:
            pos: 位置，默认为当前位置

        Returns:
            有效动作列表
        """
        if pos is None:
            pos = self.agent_pos

        valid_actions = []
        for action, (dx, dy) in self.ACTION_EFFECTS.items():
            new_x = pos[0] + dx
            new_y = pos[1] + dy
            new_pos = (new_x, new_y)

            if self._is_valid_pos(new_pos) and new_pos not in self.obstacles:
                valid_actions.append(action)

        return valid_actions

    def state_to_index(self, state: Tuple[int, int]) -> int:
        """将状态（坐标）转换为索引"""
        return state[0] * self.width + state[1]

    def index_to_state(self, index: int) -> Tuple[int, int]:
        """将索引转换为状态（坐标）"""
        return (index // self.width, index % self.width)

    def render(self, mode: str = "text") -> Optional[str]:
        """
        渲染当前环境状态

        Args:
            mode: 渲染模式 ('text' 或 'array')

        Returns:
            文本模式返回字符串，数组模式返回numpy数组
        """
        if mode == "array":
            # 返回带有智能体位置的网格副本
            render_grid = self.grid.copy()
            return render_grid

        # 文本模式
        symbols = {
            self.CELL_EMPTY: "·",
            self.CELL_OBSTACLE: "█",
            self.CELL_START: "S",
            self.CELL_GOAL: "G",
        }

        lines = []
        lines.append("┌" + "─" * (self.width * 2 + 1) + "┐")

        for i in range(self.height):
            row = "│ "
            for j in range(self.width):
                if (i, j) == self.agent_pos:
                    row += "A "  # 智能体
                elif (i, j) == self.goal:
                    row += "G "  # 终点
                elif (i, j) == self.start:
                    row += "S "  # 起点
                elif (i, j) in self.obstacles:
                    row += "█ "  # 障碍物
                else:
                    row += "· "  # 空地
            row += "│"
            lines.append(row)

        lines.append("└" + "─" * (self.width * 2 + 1) + "┘")

        result = "\n".join(lines)
        print(result)
        return result

    def get_manhattan_distance(self, pos: Tuple[int, int] = None) -> int:
        """计算当前位置到终点的曼哈顿距离"""
        if pos is None:
            pos = self.agent_pos
        return abs(pos[0] - self.goal[0]) + abs(pos[1] - self.goal[1])

    def get_optimal_steps(self) -> int:
        """获取最优步数（无障碍物时的曼哈顿距离）"""
        return self.get_manhattan_distance(self.start)

    def __str__(self) -> str:
        return f"GridEnvironment({self.height}x{self.width}, start={self.start}, goal={self.goal})"

    def __repr__(self) -> str:
        return self.__str__()

    def reset_obstacles(self, obstacles: List[Tuple[int, int]]):
        """重置障碍物"""
        self.obstacles = set(obstacles)
        self.grid = self._create_grid()

    def generate_random_obstacles(self, density: float = 0.2):
        """
        生成随机障碍物

        Args:
            density: 障碍物密度 (0.0 - 1.0)
        """
        n_obstacles = int(self.width * self.height * density)
        obstacles = set()

        while len(obstacles) < n_obstacles:
            x = random.randint(0, self.height - 1)
            y = random.randint(0, self.width - 1)
            pos = (x, y)

            # 避开起点和终点
            if pos == self.start or pos == self.goal:
                continue

            obstacles.add(pos)

        self.reset_obstacles(list(obstacles))

    def get_local_observation(self, pos: Tuple[int, int] = None) -> np.ndarray:
        """
        获取局部观察 (上下左右是否可通行/是障碍物)

        Returns:
            np.array shape (4,): [上, 下, 左, 右] 的状态
            0 = 可通行, 1 = 障碍物/边界
        """
        if pos is None:
            pos = self.agent_pos

        obs = np.zeros(4, dtype=np.float32)

        for action, (dx, dy) in self.ACTION_EFFECTS.items():
            new_x = pos[0] + dx
            new_y = pos[1] + dy
            new_pos = (new_x, new_y)

            # 如果越界或碰到障碍物，标记为1
            if not self._is_valid_pos(new_pos) or new_pos in self.obstacles:
                obs[action] = 1.0
            else:
                obs[action] = 0.0

        return obs


# ============ 测试代码 ============
if __name__ == "__main__":
    print("=" * 50)
    print("测试1: 创建基本环境")
    print("=" * 50)

    env = GridEnvironment(width=5, height=5)
    print(f"环境: {env}")
    print(f"状态空间大小: {env.n_states}")
    print(f"动作空间大小: {env.n_actions}")
    print(f"最优步数: {env.get_optimal_steps()}")
    print("\n初始状态:")
    env.render()

    print("\n" + "=" * 50)
    print("测试2: 执行动作序列")
    print("=" * 50)

    state = env.reset()
    print(f"初始位置: {state}")

    # 执行一系列动作
    actions = [1, 1, 3, 3, 1, 3]  # 下下右右下右
    for action in actions:
        next_state, reward, done, info = env.step(action)
        print(
            f"动作: {info['action']}, 新位置: {next_state}, 奖励: {reward}, 事件: {info['event']}"
        )
        if done:
            print(f"到达终点！总步数: {info['total_steps']}")
            break

    print("\n最终状态:")
    env.render()

    print("\n" + "=" * 50)
    print("测试3: 带障碍物的环境")
    print("=" * 50)

    obstacles = [(1, 1), (1, 2), (2, 1)]
    env_obs = GridEnvironment(width=5, height=5, obstacles=obstacles)
    print("带障碍物的环境:")
    env_obs.render()
    print(
        f"当前位置的有效动作: {[env_obs.ACTION_NAMES[a] for a in env_obs.get_valid_actions()]}"
    )

    print("\n" + "=" * 50)
    print("测试4: 边界碰撞")
    print("=" * 50)

    env.reset()
    state, reward, done, info = env.step(env.ACTION_UP)  # 尝试向上走出边界
    print(f"从起点向上: 位置={state}, 奖励={reward}, 事件={info['event']}")

    state, reward, done, info = env.step(env.ACTION_LEFT)  # 尝试向左走出边界
    print(f"从起点向左: 位置={state}, 奖励={reward}, 事件={info['event']}")
