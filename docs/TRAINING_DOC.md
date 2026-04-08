# 五子棋 AlphaZero 风格强化学习训练系统

## 目录

1. [系统概述](#系统概述)
2. [训练流程](#训练流程)
3. [两阶段训练策略](#两阶段训练策略)
4. [神经网络架构](#神经网络架构)
5. [蒙特卡洛树搜索 (MCTS)](#蒙特卡洛树搜索-mcts)
6. [数据增强](#数据增强)
7. [训练数据收集](#训练数据收集)
8. [优先级回放缓冲区](#优先级回放缓冲区)
9. [配置参数详解](#配置参数详解)
10. [训练输出解读](#训练输出解读)

---

## 系统概述

本系统实现了一个 AlphaZero 风格的自对战强化学习框架，用于训练五子棋 AI。

### 核心组件

```
┌─────────────────────────────────────────────────────────────┐
│                      训练流程                                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌──────────────┐     ┌──────────────┐     ┌───────────┐ │
│   │  自我对弈     │ ──▶ │  数据收集     │ ──▶ │  训练更新  │ │
│   │ (Self-Play)  │     │  (Buffer)     │     │ (Trainer) │ │
│   └──────────────┘     └──────────────┘     └───────────┘ │
│         │                    ▲                    │         │
│         │                    │                    │         │
│         └────────────────────┴────────────────────┘         │
│                      神经网络 (GobangNet)                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 关键文件

| 文件 | 功能 |
|------|------|
| `gobang_rl/model/network.py` | 神经网络架构 (ResNet + Policy/Value Head) |
| `gobang_rl/model/mcts.py` | 蒙特卡洛树搜索实现 |
| `gobang_rl/training/self_play.py` | 自我对弈数据生成 |
| `gobang_rl/training/trainer.py` | 训练器 |
| `gobang_rl/training/buffer.py` | 优先级回放缓冲区 |
| `gobang_rl/utils/data_augment.py` | 数据增强 |
| `gobang_rl/utils/pattern.py` | 启发式策略（棋型检测） |
| `gobang_rl/config.py` | 配置参数 |
| `full_training.py` | 主训练脚本 |

---

## 训练流程

### 完整训练流程图

```
                           开始
                             │
                             ▼
              ┌──────────────────────────────┐
              │     Stage 0: 预训练           │
              │   (500局启发式对局, 2轮)       │
              └──────────────────────────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │     Stage 1: 轮次 1-30        │
              │   启发式自我对弈              │
              │   - 每轮 50 局                │
              │   - 学习基础棋型              │
              └──────────────────────────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │     Stage 2: 轮次 31-60      │
              │   启发式自我对弈              │
              │   - 每轮 100 局               │
              │   - 巩固基础                  │
              └──────────────────────────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │     Stage 3: 轮次 61-160     │
              │   MCTS 自我对弈 (转折点)      │
              │   - 每轮 200 局               │
              │   - 每局 200 次模拟           │
              │   - 深度策略学习              │
              └──────────────────────────────┘
                             │
                             ▼
                         完成训练
```

### 每轮训练步骤

```python
for round_num in range(1, total_rounds + 1):
    
    # 1. 自我对弈生成数据
    games = self_play_executor.execute_round(...)
    
    # 2. 收集训练数据
    states, policies, values = collect_training_data(games)
    
    # 3. 添加到回放缓冲区
    buffer.add_game(states, policies, values, game_id=round_num)
    
    # 4. 训练更新
    losses = trainer.update(batch_size=128)
    
    # 5. 保存检查点
    if round_num % 10 == 0:
        save_checkpoint()
```

---

## 两阶段训练策略

### 阶段1-2：启发式快速学习（轮次 1-60）

**目标**：让模型快速学会基础棋型和中心优先策略

**方法**：
- 使用 `HeuristicPolicy` 生成自我对弈数据
- 启发式策略基于棋型检测：
  - 活四、冲四：立即获胜/必堵
  - 活三、眠三：强进攻/防守
  - 二：布局准备
  - 敌方活四/冲四/活三：必须防守

**优点**：
- 生成对局速度快（CPU可运行）
- 教会模型基础棋型概念
- 模型能学会中心开局

**缺点**：
- 启发式策略固定，无法自我改进
- 无法学到深层策略技巧

### 阶段3：MCTS深度学习（轮次 61-160）

**目标**：让模型通过MCTS深入学习高级策略

**方法**：
- 使用神经网络引导的MCTS进行自我对弈
- 每步进行200次模拟
- 策略基于访问次数加权

**优点**：
- 能发现启发式无法想到的妙手
- 学习到位置评估和全局策略
- 策略会随模型变强而改进

**缺点**：
- 计算量大，速度慢

### 为什么不直接从MCTS开始？

1. **冷启动问题**：随机初始化的神经网络无法提供有意义的先验，MCTS搜索会退化为随机模拟
2. **效率**：启发式能快速教会模型基础，配合MCTS才能事半功倍
3. **类比**：就像人类学习棋类，先学基础套路，再通过大量对局提升

---

## 神经网络架构

### 整体结构

```
GobangNet
├── Input: (batch, 4, 15, 15)  # 4通道输入
│   ├── Channel 0: 黑子位置 (1=有, 0=无)
│   ├── Channel 1: 白子位置
│   ├── Channel 2: 当前玩家指示 (已落子位置=当前玩家)
│   └── Channel 3: 步数归一化
├── Conv Input: 3x3 conv, 128 channels + BN + ReLU
├── ResBlocks: 10 × ResBlock (128 channels)
│   └── ResBlock: Conv→BN→ReLU→Conv→BN→SE→Add→ReLU
├── Policy Head
│   └── Conv(3x3, 32ch) → BN → ReLU → Flatten → FC(225) → Softmax
└── Value Head
    └── Conv(3x3, 32ch) → BN → ReLU → Flatten → FC(256) → ReLU → FC(1) → Tanh
```

### 各组件详解

#### SE Block (Squeeze-and-Excitation)

```python
class SEBlock(nn.Module):
    def forward(self, x):
        y = GlobalAveragePool(x)        # 压缩
        y = FC1(y) → ReLU → FC2(y)      # 激励
        y = Sigmoid(y)                   # 通道权重
        return x * y.view(b, c, 1, 1)    # 重新加权
```

作用：自适应调整各通道的权重，增强重要特征。

#### Policy Head

- 输入：最后一个ResBlock的输出
- 输出：225维向量（15×15棋盘每个位置的概率）
- 用途：预测每个位置被选择的概率

#### Value Head

- 输入：最后一个ResBlock的输出
- 输出：-1到1之间的标量
- 含义：当前玩家获胜的概率（从当前局面的评估）

### 输入预处理

```python
def get_state(self) -> np.ndarray:
    state = np.zeros((4, 15, 15), dtype=np.float32)
    state[0] = (self.board == BLACK).astype(np.float32)    # 黑子
    state[1] = (self.board == WHITE).astype(np.float32)    # 白子
    state[2] = self.current_player * (self.board != EMPTY)  # 当前玩家
    state[3] = self.steps / 225                              # 步数
    return state
```

---

## 蒙特卡洛树搜索 (MCTS)

### MCTS 搜索流程

```
function MCTS_SEARCH(root, num_simulations):
    for i in range(num_simulations):
        node = root
        env = clone(root.env)
        
        # 1. 选择 (Selection)
        while not node.is_leaf():
            action = SELECT_CHILD(node, env)
            env.move(action)
            node = node.children[action]
        
        # 2. 扩展 (Expansion)
        if not env.game_over:
            EXPAND(node, env)
            action = SELECT_CHILD(node, env)  # 再选一次
            env.move(action)
            node = node.children[action]
        
        # 3. 评估 (Evaluation)
        value = EVALUATE(node, env)
        
        # 4. 回溯 (Backup)
        BACKUP(node, value)
    
    # 返回策略
    return GET_POLICY(root)
```

### UCB评分公式

$$score = Q(s,a) + U(s,a)$$

其中：
- $Q(s,a)$：平均价值（ exploitation）
- $U(s,a) = c_{puct} \cdot P(s,a) \cdot \frac{\sqrt{N_{parent}}}{1+N_{child}}$（ exploration）

### PUCT 探索常数

```python
c_puct = 1.5  # 控制探索程度
```

- 值越大：越倾向于探索新动作
- 值越小：越倾向于选择已知的好动作

### 温度参数 (Temperature)

控制策略的随机性：

```python
if temperature < 0.01:
    # 低温：确定性选择，选择访问次数最多的动作
    best_action = argmax(visit_counts)
    policy = one_hot(best_action)
else:
    # 高温：随机选择，按访问次数加权
    visit_counts = visit_counts ** (1/temperature)
    policy = visit_counts / sum(visit_counts)
```

- temperature=1.0：接近均匀分布
- temperature=0.1：较确定性
- temperature→0：选择最优

### Dirichlet 噪声

在根节点添加探索噪声：

```python
if node.is_root():
    noise = np.random.dirichlet([alpha] * num_actions)
    prior = (1 - epsilon) * prior + epsilon * noise
```

- alpha=0.3：噪声强度
- epsilon=0.25：噪声占比

---

## 数据增强

### 增强方法

对每个训练样本，应用以下变换生成多个变体：

#### 1. 平移 (Translation)

- 将棋盘内容向四个方向平移
- 保持棋型在有效范围内
- padding=2到5

#### 2. 旋转 (Rotation)

- 90°、180°、270°、360°
- 所有方向对称变换

#### 3. 翻转 (Flip)

- 水平翻转
- 垂直翻转

#### 4. 颜色翻转 (Color Flip)

- 交换黑白双方
- 适应棋盘对称性

### 增强效果

原始样本 → 8-16个增强样本：

```
原始:     变换:
(state,   → (translate(state), translate(action))
policy,  → (rotate(state), rotate(action))
value)   → (flip(state), flip(action))
          → (color_flip(state), ...)
```

### 代码实现

```python
def augment_sample(state, policy, value):
    augmented = []
    original_action = np.argmax(policy)
    
    # 生成所有变换组合
    for t_state, t_action in translations:
        for r_state, r_action in rotations:
            for f_state, f_action in flips:
                # 创建one-hot策略
                new_policy = np.zeros(225)
                new_policy[f_action] = 1.0
                
                augmented.append((f_state, new_policy, value))
                
                # 颜色翻转
                if enable_color_flip:
                    color_state = flip_color(f_state)
                    augmented.append((color_state, new_policy.copy(), value))
    
    return augmented
```

### 训练时的实时增强

```python
# trainer.py
for i in range(len(states)):
    aug_state, aug_policy, aug_value = augmenter.augment_single(
        states[i], policies[i], values[i]
    )
    augmented.append((aug_state, aug_policy, aug_value))

np.random.shuffle(augmented)  # 打乱顺序
```

---

## 训练数据收集

### GameRecord 结构

```python
class GameRecord:
    states = []      # 每步的棋盘状态
    actions = []     # 每步选择的动作
    policies = []    # 每步的策略（one-hot）
    values = []      # 每步的价值标签
    winner = None    # 获胜方
    length = 0       # 总局数
```

### 价值标签计算

```python
def finalize(self, winner):
    for i in range(len(self.states)):
        if winner is None:                    # 平局
            values[i] = 0.0
        elif i % 2 == 0 and winner == BLACK:  # 黑方回合获胜
            values[i] = 1.0
        elif i % 2 == 1 and winner == WHITE:  # 白方回合获胜
            values[i] = 1.0
        else:
            values[i] = -1.0  # 失败
```

### collect_training_data

```python
def collect_training_data(games):
    states, policies, values = [], [], []
    
    for game in games:
        for i in range(len(game)):
            states.append(game.states[i])
            # 将概率策略转为one-hot
            policy = np.zeros(225)
            policy[game.actions[i]] = 1.0
            policies.append(policy)
            values.append(game.values[i])
    
    return states, policies, values
```

---

## 优先级回放缓冲区

### 缓冲区设计

```python
class PriorityBuffer:
    def __init__(self, capacity=500000):
        self.buffer = []           # 存储样本
        self.priorities = []       # 存储优先级
        self.capacity = capacity   # 最大容量
```

### 优先级计算

样本优先级基于：
1. **价值误差**：|predicted_value - actual_value|
2. **新颖性**：新样本给予更高优先级
3. **游戏结果**：获胜方样本优先级更高

### 采样策略

```python
def sample(self, batch_size):
    # 按优先级加权采样
    probs = np.array(self.priorities) ** self.priority_alpha
    probs /= probs.sum()
    
    indices = np.random.choice(len(self.buffer), 
                               size=batch_size, 
                               p=probs, 
                               replace=False)
    
    return [self.buffer[i] for i in indices]
```

### Alpha 和 Beta 参数

- **priority_alpha (0.7)**：控制优先级权重（0=均匀，1=完全按优先级）
- **priority_beta (0.5)**：控制重要性采样校正（0=无校正，1=完全校正）

---

## 配置参数详解

### 棋盘设置

```python
BOARD_SIZE = 15        # 棋盘大小 15×15
WIN_COUNT = 5          # 连子5获胜
NUM_ACTIONS = 225      # 动作数量
```

### 神经网络

```python
INPUT_CHANNELS = 4     # 输入通道数
NUM_RES_BLOCKS = 10    # ResBlock数量
HIDDEN_CHANNELS = 128  # 隐藏层通道数
```

### 训练参数

```python
LR = 0.001             # 学习率
BATCH_SIZE = 128      # 批量大小
EPOCHS_PER_UPDATE = 3  # 每次更新轮数
WEIGHT_DECAY = 0.0001  # 权重衰减
```

### 学习率调度

```python
# Stage 1-2: 固定学习率
LR = 0.001

# Stage 3: 余弦退火
base_lr = 0.0002  # 0.001 * 0.2
progress = (round_num - 60) / 100
lr = base_lr * (0.5 + 0.5 * cos(π * progress))
```

### MCTS 参数

```python
MCTS_SIMS_STAGE1 = 50   # Stage 1 模拟次数
MCTS_SIMS_STAGE2 = 100  # Stage 2 模拟次数
MCTS_SIMS_STAGE3 = 200  # Stage 3 模拟次数
C_PUCT = 1.5            # 探索常数
DIRICHLET_ALPHA = 0.3   # Dirichlet噪声参数
DIRICHLET_EPSILON = 0.25  # 噪声比例
```

### 数据生成

```python
GAMES_PER_ROUND_STAGE1 = 50   # Stage 1 每轮局数
GAMES_PER_ROUND_STAGE2 = 100 # Stage 2 每轮局数
GAMES_PER_ROUND_STAGE3 = 200 # Stage 3 每轮局数
TAU_THRESHOLD = 10           # 温度阈值（10步后降低温度）
```

### 阶段设置

```python
TRAIN_STAGE1_ROUNDS = 30      # Stage 1 轮数
TRAIN_STAGE2_ROUNDS = 30      # Stage 2 轮数
TRAIN_STAGE3_ROUNDS = 100     # Stage 3 轮数
MCTS_START_ROUND = 61         # MCTS开始轮次
```

---

## 训练输出解读

### 典型训练输出

```
============================================================
ROUND 61/160 (Stage 3, 200 games, 200 sims, MCTS)
============================================================
Using MCTS self-play (200 sims/game)
  MCTS games: 10/200
  MCTS games: 20/200
  ...
Generated 200 games in 1423.5s (7.1s/game)
Games: 200, Black: 102, White: 98, Draws: 0
Average steps per game: 52.3
Buffer size: 1044600
Losses: policy=1.6721, value=0.8234, total=2.4955, lr=0.000200
Time: 1456.2s
New best model saved (loss=2.4955)
```

### 指标解读

| 指标 | 含义 | 理想范围 |
|------|------|----------|
| **policy_loss** | 策略预测与MCTS策略的交叉熵 | 1.0-2.5 |
| **value_loss** | 价值预测与实际结果的均方误差 | 0.3-1.0 |
| **total_loss** | 策略损失+价值损失 | 1.5-4.0 |
| **Black/White wins** | 黑白胜率，应接近50% | 45-55% |
| **Avg steps** | 平均对局步数 | 40-80 |

### 训练质量判断

**模型表现良好**：
- policy_loss 下降到 1.5-2.5
- value_loss 下降到 0.3-0.8
- 黑白胜率接近平衡（±5%）
- 模型开局选择中心概率高

**模型存在问题**：
- policy_loss 始终 > 5：训练不稳定
- value_loss 始终 > 1.2：价值评估差
- 某一方胜率 > 60%：存在偏向性问题
- 开局选择随机：模型未学会基础

---

## 文件结构

```
/mnt/e/wuziqi/
├── gobang_rl/
│   ├── config.py                 # 配置参数
│   ├── model/
│   │   ├── network.py            # 神经网络
│   │   └── mcts.py               # MCTS实现
│   ├── env/
│   │   └── gobang_env.py         # 棋盘环境
│   ├── training/
│   │   ├── self_play.py          # 自我对弈
│   │   ├── trainer.py            # 训练器
│   │   ├── buffer.py             # 缓冲区
│   │   └── pretrain.py           # 预训练
│   └── utils/
│       ├── data_augment.py       # 数据增强
│       ├── pattern.py             # 棋型检测
│       └── evaluation.py          # 评估
├── models/
│   ├── pretrained_model.pt        # 预训练模型
│   ├── best_model.pt              # 最佳模型
│   ├── final_model.pt             # 最终模型
│   └── checkpoints/              # 检查点
├── full_training.py               # 主训练脚本
└── README_TRAINING.md             # 本文档
```

---

## 启动训练

### 完整训练

```bash
cd /mnt/e/wuziqi
python3 full_training.py
```

### 从检查点恢复

```bash
# 检查 checkpoints 目录
ls models/checkpoints/

# 编辑 full_training.py 设置 start_round
```

### 仅使用预训练模型玩

```bash
cd /mnt/e/wuziqi
python3 -c "
from gobang_rl.model.network import GobangNet
from gobang_rl.model.mcts import MCTS
from gobang_rl.env.gobang_env import GobangEnv

model = GobangNet()
model.load_state_dict(torch.load('models/pretrained_model.pt'))
mcts = MCTS(model)

env = GobangEnv()
policy, _ = mcts.search(env, num_simulations=200)
action = np.argmax(policy)
print(f'Best move: row={action//15}, col={action%15}')
"
```

---

## 常见问题

### Q: 为什么 MCTS 阶段每轮需要这么长时间？

A: MCTS 阶段每轮生成200局，每局最多225步，每步进行200次模拟。每次模拟需要：
- 遍历树选择动作
- 调用神经网络评估
- 回溯更新

在 CPU 上，一局约需 5-10 秒，MCTS阶段每轮约需 30-60 分钟。

### Q: 如何加快训练速度？

A: 方案：
1. 减少 `MCTS_SIMS_STAGE3`（如从200降到100）
2. 减少 `GAMES_PER_ROUND_STAGE3`（如从200降到100）
3. 使用 GPU（需要修改 DEVICE 配置）

### Q: 模型什么时候可以用于对战？

A: 建议：
- 至少完成 Stage 2 (60轮)
- policy_loss < 3.0
- 能在空棋盘选择中心

完全训练后 (160轮) 模型最强。

### Q: 如何评估模型水平？

A: 方法：
1. 观察开局是否选择中心
2. 检查是否能识别必胜/必堵棋型
3. 用 web 界面实际对弈
4. 让两个模型对弈，观察胜率
