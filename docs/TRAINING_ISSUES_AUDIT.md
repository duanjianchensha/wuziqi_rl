# 五子棋训练项目问题审计（非环境项，2026-04-05复查版）

本文档为最新复查结果：仅保留已通过代码静态证据确认的问题，不包含环境/部署类问题。

## 复查结论摘要

- 已修复：6项
- 未修复：1项（高优先级）
- 新增问题：未发现

## 仍存在的问题（高优先级）

### 1) 续训分支加载到的 trainer 状态未被后续训练实际使用

问题描述：
- 在 mode=3 中，代码先创建 `trainer` 并加载 checkpoint。
- 但后续调用 `train(...)` 时，`train` 函数内部又重新创建了新的 `buffer/trainer`，导致前面恢复的优化器/调度器/缓冲区状态被丢弃。

证据：
- mode=3 中创建并加载：
	- [gobang_rl/main.py](gobang_rl/main.py#L188)
	- [gobang_rl/main.py](gobang_rl/main.py#L189)
	- [gobang_rl/main.py](gobang_rl/main.py#L190)
- `train` 内部重新创建：
	- [gobang_rl/main.py](gobang_rl/main.py#L120)
	- [gobang_rl/main.py](gobang_rl/main.py#L121)

影响：
- 续训流程不能完整继承 checkpoint 中的训练态（尤其 optimizer/scheduler 状态），会影响学习率轨迹与续训一致性。

## 已修复问题（复查确认）

### A) Stage 3 已按轮次条件启用 MCTS

证据：
- 训练轮调用已显式传入 `use_mcts=round_num >= config.MCTS_START_ROUND`：
	- [gobang_rl/main.py](gobang_rl/main.py#L61)

### B) 训练策略标签不再被强制 one-hot 覆盖

证据：
- 训练数据收集已直接使用对局记录中的策略分布：
	- [gobang_rl/training/self_play.py](gobang_rl/training/self_play.py#L237)

### C) 训练统计不再用空列表更新

证据：
- 统计更新使用 `result['games']`：
	- [gobang_rl/main.py](gobang_rl/main.py#L133)

### D) `main.py` 的 full training 轮次已与配置总轮次一致

证据：
- mode=2 按配置总轮次计算：
	- [gobang_rl/main.py](gobang_rl/main.py#L184)

### E) 预训练 `final_loss` 统计已修复

证据：
- epoch loss 已累加到 `total_loss`：
	- [gobang_rl/training/pretrain.py](gobang_rl/training/pretrain.py#L175)
- 返回 `final_loss` 使用累计值：
	- [gobang_rl/training/pretrain.py](gobang_rl/training/pretrain.py#L184)

### F) 训练文档 Stage 3 示例轮次已修正

证据：
- 示例为 `ROUND 61/160 (Stage 3, ...)`：
	- [docs/TRAINING_DOC.md](docs/TRAINING_DOC.md#L557)

## 备注

- 本文档按“代码证据已确认”标准整理，不含推测项。
- 已按要求排除环境项（WSL运行场景）。
