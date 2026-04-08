# 五子棋 AI 训练效率提升实施手册

版本：2026-04-05
目标：在不牺牲训练质量的前提下，尽可能提升单位时间有效训练进度（样本吞吐、轮次时长、收敛效率）
适用范围：当前项目代码结构（gobang_rl 主训练链路）

---

## 0. 执行原则

1. 先量化再优化
- 每做一项优化都要记录前后指标，避免“感觉变快”。

2. 单项改动、单项验收
- 每次只上线一类优化，观察至少 3 到 5 个训练轮次后再叠加下一项。

3. 优先级
- 先做吞吐瓶颈（自对弈并行、MCTS 推理批量化、设备迁移）。
- 再做无效开销（重复保存、数据加载并发）。
- 最后做续训一致性（缓冲区持久化、续训轮次策略）。

4. 回退安全
- 每项优化都要有开关，出现波动时可快速回退到旧路径。

---

## 1. 基线测量（必须先做）

### 1.1 要记录的核心指标

每轮记录以下字段，连续记录至少 5 轮：
- round
- stage
- num_games
- num_sims
- self_play_time_sec
- collect_time_sec
- train_time_sec
- checkpoint_time_sec
- round_total_time_sec
- samples_generated
- samples_per_sec
- lr
- policy_loss
- value_loss
- total_loss

建议输出到单独日志文件，例如：
- models/logs/efficiency_baseline.csv

### 1.2 操作步骤

1. 在主训练循环中给以下阶段加计时：
- 自对弈开始到结束
- collect_training_data
- trainer.update
- checkpoint 与 snapshot 保存

2. 每轮结束写入一行 CSV。

3. 固定参数跑短基线：
- Stage 3
- num_games 固定
- num_sims 固定
- 连续 5 到 10 轮

4. 保存“基线版本号”与配置快照。

### 1.3 验收标准

- 有完整的 CSV 数据
- 每个阶段时间占比清晰（知道瓶颈在哪里）

---

## 2. 第一阶段优化：自对弈并行化（最高收益）

当前瓶颈：MCTS 自对弈和启发式自对弈主路径大量串行执行。

### 2.1 改造目标

- 让 Stage 1/2/3 都能走并行自对弈路径。
- 保留串行后备路径，新增配置开关。

### 2.2 建议新增配置项

在 config 中增加：
- SELF_PLAY_MODE: parallel 或 sequential
- SELF_PLAY_CHUNK_SIZE: 每批分发到进程池的对局数
- SELF_PLAY_WORKERS: 根据 CPU 核心设置

### 2.3 实施步骤

1. 对 SelfPlayExecutor.execute_round 增加统一调度：
- 若 SELF_PLAY_MODE=parallel：走 manager.generate_games
- 否则走当前 sequential 逻辑

2. MCTS 分支并行化：
- 为 worker 输入传递模型只读权重快照或可序列化网络副本
- 每个 worker 独立环境和 MCTS 实例

3. 启发式分支并行化：
- 直接复用 generate_games 路径，use_heuristic=True

4. 添加进程池生命周期管理：
- 训练开始时启动
- 训练结束时关闭
- 异常时保证 stop 执行

5. 控制随机种子：
- 主进程设置基础种子
- worker seed = base_seed + worker_id + game_id

### 2.4 风险与处理

- 风险：进程间模型拷贝开销偏高
- 处理：按轮次只广播一次参数，worker 内多局复用

- 风险：并发导致日志混乱
- 处理：只在主进程汇总打印

### 2.5 验收标准

- 同配置下 self_play_time_sec 相比基线下降 30% 以上（理想 50% 以上）
- 结果分布正常（胜率、平均步数无异常漂移）

---

## 3. 第二阶段优化：MCTS 网络推理批量化

当前瓶颈：MCTS 内先验与价值评估是高频单样本前向。

### 3.1 改造目标

- 将 MCTS 评估从单样本改为小批量（例如 16 或 32）。
- 每个批次一次前向返回 policy 和 value。

### 3.2 设计建议

1. 在 MCTS 中引入待评估队列：
- 收集叶子节点状态
- 累积到 batch_size 或达到 flush 条件
- 一次网络前向

2. 拆分函数：
- evaluate_single 保留兼容
- evaluate_batch 新增批量路径

3. 输出映射：
- 按队列顺序回填每个节点的 prior 和 value

### 3.3 实施步骤

1. 新增批处理函数，输入 shape 为 N,C,H,W。
2. 在搜索循环中将可评估节点入队。
3. 到达阈值后统一执行前向。
4. 保留原逻辑开关：
- MCTS_BATCH_EVAL=True 或 False
- MCTS_BATCH_SIZE=16

### 3.4 验收标准

- 在 Stage 3 下，round_total_time_sec 继续下降 15% 以上
- total_loss 曲线趋势不劣于基线

---

## 4. 第三阶段优化：设备迁移与推理路径统一

当前问题：设备配置固定为 CPU，且 MCTS 预处理路径未统一显式迁移到目标设备。

### 4.1 改造目标

- 支持自动设备选择（cuda 优先）。
- 确保训练与 MCTS 推理都走同一设备策略。

### 4.2 建议配置

- DEVICE: auto 或 cpu 或 cuda
- ENABLE_AMP: True 或 False

### 4.3 实施步骤

1. 配置层：
- auto 时优先 cuda，否则 cpu

2. 模型创建：
- 网络实例和输入张量统一到 config.DEVICE

3. MCTS 预处理：
- network_preprocess 返回张量时就迁移到 device

4. 训练阶段（可选）
- 开启 AMP（autocast + GradScaler）

### 4.4 验收标准

- 在有 GPU 环境下，train_time_sec 与 mcts 推理时间显著下降
- 无设备不一致错误

---

## 5. 第四阶段优化：减少无效 I/O（checkpoint/snapshot）

当前问题：同一轮可能重复保存 checkpoint，造成额外写盘。

### 5.1 改造目标

- 避免同一轮重复写同类文件。
- 保留最关键模型版本（best、周期 checkpoint、周期 snapshot）。

### 5.2 实施步骤

1. 增加本轮保存标记，例如：
- checkpoint_saved_this_round

2. 保存逻辑顺序：
- 若是 best，保存 best + checkpoint
- 周期 checkpoint 仅在本轮未保存 checkpoint 时执行

3. snapshot 仍按周期执行，但与 checkpoint 解耦。

4. 可增加异步保存（可选）：
- 保存任务放到后台线程，主训练不阻塞

### 5.3 验收标准

- checkpoint_time_sec 降低
- 文件数量与命名符合预期，无缺失

---

## 6. 第五阶段优化：训练数据管线并发

当前问题：DataLoader num_workers=0，增强为逐样本 Python 循环。

### 6.1 改造目标

- 提升 trainer.update 吞吐，减少 CPU 预处理等待。

### 6.2 建议配置

- DATALOADER_WORKERS: 2 到 8（按机器调）
- PIN_MEMORY: True（GPU 场景）
- PREFETCH_FACTOR: 2

### 6.3 实施步骤

1. DataLoader 改为可配置 workers。
2. 在 GPU 场景启用 pin_memory。
3. 将增强逻辑尽量向批量操作迁移：
- 当前 augment_single 可改为 augment_batch

4. 对 batch_size 做联合调参：
- 与显存、吞吐、收敛稳定性一起看

### 6.4 验收标准

- train_time_sec 下降
- GPU 利用率更平稳

---

## 7. 第六阶段优化：续训一致性与长期效率

### 7.1 续训轮次策略统一

当前建议：
- 续训不使用固定 +100 轮策略
- 改为明确目标轮次（例如 total_target_round）

实施方式：
- 启动时输入目标总轮次
- 或使用配置项 RESUME_TARGET_TOTAL_ROUNDS

验收：
- 续训后不会意外超出计划轮次

### 7.2 缓冲区持久化（建议）

目标：
- 续训时恢复 buffer/priorities/game_count，提高分布连续性

实施步骤：
1. 在 trainer checkpoint 中增加 buffer 状态字段
2. load_checkpoint 时恢复 buffer
3. 增加版本号防止旧 checkpoint 不兼容

验收：
- 续训首轮 loss 波动减小
- buffer size 与统计连续

---

## 8. 建议执行顺序（按收益排序）

1. 自对弈并行化
2. MCTS 批量推理
3. 设备迁移统一（含可选 AMP）
4. checkpoint 去重写盘
5. DataLoader 与增强并发
6. 续训轮次统一 + buffer 持久化

---

## 9. 每阶段回归检查清单

每完成一阶段，至少执行以下检查：

1. 功能正确性
- 能跑通 Stage 1 到 Stage 3
- 无崩溃、无设备错误、无 shape 错误

2. 指标一致性
- 胜率与平均步数分布无异常突变
- loss 曲线无明显发散

3. 性能提升
- 对比基线 CSV，记录提升百分比

4. 文件产物
- checkpoint、snapshot、final_model 均按预期生成

---

## 10. 里程碑目标（可量化）

建议设三个里程碑：

M1（并行化完成）
- self_play_time_sec 降低 30% 到 50%

M2（MCTS 批处理 + 设备优化完成）
- Stage 3 round_total_time_sec 再降 20% 到 40%

M3（全链路优化完成）
- 单日可完成轮次提升 1.8 倍以上
- 在相同墙钟时间下，模型对局质量指标提升更快

---

## 11. 实操注意事项

1. 先做小规模验证再全量训练
- 先用 3 到 5 轮做验证，再上长跑

2. 固定随机种子对比
- 对比实验尽量只变一个变量

3. 避免同时改多个核心模块
- 否则无法归因性能变化来源

4. 保留旧路径开关至少一周
- 便于快速回退

---

## 12. 最小可执行计划（7天）

Day 1
- 完成基线测量和 CSV 打点

Day 2 到 Day 3
- 完成自对弈并行化
- 做 5 轮对照并出报告

Day 4 到 Day 5
- 完成 MCTS 批量推理
- 做 5 轮对照并出报告

Day 6
- 完成设备迁移统一和 checkpoint 去重

Day 7
- 完成数据管线并发调优
- 形成最终参数建议表

---

如需，我可以在下一版提供“逐文件改造地图”（每个文件的具体函数改动点、参数建议范围、回归命令模板）。
