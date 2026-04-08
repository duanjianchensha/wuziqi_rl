# 训练任务管理 SOP

## 启动训练

```bash
cd /mnt/e/wuziqi
nohup python3 -u train_pretrain_simple.py --games 2000 --epochs 3 --batch-size 256 --augment 4 > train_output.log 2>&1 &
TRAIN_PID=$!
echo "训练已启动，PID: $TRAIN_PID"
```

## 监控命令

```bash
# 查看进程是否在运行
ps -p $TRAIN_PID -o pid,etime,cmd 2>/dev/null || echo "进程已结束"

# 实时查看日志
tail -f train_output.log

# 查看最新进度
tail -5 train_output.log
```

## 停止训练

```bash
kill -9 $TRAIN_PID 2>/dev/null
pkill -9 -f train_pretrain
```

## 超时处理

当 bash 工具超时（120秒）后：
1. 立即执行 `ps aux | grep train_pretrain` 检查后台进程
2. 如果进程在运行，向用户确认训练是否继续
3. 如果需要停止，手动执行 kill 命令
