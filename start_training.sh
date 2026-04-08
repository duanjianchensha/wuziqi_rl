#!/bin/bash
# Gobang RL Training Launcher

export PATH=/home/zg/miniconda3/envs/test_1/bin:$PATH
export PYTHONPATH=/mnt/e/wuziqi:$PYTHONPATH

if [ "$1" = "web" ]; then
    echo "Starting Web Application..."
    cd /mnt/e/wuziqi/web
    python app.py
elif [ "$1" = "full" ]; then
    echo "Starting Full Training..."
    cd /mnt/e/wuziqi
    python full_training.py
else
    echo "Starting Gobang RL Training..."
    cd /mnt/e/wuziqi/gobang_rl
    python main.py
fi
