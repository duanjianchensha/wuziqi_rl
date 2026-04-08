"""
Efficiency Logger - 训练效率指标记录
"""
import csv
import os
import time
from typing import Dict, Optional
from gobang_rl.config import config


class EfficiencyLogger:
    def __init__(self, log_path: str = None):
        if log_path is None:
            log_path = os.path.join(config.MODEL_DIR, "logs", "efficiency_baseline.csv")
        self.log_path = log_path
        self.fieldnames = [
            'round', 'stage', 'num_games', 'num_sims',
            'self_play_time_sec', 'collect_time_sec', 'train_time_sec',
            'checkpoint_time_sec', 'round_total_time_sec',
            'samples_generated', 'samples_per_sec',
            'lr', 'policy_loss', 'value_loss', 'total_loss'
        ]
        self._init_file()

    def _init_file(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        if not os.path.exists(self.log_path):
            with open(self.log_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, metrics: Dict):
        with open(self.log_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(metrics)

    def get_recent_metrics(self, n: int = 5) -> list:
        if not os.path.exists(self.log_path):
            return []
        with open(self.log_path, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        return rows[-n:] if len(rows) >= n else rows


class Timer:
    def __init__(self):
        self.times = {}
        self.start_times = {}

    def start(self, name: str):
        self.start_times[name] = time.time()

    def stop(self, name: str) -> float:
        if name not in self.start_times:
            return 0.0
        elapsed = time.time() - self.start_times[name]
        self.times[name] = elapsed
        return elapsed

    def get(self, name: str) -> float:
        return self.times.get(name, 0.0)

    def get_all(self) -> Dict[str, float]:
        return self.times.copy()

    def reset(self):
        self.times = {}
        self.start_times = {}