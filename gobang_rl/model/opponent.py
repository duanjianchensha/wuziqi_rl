"""
Opponent Selection - UCB对手选择策略
"""
import numpy as np
import os
from typing import List, Tuple, Optional
import torch
from gobang_rl.config import config


class OpponentSelector:
    def __init__(self, snapshots_dir: str = None):
        self.snapshots_dir = snapshots_dir or config.SNAPSHOT_DIR
        self.opponents = []
        self.wins = []
        self.losses = []
        self.draws = []
        self.ucb_params = {'c': 2.0}

    def add_snapshot(self, model_path: str):
        if os.path.exists(model_path):
            self.opponents.append(model_path)
            self.wins.append(0)
            self.losses.append(0)
            self.draws.append(0)
            return len(self.opponents) - 1
        return -1

    def remove_snapshot(self, index: int):
        if 0 <= index < len(self.opponents):
            self.opponents.pop(index)
            self.wins.pop(index)
            self.losses.pop(index)
            self.draws.pop(index)

    def update_result(self, opponent_index: int, result: str):
        if 0 <= opponent_index < len(self.opponents):
            if result == 'win':
                self.wins[opponent_index] += 1
            elif result == 'loss':
                self.losses[opponent_index] += 1
            else:
                self.draws[opponent_index] += 1

    def get_opponent_ucb(self, index: int) -> float:
        if index >= len(self.opponents):
            return float('inf')
        
        total_games = self.wins[index] + self.losses[index] + self.draws[index]
        if total_games == 0:
            return float('inf')
        
        win_rate = (self.wins[index] + 0.5 * self.draws[index]) / total_games
        exploration = self.ucb_params['c'] * np.sqrt(np.log(total_games + 1) / (total_games + 1))
        
        return win_rate + exploration

    def select_opponent(self) -> Optional[Tuple[int, str]]:
        if not self.opponents:
            return None
        
        ucb_scores = [self.get_opponent_ucb(i) for i in range(len(self.opponents))]
        
        max_ucb = max(ucb_scores)
        best_indices = [i for i, score in enumerate(ucb_scores) if score == max_ucb]
        
        selected_index = np.random.choice(best_indices)
        
        return selected_index, self.opponents[selected_index]

    def get_statistics(self) -> dict:
        stats = {
            'num_opponents': len(self.opponents),
            'opponents': []
        }
        
        for i, path in enumerate(self.opponents):
            total = self.wins[i] + self.losses[i] + self.draws[i]
            win_rate = (self.wins[i] + 0.5 * self.draws[i]) / max(1, total)
            stats['opponents'].append({
                'index': i,
                'path': os.path.basename(path),
                'wins': self.wins[i],
                'losses': self.losses[i],
                'draws': self.draws[i],
                'total_games': total,
                'win_rate': win_rate,
                'ucb': self.get_opponent_ucb(i)
            })
        
        return stats


class UniformOpponentSelector(OpponentSelector):
    def select_opponent(self) -> Optional[Tuple[int, str]]:
        if not self.opponents:
            return None
        
        selected_index = np.random.randint(len(self.opponents))
        return selected_index, self.opponents[selected_index]


class RecentOpponentSelector(OpponentSelector):
    def select_opponent(self) -> Optional[Tuple[int, str]]:
        if not self.opponents:
            return None
        
        recent_count = min(3, len(self.opponents))
        selected_index = len(self.opponents) - np.random.randint(1, recent_count + 1)
        return selected_index, self.opponents[selected_index]


class StrongestOpponentSelector(OpponentSelector):
    def select_opponent(self) -> Optional[Tuple[int, str]]:
        if not self.opponents:
            return None
        
        win_rates = []
        for i in range(len(self.opponents)):
            total = self.wins[i] + self.losses[i] + self.draws[i]
            if total == 0:
                win_rates.append(0.5)
            else:
                win_rates.append(self.wins[i] / total)
        
        selected_index = np.argmax(win_rates)
        return selected_index, self.opponents[selected_index]


def load_opponent_model(model_path: str, network):
    try:
        checkpoint = torch.load(model_path, map_location=config.DEVICE)
        network.load_state_dict(checkpoint.get('network_state_dict', checkpoint))
        network.eval()
        return True
    except Exception as e:
        print(f"Failed to load opponent model: {e}")
        return False
