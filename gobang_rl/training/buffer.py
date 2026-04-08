"""
Priority Buffer - 优先级经验回放队列
"""
import numpy as np
import random
import math
from typing import List, Tuple
from queue import PriorityQueue
import multiprocessing as mp
from gobang_rl.config import config


class GameSample:
    __slots__ = ['state', 'policy', 'value', 'priority', 'game_id']

    def __init__(self, state: np.ndarray, policy: np.ndarray, value: float, 
                 priority: float = None, game_id: int = 0):
        self.state = state
        self.policy = policy
        self.value = value
        self.priority = priority if priority is not None else abs(value)
        self.game_id = game_id

    def __lt__(self, other):
        return self.priority > other.priority


class PriorityBuffer:
    def __init__(self, capacity: int = 100000, alpha: float = None):
        self.capacity = capacity
        self.alpha = alpha or config.PRIORITY_ALPHA
        self.beta = config.PRIORITY_BETA
        
        self.buffer = []
        self.priorities = []
        self.total_priority = 0.0
        self.game_count = 0
        
        self._lock = mp.Lock()

    def push(self, samples: List[GameSample]):
        with self._lock:
            for sample in samples:
                if len(self.buffer) >= self.capacity:
                    self._remove_oldest()
                
                self.buffer.append(sample)
                self.priorities.append(sample.priority ** self.alpha)
                self.total_priority += sample.priority ** self.alpha
                self.game_count = max(self.game_count, sample.game_id + 1)

    def _remove_oldest(self):
        if not self.priorities:
            return
        
        min_idx = 0
        min_priority = self.priorities[0]
        for i, p in enumerate(self.priorities):
            if p < min_priority:
                min_priority = p
                min_idx = i
        
        self.total_priority -= self.priorities[min_idx]
        self.buffer.pop(min_idx)
        self.priorities.pop(min_idx)

    def sample(self, batch_size: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        with self._lock:
            if len(self.buffer) == 0:
                return [], [], []
            
            probs = np.array(self.priorities) / self.total_priority
            
            indices = np.random.choice(
                len(self.buffer), 
                size=min(batch_size, len(self.buffer)), 
                replace=False,
                p=probs
            )
            
            states = []
            policies = []
            values = []
            
            for idx in indices:
                sample = self.buffer[idx]
                states.append(sample.state)
                policies.append(sample.policy)
                values.append(sample.value)
            
            return states, policies, values

    def sample_with_is(self, batch_size: int) -> Tuple[List, List, List, List]:
        with self._lock:
            if len(self.buffer) == 0:
                return [], [], [], []
            
            probs = np.array(self.priorities) / self.total_priority
            
            indices = np.random.choice(
                len(self.buffer),
                size=min(batch_size, len(self.buffer)),
                replace=False,
                p=probs
            )
            
            weights = [(len(self.buffer) * probs[idx]) ** (-self.beta) for idx in indices]
            max_weight = max(weights) if weights else 1.0
            weights = [w / max_weight for w in weights]
            
            states = [self.buffer[idx].state for idx in indices]
            policies = [self.buffer[idx].policy for idx in indices]
            values = [self.buffer[idx].value for idx in indices]
            
            return states, policies, values, weights

    def compute_priority(self, game_record) -> float:
        value = 1.0 if game_record.winner is not None else 0.5
        if game_record.winner is None:
            value = 0.5
        length_factor = math.log(game_record.length + 1)
        return abs(value) * length_factor

    def add_game(self, states: List[np.ndarray], policies: List[np.ndarray], 
                 values: List[float], game_id: int = None):
        if game_id is None:
            game_id = self.game_count
        
        base_priority = 1.0
        if values:
            result = values[-1] if len(values) > 0 else 0.0
            base_priority = max(0.1, abs(result))
        
        samples = []
        for i in range(len(states)):
            priority = base_priority * (1.0 + 0.1 * math.log(i + 2))
            sample = GameSample(
                states[i], 
                policies[i], 
                values[i],
                priority=priority,
                game_id=game_id
            )
            samples.append(sample)
        
        self.push(samples)

    def update_priorities(self, indices: List[int], priorities: List[float]):
        with self._lock:
            for idx, priority in zip(indices, priorities):
                if 0 <= idx < len(self.buffer):
                    old_priority = self.priorities[idx] ** (1 / self.alpha)
                    self.total_priority -= self.priorities[idx]
                    
                    new_priority = priority ** self.alpha
                    self.priorities[idx] = new_priority
                    self.buffer[idx].priority = priority
                    self.total_priority += new_priority

    def get_statistics(self):
        with self._lock:
            return {
                'size': len(self.buffer),
                'total_priority': self.total_priority,
                'game_count': self.game_count,
                'avg_priority': self.total_priority / max(1, len(self.buffer)),
                'capacity': self.capacity
            }

    def clear(self):
        with self._lock:
            self.buffer.clear()
            self.priorities.clear()
            self.total_priority = 0.0

    def __len__(self):
        return len(self.buffer)


class SharedPriorityBuffer:
    def __init__(self, capacity: int = 100000, alpha: float = None):
        self.capacity = capacity
        self.alpha = alpha or config.PRIORITY_ALPHA
        
        self._manager = mp.Manager()
        self._buffer = self._manager.list()
        self._priorities = self._manager.list()
        self._total_priority = self._manager.Value('d', 0.0)
        self._game_count = self._manager.Value('i', 0)
        self._lock = self._manager.Lock()

    def push(self, samples: List[dict]):
        with self._lock:
            for sample in samples:
                if len(self._buffer) >= self.capacity:
                    self._remove_oldest()
                
                priority = sample.get('priority', abs(sample.get('value', 1.0)))
                self._buffer.append(sample)
                self._priorities.append(priority ** self.alpha)
                self._total_priority.value += self._priorities[-1]

    def _remove_oldest(self):
        if len(self._priorities) == 0:
            return
        
        min_idx = 0
        min_p = self._priorities[0]
        for i, p in enumerate(self._priorities):
            if p < min_p:
                min_p = p
                min_idx = i
        
        self._total_priority.value -= self._priorities[min_idx]
        self._buffer.pop(min_idx)
        self._priorities.pop(min_idx)

    def sample(self, batch_size: int) -> Tuple[List, List, List]:
        with self._lock:
            if len(self._buffer) == 0:
                return [], [], []
            
            priorities = np.array(list(self._priorities))
            probs = priorities / self._total_priority.value
            
            indices = np.random.choice(
                len(self._buffer),
                size=min(batch_size, len(self._buffer)),
                replace=False,
                p=probs
            )
            
            states = [self._buffer[idx]['state'] for idx in indices]
            policies = [self._buffer[idx]['policy'] for idx in indices]
            values = [self._buffer[idx]['value'] for idx in indices]
            
            return states, policies, values

    def add_game(self, states: List[np.ndarray], policies: List[np.ndarray],
                 values: List[float], game_id: int = None):
        if game_id is None:
            game_id = self._game_count.value
        
        base_priority = max(0.1, abs(values[-1] if values else 1.0))
        
        samples = []
        for i in range(len(states)):
            priority = base_priority * (1.0 + 0.1 * math.log(i + 2))
            samples.append({
                'state': states[i],
                'policy': policies[i],
                'value': values[i],
                'priority': priority,
                'game_id': game_id
            })
        
        self.push(samples)
        self._game_count.value += 1

    def __len__(self):
        return len(self._buffer)

    def get_statistics(self):
        with self._lock:
            return {
                'size': len(self._buffer),
                'total_priority': self._total_priority.value,
                'game_count': self._game_count.value
            }
