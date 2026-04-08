"""
Pattern Detection - 全棋型检测模块
用于训练时启发式策略
"""
import numpy as np
from typing import List, Tuple, Dict, Set
from gobang_rl.config import config


BLACK = 1
WHITE = 2
EMPTY = 0


class PatternDetector:
    def __init__(self, board: np.ndarray, board_size: int = None):
        self.board = board
        self.board_size = board_size or config.BOARD_SIZE
        self.win_count = config.WIN_COUNT
        self.directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

    def get_all_patterns(self, player: int) -> Dict[str, List[Tuple[int, int]]]:
        patterns = {
            'live_four': [],
            'rush_four': [],
            'double_three': [],
            'double_four': [],
            'live_three': [],
            'sleep_three': [],
            'two': [],
            'enemy_live_four': [],
            'enemy_rush_four': [],
            'enemy_live_three': [],
        }
        
        checked = set()
        
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.board[r, c] == player:
                    for pattern_name in self._get_patterns_at(r, c, player):
                        key = (pattern_name, r, c)
                        if key not in checked:
                            checked.add(key)
                            if pattern_name in patterns:
                                patterns[pattern_name].append((r, c))
                
                elif self.board[r, c] == EMPTY:
                    enemy = WHITE if player == BLACK else BLACK
                    for pattern_name in self._get_enemy_threats_at(r, c, enemy):
                        if pattern_name in patterns:
                            patterns[pattern_name].append((r, c))

        patterns['double_three'] = self._filter_double_three(patterns['live_three'], player)
        patterns['double_four'] = self._filter_double_four(patterns['rush_four'], player)

        return patterns

    def _get_patterns_at(self, row: int, col: int, player: int) -> List[str]:
        patterns = []
        
        for dr, dc in self.directions:
            line = self._get_line(row, col, dr, dc, player)
            if line is None:
                continue
            
            pattern_type = self._analyze_line(line, player)
            if pattern_type:
                patterns.append(pattern_type)

        return patterns

    def _get_enemy_threats_at(self, row: int, col: int, enemy: int) -> List[str]:
        threats = []
        
        for dr, dc in self.directions:
            line = self._get_line_with_empty(row, col, dr, dc, enemy)
            if line is None:
                continue
            
            threat_type = self._analyze_enemy_line(line, enemy)
            if threat_type:
                threats.append(threat_type)

        return threats

    def _get_line(self, row: int, col: int, dr: int, dc: int, player: int) -> List[Tuple[int, int, int]]:
        line = [(row, col, player)]
        
        for i in range(1, self.win_count):
            r, c = row + dr * i, col + dc * i
            if 0 <= r < self.board_size and 0 <= c < self.board_size:
                if self.board[r, c] == player:
                    line.append((r, c, player))
                else:
                    break
            else:
                return None

        for i in range(1, self.win_count):
            r, c = row - dr * i, col - dc * i
            if 0 <= r < self.board_size and 0 <= c < self.board_size:
                if self.board[r, c] == player:
                    line.append((r, c, player))
                else:
                    break
            else:
                return None

        return line if len(line) >= 3 else None

    def _get_line_with_empty(self, row: int, col: int, dr: int, dc: int, enemy: int) -> List[Tuple[int, int, int]]:
        line_with_empty = []
        
        for sign in [1, -1]:
            r, c = row + dr * sign, col + dc * sign
            count = 0
            for i in range(self.win_count):
                if 0 <= r < self.board_size and 0 <= c < self.board_size:
                    if self.board[r, c] == enemy:
                        count += 1
                        line_with_empty.append((r, c, enemy))
                        r, c = r + dr * sign, c + dc * sign
                    elif self.board[r, c] == EMPTY and count > 0:
                        line_with_empty.append((r, c, EMPTY))
                        break
                    else:
                        break
                else:
                    break
            
            if count == 0:
                return None

        return line_with_empty if len(line_with_empty) >= 3 else None

    def _analyze_line(self, line: List[Tuple[int, int, int]], player: int) -> str:
        if len(line) < 3:
            return None
        
        stones = [(r, c) for r, c, p in line if p == player]
        empties = [(r, c) for r, c, p in line if p == EMPTY]
        
        count = len(stones)
        
        if count >= 4:
            return 'live_four' if len(empties) >= 1 else 'rush_four'
        
        if count == 3:
            if len(empties) == 2:
                return 'live_three'
            elif len(empties) == 1:
                return 'sleep_three'
        
        if count == 2 and len(empties) >= 2:
            return 'two'
        
        return None

    def _analyze_enemy_line(self, line: List[Tuple[int, int, int]], enemy: int) -> str:
        enemy_stones = [(r, c) for r, c, p in line if p == enemy]
        empties = [(r, c) for r, c, p in line if p == EMPTY]
        
        count = len(enemy_stones)
        
        if count >= 4:
            return 'enemy_live_four' if len(empties) >= 1 else 'enemy_rush_four'
        
        if count == 3 and len(empties) >= 1:
            return 'enemy_live_three'
        
        return None

    def _filter_double_three(self, live_threes: List[Tuple[int, int]], player: int) -> List[Tuple[int, int]]:
        double_threes = []
        checked = set()
        
        for r, c in live_threes:
            key = (r, c)
            if key in checked:
                continue
            
            count = 0
            for dr, dc in self.directions:
                line = self._get_line(r, c, dr, dc, player)
                if line and self._count_threes_in_line(line, player) >= 1:
                    count += 1
            
            if count >= 2:
                double_threes.append((r, c))
                checked.add(key)
        
        return double_threes

    def _filter_double_four(self, rush_fours: List[Tuple[int, int]], player: int) -> List[Tuple[int, int]]:
        double_fours = []
        checked = set()
        
        for r, c in rush_fours:
            key = (r, c)
            if key in checked:
                continue
            
            count = 0
            for dr, dc in self.directions:
                line = self._get_line(r, c, dr, dc, player)
                if line and self._count_fours_in_line(line, player) >= 1:
                    count += 1
            
            if count >= 2:
                double_fours.append((r, c))
                checked.add(key)
        
        return double_fours

    def _count_threes_in_line(self, line: List[Tuple[int, int, int]], player: int) -> int:
        stones = [p for r, c, p in line if p == player]
        empties = [p for r, c, p in line if p == EMPTY]
        return 1 if len(stones) >= 3 and len(empties) >= 1 else 0

    def _count_fours_in_line(self, line: List[Tuple[int, int, int]], player: int) -> int:
        stones = [p for r, c, p in line if p == player]
        return 1 if len(stones) >= 4 else 0


class HeuristicPolicy:
    def __init__(self, board: np.ndarray, board_size: int = None):
        self.detector = PatternDetector(board, board_size)

    def get_heuristic_action(self, player: int, legal_moves: np.ndarray = None) -> int:
        if legal_moves is None:
            legal_moves = (board == EMPTY).flatten()
        
        patterns = self.detector.get_all_patterns(player)
        
        if patterns['live_four'] or patterns['rush_four']:
            for r, c in patterns.get('live_four', []) + patterns.get('rush_four', []):
                action = r * self.detector.board_size + c
                if legal_moves[action]:
                    return action
        
        if patterns['double_three'] or patterns['double_four']:
            for r, c in patterns.get('double_three', []) + patterns.get('double_four', []):
                action = r * self.detector.board_size + c
                if legal_moves[action]:
                    return action
        
        for r, c in patterns.get('live_three', []):
            action = r * self.detector.board_size + c
            if legal_moves[action]:
                return action
        
        for r, c in patterns.get('sleep_three', []):
            action = r * self.detector.board_size + c
            if legal_moves[action]:
                return action
        
        for r, c in patterns.get('enemy_live_four', []) + patterns.get('enemy_rush_four', []):
            action = r * self.detector.board_size + c
            if legal_moves[action]:
                return action
        
        for r, c in patterns.get('enemy_live_three', []):
            action = r * self.detector.board_size + c
            if legal_moves[action]:
                return action
        
        return -1

    def get_heuristic_policy(self, player: int, temperature: float = 1.0) -> np.ndarray:
        board = self.detector.board
        legal_moves = (board == EMPTY).flatten()
        
        if not np.any(legal_moves):
            return np.zeros(config.NUM_ACTIONS)
        
        patterns = self.detector.get_all_patterns(player)
        priority_moves = []
        
        priority_configs = [
            ('live_four', 10000),
            ('rush_four', 9000),
            ('double_three', 8000),
            ('double_four', 8000),
            ('live_three', 5000),
            ('sleep_three', 3000),
            ('enemy_live_four', 9500),
            ('enemy_rush_four', 8500),
            ('enemy_live_three', 4500),
        ]
        
        for pattern_name, base_score in priority_configs:
            for r, c in patterns.get(pattern_name, []):
                action = r * self.detector.board_size + c
                if legal_moves[action]:
                    priority_moves.append((action, base_score))
        
        scores = np.zeros(config.NUM_ACTIONS)
        for action, score in priority_moves:
            scores[action] = score
        
        if np.sum(scores) == 0:
            center = self.detector.board_size // 2
            for r in range(self.detector.board_size):
                for c in range(self.detector.board_size):
                    action = r * self.detector.board_size + c
                    if legal_moves[action]:
                        dist = abs(r - center) + abs(c - center)
                        scores[action] = 1000 // (dist + 1)
        
        if temperature < 0.01:
            best_action = np.argmax(scores)
            return np.eye(config.NUM_ACTIONS)[best_action]
        
        scores = scores / temperature
        scores = scores - np.max(scores)
        scores = np.exp(scores)
        if np.sum(scores) > 0:
            scores = scores / np.sum(scores)
        
        return scores

    def get_opponent_threats(self, player: int) -> List[Tuple[int, int, str]]:
        board = self.detector.board
        legal_moves = (board == EMPTY).flatten()
        enemy = WHITE if player == BLACK else BLACK
        
        threats = []
        patterns = self.detector.get_all_patterns(enemy)
        
        for r, c in patterns.get('live_four', []):
            action = r * self.detector.board_size + c
            if legal_moves[action]:
                threats.append((r, c, 'enemy_live_four'))
        
        for r, c in patterns.get('rush_four', []):
            action = r * self.detector.board_size + c
            if legal_moves[action]:
                threats.append((r, c, 'enemy_rush_four'))
        
        for r, c in patterns.get('live_three', []):
            action = r * self.detector.board_size + c
            if legal_moves[action]:
                threats.append((r, c, 'enemy_live_three'))
        
        return threats


def detect_and_score_moves(board: np.ndarray, player: int) -> Dict[int, float]:
    scores = {}
    detector = PatternDetector(board)
    patterns = detector.get_all_patterns(player)
    
    priority_configs = [
        ('live_four', 100000),
        ('rush_four', 90000),
        ('double_three', 80000),
        ('double_four', 80000),
        ('live_three', 50000),
        ('sleep_three', 30000),
        ('two', 10000),
        ('enemy_live_four', 95000),
        ('enemy_rush_four', 85000),
        ('enemy_live_three', 45000),
    ]
    
    legal_moves = (board == EMPTY).flatten()
    
    for pattern_name, base_score in priority_configs:
        for r, c in patterns.get(pattern_name, []):
            action = r * detector.board_size + c
            if legal_moves[action]:
                scores[action] = scores.get(action, 0) + base_score
    
    center = detector.board_size // 2
    for r in range(detector.board_size):
        for c in range(detector.board_size):
            action = r * detector.board_size + c
            if legal_moves[action] and action not in scores:
                dist = abs(r - center) + abs(c - center)
                scores[action] = 1000 // (dist + 1)
    
    return scores
