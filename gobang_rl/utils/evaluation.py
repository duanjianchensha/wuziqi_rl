"""
Evaluation - 模型评估模块
"""
import numpy as np
import torch
from typing import Tuple, List
from gobang_rl.config import config
from gobang_rl.env.gobang_env import GobangEnv
from gobang_rl.model.mcts import MCTS, PureMCTS
from gobang_rl.utils.pattern import HeuristicPolicy


BLACK = 1
WHITE = 2


class Evaluator:
    def __init__(self, network):
        self.network = network
        self.network.eval()

    def evaluate(self, opponent_network=None, num_games: int = 20, 
                 num_simulations: int = 50) -> dict:
        if opponent_network is None:
            opponent_network = self.network
        
        opponent_network.eval()
        
        results = {
            'black_wins': 0,
            'white_wins': 0,
            'draws': 0,
            'avg_game_length': 0
        }
        
        total_length = 0
        
        for i in range(num_games):
            result = self._play_game(self.network, opponent_network, num_simulations)
            
            if result['winner'] == BLACK:
                results['black_wins'] += 1
            elif result['winner'] == WHITE:
                results['white_wins'] += 1
            else:
                results['draws'] += 1
            
            total_length += result['length']
            
            if (i + 1) % 5 == 0:
                print(f"Eval game {i + 1}/{num_games} completed")
        
        results['avg_game_length'] = total_length / max(1, num_games)
        results['win_rate'] = results['black_wins'] / max(1, num_games)
        
        return results

    def _play_game(self, network1, network2, num_simulations: int) -> dict:
        env = GobangEnv()
        
        mcts1 = PureMCTS(network1, num_simulations)
        mcts2 = PureMCTS(network2, num_simulations)
        
        current_mcts = mcts1
        opponent_mcts = mcts2
        
        while not env.game_over and env.steps < config.MAX_GAME_LENGTH:
            if env.current_player == BLACK:
                action = current_mcts.get_action(env)
            else:
                action = opponent_mcts.get_action(env)
            
            env.move(action)
            
            current_mcts, opponent_mcts = opponent_mcts, current_mcts
        
        return {
            'winner': env.get_winner(),
            'length': env.get_step_count()
        }

    def evaluate_vs_heuristic(self, num_games: int = 50) -> dict:
        from gobang_rl.utils.pattern import HeuristicPolicy
        
        results = {
            'ai_wins': 0,
            'heuristic_wins': 0,
            'draws': 0
        }
        
        for i in range(num_games):
            winner = self._play_vs_heuristic()
            
            if winner == BLACK:
                results['ai_wins'] += 1
            elif winner == WHITE:
                results['heuristic_wins'] += 1
            else:
                results['draws'] += 1
        
        return results

    def _play_vs_heuristic(self):
        env = GobangEnv()
        heuristic = HeuristicPolicy(env.board)
        
        mcts = PureMCTS(self.network, num_simulations=100)
        
        while not env.game_over and env.steps < config.MAX_GAME_LENGTH:
            if env.current_player == BLACK:
                action = mcts.get_action(env)
            else:
                policy = heuristic.get_heuristic_policy(WHITE, temperature=1.0)
                legal_moves = env.get_valid_moves()
                policy = policy * legal_moves
                policy_sum = policy.sum()
                if policy_sum > 0:
                    policy = policy / policy_sum
                action = np.random.choice(len(policy), p=policy)
            
            env.move(action)
        
        return env.get_winner()


class GamePlayer:
    def __init__(self, network):
        self.network = network
        self.network.eval()
        self.mcts = MCTS(network)

    def get_action(self, env: GobangEnv, num_simulations: int = 200, 
                   temperature: float = 0.1) -> Tuple[int, np.ndarray]:
        policy, value = self.mcts.search(
            env, num_simulations, use_heuristic=False, temperature=temperature
        )
        action = np.argmax(policy)
        return action, policy

    def get_policy(self, env: GobangEnv, num_simulations: int = 200) -> np.ndarray:
        policy, _ = self.mcts.search(
            env, num_simulations, use_heuristic=False, temperature=0.1
        )
        return policy

    def evaluate_position(self, env: GobangEnv, num_simulations: int = 50) -> float:
        _, value = self.mcts.search(
            env, num_simulations, use_heuristic=False, temperature=1.0
        )
        return value
