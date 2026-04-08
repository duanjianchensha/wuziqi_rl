"""
Self-Play - 多进程自我对弈生成训练数据
"""
import numpy as np
import multiprocessing as mp
from typing import List, Tuple, Dict
import copy
import time
from gobang_rl.config import config
from gobang_rl.env.gobang_env import GobangEnv, GameRecord
from gobang_rl.model.mcts import MCTS, HeuristicMCTS
from gobang_rl.utils.pattern import HeuristicPolicy


BLACK = 1
WHITE = 2


class SelfPlayWorker:
    def __init__(self, network, worker_id: int = 0, use_heuristic: bool = True):
        self.network = network
        self.worker_id = worker_id
        self.use_heuristic = use_heuristic
        self.mcts = MCTS(network)

    def play_game(self, num_simulations: int, temperature: float = 1.0, 
                  game_id: int = 0) -> GameRecord:
        env = GobangEnv()
        record = GameRecord(env)
        
        step = 0
        while not env.game_over and step < config.MAX_GAME_LENGTH:
            state = env.get_state()
            
            if self.use_heuristic:
                policy = self._get_heuristic_policy(env)
            else:
                policy, _ = self.mcts.search(env, num_simulations, use_heuristic=False, temperature=temperature)
            
            if step < config.TAU_THRESHOLD:
                action = np.random.choice(len(policy), p=policy)
            else:
                action = np.argmax(policy)
            
            record.add(state.copy(), action, policy.copy(), 0.0)
            
            env.move(action)
            step += 1
        
        winner = env.get_winner()
        record.finalize(winner)
        
        return record

    def _get_heuristic_policy(self, env: GobangEnv) -> np.ndarray:
        heuristic = HeuristicPolicy(env.board)
        return heuristic.get_heuristic_policy(env.current_player, temperature=1.0)


def worker_self_play(args):
    network, num_simulations, use_heuristic, game_id, temperature = args
    
    network.eval()
    worker = SelfPlayWorker(network, worker_id=0, use_heuristic=use_heuristic)
    
    record = worker.play_game(num_simulations, temperature, game_id)
    
    return record


class SelfPlayManager:
    def __init__(self, network, num_workers: int = None):
        self.network = network
        self.num_workers = num_workers or config.SELF_PLAY_WORKERS
        self.pool = None

    def start(self):
        if self.pool is None:
            self.pool = mp.Pool(self.num_workers)

    def stop(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def generate_games(self, num_games: int, num_simulations: int,
                       use_heuristic: bool = True, temperature: float = 1.0,
                       game_start_id: int = 0) -> List[GameRecord]:
        if self.pool is None:
            self.start()
        
        args_list = [
            (copy.deepcopy(self.network), num_simulations, use_heuristic, game_start_id + i, temperature)
            for i in range(num_games)
        ]
        
        results = []
        for record in self.pool.imap(worker_self_play, args_list):
            results.append(record)
        
        return results

    def generate_games_sequential(self, num_games: int, num_simulations: int,
                                  use_heuristic: bool = True, 
                                  temperature: float = 1.0,
                                  game_start_id: int = 0) -> List[GameRecord]:
        self.network.eval()
        worker = SelfPlayWorker(self.network, use_heuristic=use_heuristic)
        
        results = []
        for i in range(num_games):
            record = worker.play_game(num_simulations, temperature, game_start_id + i)
            results.append(record)
        
        return results

    def __del__(self):
        self.stop()


class HeuristicSelfPlay:
    @staticmethod
    def play_game(game_id: int = 0) -> GameRecord:
        env = GobangEnv()
        record = GameRecord(env)
        
        heuristic_black = HeuristicPolicy(env.board)
        heuristic_white = HeuristicPolicy(env.board)
        
        step = 0
        while not env.game_over and step < config.MAX_GAME_LENGTH:
            state = env.get_state()
            
            if env.current_player == BLACK:
                policy = heuristic_black.get_heuristic_policy(BLACK, temperature=1.0)
            else:
                policy = heuristic_white.get_heuristic_policy(WHITE, temperature=1.0)
            
            legal_moves = env.get_valid_moves()
            policy = policy * legal_moves
            policy_sum = policy.sum()
            if policy_sum > 0:
                policy = policy / policy_sum
            else:
                policy = legal_moves / legal_moves.sum()
            
            action = np.random.choice(len(policy), p=policy)
            
            record.add(state.copy(), action, policy.copy(), 0.0)
            env.move(action)
            step += 1
        
        winner = env.get_winner()
        record.finalize(winner)
        
        return record

    @staticmethod
    def generate_dataset(num_games: int) -> List[GameRecord]:
        records = []
        for i in range(num_games):
            record = HeuristicSelfPlay.play_game(i)
            records.append(record)
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{num_games} games")
        return records


class SelfPlayExecutor:
    def __init__(self, network, num_workers: int = None):
        self.network = network
        self.num_workers = num_workers or config.SELF_PLAY_WORKERS
        self.manager = SelfPlayManager(network, self.num_workers)
        self.use_parallel = config.SELF_PLAY_MODE == "parallel"

    def execute_round(self, num_games: int, num_simulations: int,
                      stage: int, game_offset: int = 0,
                      use_mcts: bool = False) -> Tuple[List, int]:
        temperature = 1.0 if stage == 1 else 0.5
        
        if use_mcts:
            print(f"Using MCTS self-play ({num_simulations} sims/game, parallel={self.use_parallel})")
            games = self._mcts_self_play(num_games, num_simulations, temperature, game_offset)
        else:
            print(f"Using heuristic self-play (parallel={self.use_parallel})")
            games = self._heuristic_self_play(num_games, temperature, game_offset)
        
        return games, game_offset + num_games

    def _mcts_self_play(self, num_games: int, num_simulations: int,
                        temperature: float, game_offset: int) -> List[GameRecord]:
        if self.use_parallel:
            return self.manager.generate_games(
                num_games=num_games,
                num_simulations=num_simulations,
                use_heuristic=False,
                temperature=temperature,
                game_start_id=game_offset
            )
        
        games = []
        for i in range(num_games):
            record = self._play_mcts_game(num_simulations, temperature, game_offset + i)
            games.append(record)
            if (i + 1) % 10 == 0:
                print(f"  MCTS games: {i + 1}/{num_games}")
        return games

    def _heuristic_self_play(self, num_games: int, temperature: float, 
                             game_offset: int) -> List[GameRecord]:
        if self.use_parallel:
            return self.manager.generate_games_sequential(
                num_games=num_games,
                num_simulations=0,
                use_heuristic=True,
                temperature=temperature,
                game_start_id=game_offset
            )
        
        return HeuristicSelfPlay.generate_dataset(num_games)

    def _play_mcts_game(self, num_simulations: int, temperature: float, game_id: int) -> GameRecord:
        env = GobangEnv()
        record = GameRecord(env)
        mcts = MCTS(self.network)
        
        step = 0
        while not env.game_over and step < config.MAX_GAME_LENGTH:
            state = env.get_state()
            
            policy, _ = mcts.search(env, num_simulations, use_heuristic=False, temperature=temperature)
            
            if step < config.TAU_THRESHOLD:
                action = np.random.choice(len(policy), p=policy)
            else:
                action = np.argmax(policy)
            
            record.add(state.copy(), action, policy.copy(), 0.0)
            env.move(action)
            step += 1
        
        winner = env.get_winner()
        record.finalize(winner)
        
        return record

    def shutdown(self):
        self.manager.stop()


def collect_training_data(games: List[GameRecord]) -> Tuple[List, List, List]:
    states = []
    policies = []
    values = []
    
    for game in games:
        for i in range(len(game)):
            states.append(game.states[i])
            policies.append(game.policies[i].copy())
            values.append(game.values[i])
    
    return states, policies, values


def print_game_summary(games: List[GameRecord]):
    black_wins = sum(1 for g in games if g.winner == BLACK)
    white_wins = sum(1 for g in games if g.winner == WHITE)
    draws = sum(1 for g in games if g.winner is None)
    
    total_steps = sum(g.length for g in games)
    avg_steps = total_steps / max(1, len(games))
    
    print(f"Games: {len(games)}, Black: {black_wins}, White: {white_wins}, Draws: {draws}")
    print(f"Average steps per game: {avg_steps:.1f}")
