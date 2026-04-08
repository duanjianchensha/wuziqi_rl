"""
Monte Carlo Tree Search with Heuristic Guidance
用于训练时注入启发式知识
"""
import numpy as np
import math
import torch
from typing import Dict, List, Tuple, Optional
from gobang_rl.config import config
from gobang_rl.env.gobang_env import GobangEnv
from gobang_rl.utils.pattern import HeuristicPolicy, detect_and_score_moves


BLACK = 1
WHITE = 2
EMPTY = 0


class MCTSNode:
    __slots__ = ['parent', 'action', 'children', 'visit_count', 'value_sum',
                 'prior', 'player', 'state', 'is_expanded']

    def __init__(self, parent: 'MCTSNode' = None, action: int = None, 
                 prior: float = 0.0, player: int = BLACK):
        self.parent = parent
        self.action = action
        self.children: Dict[int, MCTSNode] = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior = prior
        self.player = player
        self.state = None
        self.is_expanded = False

    def get_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def is_root(self) -> bool:
        return self.parent is None


class MCTS:
    def __init__(self, network, device: str = None):
        self.network = network
        self.device = device or config.DEVICE
        self.c_puct = config.C_PUCT
        self.dirichlet_alpha = config.DIRICHLET_ALPHA
        self.dirichlet_epsilon = config.DIRICHLET_EPSILON
        self.use_batch_eval = config.MCTS_BATCH_EVAL
        self.batch_size = config.MCTS_BATCH_SIZE
        self._eval_queue = []
        self._eval_node_map = {}

    def search(self, env: GobangEnv, num_simulations: int, 
               use_heuristic: bool = False, temperature: float = 1.0) -> Tuple[np.ndarray, float]:
        root = MCTSNode(player=env.current_player)
        root.state = env.get_state()
        
        legal_moves = env.get_valid_moves()
        if use_heuristic:
            prior = self._get_heuristic_prior(env, env.current_player)
        else:
            prior = self._get_network_prior(env)
        
        prior = prior * legal_moves
        prior_sum = prior.sum()
        if prior_sum > 0:
            prior = prior / prior_sum
        else:
            prior = legal_moves / legal_moves.sum()
        
        for action in range(len(prior)):
            if prior[action] > 0:
                root.children[action] = MCTSNode(
                    parent=root, action=action, prior=prior[action], player=env.current_player
                )
        
        self._eval_queue = []
        self._eval_node_map = {}
        
        for _ in range(num_simulations):
            node = root
            sim_env = env.clone()
            
            while not node.is_leaf():
                action = self._select_child(node, sim_env)
                sim_env.move(action)
                node = node.children[action]
            
            if not sim_env.game_over:
                self._expand_node(node, sim_env, use_heuristic)
                
                if node.is_expanded and not node.is_leaf():
                    action = self._select_child(node, sim_env)
                    sim_env.move(action)
                    node = node.children[action]
            
            if self.use_batch_eval:
                self._queue_evaluation(node, sim_env)
                if len(self._eval_queue) >= self.batch_size:
                    self._flush_batch_evaluation()
            else:
                value = self._evaluate(node, sim_env)
                self._backup(node, value)
        
        if self.use_batch_eval and self._eval_queue:
            self._flush_batch_evaluation()
        
        visit_counts = self._get_visit_counts(root, len(legal_moves))
        
        if temperature < 0.01:
            best_action = np.argmax(visit_counts)
            policy = np.eye(len(visit_counts))[best_action]
        else:
            visit_counts = visit_counts ** (1 / temperature)
            policy = visit_counts / visit_counts.sum()
        
        return policy, root.get_value()

    def _queue_evaluation(self, node: MCTSNode, env: GobangEnv):
        state = node.state if node.state is not None else env.get_state()
        node_key = id(node)
        self._eval_queue.append(state)
        self._eval_node_map[node_key] = (node, env)

    def _flush_batch_evaluation(self):
        if not self._eval_queue:
            return
        
        states = np.stack(self._eval_queue) if len(self._eval_queue) > 1 else [self._eval_queue[0]]
        
        states_tensor = self.network_preprocess(states)
        
        self.network.eval()
        with torch.no_grad():
            _, values = self.network(states_tensor)
        
        if len(self._eval_queue) == 1:
            values = values.unsqueeze(0)
        values = values.cpu().numpy().flatten()
        
        for i, (node, env) in enumerate(self._eval_node_map.values()):
            value = values[i]
            self._backup(node, value)
        
        self._eval_queue = []
        self._eval_node_map = {}

    def _select_child(self, node: MCTSNode, env: GobangEnv) -> int:
        best_score = -float('inf')
        best_action = None
        
        for action, child in node.children.items():
            if env.board.flatten()[action] != EMPTY:
                continue
            
            score = self._ucb_score(child, node)
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action if best_action is not None else -1

    def _ucb_score(self, node: MCTSNode, parent: MCTSNode) -> float:
        if node.visit_count == 0:
            return float('inf')
        
        q = node.get_value()
        u = self.c_puct * node.prior * math.sqrt(parent.visit_count) / (1 + node.visit_count)
        
        return q + u

    def _expand_node(self, node: MCTSNode, env: GobangEnv, use_heuristic: bool):
        node.is_expanded = True
        node.state = env.get_state()
        
        legal_moves = env.get_valid_moves()
        
        if use_heuristic:
            prior = self._get_heuristic_prior(env, env.current_player)
        else:
            prior = self._get_network_prior(env)
        
        prior = prior * legal_moves
        prior_sum = prior.sum()
        if prior_sum > 0:
            prior = prior / prior_sum
        else:
            prior = legal_moves / max(1, legal_moves.sum())
        
        for action in range(len(prior)):
            if prior[action] > 0:
                node.children[action] = MCTSNode(
                    parent=node, action=action, prior=prior[action], player=env.current_player
                )

    def _get_network_prior(self, env: GobangEnv) -> np.ndarray:
        state = env.get_state()
        if isinstance(state, np.ndarray) and state.ndim == 3:
            state = state[np.newaxis, ...]
        
        state_tensor = self.network_preprocess(state)
        
        self.network.eval()
        with torch.no_grad():
            policy, _ = self.network(state_tensor)
        
        policy = policy[0].cpu().numpy()
        return policy

    def network_preprocess(self, state: np.ndarray) -> torch.Tensor:
        if isinstance(state, list):
            state = np.stack(state)
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state.astype(np.float32))
        return state

    def _get_heuristic_prior(self, env: GobangEnv, player: int) -> np.ndarray:
        heuristic = HeuristicPolicy(env.board)
        prior = heuristic.get_heuristic_policy(player, temperature=1.0)
        return prior

    def _evaluate(self, node: MCTSNode, env: GobangEnv) -> float:
        if env.game_over:
            if env.winner is None:
                return 0.0
            return 1.0 if env.winner == node.player else -1.0
        
        state = node.state if node.state is not None else env.get_state()
        if state.ndim == 3:
            state = state[np.newaxis, ...]
        
        state_tensor = self.network_preprocess(state)
        
        self.network.eval()
        with torch.no_grad():
            _, value = self.network(state_tensor)
        
        value = value[0].cpu().item()
        return value

    def _backup(self, node: MCTSNode, value: float):
        while node is not None:
            node.visit_count += 1
            node.value_sum += value if node.parent is None or node.parent.player == node.player else -value
            node = node.parent

    def _get_visit_counts(self, root: MCTSNode, num_actions: int) -> np.ndarray:
        visit_counts = np.zeros(num_actions)
        for action, child in root.children.items():
            visit_counts[action] = child.visit_count
        return visit_counts


class HeuristicMCTS:
    def __init__(self, network, device: str = None):
        self.mcts = MCTS(network, device)
        self.network = network
        self.device = device or config.DEVICE

    def get_action(self, env: GobangEnv, num_simulations: int, 
                   use_heuristic: bool = True, temperature: float = 1.0) -> int:
        policy, _ = self.mcts.search(env, num_simulations, use_heuristic, temperature)
        action = np.random.choice(len(policy), p=policy)
        return action

    def get_policy(self, env: GobangEnv, num_simulations: int,
                   use_heuristic: bool = True, temperature: float = 1.0) -> np.ndarray:
        policy, _ = self.mcts.search(env, num_simulations, use_heuristic, temperature)
        return policy

    def evaluate(self, env: GobangEnv, num_simulations: int = 50) -> float:
        _, value = self.mcts.search(env, num_simulations, use_heuristic=False, temperature=1.0)
        return value


class PureMCTS:
    def __init__(self, network, num_simulations: int = 100):
        self.network = network
        self.num_simulations = num_simulations
        self.mcts = MCTS(network)

    def get_action(self, env: GobangEnv) -> int:
        policy = self.get_policy(env)
        return np.random.choice(len(policy), p=policy)

    def get_policy(self, env: GobangEnv) -> np.ndarray:
        policy, _ = self.mcts.search(env, self.num_simulations, use_heuristic=False, temperature=0.1)
        return policy

    def get_value(self, env: GobangEnv) -> float:
        _, value = self.mcts.search(env, self.num_simulations, use_heuristic=False, temperature=1.0)
        return value


def batch_mcts_search(states: List[np.ndarray], network, num_simulations: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    policies = []
    values = []
    
    batch_size = 16
    for i in range(0, len(states), batch_size):
        batch_states = states[i:i + batch_size]
        batch_policies = []
        batch_values = []
        
        for state in batch_states:
            env = GobangEnv()
            env.board = state[0] + 2 * state[1]
            env.board = (env.board != 0).astype(np.int8) * np.where(state[0] == 1, 1, np.where(state[1] == 1, 2, 0))
            
            if state[2].max() == 1:
                current_player = BLACK
            else:
                current_player = WHITE
            
            if np.any(state[0]):
                current_player = WHITE if state[0].sum() > state[1].sum() else BLACK
            
            env.current_player = current_player
            
            mcts = MCTS(network)
            policy, value = mcts.search(env, num_simulations, use_heuristic=False, temperature=0.1)
            batch_policies.append(policy)
            batch_values.append([value])
        
        policies.extend(batch_policies)
        values.extend(batch_values)
    
    return np.array(policies), np.array(values)
