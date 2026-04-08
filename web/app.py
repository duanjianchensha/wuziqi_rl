"""
Flask Web Application for Gobang Human vs AI Game
"""
import os
import sys
import numpy as np
import torch
from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from gobang_rl.config import config
from gobang_rl.model.network import GobangNet
from gobang_rl.model.mcts import MCTS
from gobang_rl.env.gobang_env import GobangEnv

app = Flask(__name__)

BLACK = 1
WHITE = 2
EMPTY = 0


class GameState:
    def __init__(self):
        self.env = GobangEnv()
        self.network = None
        self.mcts = None
        self.player_color = BLACK
        self.current_turn = BLACK
        self.game_over = False
        self.winner = None
        self.last_action = None
        self.policy_history = []

    def reset(self):
        self.env = GobangEnv()
        self.current_turn = BLACK
        self.game_over = False
        self.winner = None
        self.last_action = None
        self.policy_history = []

    def set_network(self, network):
        self.network = network
        self.mcts = MCTS(network)

    def make_move(self, row: int, col: int) -> bool:
        if self.game_over:
            return False
        
        action = row * config.BOARD_SIZE + col
        
        if self.env.board[row, col] != EMPTY:
            return False
        
        if self.current_turn != self.player_color:
            return False
        
        self.env.move(action)
        self.last_action = action
        self.current_turn = WHITE if self.current_turn == BLACK else BLACK
        
        if self.env.game_over:
            self.game_over = True
            self.winner = self.env.get_winner()
        
        return True

    def ai_move(self, num_simulations: int = 200) -> tuple:
        if self.game_over:
            return None, None, None
        
        # AI moves on its turn (whatever color that is)
        # This should be called when it's NOT the human's turn
        if self.player_color == BLACK and self.current_turn != WHITE:
            return None, None, None
        if self.player_color == WHITE and self.current_turn != BLACK:
            return None, None, None
        
        policy, _ = self.mcts.search(
            self.env, num_simulations, use_heuristic=False, temperature=0.1
        )
        
        self.policy_history.append(policy)
        
        action = np.argmax(policy)
        row, col = self.env.get_coord_from_action(action)
        
        self.env.move(action)
        self.last_action = action
        self.current_turn = BLACK if self.player_color == BLACK else WHITE
        
        if self.env.game_over:
            self.game_over = True
            self.winner = self.env.get_winner()
        
        return row, col, policy

    def get_state(self) -> dict:
        board_state = []
        for r in range(config.BOARD_SIZE):
            row = []
            for c in range(config.BOARD_SIZE):
                cell = self.env.board[r, c]
                if cell == BLACK:
                    row.append('black')
                elif cell == WHITE:
                    row.append('white')
                else:
                    row.append('empty')
            board_state.append(row)
        
        last_move_tuple = self.env.get_coord_from_action(self.last_action) if self.last_action is not None else None
        if last_move_tuple is not None:
            last_move_tuple = (int(last_move_tuple[0]), int(last_move_tuple[1]))
        
        return {
            'board': board_state,
            'current_turn': 'black' if self.current_turn == BLACK else 'white',
            'game_over': bool(self.game_over),
            'winner': 'black' if self.winner == BLACK else ('white' if self.winner == WHITE else None),
            'last_move': last_move_tuple,
            'player_color': 'black' if self.player_color == BLACK else 'white'
        }

    def get_last_policy(self) -> np.ndarray:
        if self.policy_history:
            return self.policy_history[-1]
        return np.zeros(config.NUM_ACTIONS)


game_state = GameState()


def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'final_model.pt')
    
    if not os.path.exists(model_path):
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pt')
    
    if not os.path.exists(model_path):
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'pretrained_model.pt')
    
    if not os.path.exists(model_path):
        print("No trained model found. Using random initialization.")
        network = GobangNet().to(config.DEVICE)
    else:
        print(f"Loading model from {model_path}")
        network = GobangNet().to(config.DEVICE)
        checkpoint = torch.load(model_path, map_location=config.DEVICE)
        if 'network_state_dict' in checkpoint:
            network.load_state_dict(checkpoint['network_state_dict'])
        else:
            network.load_state_dict(checkpoint)
    
    network.eval()
    game_state.set_network(network)
    print("Model loaded successfully")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/reset', methods=['POST'])
def reset_game():
    game_state.reset()
    return jsonify({'status': 'ok', 'state': game_state.get_state()})


@app.route('/api/set_color', methods=['POST'])
def set_color():
    data = request.get_json()
    color = data.get('color', 'black')
    game_state.player_color = BLACK if color == 'black' else WHITE
    game_state.current_turn = BLACK  # Black always moves first
    return jsonify({'status': 'ok', 'player_color': color})


@app.route('/api/state', methods=['GET'])
def get_state():
    return jsonify(game_state.get_state())


@app.route('/api/move', methods=['POST'])
def make_move():
    data = request.get_json()
    row = data.get('row')
    col = data.get('col')
    
    if row is None or col is None:
        return jsonify({'status': 'error', 'message': 'Invalid coordinates'}), 400
    
    success = game_state.make_move(row, col)
    
    if not success:
        return jsonify({'status': 'error', 'message': 'Invalid move'}), 400
    
    response = {
        'status': 'ok',
        'state': game_state.get_state()
    }
    
    if not game_state.game_over:
        ai_row, ai_col, policy = game_state.ai_move(num_simulations=50)
        
        if ai_row is not None:
            response['ai_move'] = {'row': int(ai_row), 'col': int(ai_col)}
            response['ai_policy'] = [float(x) for x in policy]
            response['state'] = game_state.get_state()
    
    return jsonify(response)


@app.route('/api/policy', methods=['GET'])
def get_policy():
    num_simulations = request.args.get('sims', 200, type=int)
    
    if game_state.game_over or game_state.current_turn != WHITE:
        return jsonify({'status': 'error', 'message': 'AI not thinking'}), 400
    
    policy, value = game_state.mcts.search(
        game_state.env, num_simulations, use_heuristic=False, temperature=0.1
    )
    
    return jsonify({
        'status': 'ok',
        'policy': [float(x) for x in policy],
        'value': float(value)
    })


@app.route('/api/undo', methods=['POST'])
def undo_move():
    if len(game_state.env.history) < 2:
        return jsonify({'status': 'error', 'message': 'Cannot undo'}), 400
    
    game_state.env.undo()
    game_state.env.undo()
    
    if game_state.policy_history:
        game_state.policy_history.pop()
    
    return jsonify({'status': 'ok', 'state': game_state.get_state()})


@app.route('/api/ai_move', methods=['POST'])
def ai_move():
    if game_state.game_over:
        return jsonify({'status': 'error', 'message': 'Game over'}), 400
    
    num_sims = request.args.get('sims', 50, type=int)
    ai_row, ai_col, policy = game_state.ai_move(num_simulations=num_sims)
    
    if ai_row is not None:
        return jsonify({
            'status': 'ok',
            'ai_move': {'row': int(ai_row), 'col': int(ai_col)},
            'ai_policy': [float(x) for x in policy],
            'state': game_state.get_state()
        })
    return jsonify({'status': 'error', 'message': 'AI cannot move'}), 400


def create_app():
    load_model()
    return app


if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
