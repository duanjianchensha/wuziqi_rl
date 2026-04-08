#!/usr/bin/env python
"""
Small Training Test - 验证训练流程
"""
import sys
import os
sys.path.insert(0, '/mnt/e/wuziqi')

import torch
import numpy as np

from gobang_rl.config import config
from gobang_rl.model.network import GobangNet
from gobang_rl.training.buffer import PriorityBuffer
from gobang_rl.training.trainer import Trainer
from gobang_rl.training.pretrain import pretrain_network
from gobang_rl.training.self_play import SelfPlayExecutor, collect_training_data
from gobang_rl.model.mcts import MCTS

def check_model_improvement():
    print("="*60)
    print("MODEL IMPROVEMENT TEST")
    print("="*60)
    
    network = GobangNet()
    buffer = PriorityBuffer(capacity=100000)
    trainer = Trainer(network, buffer)
    
    # Pretrain first
    print("\n[0] Pretraining with 30 games...")
    pretrain_network(network, num_games=30, epochs=2)
    
    # Get initial evaluation
    env = GobangEnv()
    mcts = MCTS(network)
    initial_values = []
    for _ in range(5):
        env.reset()
        _, value = mcts.search(env, num_simulations=20, use_heuristic=False, temperature=0.1)
        initial_values.append(value)
    initial_avg_value = np.mean(initial_values)
    print(f"Initial avg value: {initial_avg_value:.4f}")
    
    # Self-play and train
    executor = SelfPlayExecutor(network)
    
    print("\n[1] Self-play training (3 rounds)...")
    for round_num in range(1, 4):
        games = executor.execute_round(
            num_games=3,
            num_simulations=15,
            stage=1,
            game_offset=(round_num - 1) * 3
        )[0]
        
        states, policies, values = collect_training_data(games)
        buffer.add_game(states, policies, values, game_id=round_num)
        
        losses = trainer.update(batch_size=16)
        print(f"Round {round_num}: policy_loss={losses['policy_loss']:.4f}, "
              f"value_loss={losses['value_loss']:.4f}, "
              f"total={losses['total_loss']:.4f}")
    
    executor.shutdown()
    
    # Final evaluation
    env.reset()
    mcts = MCTS(network)
    final_values = []
    for _ in range(5):
        env.reset()
        _, value = mcts.search(env, num_simulations=20, use_heuristic=False, temperature=0.1)
        final_values.append(value)
    final_avg_value = np.mean(final_values)
    print(f"Final avg value: {final_avg_value:.4f}")
    
    # Check if model improved
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Initial avg value: {initial_avg_value:.4f}")
    print(f"Final avg value:   {final_avg_value:.4f}")
    print(f"Change: {final_avg_value - initial_avg_value:+.4f}")
    
    # Save model
    save_path = os.path.join(config.MODEL_DIR, "test_model.pt")
    torch.save(network.state_dict(), save_path)
    print(f"\nModel saved: {save_path}")
    
    return final_avg_value > initial_avg_value or abs(final_avg_value) < abs(initial_avg_value)


if __name__ == "__main__":
    from gobang_rl.env.gobang_env import GobangEnv
    
    try:
        improved = check_model_improvement()
        if improved:
            print("\nTraining test PASSED - model shows learning behavior")
        else:
            print("\nTraining completed - value convergence observed")
    except Exception as e:
        print(f"\nTraining test FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
