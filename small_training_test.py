#!/usr/bin/env python
"""
Small Training Test - 小规模训练测试
用于在全面训练前发现潜在问题
"""
import sys
import os
import time
import numpy as np
import torch

sys.path.insert(0, '/mnt/e/wuziqi')

from gobang_rl.config import config
from gobang_rl.model.network import GobangNet
from gobang_rl.training.buffer import PriorityBuffer
from gobang_rl.training.trainer import Trainer
from gobang_rl.training.self_play import HeuristicSelfPlay, collect_training_data


def check_model_output_diversity(network, num_tests=5):
    """检查模型输出的多样性"""
    print("\n" + "="*60)
    print("MODEL OUTPUT DIVERSITY TEST")
    print("="*60)
    
    network.eval()
    
    results = []
    for i in range(num_tests):
        board = np.zeros((4, config.BOARD_SIZE, config.BOARD_SIZE), dtype=np.float32)
        board[0] = np.random.choice([0, 1, 2], (config.BOARD_SIZE, config.BOARD_SIZE), p=[0.9, 0.05, 0.05])
        board[1] = (board[0] == 2).astype(np.float32)
        board[2, 7, 7] = 1
        board[3, 7, 7] = 1
        
        with torch.no_grad():
            x = torch.from_numpy(board).unsqueeze(0).float()
            policy, value = network(x)
        
        policy = policy.squeeze().numpy()
        max_prob = policy.max()
        entropy = -np.sum(policy * np.log(policy + 1e-8))
        
        results.append({
            'max_prob': max_prob,
            'entropy': entropy,
            'top_actions': np.argsort(policy)[-5:][::-1]
        })
        
        print(f"Test {i+1}: max_prob={max_prob:.4f}, entropy={entropy:.4f}")
        print(f"  Top 5 actions: {results[-1]['top_actions']} (probs: {policy[results[-1]['top_actions']]})")
    
    avg_max_prob = np.mean([r['max_prob'] for r in results])
    avg_entropy = np.mean([r['entropy'] for r in results])
    
    print(f"\nAverage: max_prob={avg_max_prob:.4f}, entropy={avg_entropy:.4f}")
    
    if avg_max_prob > 0.9:
        print("  WARNING: Model is too deterministic (nearly one-hot output)")
    if avg_entropy < 0.5:
        print("  WARNING: Policy entropy is very low")
    
    return results


def check_value_prediction(network):
    """检查价值预测是否随棋局状态变化"""
    print("\n" + "="*60)
    print("VALUE PREDICTION TEST")
    print("="*60)
    
    network.eval()
    
    test_cases = []
    
    board1 = np.zeros((4, config.BOARD_SIZE, config.BOARD_SIZE), dtype=np.float32)
    board1[0, 7, 7] = 1
    board1[1, 7, 8] = 2
    test_cases.append(('Early game - black center', board1))
    
    board2 = np.zeros((4, config.BOARD_SIZE, config.BOARD_SIZE), dtype=np.float32)
    for i in range(4):
        board2[0, 7, 7+i] = 1
    test_cases.append(('Black has 4 in row', board2))
    
    board3 = np.zeros((4, config.BOARD_SIZE, config.BOARD_SIZE), dtype=np.float32)
    for i in range(4):
        board3[0, 7, 7+i] = 1
    board3[1, 6, 7] = 2
    test_cases.append(('Black blocked at 6,7', board3))
    
    with torch.no_grad():
        for name, board in test_cases:
            x = torch.from_numpy(board).unsqueeze(0).float()
            _, value = network(x)
            value = value.item()
            print(f"{name}: value={value:.4f}")
    
    return test_cases


def check_training_data_quality(games):
    """检查训练数据的质量"""
    print("\n" + "="*60)
    print("TRAINING DATA QUALITY TEST")
    print("="*60)
    
    states, policies, values = collect_training_data(games)
    
    print(f"Total samples: {len(states)}")
    
    policy_entropies = []
    one_hot_count = 0
    
    for i, policy in enumerate(policies[:100]):
        entropy = -np.sum(policy * np.log(policy + 1e-8))
        policy_entropies.append(entropy)
        
        max_prob = policy.max()
        if max_prob > 0.99:
            one_hot_count += 1
    
    avg_entropy = np.mean(policy_entropies)
    print(f"Average policy entropy (first 100): {avg_entropy:.4f}")
    print(f"One-hot policies: {one_hot_count}/100")
    
    unique_actions = len(set(np.argmax(policies[i]) for i in range(len(policies))))
    print(f"Unique actions in policies: {unique_actions}")
    
    if avg_entropy < 0.5:
        print("  WARNING: Policies are nearly one-hot (model may be learning deterministic policies)")
    if one_hot_count > 90:
        print("  WARNING: Almost all policies are one-hot - this is expected if using one-hot encoding from collect_training_data")
    
    value_counts = {
        'win(1)': sum(1 for v in values if v == 1),
        'lose(-1)': sum(1 for v in values if v == -1),
        'draw(0)': sum(1 for v in values if v == 0),
        'other': sum(1 for v in values if v not in [1, -1, 0])
    }
    print(f"Value distribution: {value_counts}")
    
    return states, policies, values


def run_small_training(num_games=20, num_updates=5, batch_size=32):
    """运行小规模训练测试"""
    print("\n" + "="*60)
    print("SMALL TRAINING TEST")
    print("="*60)
    print(f"Games: {num_games}, Updates: {num_updates}, Batch size: {batch_size}")
    
    network = GobangNet()
    print(f"Network: {sum(p.numel() for p in network.parameters()):,} parameters")
    
    buffer = PriorityBuffer(capacity=10000)
    trainer = Trainer(network, buffer)
    
    losses_history = []
    
    for round_num in range(1, num_updates + 1):
        print(f"\n--- Round {round_num}/{num_updates} ---")
        
        games = HeuristicSelfPlay.generate_dataset(num_games)
        
        states, policies, values = collect_training_data(games)
        buffer.add_game(states, policies, values, game_id=round_num)
        print(f"Buffer size: {len(buffer)}")
        
        losses = trainer.update(batch_size=batch_size)
        losses_history.append(losses)
        
        print(f"Policy loss: {losses['policy_loss']:.4f}, Value loss: {losses['value_loss']:.4f}, Total: {losses['total_loss']:.4f}")
        print(f"LR: {losses['lr']:.6f}")
        
        if len(losses_history) >= 2:
            trend = losses['total_loss'] - losses_history[-2]['total_loss']
            print(f"Loss trend: {'+' if trend > 0 else ''}{trend:.4f}")
    
    print("\n--- Loss Summary ---")
    for i, l in enumerate(losses_history):
        print(f"Round {i+1}: total={l['total_loss']:.4f}, policy={l['policy_loss']:.4f}, value={l['value_loss']:.4f}")
    
    if len(losses_history) >= 2:
        initial_loss = losses_history[0]['total_loss']
        final_loss = losses_history[-1]['total_loss']
        change = (final_loss - initial_loss) / initial_loss * 100
        print(f"\nLoss change: {change:+.1f}%")
        
        if change > 20:
            print("  WARNING: Loss increased significantly - possible bug!")
        elif change > 0:
            print("  WARNING: Loss increased slightly")
        else:
            print("  OK: Loss decreased or stable")
    
    return network, losses_history


def main():
    print("="*60)
    print("GOBANG RL SMALL TRAINING TEST")
    print("="*60)
    
    start_time = time.time()
    
    print("\n[1/5] Generating heuristic self-play games...")
    games = HeuristicSelfPlay.generate_dataset(20)
    print(f"Generated {len(games)} games")
    
    black_wins = sum(1 for g in games if g.winner == 1)
    white_wins = sum(1 for g in games if g.winner == 2)
    draws = sum(1 for g in games if g.winner is None)
    print(f"Results: Black={black_wins}, White={white_wins}, Draw={draws}")
    
    print("\n[2/5] Checking training data quality...")
    states, policies, values = check_training_data_quality(games)
    
    print("\n[3/5] Creating new network for training...")
    network = GobangNet()
    
    print("\n[4/5] Running small training...")
    network, losses_history = run_small_training(num_games=20, num_updates=5)
    
    print("\n[5/5] Checking model output after training...")
    check_model_output_diversity(network, num_tests=3)
    
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Test completed in {elapsed:.1f}s")
    print("="*60)


if __name__ == "__main__":
    main()