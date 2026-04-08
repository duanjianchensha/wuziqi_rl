#!/usr/bin/env python
"""
Full Training - 全量训练脚本
Stage 1: Round 1-30 (50 games, 50 sims)
Stage 2: Round 31-60 (100 games, 100 sims)
Stage 3: Round 61-160 (200 games, 200 sims)
"""
import sys
import os
import time
sys.path.insert(0, '/mnt/e/wuziqi')

import torch
import numpy as np

from gobang_rl.config import config
from gobang_rl.model.network import GobangNet
from gobang_rl.training.buffer import PriorityBuffer
from gobang_rl.training.trainer import Trainer, TrainingStats
from gobang_rl.training.pretrain import pretrain_network
from gobang_rl.training.self_play import SelfPlayExecutor, collect_training_data, print_game_summary


def load_or_create_network():
    """加载已有模型或创建新模型"""
    best_path = os.path.join(config.MODEL_DIR, "best_model.pt")
    pretrained_path = os.path.join(config.MODEL_DIR, "pretrained_model.pt")
    
    network = GobangNet()
    
    if os.path.exists(best_path):
        print(f"Loading existing model from {best_path}")
        network.load_state_dict(torch.load(best_path, map_location=config.DEVICE))
    elif os.path.exists(pretrained_path):
        print(f"Loading pretrained model from {pretrained_path}")
        network.load_state_dict(torch.load(pretrained_path, map_location=config.DEVICE))
    else:
        print("Creating new network")
    
    return network


def train_full():
    start_time = time.time()
    
    print("="*60)
    print("GOBANG RL FULL TRAINING - ALPHAZERO STYLE")
    print("="*60)
    print(f"Device: {config.DEVICE}")
    print(f"Total rounds: {config.TRAIN_STAGE1_ROUNDS + config.TRAIN_STAGE2_ROUNDS + config.TRAIN_STAGE3_ROUNDS}")
    print(f"Stage 1: Rounds 1-{config.TRAIN_STAGE1_ROUNDS} (Heuristic, {config.GAMES_PER_ROUND_STAGE1} games)")
    print(f"Stage 2: Rounds {config.TRAIN_STAGE1_ROUNDS+1}-{config.TRAIN_STAGE1_ROUNDS + config.TRAIN_STAGE2_ROUNDS} (Heuristic, {config.GAMES_PER_ROUND_STAGE2} games)")
    print(f"Stage 3: Rounds {config.TRAIN_STAGE1_ROUNDS + config.TRAIN_STAGE2_ROUNDS+1}-{config.TRAIN_STAGE1_ROUNDS + config.TRAIN_STAGE2_ROUNDS + config.TRAIN_STAGE3_ROUNDS} (MCTS from round {config.MCTS_START_ROUND}, {config.GAMES_PER_ROUND_STAGE3} games)")
    print("="*60)
    
    # 加载或创建网络
    network = load_or_create_network()
    print(f"Network: {sum(p.numel() for p in network.parameters()):,} parameters")
    
    # 检查是否需要预训练
    pretrained_path = os.path.join(config.MODEL_DIR, "pretrained_model.pt")
    if not os.path.exists(pretrained_path):
        print("\n" + "="*60)
        print("STAGE 0: PRETRAINING (500 heuristic games)")
        print("="*60)
        result = pretrain_network(network, num_games=500, epochs=2)
        print(f"Pretraining: {result['num_samples']} samples, "
              f"final_loss={result['final_loss']:.4f}, "
              f"time={result['training_time']:.1f}s")
        
        save_path = os.path.join(config.MODEL_DIR, "pretrained_model.pt")
        torch.save(network.state_dict(), save_path)
        print(f"Pretrained model saved: {save_path}")
    
    # 设置训练
    buffer = PriorityBuffer(capacity=500000)
    trainer = Trainer(network, buffer)
    executor = SelfPlayExecutor(network)
    stats = TrainingStats()
    
    best_loss = float('inf')
    start_round = 1
    
    # 检查是否有 checkpoint 可以恢复
    checkpoints = sorted([f for f in os.listdir(config.CHECKPOINT_DIR) if f.endswith('.pt')])
    if checkpoints:
        latest = checkpoints[-1]
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, latest)
        trainer.load_checkpoint(checkpoint_path)
        start_round = int(latest.split('_')[-1].split('.')[0]) + 1
        print(f"Resuming from round {start_round}")
    
    total_rounds = config.TRAIN_STAGE1_ROUNDS + config.TRAIN_STAGE2_ROUNDS + config.TRAIN_STAGE3_ROUNDS
    
    print("\n" + "="*60)
    print(f"STARTING RL TRAINING (Rounds {start_round}-{total_rounds})")
    print("="*60)
    
    try:
        for round_num in range(start_round, total_rounds + 1):
            round_start_time = time.time()
            stage = config.get_stage(round_num)
            num_games = config.get_games_per_round(stage)
            num_sims = config.get_mcts_sims(stage)
            use_mcts = round_num >= config.MCTS_START_ROUND
            
            print(f"\n{'='*60}")
            print(f"ROUND {round_num}/{total_rounds} (Stage {stage}, {num_games} games, {num_sims} sims, {'MCTS' if use_mcts else 'Heuristic'})")
            print("="*60)
            
            # 自我对弈
            games = executor.execute_round(
                num_games=num_games,
                num_simulations=num_sims,
                stage=stage,
                game_offset=(round_num - 1) * num_games,
                use_mcts=use_mcts
            )[0]
            
            print_game_summary(games)
            
            # 收集数据
            states, policies, values = collect_training_data(games)
            buffer.add_game(states, policies, values, game_id=round_num)
            print(f"Buffer size: {len(buffer)}")
            
            # 训练
            losses = trainer.update(batch_size=config.BATCH_SIZE)
            
            elapsed = time.time() - round_start_time
            
            print(f"Losses: policy={losses['policy_loss']:.4f}, "
                  f"value={losses['value_loss']:.4f}, "
                  f"total={losses['total_loss']:.4f}, "
                  f"lr={losses['lr']:.6f}")
            print(f"Time: {elapsed:.1f}s")
            
            # 保存最佳模型
            if losses['total_loss'] < best_loss:
                best_loss = losses['total_loss']
                best_path = os.path.join(config.MODEL_DIR, "best_model.pt")
                torch.save(network.state_dict(), best_path)
                print(f"New best model saved (loss={best_loss:.4f})")
            
            # 定期保存 checkpoint
            if round_num % config.CHECKPOINT_INTERVAL == 0:
                checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"model_round_{round_num:03d}.pt")
                trainer.save_checkpoint(checkpoint_path)
            
            # 定期保存 snapshot
            if round_num % config.SNAPSHOT_INTERVAL == 0:
                snapshot_path = os.path.join(config.SNAPSHOT_DIR, f"snapshot_{round_num}.pt")
                torch.save(network.state_dict(), snapshot_path)
                print(f"Snapshot saved: {snapshot_path}")
            
            # 定期打印统计
            if round_num % 5 == 0:
                stats.update_game_stats(games)
                stats.update_training_stats(losses)
                stats.print_summary()
            
            # 总体进度
            total_elapsed = time.time() - start_time
            avg_time_per_round = total_elapsed / (round_num - start_round + 1)
            estimated_remaining = avg_time_per_round * (total_rounds - round_num)
            print(f"\nProgress: {round_num}/{total_rounds} ({100*round_num/total_rounds:.1f}%)")
            print(f"Elapsed: {total_elapsed/3600:.1f}h, Est. remaining: {estimated_remaining/3600:.1f}h")
    
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    
    finally:
        executor.shutdown()
        
        # 保存最终模型
        final_path = os.path.join(config.MODEL_DIR, "final_model.pt")
        torch.save(network.state_dict(), final_path)
        print(f"\nFinal model saved: {final_path}")
        
        total_time = time.time() - start_time
        print(f"\nTotal training time: {total_time/3600:.2f} hours")
        print("\nTraining completed!")


if __name__ == "__main__":
    train_full()
