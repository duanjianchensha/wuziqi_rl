"""
Gobang RL Training - Main Entry Point
"""
import os
import sys
import time
import torch
import numpy as np
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from gobang_rl.model.network import GobangNet
from gobang_rl.training.buffer import PriorityBuffer
from gobang_rl.training.trainer import Trainer, TrainingStats
from gobang_rl.training.self_play import SelfPlayExecutor, collect_training_data, print_game_summary
from gobang_rl.training.pretrain import pretrain_network
from gobang_rl.utils.evaluation import Evaluator
from gobang_rl.model.opponent import OpponentSelector, load_opponent_model
from gobang_rl.utils.efficiency_logger import EfficiencyLogger


def setup_directories():
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
    print(f"Directories created: {config.MODEL_DIR}")


def create_network() -> GobangNet:
    device = config.get_device()
    network = GobangNet().to(device)
    print(f"Network created with {sum(p.numel() for p in network.parameters()):,} parameters on {device}")
    return network


def pretrain(network: GobangNet, num_games: int = 10000, augment_per_sample: int = 8) -> dict:
    print("\n" + "="*60)
    print("STAGE 0: PRETRAINING (HEURISTIC DATA)")
    print("="*60)
    result = pretrain_network(network, num_games=num_games, epochs=config.PRETRAIN_EPOCHS, 
                             augment_per_sample=augment_per_sample)
    print(f"Pretraining completed in {result['training_time']:.1f}s")
    return result


def train_round(network: GobangNet, buffer: PriorityBuffer, trainer: Trainer,
                executor: SelfPlayExecutor, round_num: int, stage: int,
                efficiency_logger=None) -> dict:
    stage = config.get_stage(round_num)
    num_games = config.get_games_per_round(stage)
    num_sims = config.get_mcts_sims(stage)
    
    print(f"\n{'='*60}")
    print(f"ROUND {round_num} (Stage {stage}, {num_games} games, {num_sims} sims)")
    print("="*60)
    
    round_start = time.time()
    self_play_start = time.time()
    
    games, game_offset = executor.execute_round(
        num_games=num_games,
        num_simulations=num_sims,
        stage=stage,
        game_offset=round_num * num_games,
        use_mcts=round_num >= config.MCTS_START_ROUND
    )
    
    self_play_time = time.time() - self_play_start
    
    print_game_summary(games)
    
    collect_start = time.time()
    states, policies, values = collect_training_data(games)
    collect_time = time.time() - collect_start
    
    samples_generated = len(states)
    
    buffer.add_game(states, policies, values, game_id=round_num)
    
    print(f"Buffer size: {len(buffer)}")
    
    train_start = time.time()
    losses = trainer.update(batch_size=config.BATCH_SIZE)
    train_time = time.time() - train_start
    
    checkpoint_start = time.time()
    checkpoint_time = 0.0
    
    elapsed = time.time() - round_start
    
    if efficiency_logger:
        metrics = {
            'round': round_num,
            'stage': stage,
            'num_games': num_games,
            'num_sims': num_sims,
            'self_play_time_sec': round(self_play_time, 3),
            'collect_time_sec': round(collect_time, 3),
            'train_time_sec': round(train_time, 3),
            'checkpoint_time_sec': round(checkpoint_time, 3),
            'round_total_time_sec': round(elapsed, 3),
            'samples_generated': samples_generated,
            'samples_per_sec': round(samples_generated / max(0.001, elapsed), 1),
            'lr': losses.get('lr', 0),
            'policy_loss': round(losses.get('policy_loss', 0), 6),
            'value_loss': round(losses.get('value_loss', 0), 6),
            'total_loss': round(losses.get('total_loss', 0), 6)
        }
        efficiency_logger.log(metrics)
    
    return {
        'round': round_num,
        'stage': stage,
        'games': games,
        'buffer_size': len(buffer),
        'losses': losses,
        'time': elapsed,
        'self_play_time': self_play_time,
        'collect_time': collect_time,
        'train_time': train_time,
        'samples_generated': samples_generated
    }


def save_checkpoint(network: GobangNet, trainer: Trainer, round_num: int):
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"model_round_{round_num:03d}.pt")
    trainer.save_checkpoint(checkpoint_path)
    
    best_path = os.path.join(config.MODEL_DIR, "best_model.pt")
    torch.save(network.state_dict(), best_path)


def save_snapshot(network: GobangNet, round_num: int):
    snapshot_path = os.path.join(config.SNAPSHOT_DIR, f"snapshot_{round_num}.pt")
    torch.save(network.state_dict(), snapshot_path)
    print(f"Snapshot saved: {snapshot_path}")


def load_latest_checkpoint(network: GobangNet, trainer: Optional[Trainer] = None) -> int:
    checkpoints = sorted([f for f in os.listdir(config.CHECKPOINT_DIR) if f.endswith('.pt')])
    
    if not checkpoints:
        return 0
    
    latest = checkpoints[-1]
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, latest)
    
    if trainer is not None:
        trainer.load_checkpoint(checkpoint_path)
    else:
        network.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE))
    
    round_num = int(latest.split('_')[-1].split('.')[0])
    print(f"Loaded checkpoint from round {round_num}")
    return round_num


def train(network: GobangNet, start_round: int = 0, total_rounds: int = 100,
            trainer: Optional[Trainer] = None, buffer: Optional[PriorityBuffer] = None,
            efficiency_logger=None):
    if trainer is None or buffer is None:
        buffer = PriorityBuffer(capacity=500000)
        trainer = Trainer(network, buffer)
    executor = SelfPlayExecutor(network)
    
    stats = TrainingStats()
    
    best_loss = float('inf')
    
    try:
        for round_num in range(start_round + 1, total_rounds + 1):
            result = train_round(network, buffer, trainer, executor, round_num, 
                                config.get_stage(round_num), efficiency_logger)
            
            stats.update_game_stats(result['games'])
            stats.update_training_stats(result['losses'])
            
            checkpoint_start = time.time()
            checkpoint_saved_this_round = False
            
            if result['losses']['total_loss'] < best_loss:
                best_loss = result['losses']['total_loss']
                save_checkpoint(network, trainer, round_num)
                checkpoint_saved_this_round = True
            
            if round_num % config.SNAPSHOT_INTERVAL == 0:
                save_snapshot(network, round_num)
            
            if round_num % 5 == 0:
                stats.print_summary()
            
            if round_num % config.CHECKPOINT_INTERVAL == 0 and not checkpoint_saved_this_round:
                save_checkpoint(network, trainer, round_num)
            
            checkpoint_time = time.time() - checkpoint_start
            
            if efficiency_logger and checkpoint_time > 0:
                recent = efficiency_logger.get_recent_metrics(1)
                if recent:
                    recent[0]['checkpoint_time_sec'] = round(checkpoint_time, 3)
    
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    finally:
        executor.shutdown()
        print("\nTraining completed!")
        
        final_path = os.path.join(config.MODEL_DIR, "final_model.pt")
        torch.save(network.state_dict(), final_path)
        print(f"Final model saved: {final_path}")
    
    return stats


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Gobang RL Training')
    parser.add_argument('--mode', type=int, choices=[1, 2, 3], default=None,
                        help='1: Pretrain only, 2: Full training, 3: Continue from checkpoint')
    parser.add_argument('--pretrain-games', type=int, default=10000,
                        help='Number of games for pretraining')
    args = parser.parse_args()
    
    print("="*60)
    print("GOBANG RL TRAINING - ALPHAZERO STYLE")
    print("="*60)
    
    setup_directories()
    
    network = create_network()
    
    mode = args.mode
    if mode is None:
        mode = input("\nSelect mode:\n1. Pretrain only (10k games)\n2. Full training (pretrain + RL)\n3. Continue training from checkpoint\nChoice: ").strip()
        mode = int(mode)
    
    if mode == 1:
        pretrain(network, num_games=args.pretrain_games)
        save_path = os.path.join(config.MODEL_DIR, "pretrained_model.pt")
        torch.save(network.state_dict(), save_path)
        print(f"Pretrained model saved: {save_path}")
    
    elif mode == 2:
        pretrain(network, num_games=args.pretrain_games)
        save_path = os.path.join(config.MODEL_DIR, "pretrained_model.pt")
        torch.save(network.state_dict(), save_path)
        total_rounds = config.TRAIN_STAGE1_ROUNDS + config.TRAIN_STAGE2_ROUNDS + config.TRAIN_STAGE3_ROUNDS
        efficiency_logger = EfficiencyLogger()
        train(network, start_round=0, total_rounds=total_rounds, efficiency_logger=efficiency_logger)
    
    elif mode == 3:
        buffer = PriorityBuffer(capacity=500000)
        trainer = Trainer(network, buffer)
        start_round = load_latest_checkpoint(network, trainer)
        total_target = config.TRAIN_STAGE1_ROUNDS + config.TRAIN_STAGE2_ROUNDS + config.TRAIN_STAGE3_ROUNDS
        efficiency_logger = EfficiencyLogger()
        train(network, start_round=start_round, total_rounds=total_target,
              trainer=trainer, buffer=buffer, efficiency_logger=efficiency_logger)


if __name__ == "__main__":
    main()
