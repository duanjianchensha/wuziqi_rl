"""
完整的预训练流程
1. 生成启发式对局数据存到磁盘
2. 使用 DataLoader + 在线增强训练
3. 多 epoch 充分利用数据
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import os
import sys

sys.path.insert(0, '/mnt/e/wuziqi')

from gobang_rl.config import config
from gobang_rl.model.network import GobangNet, create_network
from gobang_rl.data.pretrain_dataset import generate_pretrain_data, create_pretrain_dataloader


def train_pretrain(network, num_games: int = 20000, epochs: int = 10, 
                    batch_size: int = 256, augment_per_sample: int = 4,
                    num_workers: int = 4, data_dir: str = None):
    if data_dir is None:
        data_dir = '/mnt/e/wuziqi/gobang_rl/data/pretrain_full'

    print("="*60)
    print("PRETRAINING WITH DISK-BASED DATA + ONLINE AUGMENTATION")
    print("="*60)

    print(f"\n[1/3] Generating {num_games} games of heuristic data...")
    start_time = time.time()
    num_parts = generate_pretrain_data(num_games, data_dir, verbose=True)
    gen_time = time.time() - start_time
    print(f"Data generation completed in {gen_time:.1f}s ({num_parts} files)")

    print(f"\n[2/3] Creating DataLoader (batch_size={batch_size}, augment_per_sample={augment_per_sample})...")
    loader = create_pretrain_dataloader(
        data_dir, 
        batch_size=batch_size,
        augment_per_sample=augment_per_sample,
        num_workers=num_workers
    )
    print(f"Dataset size: {len(loader.dataset)} samples")
    print(f"Batches per epoch: {len(loader)}")

    print(f"\n[3/3] Training for {epochs} epochs...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    network = network.to(device)
    
    optimizer = optim.Adam(network.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=config.LR_MIN)

    for epoch in range(epochs):
        epoch_start = time.time()
        network.train()
        
        total_policy_loss = 0
        total_value_loss = 0
        num_batches = 0

        for batch_idx, (states, policies, values) in enumerate(loader):
            states = states.to(device)
            policies = policies.to(device)
            values = values.to(device).unsqueeze(1)

            optimizer.zero_grad()
            policy_pred, value_pred = network(states)

            policy_loss = -torch.sum(policies * torch.log(policy_pred + 1e-8)) / len(states)
            value_loss = torch.sum((value_pred - values) ** 2) / len(states)
            loss = policy_loss + value_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1

            if batch_idx % 50 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(loader)}, "
                      f"Loss: {loss.item():.4f}", end='\r')

        scheduler.step()
        
        epoch_time = time.time() - epoch_start
        avg_policy_loss = total_policy_loss / max(1, num_batches)
        avg_value_loss = total_value_loss / max(1, num_batches)
        
        print(f"\n  Epoch {epoch+1}/{epochs} completed in {epoch_time:.1f}s | "
              f"Policy Loss: {avg_policy_loss:.4f} | Value Loss: {avg_value_loss:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"PRETRAINING COMPLETED in {total_time/60:.1f} minutes")
    print(f"{'='*60}")

    return network


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=int, default=20000, help='Number of games to generate')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--augment', type=int, default=4, help='Augmentations per sample')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--data-dir', type=str, default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    network = create_network()
    print(f"Network parameters: {sum(p.numel() for p in network.parameters()):,}")

    network = train_pretrain(
        network,
        num_games=args.games,
        epochs=args.epochs,
        batch_size=args.batch_size,
        augment_per_sample=args.augment,
        num_workers=args.workers,
        data_dir=args.data_dir
    )

    save_path = '/mnt/e/wuziqi/models/pretrained_model.pt'
    torch.save(network.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == '__main__':
    main()
