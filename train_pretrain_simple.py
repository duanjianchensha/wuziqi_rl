"""
简化版预训练 - 无复杂 DataLoader，直接内存训练
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time
import os
import sys

sys.path.insert(0, '/mnt/e/wuziqi')

from gobang_rl.config import config
from gobang_rl.model.network import GobangNet, create_network
from gobang_rl.training.pretrain import HeuristicDataGenerator
from gobang_rl.utils.data_augment import DataAugmenter


def train_with_augmentation(network, num_games: int, epochs: int, 
                           batch_size: int, augment_per_sample: int):
    print(f"Generating {num_games} games...")
    generator = HeuristicDataGenerator()
    states, policies, values = generator.generate_games(num_games, verbose=True)
    print(f"Generated {len(states)} samples")

    augmenter = DataAugmenter(max_translations=8)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    network = network.to(device)
    optimizer = optim.Adam(network.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=config.LR_MIN)

    n_samples = len(states)
    indices = np.arange(n_samples)

    for epoch in range(epochs):
        epoch_start = time.time()
        np.random.shuffle(indices)

        total_policy_loss = 0
        total_value_loss = 0
        num_batches = 0

        for batch_start in range(0, n_samples, batch_size):
            batch_idx = indices[batch_start:batch_start + batch_size]

            batch_states = [states[i] for i in batch_idx]
            batch_policies = [policies[i] for i in batch_idx]
            batch_values = [values[i] for i in batch_idx]

            aug_states, aug_policies, aug_values = [], [], []
            for s, p, v in zip(batch_states, batch_policies, batch_values):
                if np.random.random() < 0.8:
                    augs = augmenter.augment_single(s, p, v)
                    np.random.shuffle(augs)
                    n_aug = min(augment_per_sample, len(augs))
                    for aug_s, aug_p, aug_v in augs[:n_aug]:
                        aug_states.append(aug_s)
                        aug_policies.append(aug_p)
                        aug_values.append(aug_v)
                else:
                    aug_states.append(s)
                    aug_policies.append(p)
                    aug_values.append(v)

            states_batch = torch.from_numpy(np.array(aug_states)).float().to(device)
            policies_batch = torch.from_numpy(np.array(aug_policies)).float().to(device)
            values_batch = torch.tensor(aug_values, dtype=torch.float32).unsqueeze(1).to(device)

            optimizer.zero_grad()
            policy_pred, value_pred = network(states_batch)

            policy_loss = -torch.sum(policies_batch * torch.log(policy_pred + 1e-8)) / len(states_batch)
            value_loss = torch.sum((value_pred - values_batch) ** 2) / len(states_batch)
            loss = policy_loss + value_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1

            if num_batches % 20 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Batch {num_batches}, Loss: {loss.item():.4f}", end='\r', flush=True)

        scheduler.step()
        epoch_time = time.time() - epoch_start
        avg_policy_loss = total_policy_loss / max(1, num_batches)
        avg_value_loss = total_value_loss / max(1, num_batches)
        print(f"\n  Epoch {epoch+1}/{epochs} done in {epoch_time:.1f}s | Policy: {avg_policy_loss:.4f} | Value: {avg_value_loss:.4f}")

    return network


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--augment', type=int, default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    network = create_network()
    print(f"Parameters: {sum(p.numel() for p in network.parameters()):,}")

    start = time.time()
    network = train_with_augmentation(
        network, 
        num_games=args.games,
        epochs=args.epochs,
        batch_size=args.batch_size,
        augment_per_sample=args.augment
    )
    print(f"\nTotal time: {(time.time()-start)/60:.1f} min")

    os.makedirs('/mnt/e/wuziqi/models', exist_ok=True)
    torch.save(network.state_dict(), '/mnt/e/wuziqi/models/pretrained_model.pt')
    print("Model saved!")


if __name__ == '__main__':
    main()
