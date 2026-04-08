"""
Trainer - 模型训练器
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional
import os
import time
from gobang_rl.config import config
from gobang_rl.training.buffer import PriorityBuffer, GameSample
from gobang_rl.utils.data_augment import DataAugmenter


class GobangDataset(Dataset):
    def __init__(self, states: List[np.ndarray], policies: List[np.ndarray], 
                 values: List[float], weights: List[float] = None):
        self.states = states
        self.policies = policies
        self.values = values
        self.weights = weights or [1.0] * len(states)
        
        self.states = [np.array(s, dtype=np.float32) for s in self.states]
        self.policies = [np.array(p, dtype=np.float32) for p in self.policies]
        self.values = [np.array(v, dtype=np.float32) for v in self.values]
        self.weights = [np.array(w, dtype=np.float32) for w in self.weights]

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.policies[idx]),
            torch.tensor(self.values[idx], dtype=torch.float32),
            torch.tensor(self.weights[idx], dtype=torch.float32)
        )


class Trainer:
    def __init__(self, network, buffer: PriorityBuffer = None):
        self.network = network
        self.buffer = buffer if buffer is not None else PriorityBuffer()
        self.augmenter = DataAugmenter()
        
        self.optimizer = optim.Adam(
            network.parameters(),
            lr=config.LR,
            weight_decay=config.WEIGHT_DECAY
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=config.TRAIN_STAGE1_ROUNDS + config.TRAIN_STAGE2_ROUNDS + config.TRAIN_STAGE3_ROUNDS,
            eta_min=config.LR_MIN
        )
        
        self.policy_loss_history = []
        self.value_loss_history = []
        self.total_loss_history = []

    def update(self, batch_size: int = None, num_epochs: int = None) -> dict:
        batch_size = batch_size or config.BATCH_SIZE
        num_epochs = num_epochs or config.EPOCHS_PER_UPDATE
        
        states, policies, values = self.buffer.sample(batch_size * 2)
        
        if len(states) == 0:
            return {'policy_loss': 0, 'value_loss': 0, 'total_loss': 0}
        
        augmented = []
        for i in range(len(states)):
            all_augmented = self.augmenter.augment_single(
                states[i], policies[i], values[i]
            )
            augmented.extend(all_augmented)
        
        np.random.shuffle(augmented)
        
        aug_states = [s for s, p, v in augmented]
        aug_policies = [p for s, p, v in augmented]
        aug_values = [v for s, p, v in augmented]
        
        dataset = GobangDataset(aug_states, aug_policies, aug_values)
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=config.DATALOADER_WORKERS,
            pin_memory=config.PIN_MEMORY,
            prefetch_factor=config.PREFETCH_FACTOR if config.DATALOADER_WORKERS > 0 else None
        )
        
        total_policy_loss = 0
        total_value_loss = 0
        num_batches = 0
        
        for epoch in range(num_epochs):
            for states_batch, policies_batch, values_batch, weights_batch in dataloader:
                states_batch = states_batch.to(config.DEVICE)
                policies_batch = policies_batch.to(config.DEVICE)
                values_batch = values_batch.to(config.DEVICE).unsqueeze(1)
                weights_batch = weights_batch.to(config.DEVICE).unsqueeze(1)
                
                self.optimizer.zero_grad()
                
                policy_pred, value_pred = self.network(states_batch)
                
                policy_loss = -torch.sum(policies_batch * torch.log(policy_pred + 1e-8)) / len(states_batch)
                value_loss = torch.sum(weights_batch * (value_pred - values_batch) ** 2) / len(states_batch)
                
                total_loss = policy_loss + value_loss
                
                total_loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                num_batches += 1
        
        self.scheduler.step()
        
        avg_policy_loss = total_policy_loss / max(1, num_batches)
        avg_value_loss = total_value_loss / max(1, num_batches)
        
        self.policy_loss_history.append(avg_policy_loss)
        self.value_loss_history.append(avg_value_loss)
        self.total_loss_history.append(avg_policy_loss + avg_value_loss)
        
        return {
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss,
            'total_loss': avg_policy_loss + avg_value_loss,
            'lr': self.scheduler.get_last_lr()[0]
        }

    def add_game(self, states: List[np.ndarray], policies: List[np.ndarray], 
                 values: List[float], game_id: int = None):
        self.buffer.add_game(states, policies, values, game_id)

    def save_checkpoint(self, path: str):
        buffer_stats = self.buffer.get_statistics()
        checkpoint = {
            'version': 2,
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'policy_loss_history': self.policy_loss_history,
            'value_loss_history': self.value_loss_history,
            'total_loss_history': self.total_loss_history,
            'buffer_size': buffer_stats['size'],
            'buffer_game_count': buffer_stats['game_count'],
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=config.DEVICE)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.policy_loss_history = checkpoint.get('policy_loss_history', [])
        self.value_loss_history = checkpoint.get('value_loss_history', [])
        self.total_loss_history = checkpoint.get('total_loss_history', [])
        buffer_size = checkpoint.get('buffer_size', 0)
        buffer_game_count = checkpoint.get('buffer_game_count', 0)
        print(f"Checkpoint loaded from {path} (buffer: {buffer_size} samples, {buffer_game_count} games)")

    def get_statistics(self):
        stats = self.buffer.get_statistics()
        if self.total_loss_history:
            stats['avg_policy_loss'] = sum(self.policy_loss_history[-100:]) / max(1, len(self.policy_loss_history[-100:]))
            stats['avg_value_loss'] = sum(self.value_loss_history[-100:]) / max(1, len(self.value_loss_history[-100:]))
            stats['avg_total_loss'] = sum(self.total_loss_history[-100:]) / max(1, len(self.total_loss_history[-100:]))
        return stats


class TrainingStats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.games_played = 0
        self.total_steps = 0
        self.black_wins = 0
        self.white_wins = 0
        self.draws = 0
        self.policy_losses = []
        self.value_losses = []
        self.start_time = time.time()

    def update_game_stats(self, games):
        self.games_played += len(games)
        for game in games:
            self.total_steps += game.length
            if game.winner == 1:
                self.black_wins += 1
            elif game.winner == 2:
                self.white_wins += 1
            else:
                self.draws += 1

    def update_training_stats(self, losses: dict):
        self.policy_losses.append(losses.get('policy_loss', 0))
        self.value_losses.append(losses.get('value_loss', 0))

    def get_summary(self) -> dict:
        elapsed = time.time() - self.start_time
        return {
            'games_played': self.games_played,
            'total_steps': self.total_steps,
            'black_wins': self.black_wins,
            'white_wins': self.white_wins,
            'draws': self.draws,
            'avg_game_length': self.total_steps / max(1, self.games_played),
            'avg_policy_loss': sum(self.policy_losses[-100:]) / max(1, len(self.policy_losses[-100:])),
            'avg_value_loss': sum(self.value_losses[-100:]) / max(1, len(self.value_losses[-100:])),
            'elapsed_time': elapsed,
            'games_per_hour': self.games_played / max(1, elapsed / 3600)
        }

    def print_summary(self):
        summary = self.get_summary()
        print(f"\n{'='*50}")
        print(f"Training Statistics:")
        print(f"  Games: {summary['games_played']} ({summary['games_per_hour']:.1f}/hour)")
        print(f"  Steps: {summary['total_steps']} (avg: {summary['avg_game_length']:.1f}/game)")
        print(f"  Wins: Black={summary['black_wins']}, White={summary['white_wins']}, Draw={summary['draws']}")
        print(f"  Losses: Policy={summary['avg_policy_loss']:.4f}, Value={summary['avg_value_loss']:.4f}")
        print(f"  Time: {summary['elapsed_time']/3600:.1f} hours")
        print(f"{'='*50}\n")
