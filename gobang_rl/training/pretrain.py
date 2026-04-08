"""
Pre-training - 热启动预训练
使用启发式对局数据进行监督预训练
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple
import time
from gobang_rl.config import config
from gobang_rl.env.gobang_env import GobangEnv
from gobang_rl.utils.pattern import HeuristicPolicy
from gobang_rl.utils.data_augment import DataAugmenter


BLACK = 1
WHITE = 2


class PretrainDataset(Dataset):
    def __init__(self, data: List[Tuple[np.ndarray, np.ndarray, float]]):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        state, policy, value = self.data[idx]
        return (
            torch.from_numpy(state.astype(np.float32)),
            torch.from_numpy(policy.astype(np.float32)),
            torch.tensor(value, dtype=torch.float32)
        )


class HeuristicDataGenerator:
    def __init__(self):
        self.batch_size = 500

    def generate_games(self, num_games: int, verbose: bool = True) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
        states = []
        policies = []
        values = []
        
        for game_id in range(num_games):
            game_states, game_policies, game_values = self._play_single_game()
            
            states.extend(game_states)
            policies.extend(game_policies)
            values.extend(game_values)
            
            if verbose and (game_id + 1) % 100 == 0:
                print(f"Generated {game_id + 1}/{num_games} games, {len(states)} total samples")
        
        return states, policies, values

    def _play_single_game(self) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
        env = GobangEnv()
        states = []
        policies = []
        values = []
        
        heuristic = HeuristicPolicy(env.board)
        
        while not env.game_over and env.steps < config.MAX_GAME_LENGTH:
            state = env.get_state()
            
            policy = heuristic.get_heuristic_policy(env.current_player, temperature=1.0)
            
            legal_moves = env.get_valid_moves()
            policy = policy * legal_moves
            policy_sum = policy.sum()
            if policy_sum > 0:
                policy = policy / policy_sum
            else:
                policy = legal_moves / legal_moves.sum()
            
            action = np.random.choice(len(policy), p=policy)
            
            states.append(state.copy())
            policies.append(policy.copy())
            values.append(0.0)
            
            env.move(action)
        
        winner = env.get_winner()
        
        for i in range(len(values)):
            if winner is None:
                values[i] = 0.0
            elif (i % 2 == 0 and winner == BLACK) or (i % 2 == 1 and winner == WHITE):
                values[i] = 1.0
            else:
                values[i] = -1.0
        
        return states, policies, values


class Pretrainer:
    def __init__(self, network):
        self.network = network
        self.augmenter = DataAugmenter()
        
        self.optimizer = optim.Adam(
            network.parameters(),
            lr=config.LR,
            weight_decay=config.WEIGHT_DECAY
        )
        
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=1, 
            gamma=0.5
        )

    def pretrain(self, num_games: int, epochs: int = None, batch_size: int = None, 
                  augment_per_sample: int = 8) -> dict:
        epochs = epochs or config.PRETRAIN_EPOCHS
        batch_size = batch_size or config.PRETRAIN_BATCH_SIZE
        augment_per_sample = augment_per_sample or 8
        
        print(f"Generating {num_games} heuristic games for pretraining...")
        start_time = time.time()
        
        generator = HeuristicDataGenerator()
        states, policies, values = generator.generate_games(num_games, verbose=True)
        
        print(f"Generated {len(states)} samples in {time.time() - start_time:.1f}s")
        print(f"Using {augment_per_sample} augmentations per sample")
        
        print(f"Training for {epochs} epochs (on-the-fly augmentation)...")
        
        total_loss = 0
        num_batches = 0
        steps_per_epoch = len(states) // batch_size
        
        for epoch in range(epochs):
            indices = np.random.permutation(len(states))
            epoch_loss = 0
            epoch_batches = 0
            
            for batch_start in range(0, len(states), batch_size):
                batch_idx = indices[batch_start:batch_start + batch_size]
                
                batch_states = [states[i] for i in batch_idx]
                batch_policies = [policies[i] for i in batch_idx]
                batch_values = [values[i] for i in batch_idx]
                
                aug_states, aug_policies, aug_values = [], [], []
                for s, p, v in zip(batch_states, batch_policies, batch_values):
                    all_augmented = self.augmenter.augment_single(s, p, v)
                    np.random.shuffle(all_augmented)
                    selected = all_augmented[:augment_per_sample]
                    for aug_s, aug_p, aug_v in selected:
                        aug_states.append(aug_s)
                        aug_policies.append(aug_p)
                        aug_values.append(aug_v)
                
                states_batch = torch.from_numpy(np.array(aug_states)).float().to(config.DEVICE)
                policies_batch = torch.from_numpy(np.array(aug_policies)).float().to(config.DEVICE)
                values_batch = torch.tensor(aug_values, dtype=torch.float32).unsqueeze(1).to(config.DEVICE)
                
                self.optimizer.zero_grad()
                
                policy_pred, value_pred = self.network(states_batch)
                
                policy_loss = -torch.sum(policies_batch * torch.log(policy_pred + 1e-8)) / len(states_batch)
                value_loss = torch.sum((value_pred - values_batch) ** 2) / len(states_batch)
                
                loss = policy_loss + value_loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                self.optimizer.step()
                
                epoch_loss += loss.item()
                epoch_batches += 1
                num_batches += 1
            
            total_loss += epoch_loss
            self.scheduler.step()
            
            avg_epoch_loss = epoch_loss / max(1, epoch_batches)
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_epoch_loss:.4f}, LR: {self.scheduler.get_last_lr()[0]:.6f}")
        
        return {
            'num_samples': len(states) * epochs,
            'num_epochs': epochs,
            'final_loss': total_loss / max(1, num_batches),
            'training_time': time.time() - start_time
        }

    def save_pretrained(self, path: str):
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"Pretrained model saved to {path}")


def pretrain_network(network, num_games: int = 1000, epochs: int = 3, augment_per_sample: int = 8) -> dict:
    pretrainer = Pretrainer(network)
    result = pretrainer.pretrain(num_games, epochs, augment_per_sample=augment_per_sample)
    return result
