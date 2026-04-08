"""
Gobang Policy and Value Network - ResNet架构
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from gobang_rl.config import config


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = F.relu(out + residual)
        return out


class PolicyHead(nn.Module):
    def __init__(self, channels, num_actions):
        super().__init__()
        self.conv = nn.Conv2d(channels, 32, 3, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.fc = nn.Linear(32 * config.BOARD_SIZE * config.BOARD_SIZE, num_actions)

    def forward(self, x):
        out = F.relu(self.bn(self.conv(x)))
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return F.softmax(out, dim=1)


class ValueHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 32, 3, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.fc1 = nn.Linear(32 * config.BOARD_SIZE * config.BOARD_SIZE, 256)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x):
        out = F.relu(self.bn(self.conv(x)))
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out))
        out = self.fc2(out)
        return torch.tanh(out)


class GobangNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.board_size = config.BOARD_SIZE
        self.num_actions = config.NUM_ACTIONS
        
        self.conv_input = nn.Conv2d(config.INPUT_CHANNELS, config.HIDDEN_CHANNELS, 3, padding=1)
        self.bn_input = nn.BatchNorm2d(config.HIDDEN_CHANNELS)
        
        self.res_blocks = nn.ModuleList([
            ResBlock(config.HIDDEN_CHANNELS) 
            for _ in range(config.NUM_RES_BLOCKS)
        ])
        
        self.policy_head = PolicyHead(config.HIDDEN_CHANNELS, self.num_actions)
        self.value_head = ValueHead(config.HIDDEN_CHANNELS)

    def forward(self, x):
        x = x.view(-1, config.INPUT_CHANNELS, self.board_size, self.board_size)
        
        x = F.relu(self.bn_input(self.conv_input(x)))
        
        for res_block in self.res_blocks:
            x = res_block(x)
        
        policy = self.policy_head(x)
        value = self.value_head(x)
        
        return policy, value

    def predict(self, x):
        with torch.no_grad():
            if isinstance(x, list):
                x = torch.stack([torch.from_numpy(s).float() for s in x])
            elif isinstance(x, np.ndarray):
                x = torch.from_numpy(x.astype(np.float32))
            x = x.to(config.DEVICE)
            policy, value = self(x)
            return policy.cpu().numpy(), value.cpu().numpy()

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location=config.DEVICE))


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


import numpy as np

def create_network():
    return GobangNet().to(config.DEVICE)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = create_network()
    print(f"Model parameters: {count_parameters(net):,}")
    
    x = torch.randn(2, config.INPUT_CHANNELS, config.BOARD_SIZE, config.BOARD_SIZE)
    policy, value = net(x)
    print(f"Policy shape: {policy.shape}")
    print(f"Value shape: {value.shape}")
