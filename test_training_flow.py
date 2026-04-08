"""
小规模训练流程测试 (快速版)
"""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gobang_rl.config import config
from gobang_rl.model.network import GobangNet
from gobang_rl.training.buffer import PriorityBuffer
from gobang_rl.training.trainer import Trainer
from gobang_rl.training.self_play import SelfPlayExecutor, collect_training_data
from gobang_rl.utils.efficiency_logger import EfficiencyLogger, Timer


def test_config():
    print("\n=== Test 1: Config ===")
    print(f"DEVICE: {config.DEVICE}")
    print(f"SELF_PLAY_MODE: {config.SELF_PLAY_MODE}")
    print(f"MCTS_START_ROUND: {config.MCTS_START_ROUND}")
    print(f"CHECKPOINT_INTERVAL: {config.CHECKPOINT_INTERVAL}")
    assert config.SELF_PLAY_MODE == "parallel"
    assert config.MCTS_START_ROUND == 1
    print("✓ Config loaded correctly")


def test_network():
    print("\n=== Test 2: Network ===")
    network = GobangNet()
    print(f"Network params: {sum(p.numel() for p in network.parameters()):,}")
    
    dummy_input = torch.randn(2, 4, 15, 15)
    policy, value = network(dummy_input)
    print(f"Policy shape: {policy.shape}, Value shape: {value.shape}")
    assert policy.shape == (2, 225)
    assert value.shape == (2, 1)
    print("✓ Network forward pass OK")


def test_self_play_sequential():
    print("\n=== Test 3: Sequential Heuristic Self-Play ===")
    config.SELF_PLAY_MODE = "sequential"
    
    network = GobangNet()
    executor = SelfPlayExecutor(network)
    
    games, _ = executor.execute_round(
        num_games=3,
        num_simulations=10,
        stage=1,
        game_offset=0,
        use_mcts=False
    )
    
    print(f"Generated {len(games)} games")
    assert len(games) == 3
    assert all(g.winner is not None for g in games)
    print("✓ Sequential heuristic self-play OK")
    
    executor.shutdown()


def test_self_play_parallel():
    print("\n=== Test 4: Parallel Heuristic Self-Play ===")
    config.SELF_PLAY_MODE = "parallel"
    
    network = GobangNet()
    executor = SelfPlayExecutor(network)
    
    games, _ = executor.execute_round(
        num_games=6,
        num_simulations=10,
        stage=1,
        game_offset=0,
        use_mcts=False
    )
    
    print(f"Generated {len(games)} games in parallel")
    assert len(games) == 6
    print("✓ Parallel heuristic self-play OK")
    
    executor.shutdown()


def test_mcts_sequential():
    print("\n=== Test 5: MCTS Self-Play (sequential) ===")
    config.SELF_PLAY_MODE = "sequential"
    
    network = GobangNet()
    executor = SelfPlayExecutor(network)
    
    games, _ = executor.execute_round(
        num_games=1,
        num_simulations=5,
        stage=3,
        game_offset=0,
        use_mcts=True
    )
    
    print(f"Generated {len(games)} MCTS games")
    assert len(games) == 1
    print("✓ MCTS self-play OK")
    
    executor.shutdown()


def test_mcts_batch():
    print("\n=== Test 6: MCTS Batch Evaluation ===")
    config.SELF_PLAY_MODE = "sequential"
    config.MCTS_BATCH_EVAL = True
    config.MCTS_BATCH_SIZE = 4
    
    network = GobangNet()
    executor = SelfPlayExecutor(network)
    
    games, _ = executor.execute_round(
        num_games=2,
        num_simulations=5,
        stage=3,
        game_offset=0,
        use_mcts=True
    )
    
    print(f"Generated {len(games)} games with batch MCTS")
    assert len(games) == 2
    print("✓ MCTS batch evaluation OK")
    
    executor.shutdown()
    config.MCTS_BATCH_EVAL = False


def test_collect_training_data():
    print("\n=== Test 7: Collect Training Data ===")
    network = GobangNet()
    executor = SelfPlayExecutor(network)
    config.SELF_PLAY_MODE = "sequential"
    
    games, _ = executor.execute_round(
        num_games=3,
        num_simulations=10,
        stage=1,
        game_offset=0,
        use_mcts=False
    )
    
    states, policies, values = collect_training_data(games)
    
    print(f"Samples: {len(states)}, Policies: {len(policies)}, Values: {len(values)}")
    print(f"Policy sum: {policies[0].sum():.4f}")
    assert len(states) > 0
    assert abs(policies[0].sum() - 1.0) < 0.01
    print("✓ Collect training data OK")
    
    executor.shutdown()


def test_trainer():
    print("\n=== Test 8: Trainer Update ===")
    config.SELF_PLAY_MODE = "sequential"
    
    network = GobangNet()
    buffer = PriorityBuffer(capacity=10000)
    trainer = Trainer(network, buffer)
    
    executor = SelfPlayExecutor(network)
    games, _ = executor.execute_round(
        num_games=5,
        num_simulations=10,
        stage=1,
        game_offset=0,
        use_mcts=False
    )
    
    states, policies, values = collect_training_data(games)
    buffer.add_game(states, policies, values, game_id=0)
    
    print(f"Buffer size: {len(buffer)}")
    
    losses = trainer.update(batch_size=16)
    
    print(f"Losses: policy={losses['policy_loss']:.4f}, value={losses['value_loss']:.4f}")
    assert losses['total_loss'] > 0
    print("✓ Trainer update OK")
    
    executor.shutdown()


def test_checkpoint():
    print("\n=== Test 9: Checkpoint Save/Load ===")
    network = GobangNet()
    buffer = PriorityBuffer(capacity=10000)
    trainer = Trainer(network, buffer)
    
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as f:
        temp_path = f.name
    
    trainer.save_checkpoint(temp_path)
    
    network2 = GobangNet()
    buffer2 = PriorityBuffer(capacity=10000)
    trainer2 = Trainer(network2, buffer2)
    trainer2.load_checkpoint(temp_path)
    
    print("✓ Checkpoint save/load OK")
    
    os.unlink(temp_path)


def test_efficiency_logger():
    print("\n=== Test 10: Efficiency Logger ===")
    logger = EfficiencyLogger()
    
    logger.log({
        'round': 1, 'stage': 1, 'num_games': 2, 'num_sims': 10,
        'self_play_time_sec': 1.5, 'collect_time_sec': 0.1, 'train_time_sec': 0.5,
        'checkpoint_time_sec': 0.2, 'round_total_time_sec': 2.3,
        'samples_generated': 100, 'samples_per_sec': 43.5,
        'lr': 0.001, 'policy_loss': 0.5, 'value_loss': 0.3, 'total_loss': 0.8
    })
    
    recent = logger.get_recent_metrics(1)
    assert len(recent) == 1
    assert recent[0]['round'] == '1'
    print("✓ Efficiency logger OK")


def test_stage_transitions():
    print("\n=== Test 11: Stage Transitions ===")
    
    test_cases = [
        (1, 1, True),
        (30, 1, True),
        (31, 2, True),
        (60, 2, True),
        (61, 3, True),
        (100, 3, True),
        (160, 3, True),
    ]
    
    for round_num, expected_stage, expected_mcts in test_cases:
        actual_stage = config.get_stage(round_num)
        actual_mcts = round_num >= config.MCTS_START_ROUND
        status = "✓" if actual_stage == expected_stage and actual_mcts == expected_mcts else "✗"
        print(f"Round {round_num}: stage={actual_stage}(exp={expected_stage}), mcts={actual_mcts}(exp={expected_mcts}) {status}")
        assert actual_stage == expected_stage
        assert actual_mcts == expected_mcts
    
    print("✓ Stage transitions OK")


def test_dataloader_workers():
    print("\n=== Test 12: DataLoader Configuration ===")
    print(f"DATALOADER_WORKERS: {config.DATALOADER_WORKERS}")
    print(f"PREFETCH_FACTOR: {config.PREFETCH_FACTOR}")
    print(f"PIN_MEMORY: {config.PIN_MEMORY}")
    assert config.DATALOADER_WORKERS >= 0
    assert config.PREFETCH_FACTOR >= 1
    print("✓ DataLoader config OK")


def main():
    print("="*60)
    print("SMALL-SCALE TRAINING FLOW TEST (QUICK)")
    print("="*60)
    
    test_config()
    test_network()
    test_stage_transitions()
    test_dataloader_workers()
    test_self_play_sequential()
    test_self_play_parallel()
    test_mcts_sequential()
    test_mcts_batch()
    test_collect_training_data()
    test_trainer()
    test_checkpoint()
    test_efficiency_logger()
    
    print("\n" + "="*60)
    print("ALL TESTS PASSED!")
    print("="*60)


if __name__ == "__main__":
    main()
