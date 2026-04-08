"""
Configuration for Gobang RL Training
"""
import os
import math
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")
SNAPSHOT_DIR = os.path.join(MODEL_DIR, "snapshots")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(SNAPSHOT_DIR, exist_ok=True)


class Config:
    BOARD_SIZE = 15
    WIN_COUNT = 5
    NUM_ACTIONS = BOARD_SIZE * BOARD_SIZE

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")
    SNAPSHOT_DIR = os.path.join(MODEL_DIR, "snapshots")

    DEVICE = "cpu"
    DEVICE_AUTO_DETECT = True
    ENABLE_AMP = False
    
    @classmethod
    def get_device(cls):
        if cls.DEVICE_AUTO_DETECT:
            if torch.cuda.is_available():
                cls.DEVICE = "cuda"
                cls.PIN_MEMORY = True
                return "cuda"
        return cls.DEVICE if cls.DEVICE else "cpu"

    INPUT_CHANNELS = 4
    NUM_RES_BLOCKS = 10
    HIDDEN_CHANNELS = 128

    LR = 0.001
    LR_WARMUP_ROUNDS = 5
    LR_MIN = 0.00001
    WEIGHT_DECAY = 0.0001

    BATCH_SIZE = 128
    EPOCHS_PER_UPDATE = 3

    MCTS_SIMS_STAGE1 = 50
    MCTS_SIMS_STAGE2 = 100
    MCTS_SIMS_STAGE3 = 200

    GAMES_PER_ROUND_STAGE1 = 50
    GAMES_PER_ROUND_STAGE2 = 100
    GAMES_PER_ROUND_STAGE3 = 200

    SELF_PLAY_WORKERS = 8
    SELF_PLAY_MODE = "parallel"
    SELF_PLAY_CHUNK_SIZE = 10
    MAX_GAME_LENGTH = 300
    
    DATALOADER_WORKERS = 4
    PIN_MEMORY = False
    PREFETCH_FACTOR = 2
    
    MCTS_BATCH_EVAL = False
    MCTS_BATCH_SIZE = 16

    TAU_THRESHOLD = 10

    C_PUCT = 1.5
    DIRICHLET_ALPHA = 0.3
    DIRICHLET_EPSILON = 0.25

    PRIORITY_ALPHA = 0.7
    PRIORITY_BETA = 0.5

    TRAIN_STAGE1_ROUNDS = 30
    TRAIN_STAGE2_ROUNDS = 30
    TRAIN_STAGE3_ROUNDS = 100

    MCTS_START_ROUND = 61  # Start using MCTS from Stage 3 (round 61+)

    PRETRAIN_STEPS = 100000
    PRETRAIN_EPOCHS = 3
    PRETRAIN_BATCH_SIZE = 128

    AUG_TRANSLATION = True
    AUG_ROTATION = True
    AUG_COLOR_FLIP = True

    CHECKPOINT_INTERVAL = 10
    SNAPSHOT_INTERVAL = 30

    EVAL_GAMES = 20
    EVAL_OPPONENT = "previous"

    @classmethod
    def get_stage(cls, round_num):
        if round_num <= cls.TRAIN_STAGE1_ROUNDS:
            return 1
        elif round_num <= cls.TRAIN_STAGE1_ROUNDS + cls.TRAIN_STAGE2_ROUNDS:
            return 2
        else:
            return 3

    @classmethod
    def get_mcts_sims(cls, stage):
        return {
            1: cls.MCTS_SIMS_STAGE1,
            2: cls.MCTS_SIMS_STAGE2,
            3: cls.MCTS_SIMS_STAGE3
        }.get(stage, cls.MCTS_SIMS_STAGE3)

    @classmethod
    def get_games_per_round(cls, stage):
        return {
            1: cls.GAMES_PER_ROUND_STAGE1,
            2: cls.GAMES_PER_ROUND_STAGE2,
            3: cls.GAMES_PER_ROUND_STAGE3
        }.get(stage, cls.GAMES_PER_ROUND_STAGE3)

    @classmethod
    def get_lr(cls, round_num, stage):
        if stage == 1:
            return cls.LR
        elif stage == 2:
            return cls.LR * 0.5
        else:
            base_lr = cls.LR * 0.2
            total_rounds = cls.TRAIN_STAGE1_ROUNDS + cls.TRAIN_STAGE2_ROUNDS + cls.TRAIN_STAGE3_ROUNDS
            progress = (round_num - cls.TRAIN_STAGE1_ROUNDS - cls.TRAIN_STAGE2_ROUNDS) / max(1, cls.TRAIN_STAGE3_ROUNDS)
            return max(cls.LR_MIN, base_lr * (0.5 + 0.5 * math.cos(math.pi * progress)))

    @classmethod
    def get_translation_factors(cls):
        return {
            1: 1,
            2: 3,
            3: 7
        }

config = Config()
