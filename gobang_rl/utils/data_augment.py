"""
Data Augmentation - 数据增强模块
平移 + 旋转 + 翻转 + 颜色翻转
"""
import numpy as np
from typing import List, Tuple
from gobang_rl.config import config


BLACK = 1
WHITE = 2


def get_bounding_box(board: np.ndarray) -> Tuple[int, int, int, int]:
    rows = np.any(board != 0, axis=1)
    cols = np.any(board != 0, axis=0)
    if not np.any(rows) or not np.any(cols):
        return 0, 0, config.BOARD_SIZE, config.BOARD_SIZE
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return rmin, cmin, rmax + 1, cmax + 1


def translate_state(state: np.ndarray, dr: int, dc: int) -> np.ndarray:
    new_state = np.zeros_like(state)
    h, w = state.shape[1], state.shape[2]
    
    src_r_start = max(0, dr)
    src_r_end = min(h, h + dr)
    src_c_start = max(0, dc)
    src_c_end = min(w, w + dc)
    
    dst_r_start = max(0, -dr)
    dst_r_end = min(h, h - dr)
    dst_c_start = max(0, -dc)
    dst_c_end = min(w, w - dc)
    
    new_state[:, dst_r_start:dst_r_end, dst_c_start:dst_c_end] = \
        state[:, src_r_start:src_r_end, src_c_start:src_c_end]
    
    return new_state


def translate_action(action: int, dr: int, dc: int) -> int:
    row = action // config.BOARD_SIZE
    col = action % config.BOARD_SIZE
    
    new_row = row + dr
    new_col = col + dc
    
    if 0 <= new_row < config.BOARD_SIZE and 0 <= new_col < config.BOARD_SIZE:
        return new_row * config.BOARD_SIZE + new_col
    return -1


def rotate_state(state: np.ndarray, k: int) -> np.ndarray:
    k = k % 4
    if k == 0:
        return state
    new_state = np.copy(state)
    for c in range(state.shape[0]):
        new_state[c] = np.rot90(state[c], k)
    return new_state


def rotate_action(action: int, k: int) -> int:
    k = k % 4
    if k == 0:
        return action
    
    row = action // config.BOARD_SIZE
    col = action % config.BOARD_SIZE
    size = config.BOARD_SIZE
    
    for _ in range(k):
        new_row = col
        new_col = size - 1 - row
        row, col = new_row, new_col
    
    return row * size + col


def rotate_policy(policy: np.ndarray, k: int) -> np.ndarray:
    k = k % 4
    if k == 0:
        return policy.copy()
    
    size = config.BOARD_SIZE
    old_policy = policy.reshape(size, size)
    new_policy = np.rot90(old_policy, k).flatten()
    return new_policy


def flip_policy(policy: np.ndarray, horizontal: bool = True) -> np.ndarray:
    size = config.BOARD_SIZE
    old_policy = policy.reshape(size, size)
    if horizontal:
        new_policy = np.fliplr(old_policy).flatten()
    else:
        new_policy = np.flipud(old_policy).flatten()
    return new_policy


def flip_state(state: np.ndarray, horizontal: bool = True) -> np.ndarray:
    new_state = np.copy(state)
    for c in range(state.shape[0]):
        if horizontal:
            new_state[c] = np.fliplr(state[c])
        else:
            new_state[c] = np.flipud(state[c])
    return new_state


def flip_action(action: int, horizontal: bool = True) -> int:
    row = action // config.BOARD_SIZE
    col = action % config.BOARD_SIZE
    size = config.BOARD_SIZE
    
    if horizontal:
        new_col = size - 1 - col
        new_row = row
    else:
        new_row = size - 1 - row
        new_col = col
    
    return new_row * size + new_col


def flip_color(state: np.ndarray) -> np.ndarray:
    new_state = np.copy(state)
    new_state[0], new_state[1] = state[1].copy(), state[0].copy()
    return new_state


def generate_translations(state: np.ndarray, action: int, 
                          min_padding: int = 2, max_padding: int = 5) -> List[Tuple[np.ndarray, int]]:
    results = []
    
    rmin, cmin, rmax, cmax = get_bounding_box(state[0] + state[1])
    
    height = rmax - rmin
    width = cmax - cmin
    
    for pad in range(min_padding, max_padding + 1):
        max_dr = pad
        max_dc = pad
        
        for dr in range(-max_dr, max_dr + 1):
            for dc in range(-max_dc, max_dc + 1):
                new_rmin = rmin + dr
                new_cmin = cmin + dc
                new_rmax = new_rmin + height
                new_cmax = new_cmin + width
                
                if new_rmin >= 0 and new_cmin >= 0 and new_rmax <= config.BOARD_SIZE and new_cmax <= config.BOARD_SIZE:
                    new_action = translate_action(action, dr, dc)
                    if new_action >= 0:
                        new_state = translate_state(state, dr, dc)
                        results.append((new_state, new_action))
    
    if not results:
        results.append((state, action))
    
    return results


def generate_rotations(state: np.ndarray, action: int) -> List[Tuple[np.ndarray, int]]:
    return [(rotate_state(state, k), rotate_action(action, k)) for k in range(4)]


def generate_flips(state: np.ndarray, action: int) -> List[Tuple[np.ndarray, int]]:
    results = [(state, action)]
    results.append((flip_state(state, horizontal=True), flip_action(action, horizontal=True)))
    results.append((flip_state(state, horizontal=False), flip_action(action, horizontal=False)))
    return results


def augment_sample(state: np.ndarray, policy: np.ndarray, value: float,
                    enable_translation: bool = True,
                    enable_rotation: bool = True,
                    enable_flip: bool = True,
                    enable_color_flip: bool = True,
                    max_translations: int = 20) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    augmented = []
    
    is_one_hot = np.sum(policy > 0) == 1 and np.sum(policy) == 1.0
    original_action = np.argmax(policy)
    
    translations = generate_translations(state, original_action, min_padding=2, max_padding=5) if enable_translation else [(state, original_action)]
    translations = translations[:max_translations]
    
    for t_state, t_action in translations:
        for r_k in ([0, 1, 2, 3] if enable_rotation else [0]):
            r_state = rotate_state(t_state, r_k)
            for flip_h, flip_v in ([(False, False), (True, False), (False, True)] if enable_flip else [(False, False)]):
                f_state = r_state
                if flip_h:
                    f_state = flip_state(f_state, horizontal=True)
                elif flip_v:
                    f_state = flip_state(f_state, horizontal=False)
                
                if is_one_hot:
                    new_policy = np.zeros_like(policy)
                    action = rotate_action(t_action, r_k)
                    if flip_h:
                        action = flip_action(action, horizontal=True)
                    elif flip_v:
                        action = flip_action(action, horizontal=False)
                    if action >= 0 and action < len(policy):
                        new_policy[action] = 1.0
                else:
                    new_policy = policy.copy()
                    if r_k != 0:
                        new_policy = rotate_policy(new_policy, r_k)
                    if flip_h:
                        new_policy = flip_policy(new_policy, horizontal=True)
                    elif flip_v:
                        new_policy = flip_policy(new_policy, horizontal=False)
                
                augmented.append((f_state, new_policy, value))
                
                if enable_color_flip:
                    color_state = flip_color(f_state)
                    augmented.append((color_state, new_policy.copy(), value))
    
    return augmented


def augment_batch(batch: List[Tuple[np.ndarray, np.ndarray, float]],
                  enable_translation: bool = True,
                  enable_rotation: bool = True,
                  enable_flip: bool = True,
                  enable_color_flip: bool = True,
                  max_translations: int = 20) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    augmented_batch = []
    
    for state, policy, value in batch:
        augmented_batch.extend(
            augment_sample(
                state, policy, value,
                enable_translation=enable_translation,
                enable_rotation=enable_rotation,
                enable_flip=enable_flip,
                enable_color_flip=enable_color_flip,
                max_translations=max_translations
            )
        )
    
    return augmented_batch


class DataAugmenter:
    def __init__(self, 
                 enable_translation: bool = True,
                 enable_rotation: bool = True,
                 enable_flip: bool = True,
                 enable_color_flip: bool = True,
                 max_translations: int = 20):
        self.enable_translation = enable_translation
        self.enable_rotation = enable_rotation
        self.enable_flip = enable_flip
        self.enable_color_flip = enable_color_flip
        self.max_translations = max_translations

    def augment(self, batch: List[Tuple[np.ndarray, np.ndarray, float]]) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        return augment_batch(
            batch,
            enable_translation=self.enable_translation,
            enable_rotation=self.enable_rotation,
            enable_flip=self.enable_flip,
            enable_color_flip=self.enable_color_flip,
            max_translations=self.max_translations
        )

    def augment_single(self, state: np.ndarray, policy: np.ndarray, value: float) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        augmented = augment_sample(
            state, policy, value,
            enable_translation=self.enable_translation,
            enable_rotation=self.enable_rotation,
            enable_flip=self.enable_flip,
            enable_color_flip=self.enable_color_flip,
            max_translations=self.max_translations
        )
        return augmented if augmented else [(state, policy, value)]
