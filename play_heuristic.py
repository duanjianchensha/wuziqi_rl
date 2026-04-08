"""
启发式对弈演示
"""
import numpy as np
from gobang_rl.env.gobang_env import GobangEnv
from gobang_rl.utils.pattern import HeuristicPolicy


def print_board(board, last_move=None):
    print("\n    0 1 2 3 4 5 6 7 8 9 0 1 2 3 4")
    print("  " + "-" * 33)
    for r in range(15):
        row = f"{r:2d}|"
        for c in range(15):
            val = board[r, c]
            if val == 0:
                row += ". "
            elif val == 1:
                row += "X "
            else:
                row += "O "
        print(row)
    print()


def play_game(verbose=True):
    env = GobangEnv()
    
    step = 0
    while not env.game_over and step < 225:
        current = env.current_player
        player_name = "黑(X)" if current == 1 else "白(O)"
        
        heuristic = HeuristicPolicy(env.board)
        policy = heuristic.get_heuristic_policy(current, temperature=1.0)
        legal = env.get_valid_moves()
        policy = policy * legal
        policy_sum = policy.sum()
        if policy_sum > 0:
            policy = policy / policy_sum
        else:
            policy = legal / legal.sum()
        
        action = np.random.choice(225, p=policy)
        
        if verbose:
            top_moves = sorted(enumerate(policy), key=lambda x: -x[1])[:5]
            print(f"{step+1}. {player_name} 思考中...")
            print(f"   Top5 落点: ", end="")
            for pos, prob in top_moves:
                if prob > 0.001:
                    r, c = pos // 15, pos % 15
                    print(f"({r},{c}):{prob:.2f} ", end="")
            print()
        
        env.move(action)
        
        if verbose:
            print(f"   落子: ({action//15},{action%15})")
            if (step + 1) % 5 == 0:
                print_board(env.board, action)
        
        step += 1
    
    winner = env.get_winner()
    if winner == 1:
        winner_name = "黑"
    elif winner == 2:
        winner_name = "白"
    else:
        winner_name = "平局"
    
    return step, winner_name, winner


def main():
    print("="*50)
    print("启发式对弈演示")
    print("="*50)
    
    num_games = int(input("\n对战局数 (默认3): ").strip() or "3")
    
    black_wins = 0
    white_wins = 0
    draws = 0
    total_steps = 0
    
    for i in range(num_games):
        print(f"\n{'='*50}")
        print(f"第 {i+1} 局")
        print("="*50)
        
        steps, winner_name, winner = play_game(verbose=True)
        total_steps += steps
        
        print(f"\n结果: {winner_name}胜 ({steps}步)")
        
        if winner == 1:
            black_wins += 1
        elif winner == 2:
            white_wins += 1
        else:
            draws += 1
    
    print(f"\n{'='*50}")
    print("统计结果")
    print("="*50)
    print(f"总对局: {num_games}")
    print(f"黑胜: {black_wins} ({black_wins/num_games*100:.1f}%)")
    print(f"白胜: {white_wins} ({white_wins/num_games*100:.1f}%)")
    print(f"平局: {draws} ({draws/num_games*100:.1f}%)")
    print(f"平均步数: {total_steps/num_games:.1f}")


if __name__ == "__main__":
    main()
