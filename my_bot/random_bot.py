import random
import time
import chess


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    start = time.perf_counter()
    deadline = start + time_limit * 0.8
    
    moves = list(board.legal_moves)
    return random.choice(moves)
