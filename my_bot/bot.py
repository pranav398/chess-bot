import random
import time
import chess


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
	moves = list(board.legal_moves)
	return random.choice(moves)

