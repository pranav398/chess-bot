import time
import chess
import chess.polyglot

MATERIAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,}

MATE = 30000
INF = 32000

MAX_PLY = 64
MAX_TT = 40000
MAX_QPLY = 12

EXACT = 0
LOWER = 1
UPPER = 2

TT = {}
KILLERS = [[None, None] for _ in range(MAX_PLY)]
HISTORY = [[0] * 4096 for _ in range(2)]

deadline = 0.0
nodes = 0

class SearchTimeout(Exception):
    pass

def check_time():
    global nodes
    nodes += 1

    if (nodes & 127) == 0:
        if time.perf_counter() >= deadline:
            raise SearchTimeout

def tt_key(board):
    return (chess.polyglot.zobrist_hash(board), board.castling_rights, board.ep_square, board.chess960, min(board.halfmove_clock, 100),)

def repetition_sensitive(board):
    if board.halfmove_clock >= 90:
        return True

    return board.is_repetition(2)

def terminal_score(board, ply):
    if board.is_checkmate():
        return -MATE + ply

    if (board.is_stalemate() or board.is_insufficient_material() or board.is_seventyfive_moves() or board.is_fivefold_repetition()):
        return 0

    if board.is_repetition(2) and board.can_claim_threefold_repetition():
        return 0

    if board.halfmove_clock >= 100 and board.can_claim_fifty_moves():
        return 0

    return None

def center_score(file_, rank):
    return 7 - (abs(3.5 - file_) + abs(3.5 - rank))

def piece_square(piece_type, color, square, phase):
    file_ = chess.square_file(square)
    rank = chess.square_rank(square)

    if color == chess.BLACK:
        rank = 7 - rank

    center = center_score(file_, rank)
    advancement = rank

    if piece_type == chess.PAWN:
        mg = advancement * 7 + center * 2
        eg = advancement * 12 + center * 3

    elif piece_type == chess.KNIGHT:
        mg = center * 9 - (2 if rank == 0 else 0)
        eg = center * 7

    elif piece_type == chess.BISHOP:
        mg = center * 5 + advancement
        eg = center * 5

    elif piece_type == chess.ROOK:
        mg = advancement * 2
        if rank == 6:
            mg += 8
        eg = advancement * 3

    elif piece_type == chess.QUEEN:
        mg = center * 3
        eg = center * 5

    else:
        mg = -center * 8 - advancement * 2
        eg = center * 9 + advancement * 3

    return (mg * phase + eg * (24 - phase)) // 24

def evaluate(board):
    mg_score = 0
    eg_score = 0
    phase = 0

    pawns = {chess.WHITE: [0] * 8, chess.BLACK: [0] * 8,}
    pawn_squares = {chess.WHITE: [], chess.BLACK: [],}
    piece_lists = {chess.WHITE: [], chess.BLACK: [],}

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        for pt in range(chess.PAWN, chess.KING + 1):
            for sq in board.pieces(pt, color):
                file_ = chess.square_file(sq)
                piece_lists[color].append((pt, sq))

                if pt == chess.PAWN:
                    pawns[color][file_] += 1
                    pawn_squares[color].append(sq)

                if pt in (chess.KNIGHT, chess.BISHOP):
                    phase += 1
                elif pt == chess.ROOK:
                    phase += 2
                elif pt == chess.QUEEN:
                    phase += 4

                value = MATERIAL[pt]

                mg_score += sign * (value + piece_square(pt, color, sq, 24))
                eg_score += sign * (value + piece_square(pt, color, sq, 0))

    phase = min(24, phase)
    score = (mg_score * phase + eg_score * (24 - phase)) // 24

    for color in (chess.WHITE, chess.BLACK):
        if len(board.pieces(chess.BISHOP, color)) >= 2:
            score += 30 if color == chess.WHITE else -30

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        enemy = not color

        for file_ in range(8):
            count = pawns[color][file_]
            if count > 1:
                score -= sign * 15 * (count - 1)

            if count:
                left_empty = (file_ == 0 or pawns[color][file_ - 1] == 0)
                right_empty = (file_ == 7 or pawns[color][file_ + 1] == 0)

                if left_empty and right_empty:
                    score -= sign * 12 * count

        enemy_pawns = pawn_squares[enemy]

        for sq in pawn_squares[color]:

            file_ = chess.square_file(sq)
            rank = chess.square_rank(sq)

            relative_rank = (rank if color == chess.WHITE else 7 - rank)
            passed = True

            for enemy_sq in enemy_pawns:
                ef = chess.square_file(enemy_sq)
                er = chess.square_rank(enemy_sq)
                ahead = (er > rank if color == chess.WHITE else er < rank)

                if abs(ef - file_) <= 1 and ahead:
                    passed = False
                    break

            if passed:
                bonus = 8 + relative_rank * relative_rank * 3
                score += sign * bonus

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        enemy = not color
        for sq in board.pieces(chess.ROOK, color):
            file_ = chess.square_file(sq)

            if pawns[color][file_] == 0:
                bonus = (18 if pawns[enemy][file_] == 0 else 10)
                score += sign * bonus

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        mobility = 0

        for pt, sq in piece_lists[color]:
            if pt != chess.PAWN and pt != chess.KING:
                mobility += len(board.attacks(sq))

        score += sign * min(mobility, 80) * 2

    for color in (chess.WHITE, chess.BLACK):
        king = board.king(color)

        if king is None:
            continue

        sign = 1 if color == chess.WHITE else -1

        kf = chess.square_file(king)
        kr = chess.square_rank(king)

        forward = 1 if color == chess.WHITE else -1
        shelter = 0

        for df in (-1, 0, 1):
            nf = kf + df
            nr = kr + forward

            if 0 <= nf < 8 and 0 <= nr < 8:
                sq = chess.square(nf, nr)
                piece = board.piece_at(sq)

                if (piece is not None and piece.piece_type == chess.PAWN and piece.color == color):
                    shelter += 7

        score += sign * shelter * phase // 24

    if board.turn == chess.BLACK:
        score = -score

    return score

def move_score(board, move, tt_move, ply):
    if tt_move is not None and move == tt_move:
        return 2000000

    if move.promotion:
        return 1000000 + MATERIAL.get(move.promotion, 0)

    if board.is_capture(move):
        victim = board.piece_at(move.to_square)

        if victim is None:
            victim_value = MATERIAL[chess.PAWN]
        else:
            victim_value = MATERIAL[victim.piece_type]

        attacker = board.piece_at(move.from_square)

        attacker_value = (MATERIAL[attacker.piece_type] if attacker else 0)
        return (500000 + victim_value * 10 - attacker_value)

    if ply < MAX_PLY:
        if move == KILLERS[ply][0]:
            return 400000

        if move == KILLERS[ply][1]:
            return 390000

    color_index = (0 if board.turn == chess.WHITE else 1)
    index = (move.from_square * 64 + move.to_square)

    return HISTORY[color_index][index]

def ordered_moves(board, tt_move, ply):
    moves = list(board.legal_moves)
    moves.sort(key=lambda move: move_score(board, move, tt_move, ply), reverse=True)
    return moves

def record_quiet_cutoff(board, move, ply, depth):
    if ply < MAX_PLY:
        killers = KILLERS[ply]

        if move != killers[0]:
            killers[1] = killers[0]
            killers[0] = move

    color_index = (0 if board.turn == chess.WHITE else 1)
    index = (move.from_square * 64 + move.to_square)

    HISTORY[color_index][index] += depth * depth

    if HISTORY[color_index][index] > 100000:
        for color in HISTORY:
            for i in range(4096):
                color[i] //= 2

def quiescence(board, alpha, beta, ply, qply=0):
    check_time()
    terminal = terminal_score(board, ply)

    if terminal is not None:
        return terminal

    in_check = board.is_check()
    if not in_check:
        stand_pat = evaluate(board)

        if stand_pat >= beta:
            return beta

        if stand_pat > alpha:
            alpha = stand_pat

        if qply >= MAX_QPLY:
            return alpha

        moves = [move for move in board.legal_moves if board.is_capture(move) or move.promotion]
        moves.sort(key=lambda move: move_score(board, move, None, ply), reverse=True)

    else:
        moves = ordered_moves(board, None, ply)

        if qply >= MAX_QPLY:
            best = -INF

            for move in moves:
                board.push(move)
                try:
                    score = -evaluate(board)
                finally:
                    board.pop()

                if score > best:
                    best = score

            return best if moves else -MATE + ply

    for move in moves:
        board.push(move)

        try:
            score = -quiescence(board, -beta, -alpha, ply + 1, qply + 1)
        finally:
            board.pop()

        if score >= beta:
            return beta

        if score > alpha:
            alpha = score

    return alpha

def negamax(board, depth, alpha, beta, ply):
    check_time()
    terminal = terminal_score(board, ply)

    if terminal is not None:
        return terminal

    if ply >= MAX_PLY - 1:
        return evaluate(board)

    if depth <= 0:
        return quiescence(board, alpha, beta, ply)

    original_alpha = alpha
    original_beta = beta
    key = tt_key(board)
    sensitive = repetition_sensitive(board)
    tt_move = None

    if not sensitive:
        entry = TT.get(key)

        if entry is not None:
            tt_depth, tt_score, tt_flag, tt_move = entry

            if tt_depth >= depth:
                if tt_flag == EXACT:
                    return tt_score

                elif tt_flag == LOWER:
                    alpha = max(alpha, tt_score)

                elif tt_flag == UPPER:
                    beta = min(beta, tt_score)

                if alpha >= beta:
                    return tt_score

    in_check = board.is_check()
    if in_check and depth < 10:
        depth += 1

    moves = ordered_moves(board, tt_move, ply)
    if not moves:
        if in_check:
            return -MATE + ply

        return 0

    best_score = -INF
    best_move = None

    for move in moves:
        quiet = (not board.is_capture(move) and not move.promotion)
        board.push(move)

        try:
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        finally:
            board.pop()

        if score > best_score:
            best_score = score
            best_move = move

        if score > alpha:
            alpha = score

        if alpha >= beta:
            if quiet:
                record_quiet_cutoff(board, move, ply, depth)

            break

    if not sensitive:
        if best_score <= original_alpha:
            flag = UPPER

        elif best_score >= original_beta:
            flag = LOWER

        else:
            flag = EXACT

        if len(TT) >= MAX_TT:
            TT.clear()

        TT[key] = (depth, best_score, flag, best_move)

    return best_score

def root_search(board, depth, previous_best):
    alpha = -INF
    beta = INF

    best_score = -INF
    best_move = previous_best

    moves = ordered_moves(board, previous_best, 0)
    if previous_best in moves:
        moves.remove(previous_best)
        moves.insert(0, previous_best)

    for move in moves:
        check_time()
        board.push(move)

        try:
            score = -negamax(board, depth - 1, -beta, -alpha, 1)
        finally:
            board.pop()

        if score > best_score:
            best_score = score
            best_move = move

        if score > alpha:
            alpha = score

    return best_move, best_score

def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global deadline, nodes
    fallback = next(iter(board.legal_moves), None)

    if fallback is None:
        return chess.Move.null()

    if time_limit <= 0:
        return fallback

    nodes = 0
    budget = max(0.005, time_limit * 0.88)
    deadline = time.perf_counter() + budget
    best_move = fallback

    for ply in range(MAX_PLY):
        KILLERS[ply][0] = None
        KILLERS[ply][1] = None

    for depth in range(1, MAX_PLY):
        if time.perf_counter() >= deadline:
            break

        try:
            candidate, score = root_search(board, depth, best_move)
        
            if (candidate is not None and candidate in board.legal_moves):
                best_move = candidate

        except SearchTimeout:
            break

        except Exception:
            break

        if abs(score) >= MATE - MAX_PLY:
            break

    if best_move not in board.legal_moves:
        return fallback

    return best_move
