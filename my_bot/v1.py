import math
import random
import time
import chess
from chess import (BB_ALL, BB_DIAG_ATTACKS, BB_DIAG_MASKS, BB_FILE_ATTACKS, BB_FILE_MASKS, BB_FILES, BB_KING_ATTACKS, BB_KNIGHT_ATTACKS, BB_PAWN_ATTACKS, BB_RANK_ATTACKS, BB_RANK_MASKS, BB_SQUARES)

USE_TT = True
USE_QSEARCH = True
USE_ORDERING = True
USE_KILLERS_HISTORY = True
USE_PVS = True
USE_CHECK_EXT = True
USE_NULL_MOVE = True
USE_LMR = True
USE_PRUNING = True
USE_ASPIRATION = True
USE_SEE = True
USE_PST_ORDER = True
USE_EVAL_CACHE = True

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = range(1, 7)

MATE = 30000
MATE_BOUND = MATE - 1000
INF = 32000
MAX_PLY = 64

TIME_FRACTION = 0.80
TIME_MARGIN = 0.005

TT_SIZE = 1 << 18
TT_MASK = TT_SIZE - 1
EXACT, LOWER, UPPER = 0, 1, 2
PAWN_CACHE_LIMIT = 20000
EVAL_CACHE_LIMIT = 100000
HISTORY_MAX = 16000

PIECE_VALUE = (0, 100, 320, 330, 500, 900, 0)
SEE_VALUE = (0, 100, 320, 330, 500, 900, 10000)
PHASE_WEIGHT = (0, 0, 1, 1, 2, 4, 0)
MAX_PHASE = 24
TEMPO = 10

PAWN_MG = (
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 55, 55, 60, 60, 55, 55, 50,
    12, 14, 22, 32, 32, 22, 14, 12,
    4, 6, 12, 26, 26, 12, 6, 4,
    -2, 0, 8, 22, 22, 6, 0, -2,
    2, 0, -2, 8, 8, -4, 0, 2,
    2, 6, 4, -14, -14, 8, 8, 2,
    0, 0, 0, 0, 0, 0, 0, 0)

PAWN_EG = (
    0, 0, 0, 0, 0, 0, 0, 0,
    80, 78, 72, 66, 66, 72, 78, 80,
    50, 48, 42, 36, 36, 42, 48, 50,
    28, 26, 20, 16, 16, 20, 26, 28,
    14, 12, 8, 6, 6, 8, 12, 14,
    5, 4, 2, 2, 2, 2, 4, 5,
    2, 2, 2, 0, 0, 2, 2, 2,
    0, 0, 0, 0, 0, 0, 0, 0)

KNIGHT_MG = (
    -55, -38, -28, -24, -24, -28, -38, -55,
    -34, -16, 4, 8, 8, 4, -16, -34,
    -20, 8, 20, 26, 26, 20, 8, -20,
    -14, 8, 20, 28, 28, 20, 8, -14,
    -18, 4, 16, 24, 24, 16, 4, -18,
    -24, 2, 14, 14, 14, 14, 2, -24,
    -34, -18, -2, 4, 4, -2, -18, -34,
    -48, -28, -22, -18, -18, -22, -28, -48)

BISHOP_MG = (
    -18, -10, -10, -10, -10, -10, -10, -18,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -8, 4, 8, 10, 10, 8, 4, -8,
    -8, 10, 10, 14, 14, 10, 10, -8,
    -6, 4, 14, 14, 14, 14, 4, -6,
    -4, 12, 12, 8, 8, 12, 12, -4,
    -4, 16, 6, 6, 6, 6, 16, -4,
    -18, -10, -14, -12, -12, -14, -10, -18)

ROOK_MG = (
    6, 8, 8, 8, 8, 8, 8, 6,
    16, 22, 22, 22, 22, 22, 22, 16,
    -4, 0, 2, 4, 4, 2, 0, -4,
    -6, -2, 0, 2, 2, 0, -2, -6,
    -8, -2, 0, 2, 2, 0, -2, -8,
    -8, -2, 0, 2, 2, 0, -2, -8,
    -8, -2, 2, 4, 4, 2, -2, -8,
    -4, -2, 4, 10, 10, 6, -2, -4)

QUEEN_MG = (
    -16, -8, -6, -4, -4, -6, -8, -16,
    -8, 0, 2, 2, 2, 2, 0, -8,
    -6, 2, 6, 6, 6, 6, 2, -6,
    -4, 2, 6, 8, 8, 6, 2, -4,
    -4, 2, 6, 8, 8, 6, 2, -4,
    -6, 4, 6, 6, 6, 6, 4, -6,
    -8, 0, 4, 4, 4, 4, 0, -8,
    -16, -8, -6, 0, 0, -6, -8, -16)

KING_MG = (
    -60, -70, -70, -80, -80, -70, -70, -60,
    -50, -60, -60, -70, -70, -60, -60, -50,
    -40, -50, -55, -65, -65, -55, -50, -40,
    -35, -45, -50, -60, -60, -50, -45, -35,
    -25, -35, -40, -50, -50, -40, -35, -25,
    -10, -20, -25, -30, -30, -25, -20, -10,
    14, 14, -4, -18, -18, -6, 14, 14,
    18, 32, 26, -4, -2, 4, 34, 20)

KING_EG = (
    -50, -32, -24, -18, -18, -24, -32, -50,
    -26, -8, 4, 10, 10, 4, -8, -26,
    -18, 8, 24, 30, 30, 24, 8, -18,
    -20, 8, 28, 38, 38, 28, 8, -20,
    -24, 2, 24, 34, 34, 24, 2, -24,
    -28, -6, 12, 20, 20, 12, -6, -28,
    -34, -18, 0, 6, 6, 0, -18, -34,
    -56, -38, -28, -22, -22, -28, -38, -56)

CENTER_DIST = tuple(max(3 - (s & 7), (s & 7) - 4) + max(3 - (s >> 3), (s >> 3) - 4) for s in range(64))


def _build_piece_square():
    knight_eg = tuple(18 - 9 * CENTER_DIST[s ^ 56] for s in range(64))
    bishop_eg = tuple(10 - 5 * CENTER_DIST[s ^ 56] for s in range(64))
    rook_eg = tuple(8 if s // 8 <= 1 else 0 for s in range(64))
    queen_eg = tuple(16 - 7 * CENTER_DIST[s ^ 56] for s in range(64))
    tables_mg = (None, PAWN_MG, KNIGHT_MG, BISHOP_MG, ROOK_MG, QUEEN_MG, KING_MG)
    tables_eg = (None, PAWN_EG, knight_eg, bishop_eg, rook_eg, queen_eg, KING_EG)

    result = []
    for tables in (tables_mg, tables_eg):
        by_color = [[None] * 7, [None] * 7]

        for piece in range(1, 7):
            value = PIECE_VALUE[piece]
            table = tables[piece]
            by_color[chess.WHITE][piece] = [value + table[s ^ 56] for s in range(64)]
            by_color[chess.BLACK][piece] = [-value - table[s] for s in range(64)]
        result.append(by_color)
    return result


PSQ_MG, PSQ_EG = _build_piece_square()

def _mask(files, ranks):
    bb = 0
    for r in ranks:
        for f in files:
            if 0 <= f < 8 and 0 <= r < 8:
                bb |= BB_SQUARES[r * 8 + f]
    return bb


def _build_masks():
    front, passed, shield1, shield2, zone = ([[0] * 64, [0] * 64] for _ in range(5))
    for color in (chess.BLACK, chess.WHITE):
        step = 1 if color else -1

        for sq in range(64):
            f, r = sq & 7, sq >> 3
            ahead = range(r + 1, 8) if color else range(r - 1, -1, -1)
            front[color][sq] = _mask((f,), ahead)
            passed[color][sq] = _mask((f - 1, f, f + 1), ahead)
            shield_files = (f - 1, f, f + 1)
            shield1[color][sq] = _mask(shield_files, (r + step,))
            shield2[color][sq] = _mask(shield_files, (r + 2 * step,))
            zone[color][sq] = (BB_KING_ATTACKS[sq] | BB_SQUARES[sq]
                               | shield2[color][sq])
    return front, passed, shield1, shield2, zone


FRONT_FILE, PASSED_MASK, SHIELD1, SHIELD2, KING_ZONE = _build_masks()
ADJACENT_FILES = tuple(_mask((f - 1, f + 1), range(8)) for f in range(8))
PASSED_MG = (0, 5, 8, 12, 25, 45, 70, 0)
PASSED_EG = (0, 12, 18, 30, 52, 85, 130, 0)

_rng = random.Random(960)

def _rand64():
    return _rng.getrandbits(64)

Z_PIECE = [[[_rand64() for _ in range(64)] for _ in range(7)] for _ in range(2)]
Z_CASTLE = [_rand64() for _ in range(64)]
Z_EP = [_rand64() for _ in range(8)]
Z_SIDE = _rand64()

def _ep_key(board):
    ep = board.ep_square
    if (ep is not None and BB_PAWN_ATTACKS[not board.turn][ep]
            & board.pawns & board.occupied_co[board.turn]):
        return Z_EP[ep & 7]
    return 0


def position_terms(board):
    key = 0 if board.turn else Z_SIDE
    mg = eg = phase = 0
    piece_boards = (board.pawns, board.knights, board.bishops,
                    board.rooks, board.queens, board.kings)
    for color in (chess.WHITE, chess.BLACK):
        own = board.occupied_co[color]

        for piece, bb in enumerate(piece_boards, 1):
            bb &= own
            while bb:
                sq = bb.bit_length() - 1
                bb ^= BB_SQUARES[sq]
                key ^= Z_PIECE[color][piece][sq]
                mg += PSQ_MG[color][piece][sq]
                eg += PSQ_EG[color][piece][sq]
                phase += PHASE_WEIGHT[piece]
    rights = board.clean_castling_rights()
    while rights:
        sq = rights.bit_length() - 1
        rights ^= BB_SQUARES[sq]
        key ^= Z_CASTLE[sq]
    return key ^ _ep_key(board), mg, eg, phase


def make_move(board, move, key, mg, eg, phase):
    us = board.turn
    them = not us
    frm = move.from_square
    to = move.to_square
    piece = board.piece_type_at(frm)
    own_keys, own_mg, own_eg = Z_PIECE[us], PSQ_MG[us], PSQ_EG[us]
    rights = board.clean_castling_rights()
    key ^= Z_SIDE ^ _ep_key(board)

    if piece == KING and board.is_castling(move):
        kingside = board.is_kingside_castling(move)
        base = 0 if us else 56

        if BB_SQUARES[to] & board.occupied_co[us]:
            rook_from = to
        else:
            rook_from = base + (7 if kingside else 0)
        king_to = base + (6 if kingside else 2)
        rook_to = base + (5 if kingside else 3)

        for kind, old, new in ((KING, frm, king_to), (ROOK, rook_from, rook_to)):
            key ^= own_keys[kind][old] ^ own_keys[kind][new]
            mg += own_mg[kind][new] - own_mg[kind][old]
            eg += own_eg[kind][new] - own_eg[kind][old]
    else:
        captured = board.piece_type_at(to)
        capture_sq = to

        if captured is None and piece == PAWN and to == board.ep_square:
            captured = PAWN
            capture_sq = to - 8 if us else to + 8

        if captured is not None:
            key ^= Z_PIECE[them][captured][capture_sq]
            mg -= PSQ_MG[them][captured][capture_sq]
            eg -= PSQ_EG[them][captured][capture_sq]
            phase -= PHASE_WEIGHT[captured]

        placed = move.promotion or piece
        if placed != piece:
            phase += PHASE_WEIGHT[placed]
        key ^= own_keys[piece][frm] ^ own_keys[placed][to]
        mg += own_mg[placed][to] - own_mg[piece][frm]
        eg += own_eg[placed][to] - own_eg[piece][frm]

    board.push(move)

    changed = rights ^ board.clean_castling_rights()
    while changed:
        sq = changed.bit_length() - 1
        changed ^= BB_SQUARES[sq]
        key ^= Z_CASTLE[sq]

    if board.ep_square is not None:
        key ^= _ep_key(board)
    return key, mg, eg, phase

_pawn_cache = {}

def _pawn_structure(wp, bp):
    mg = eg = 0
    passers = [0, 0]
    for color, own, enemy, sign in ((chess.WHITE, wp, bp, 1), (chess.BLACK, bp, wp, -1)):
        bb = own
        while bb:
            sq = bb.bit_length() - 1
            bb ^= BB_SQUARES[sq]
            rank = sq >> 3 if color else 7 - (sq >> 3)
            doubled = FRONT_FILE[color][sq] & own
            if doubled:
                mg -= sign * 8
                eg -= sign * 18
            neighbours = ADJACENT_FILES[sq & 7] & own

            if not neighbours:
                mg -= sign * 12
                eg -= sign * 14
            elif BB_PAWN_ATTACKS[not color][sq] & own:
                mg += sign * (4 + 2 * rank)
                eg += sign * (2 + rank)
            
            if not doubled and not PASSED_MASK[color][sq] & enemy:
                passers[color] |= BB_SQUARES[sq]
                mg += sign * PASSED_MG[rank]
                eg += sign * PASSED_EG[rank]

    white_attacks = ((wp & ~chess.BB_FILE_A) << 7 | (wp & ~chess.BB_FILE_H) << 9) & BB_ALL
    black_attacks = (bp & ~chess.BB_FILE_A) >> 9 | (bp & ~chess.BB_FILE_H) >> 7
    entry = (mg, eg, passers[chess.WHITE], passers[chess.BLACK], white_attacks, black_attacks)
    if len(_pawn_cache) >= PAWN_CACHE_LIMIT:
        _pawn_cache.clear()
    _pawn_cache[wp, bp] = entry
    return entry

def _passer_terms(board, color, passed, own_king, enemy_king, enemy_has_pieces):
    bonus = 0

    while passed:
        sq = passed.bit_length() - 1
        passed ^= BB_SQUARES[sq]
        rank = sq >> 3 if color else 7 - (sq >> 3)
        stop = sq + 8 if color else sq - 8
        if rank >= 3:
            weight = rank - 2
            bonus += weight * (5 * chess.square_distance(enemy_king, stop) - 2 * chess.square_distance(own_king, stop))
            if board.occupied & BB_SQUARES[stop]:
                bonus -= 8 * weight

        if not enemy_has_pieces and not FRONT_FILE[color][sq] & board.occupied:
            queening = (sq & 7) + (56 if color else 0)
            steps = min(5, 7 - rank)
            reach = chess.square_distance(enemy_king, queening)
            if board.turn != color:
                reach -= 1
            if reach > steps:
                bonus += 450 + 20 * rank
    return bonus

def evaluate(board, mg, eg, phase):
    occupied = board.occupied
    white = board.occupied_co[chess.WHITE]
    black = board.occupied_co[chess.BLACK]
    pawns, knights, bishops = board.pawns, board.knights, board.bishops
    rooks, queens, kings = board.rooks, board.queens, board.kings
    wp = pawns & white
    bp = pawns & black
    entry = _pawn_cache.get((wp, bp)) or _pawn_structure(wp, bp)
    pawn_mg, pawn_eg, white_passed, black_passed, white_attacks, black_attacks = entry
    mg += pawn_mg
    eg += pawn_eg
    white_king = (kings & white).bit_length() - 1
    black_king = (kings & black).bit_length() - 1

    for color, own, own_pawns, enemy_pawns, enemy_attacks, own_king, enemy_king in ((chess.WHITE, white, wp, bp, black_attacks, white_king, black_king), (chess.BLACK, black, bp, wp, white_attacks, black_king, white_king)):
        side_mg = side_eg = 0
        attackers = units = 0
        zone = KING_ZONE[not color][enemy_king]
        safe = ~(own | enemy_attacks)

        bb = knights & own
        while bb:
            sq = bb.bit_length() - 1
            bb ^= BB_SQUARES[sq]
            attacks = BB_KNIGHT_ATTACKS[sq]
            mobility = (attacks & safe).bit_count() - 4
            side_mg += 4 * mobility
            side_eg += 4 * mobility
            hits = attacks & zone
            if hits:
                attackers += 1
                units += 2 * hits.bit_count()

        bb = bishops & own
        if bb & (bb - 1):
            side_mg += 30
            side_eg += 50

        while bb:
            sq = bb.bit_length() - 1
            bb ^= BB_SQUARES[sq]
            attacks = BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occupied]
            mobility = (attacks & safe).bit_count() - 6
            side_mg += 5 * mobility
            side_eg += 4 * mobility
            hits = attacks & zone
            if hits:
                attackers += 1
                units += 2 * hits.bit_count()

        bb = rooks & own
        while bb:
            sq = bb.bit_length() - 1
            bb ^= BB_SQUARES[sq]
            attacks = (BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occupied] | BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occupied])
            mobility = (attacks & safe).bit_count() - 7
            side_mg += 2 * mobility
            side_eg += 4 * mobility
            file_bb = BB_FILES[sq & 7]
            if not file_bb & own_pawns:
                if file_bb & enemy_pawns:
                    side_mg += 12
                    side_eg += 8
                else:
                    side_mg += 26
                    side_eg += 12
            hits = attacks & zone
            if hits:
                attackers += 1
                units += 3 * hits.bit_count()

        bb = queens & own
        has_queen = bb
        while bb:
            sq = bb.bit_length() - 1
            bb ^= BB_SQUARES[sq]
            attacks = (BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occupied]
                       | BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occupied]
                       | BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occupied])
            mobility = (attacks & safe).bit_count() - 13
            side_mg += mobility
            side_eg += 2 * mobility
            hits = attacks & zone
            if hits:
                attackers += 1
                units += 4 * hits.bit_count()

        if attackers >= 2:
            danger = min(units * units // 3, 400)
            side_mg += danger if has_queen else danger // 3

        if (own_king >> 3 if color else 7 - (own_king >> 3)) <= 1:
            side_mg += (12 * (SHIELD1[color][own_king] & own_pawns).bit_count()
                        + 6 * (SHIELD2[color][own_king] & own_pawns).bit_count())
            king_file = own_king & 7
            for f in range(max(0, king_file - 1), min(8, king_file + 2)):
                if not BB_FILES[f] & own_pawns:
                    side_mg -= 14

        if color:
            mg += side_mg
            eg += side_eg
        else:
            mg -= side_mg
            eg -= side_eg

    if white_passed:
        eg += _passer_terms(board, chess.WHITE, white_passed, white_king,
                            black_king, black & ~(pawns | kings))
    if black_passed:
        eg -= _passer_terms(board, chess.BLACK, black_passed, black_king,
                            white_king, white & ~(pawns | kings))

    if phase > MAX_PHASE:
        phase = MAX_PHASE
    score = (mg * phase + eg * (MAX_PHASE - phase)) // MAX_PHASE

    if score:
        if score > 0:
            strong, weak, strong_pawns, weak_pawns = white, black, wp, bp
            strong_king, weak_king = white_king, black_king
        else:
            strong, weak, strong_pawns, weak_pawns = black, white, bp, wp
            strong_king, weak_king = black_king, white_king
        if not strong_pawns:
            lead = 0
            for piece_bb, value in ((knights, 320), (bishops, 330), (rooks, 500), (queens, 900)):
                lead += value * ((piece_bb & strong).bit_count() - (piece_bb & weak).bit_count())
            only_knights = not strong & (bishops | rooks | queens)
            
            if lead < 400 or (only_knights and not weak_pawns and (knights & strong).bit_count() <= 2):
                score = int(score / 8)
            elif not weak_pawns:
                drive = (12 * CENTER_DIST[weak_king] + 6 * (7 - chess.square_distance(strong_king, weak_king)))
                score += drive if score > 0 else -drive

    clock = board.halfmove_clock
    if clock > 20:
        score = int(score * (220 - clock) / 200)

    return (score if board.turn else -score) + TEMPO

_eval_cache = {}

def cached_evaluate(board, key, mg, eg, phase):
    if not USE_EVAL_CACHE or board.halfmove_clock > 20:
        return evaluate(board, mg, eg, phase)
    value = _eval_cache.get(key)
    if value is None:
        if len(_eval_cache) >= EVAL_CACHE_LIMIT:
            _eval_cache.clear()
        value = _eval_cache[key] = evaluate(board, mg, eg, phase)
    return value

def _encode(move):
    return move.from_square | move.to_square << 6 | (move.promotion or 0) << 12

def _decode(code):
    return chess.Move(code & 63, code >> 6 & 63, code >> 12 or None)

def see(board, move):
    to = move.to_square
    frm = move.from_square
    occupied = board.occupied ^ BB_SQUARES[frm]
    gains = [SEE_VALUE[board.piece_type_at(to) or PAWN]]
    on_square = SEE_VALUE[board.piece_type_at(frm)]
    color = not board.turn
    boards = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    
    while True:
        attackers = board.attackers_mask(color, to, occupied) & occupied
        if not attackers:
            break
        for piece, bb in enumerate(boards, 1):
            subset = attackers & bb
            if subset:
                break
        if piece == KING and board.attackers_mask(not color, to, occupied) & occupied:
            break
        gains.append(on_square - gains[-1])
        on_square = SEE_VALUE[piece]
        occupied ^= subset & -subset
        color = not color
    
    for i in range(len(gains) - 1, 0, -1):
        gains[i - 1] = -max(-gains[i - 1], gains[i])
    return gains[0]

LMR_TABLE = [[int(0.75 + math.log(d) * math.log(m) / 2.25) if d and m else 0 for m in range(64)] for d in range(MAX_PLY)]

class _Timeout(Exception):
    pass

class Engine:
    def __init__(self):
        self.tt = [None] * TT_SIZE
        self.history = [[0] * 4096, [0] * 4096]
        self.killers = [(0, 0)] * (MAX_PLY + 1)
        self.keys = []
        self.root_index = 0
        self.seen = {}
        self.board = None
        self.deadline = 0.0
        self.generation = 0
        self.nodes = 0
        self.depth = 0
        self.score = 0
        self.best_move = None

    def ordered_moves(self, tt_code, ply):
        board = self.board
        if not USE_ORDERING:
            yield from list(board.generate_legal_moves())
            return
        if tt_code:
            move = _decode(tt_code)
            if board.is_legal(move):
                yield move
            else:
                tt_code = 0

        noisy, late = self.noisy_moves(tt_code, False)
        for item in noisy:
            yield item[2]

        first, second = self.killers[ply]
        for code in (first, second):
            if code and code != tt_code:
                move = _decode(code)
                if board.is_legal(move) and not board.is_capture(move):
                    yield move

        history = self.history[board.turn]
        ep = board.ep_square
        piece_type_at = board.piece_type_at
        table = PSQ_MG[board.turn]
        sign = 1 if board.turn else -1
        quiets = []

        for move in board.generate_legal_moves(BB_ALL, BB_ALL & ~board.occupied_co[not board.turn]):
            if move.promotion:
                continue
            frm = move.from_square
            to = move.to_square
            if to == ep and board.is_en_passant(move):
                continue
            code = frm | to << 6
            if code == tt_code or code == first or code == second:
                continue
            score = history[code]
            if USE_PST_ORDER:
                values = table[piece_type_at(frm)]
                score += sign * (values[to] - values[frm])
            quiets.append((score, code, move))
        quiets.sort(reverse=True)
        for item in quiets:
            yield item[2]

        for item in late:
            yield item[2]

    def noisy_moves(self, skip_code, quiescence):
        board = self.board
        piece_type_at = board.piece_type_at
        good = []
        late = []
        moves = list(board.generate_legal_captures())
        turn = board.turn
        seventh = (board.pawns & board.occupied_co[turn] & (chess.BB_RANK_7 if turn else chess.BB_RANK_2))
        if seventh:
            moves += board.generate_legal_moves(seventh, BB_ALL & ~board.occupied)
        
        for move in moves:
            promotion = move.promotion
            code = move.from_square | move.to_square << 6 | (promotion or 0) << 12
            if code == skip_code:
                continue
            victim = piece_type_at(move.to_square)
            attacker = piece_type_at(move.from_square)
            if victim is None:
                victim = PAWN if not promotion else 0
            score = PIECE_VALUE[victim] * 16 - attacker
            
            if promotion:
                if promotion != QUEEN:
                    if not quiescence:
                        late.append((score - 20000, code, move))
                    continue
                score += 16000

            elif (USE_SEE and PIECE_VALUE[attacker] > PIECE_VALUE[victim] and see(board, move) < 0):
                if not quiescence:
                    late.append((score, code, move))
                continue
            good.append((score, code, move))

        good.sort(reverse=True)
        late.sort(reverse=True)
        return good, late

    def remember_cutoff(self, code, ply, depth, tried):
        first = self.killers[ply][0]
        if code != first:
            self.killers[ply] = (code, first)
        history = self.history[self.board.turn]
        bonus = min(depth * depth * 16, 1600)
        index = code & 4095
        history[index] += bonus - history[index] * bonus // HISTORY_MAX
        for other in tried:
            index = other & 4095
            history[index] -= bonus + history[index] * bonus // HISTORY_MAX

    def draw_score(self, key, ply, phase):
        board = self.board
        clock = board.halfmove_clock
        if clock >= 100:
            return -MATE + ply if board.is_checkmate() else 0
        if phase <= 2 and not board.pawns and board.is_insufficient_material():
            return 0
        if clock >= 4:
            window = self.keys[-clock - 1:-1]
            if window.count(key) >= 2:
                return 0
            search_start = max(self.root_index, len(self.keys) - clock - 1)
            if key in self.keys[search_start:-1]:
                return 0
        return None

    def search(self, depth, alpha, beta, ply, key, mg, eg, phase, null_ok, history_clean):
        self.nodes += 1
        if not self.nodes & 15 and time.perf_counter() >= self.deadline:
            raise _Timeout

        board = self.board
        clock = board.halfmove_clock
        draw = self.draw_score(key, ply, phase)
        if draw is not None:
            return draw
        keys = self.keys

        if alpha < -MATE + ply:
            alpha = -MATE + ply
        if beta > MATE - ply - 1:
            beta = MATE - ply - 1
        if alpha >= beta:
            return alpha

        in_check = board.is_check()
        if in_check and USE_CHECK_EXT:
            depth += 1
        if depth <= 0 or ply >= MAX_PLY:
            return self.quiescence(alpha, beta, ply, key, mg, eg, phase)

        pv_node = beta - alpha > 1
        index = key & TT_MASK
        entry = self.tt[index]
        tt_code = 0

        if entry is not None and entry[0] == key:
            _, tt_depth, flag, score, tt_code, generation, entry_clean = entry
            if (tt_depth >= depth and not pv_node and clock == 0 and history_clean and entry_clean):
                if score > MATE_BOUND:
                    score -= ply
                elif score < -MATE_BOUND:
                    score += ply
                if (flag == EXACT or (flag == LOWER and score >= beta)
                        or (flag == UPPER and score <= alpha)):
                    return score

        static = 0
        prunable = not pv_node and not in_check and -MATE_BOUND < beta < MATE_BOUND
        if prunable:
            static = cached_evaluate(board, key, mg, eg, phase)

            if USE_PRUNING and depth <= 3 and static - 100 * depth >= beta:
                return static

            if (USE_NULL_MOVE and null_ok and depth >= 2 and static >= beta
                    and board.occupied_co[board.turn] & ~(board.pawns | board.kings)):
                reduction = 2 + depth // 4
                child_key = key ^ Z_SIDE ^ _ep_key(board)
                board.push(chess.Move.null())
                board.halfmove_clock = 0
                keys.append(child_key)
                score = -self.search(depth - 1 - reduction, -beta, -beta + 1, ply + 1, child_key, mg, eg, phase, False, False)
                keys.pop()
                board.pop()
                if score >= beta:
                    return beta if score > MATE_BOUND else score

        original_alpha = alpha
        best = -INF
        best_code = 0
        count = 0
        tried = []
        killers = self.killers[ply]
        for move in self.ordered_moves(tt_code, ply):
            count += 1
            promotion = move.promotion
            quiet = not promotion and not board.is_capture(move)
            code = move.from_square | move.to_square << 6 | (promotion or 0) << 12

            if (USE_PRUNING and quiet and prunable and depth <= 3 and best > -MATE_BOUND):
                if count > 3 + 2 * depth * depth:
                    continue
                if depth <= 2 and static + 60 + 100 * depth <= alpha:
                    continue

            child_history_clean = history_clean or board.is_zeroing(move)
            child_key, child_mg, child_eg, child_phase = make_move(board, move, key, mg, eg, phase)
            keys.append(child_key)

            if count == 1 or not (USE_PVS or USE_LMR):
                score = -self.search(depth - 1, -beta, -alpha, ply + 1, child_key, child_mg, child_eg, child_phase, True, child_history_clean)
            else:
                reduction = 0
                if (USE_LMR and depth >= 3 and count > 3 and quiet and not in_check and not board.is_check()):
                    reduction = LMR_TABLE[min(depth, 63)][min(count, 63)]
                    if pv_node:
                        reduction -= 1
                    if code in killers:
                        reduction -= 1
                    reduction = max(0, min(reduction, depth - 2))
                window = -alpha - 1 if USE_PVS else -beta
                score = -self.search(depth - 1 - reduction, window, -alpha, ply + 1, child_key, child_mg, child_eg, child_phase, True, child_history_clean)
                
                if reduction and score > alpha:
                    score = -self.search(depth - 1, window, -alpha, ply + 1, child_key,child_mg, child_eg, child_phase, True,child_history_clean)
                if USE_PVS and alpha < score < beta:
                    score = -self.search(depth - 1, -beta, -alpha, ply + 1, child_key,child_mg, child_eg, child_phase, True,child_history_clean)

            keys.pop()
            board.pop()

            if score > best:
                best = score
                if score > alpha:
                    best_code = code
                    alpha = score
                    if alpha >= beta:
                        if quiet and USE_KILLERS_HISTORY:
                            self.remember_cutoff(code, ply, depth, tried)
                        break
            if quiet:
                tried.append(code)

        if not count:
            return -MATE + ply if in_check else 0

        if USE_TT:
            flag = (LOWER if best >= beta else EXACT if best > original_alpha else UPPER)
            stored = best
            if stored > MATE_BOUND:
                stored += ply
            elif stored < -MATE_BOUND:
                stored -= ply
            old = self.tt[index]
            if (old is None or old[5] != self.generation or old[0] == key or depth >= old[1] - 2):
                self.tt[index] = (key, depth, flag, stored, best_code or tt_code, self.generation, history_clean and clock == 0)
        return best

    def quiescence(self, alpha, beta, ply, key, mg, eg, phase):
        self.nodes += 1
        if not self.nodes & 15 and time.perf_counter() >= self.deadline:
            raise _Timeout

        board = self.board
        draw = self.draw_score(key, ply, phase)
        if draw is not None:
            return draw
        in_check = board.is_check()
        if not USE_QSEARCH:
            if not any(board.generate_legal_moves()):
                return -MATE + ply if in_check else 0
            return evaluate(board, mg, eg, phase)

        if in_check:
            moves = list(self.ordered_moves(0, min(ply, MAX_PLY)))
            if not moves:
                return -MATE + ply
            if ply >= MAX_PLY:
                return evaluate(board, mg, eg, phase)
            best = static = -INF
        else:
            best = static = cached_evaluate(board, key, mg, eg, phase)
            if best >= beta or ply >= MAX_PLY:
                if not any(board.generate_legal_moves()):
                    return 0
                return best
            if best > alpha:
                alpha = best
            moves = [item[2] for item in self.noisy_moves(0, True)[0]]
            if not moves and not any(board.generate_legal_moves()):
                return 0

        for move in moves:
            if not in_check and not move.promotion:
                victim = board.piece_type_at(move.to_square) or PAWN
                if static + PIECE_VALUE[victim] + 180 <= alpha:
                    continue
            child = make_move(board, move, key, mg, eg, phase)
            self.keys.append(child[0])
            score = -self.quiescence(-beta, -alpha, ply + 1, *child)
            self.keys.pop()
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best

    def search_root(self, moves, depth, alpha, beta, terms, history_clean):
        board = self.board
        best = -INF
        for number, move in enumerate(moves):
            child_history_clean = history_clean or board.is_zeroing(move)
            child_key, mg, eg, phase = make_move(board, move, *terms)
            self.keys.append(child_key)
            if number == 0 or not USE_PVS:
                score = -self.search(depth - 1, -beta, -alpha, 1, child_key, mg, eg, phase, True, child_history_clean)
            else:
                score = -self.search(depth - 1, -alpha - 1, -alpha, 1, child_key,mg, eg, phase, True, child_history_clean)
                if score > alpha:
                    score = -self.search(depth - 1, -beta, -alpha, 1, child_key, mg, eg, phase, True, child_history_clean)
            self.keys.pop()
            board.pop()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
                moves.insert(0, moves.pop(number))
                if alpha >= beta:
                    break
        return best

    def game_history(self, board, key):
        clock = board.halfmove_clock
        ply = board.ply()
        if self.seen and ply <= max(self.seen) - 2:
            self.seen.clear()

        self.seen[ply] = key
        history = []
        available = min(clock, len(board.move_stack))
        if available:
            replay = board.copy(stack=available)
            for _ in range(available):
                replay.pop()
                history.append(position_terms(replay)[0])
            history.reverse()
        elif clock:
            history = [self.seen[p] for p in range(ply - clock, ply) if p in self.seen]
        return history

    def new_move(self):
        self.generation += 1
        self.killers = self.killers[2:] + [(0, 0), (0, 0)]
        for table in self.history:
            table[:] = [value // 2 for value in table]

    def think(self, board, time_limit, max_depth=MAX_PLY - 1):
        start = time.perf_counter()
        self.deadline = start + max(0.0, time_limit * TIME_FRACTION - TIME_MARGIN)
        self.nodes = self.depth = self.score = 0

        root = board.copy()
        root.castling_rights = root.clean_castling_rights()
        self.board = root
        terms = position_terms(root)
        key = terms[0]
        self.new_move()
        history = self.game_history(board, key)
        self.keys = history + [key]
        self.root_index = len(history)
        history_clean = root.halfmove_clock == 0

        entry = self.tt[key & TT_MASK]
        tt_code = entry[4] if entry is not None and entry[0] == key else 0
        moves = list(self.ordered_moves(tt_code, 0))
        if not moves:
            return None
        self.best_move = moves[0]

        if len(moves) > 1:
            try:
                self.deepen(moves, terms, max_depth, history_clean)
            except _Timeout:
                pass

        root = board.copy(stack=False)
        root.castling_rights = root.clean_castling_rights()
        self.seen[board.ply() + 1] = make_move(root, self.best_move, *terms)[0]
        return self.best_move

    def deepen(self, moves, terms, max_depth, history_clean):
        score = 0
        for depth in range(1, max_depth + 1):
            delta = 35
            if USE_ASPIRATION and depth >= 4 and abs(score) < MATE_BOUND:
                alpha, beta = score - delta, score + delta
            else:
                alpha, beta = -INF, INF
            while True:
                result = self.search_root(moves, depth, alpha, beta, terms,
                                          history_clean)
                if result <= alpha:
                    alpha = max(-INF, result - delta)
                elif result >= beta:
                    beta = min(INF, result + delta)
                else:
                    break
                delta *= 4
            score = result
            self.score = score
            self.depth = depth
            self.best_move = moves[0]

            if abs(score) > MATE_BOUND and depth >= MATE - abs(score) + 2:
                break
            if time.perf_counter() >= self.deadline:
                break

_ENGINE = Engine()

def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    _ENGINE.best_move = None
    try:
        move = _ENGINE.think(board, time_limit)
    except Exception:
        move = _ENGINE.best_move
    if move is None or move not in board.legal_moves:
        move = next(iter(board.legal_moves), chess.Move.null())
    return move