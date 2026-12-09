"""
Chessbot League 2026 - v2.py
High-performance Chess960 / Standard Chess Engine (Python 3.11).
Features:
- Incremental 64-bit Zobrist Hashing (pieces, side, EP, Chess960 castling, pawn key)
- 2-Bucket Packed Transposition Table (depth-preferred + always-replace) with static eval
- Fixed-size Direct-Mapped Evaluation Cache & Pawn Structure Cache
- FastBoard pure-Python Bitboard Engine with Kindergarten sliding tables & staged movegen
- Seamless python-chess Fallback Engine for any Finals rule-change variants
"""

import math
import random
import time
import chess
from chess import (
  BB_ALL, BB_DIAG_ATTACKS, BB_DIAG_MASKS, BB_FILE_ATTACKS, BB_FILE_MASKS,
  BB_KING_ATTACKS, BB_KNIGHT_ATTACKS, BB_PAWN_ATTACKS, BB_RANK_ATTACKS,
  BB_RANK_MASKS, BB_SQUARES,
)

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6
BLACK, WHITE = 0, 1

MATE = 30000
MATE_BOUND = 29000
INF = 32000
MAX_PLY = 64
NO_EVAL = -32768

TT_NONE, TT_UPPER, TT_LOWER, TT_EXACT = 0, 1, 2, 3

TT_SIZE = 1 << 19          # 524,288 slots (262,144 2-slot buckets)
TT_MASK = TT_SIZE - 1
EVAL_CACHE_SIZE = 1 << 18  # 262,144 slots
EVAL_CACHE_MASK = EVAL_CACHE_SIZE - 1
PAWN_CACHE_SIZE = 1 << 14  # 16,384 slots
PAWN_CACHE_MASK = PAWN_CACHE_SIZE - 1

HISTORY_MAX = 16384
MAX_PHASE = 24
PHASE_WEIGHT = (0, 0, 1, 1, 2, 4, 0)

MG_VALUE = (0, 88, 325, 345, 485, 980, 0)
EG_VALUE = (0, 102, 295, 325, 525, 955, 0)
SEE_VALUE = (0, 100, 325, 335, 500, 975, 20000)

LIGHT_SQUARES = 0x55AA55AA55AA55AA
DARK_SQUARES = 0xAA55AA55AA55AA55

BB_SQ = tuple(1 << s for s in range(64))
FILE_BB = tuple(0x0101010101010101 << f for f in range(8))
RANK_BB = tuple(0xFF << (8 * r) for r in range(8))
NOT_FILE_A = ~FILE_BB[0] & BB_ALL
NOT_FILE_H = ~FILE_BB[7] & BB_ALL

KNIGHT_ATK = tuple(BB_KNIGHT_ATTACKS[s] for s in range(64))
KING_ATK = tuple(BB_KING_ATTACKS[s] for s in range(64))
PAWN_ATK = (tuple(BB_PAWN_ATTACKS[False][s] for s in range(64)), tuple(BB_PAWN_ATTACKS[True][s] for s in range(64)))
SQ_DIST = tuple(tuple(max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3))) for b in range(64)) for a in range(64))
CENTER_DIST = tuple(max(3 - (s & 7), (s & 7) - 4) + max(3 - (s >> 3), (s >> 3) - 4) for s in range(64))


def _build_attack_tables():
  def ray_atk(sq, occ, dirs):
    atk, r0, f0 = 0, sq >> 3, sq & 7
    for dr, df in dirs:
      r, f = r0 + dr, f0 + df
      while 0 <= r < 8 and 0 <= f < 8:
        b = 1 << (r * 8 + f); atk |= b
        if occ & b: break
        r += dr; f += df
    return atk

  bishop_mask, bishop_atk = [0] * 64, [{} for _ in range(64)]
  file_mask, file_atk = [0] * 64, [{} for _ in range(64)]
  rank_atk = [[0] * 64 for _ in range(64)]
  diag_empty, orth_empty = [0] * 64, [0] * 64
  between, line = [[0] * 64 for _ in range(64)], [[0] * 64 for _ in range(64)]
  b_dirs, r_dirs = ((1, 1), (-1, -1), (1, -1), (-1, 1)), ((0, 1), (0, -1), (1, 0), (-1, 0))

  for sq in range(64):
    r0, f0 = sq >> 3, sq & 7
    bbits = [1 << (r * 8 + f) for r in range(1, 7) for f in range(1, 7) if r * 8 + f != sq and abs(r - r0) == abs(f - f0)]
    bm = 0
    for b in bbits: bm |= b
    bishop_mask[sq] = bm
    bd, nb = bishop_atk[sq], len(bbits)
    for idx in range(1 << nb):
      occ_b = 0
      for i in range(nb):
        if (idx >> i) & 1: occ_b |= bbits[i]
      bd[occ_b] = ray_atk(sq, occ_b, b_dirs)

    file_mask[sq] = (0x0001010101010100 << f0) & ~(1 << sq)
    fd = file_atk[sq]
    fbits = [1 << (r * 8 + f0) for r in range(1, 7) if r != r0]
    nf = len(fbits)
    for idx in range(1 << nf):
      occ_f = 0
      for i in range(nf):
        if (idx >> i) & 1: occ_f |= fbits[i]
      fd[occ_f] = ray_atk(sq, occ_f, ((1, 0), (-1, 0)))

    for idx in range(64):
      rank_atk[sq][idx] = ray_atk(sq, idx << ((sq & 56) + 1), ((0, 1), (0, -1)))
    diag_empty[sq], orth_empty[sq] = ray_atk(sq, 0, b_dirs), ray_atk(sq, 0, r_dirs)

    for sq2 in range(64):
      if sq == sq2: continue
      r1, f1 = sq2 >> 3, sq2 & 7
      dr, df = r1 - r0, f1 - f0
      if dr == 0 or df == 0 or abs(dr) == abs(df):
        sr = (1 if dr > 0 else -1) if dr else 0
        sf = (1 if df > 0 else -1) if df else 0
        bw = 0; r, f = r0 + sr, f0 + sf
        while r != r1 or f != f1:
          bw |= 1 << (r * 8 + f); r += sr; f += sf
        between[sq][sq2] = bw
        ln = (1 << sq) | (1 << sq2) | bw
        r, f = r0 - sr, f0 - sf
        while 0 <= r < 8 and 0 <= f < 8: ln |= 1 << (r * 8 + f); r -= sr; f -= sf
        r, f = r1 + sr, f1 + sf
        while 0 <= r < 8 and 0 <= f < 8: ln |= 1 << (r * 8 + f); r += sr; f += sf
        line[sq][sq2] = ln

  return (
    tuple(bishop_mask), tuple(bishop_atk), tuple(file_mask), tuple(file_atk),
    tuple(tuple(x) for x in rank_atk), tuple((sq & 56) + 1 for sq in range(64)),
    tuple(diag_empty), tuple(orth_empty), tuple(tuple(x) for x in between), tuple(tuple(x) for x in line),
  )


BISHOP_MASK, BISHOP_ATK, FILE_MASK, FILE_ATK, RANK_ATK, RSHIFT, DIAG_EMPTY, ORTH_EMPTY, BETWEEN_BB, LINE_BB = _build_attack_tables()


def bishop_attacks(sq: int, occ: int) -> int:
  return BISHOP_ATK[sq][occ & BISHOP_MASK[sq]]


def rook_attacks(sq: int, occ: int) -> int:
  return RANK_ATK[sq][(occ >> RSHIFT[sq]) & 63] | FILE_ATK[sq][occ & FILE_MASK[sq]]


# PeSTO-calibrated Piece-Square Tables (rank 8 -> rank 1)
PAWN_MG = (
  0,0,0,0,0,0,0,0, 98,134,61,95,68,126,34,-11, -6,7,26,31,65,56,25,-20, -14,13,6,21,23,12,17,-23,
  -27,-2,-5,12,17,6,10,-25, -26,-4,-4,-10,3,3,33,-12, -35,-1,-20,-23,-15,24,38,-22, 0,0,0,0,0,0,0,0,
)
PAWN_EG = (
  0,0,0,0,0,0,0,0, 178,173,158,134,147,132,165,187, 94,100,85,67,56,53,82,84, 32,24,13,5,-2,4,17,17,
  13,9,-3,-7,-7,-8,3,-1, 4,7,-6,1,0,-5,-1,-8, 13,8,8,10,13,0,2,-7, 0,0,0,0,0,0,0,0,
)
KNIGHT_MG = (
  -167,-89,-34,-49,61,-97,-15,-107, -73,-41,72,36,23,62,7,-17, -47,60,37,65,84,129,73,44, -9,17,19,53,37,69,18,22,
  -13,4,16,13,28,19,21,-8, -23,-9,12,10,19,17,25,-16, -29,-53,-12,-3,-1,18,-14,-19, -105,-21,-58,-33,-17,-28,-19,-23,
)
KNIGHT_EG = (
  -58,-38,-13,-28,-31,-27,-63,-99, -25,-8,-25,-2,-9,-25,-24,-52, -24,-20,10,9,-1,-9,-19,-41, -17,3,22,22,22,11,8,-18,
  -18,-6,16,25,16,17,4,-18, -23,-3,-1,15,10,-3,-20,-22, -42,-20,-10,-5,-2,-20,-23,-44, -29,-51,-23,-15,-22,-18,-50,-64,
)
BISHOP_MG = (
  -29,4,-82,-37,-25,-42,7,-8, -26,16,-18,-13,30,59,18,-47, -16,37,43,40,35,50,37,-2, -4,5,19,50,37,37,7,-2,
  -6,13,13,26,34,12,10,4, 0,15,15,15,14,27,18,10, 4,15,16,0,7,21,33,1, -33,-3,-14,-21,-13,-12,-39,-21,
)
BISHOP_EG = (
  -14,-21,-11,-8,-7,-9,-17,-24, -8,-4,7,-12,-3,-13,-4,-14, 2,-8,0,-1,-2,6,0,4, -3,9,12,9,14,10,3,2,
  -6,3,13,19,7,10,-3,-9, -12,-3,8,10,13,3,-7,-15, -14,-18,-7,-1,4,-9,-15,-27, -23,-9,-23,-5,-9,-16,-5,-17,
)
ROOK_MG = (
  32,42,32,51,63,9,31,43, 27,32,58,62,80,67,26,44, -5,19,26,36,17,45,61,16, -24,-11,7,26,24,35,-8,-20,
  -36,-26,-12,-1,9,-7,6,-23, -45,-25,-16,-17,3,0,-5,-33, -44,-16,-20,-9,-1,11,-6,-71, -19,-13,1,17,16,7,-37,-26,
)
ROOK_EG = (
  13,10,18,15,12,12,8,5, 11,13,13,11,-3,3,8,3, 7,7,7,5,4,-3,-5,-3, 4,3,13,1,2,1,-1,2,
  3,5,8,4,-5,-6,-8,-11, -4,0,-5,-1,-7,-12,-8,-16, -6,-6,0,2,-9,-9,-11,-3, -9,2,3,-1,-5,-13,4,-20,
)
QUEEN_MG = (
  -28,0,29,12,59,44,43,45, -24,-39,-5,1,-16,57,28,54, -13,-17,7,8,29,56,47,57, -27,-27,-16,-16,-1,17,-2,1,
  -9,-26,-9,-10,-2,-4,3,-3, -14,2,-11,-2,-5,2,14,5, -35,-8,11,2,8,15,-3,1, -1,-18,-9,10,-15,-25,-31,-50,
)
QUEEN_EG = (
  -9,22,22,27,27,19,10,20, -17,20,32,41,58,25,30,0, -20,6,9,49,47,35,19,9, 3,22,24,45,57,40,57,36,
  -18,28,19,47,31,34,39,23, -16,-27,15,6,9,17,10,5, -22,-23,-30,-16,-16,-23,-36,-32, -33,-28,-22,-43,-5,-32,-20,-41,
)
KING_MG = (
  -65,23,16,-15,-56,-34,2,13, 29,-1,-20,-7,-8,-4,-38,-29, -9,24,2,-16,-20,6,22,-22, -17,-20,-12,-27,-30,-25,-14,-36,
  -49,-1,-27,-39,-46,-44,-33,-51, -14,-14,-22,-46,-44,-30,-15,-27, 1,7,-8,-64,-43,-16,9,8, -15,36,12,-54,-8,-28,24,14,
)
KING_EG = (
  -74,-35,-18,-18,-11,15,4,-17, -12,17,14,17,17,38,23,11, 10,17,23,15,20,45,44,13, -8,22,24,27,26,33,26,3,
  -18,-4,21,24,27,23,9,-11, -19,-3,11,21,23,16,7,-9, -27,-11,4,13,14,4,-5,-17, -53,-33,-12,-14,-14,-19,-34,-56,
)


def _build_pst():
  mg_t = (None, PAWN_MG, KNIGHT_MG, BISHOP_MG, ROOK_MG, QUEEN_MG, KING_MG)
  eg_t = (None, PAWN_EG, KNIGHT_EG, BISHOP_EG, ROOK_EG, QUEEN_EG, KING_EG)
  psq_mg = [[None] * 7, [None] * 7]
  psq_eg = [[None] * 7, [None] * 7]
  for p in range(1, 7):
    mv, ev, mt, et = MG_VALUE[p], EG_VALUE[p], mg_t[p], eg_t[p]
    psq_mg[WHITE][p] = tuple(mv + mt[s ^ 56] for s in range(64))
    psq_mg[BLACK][p] = tuple(-(mv + mt[s]) for s in range(64))
    psq_eg[WHITE][p] = tuple(ev + et[s ^ 56] for s in range(64))
    psq_eg[BLACK][p] = tuple(-(ev + et[s]) for s in range(64))
  return tuple(tuple(x) for x in psq_mg), tuple(tuple(x) for x in psq_eg)


PSQ_MG, PSQ_EG = _build_pst()


def _mask(files, ranks):
  bb = 0
  for r in ranks:
    if 0 <= r < 8:
      for f in files:
        if 0 <= f < 8: bb |= 1 << (r * 8 + f)
  return bb


def _build_eval_masks():
  front, passed, behind_adj, shield1, shield2, kzone = ([[0] * 64, [0] * 64] for _ in range(6))
  for c in (BLACK, WHITE):
    step = 1 if c else -1
    for sq in range(64):
      f, r = sq & 7, sq >> 3
      ahead = range(r + 1, 8) if c else range(r - 1, -1, -1)
      boe = range(0, r + 1) if c else range(r, 8)
      sf = (f - 1, f, f + 1)
      front[c][sq], passed[c][sq], behind_adj[c][sq] = _mask((f,), ahead), _mask(sf, ahead), _mask((f - 1, f + 1), boe)
      shield1[c][sq], shield2[c][sq] = _mask(sf, (r + step,)), _mask(sf, (r + 2 * step,))
      kzone[c][sq] = KING_ATK[sq] | BB_SQ[sq] | shield2[c][sq]
  adj_files = tuple(_mask((f - 1, f + 1), range(8)) for f in range(8))
  king_flank = tuple(_mask((f - 1, f, f + 1), range(8)) for f in range(8))
  king_flank_files = tuple(tuple(FILE_BB[x] for x in range(max(0, f - 1), min(8, f + 2))) for f in range(8))
  trap_b = [[0] * 64, [0] * 64]
  trap_b[WHITE][48], trap_b[WHITE][55] = BB_SQ[41] | BB_SQ[50], BB_SQ[46] | BB_SQ[53]
  trap_b[BLACK][8], trap_b[BLACK][15] = BB_SQ[17] | BB_SQ[10], BB_SQ[22] | BB_SQ[13]
  return (
    tuple(tuple(x) for x in front), tuple(tuple(x) for x in passed), tuple(tuple(x) for x in behind_adj),
    tuple(tuple(x) for x in shield1), tuple(tuple(x) for x in shield2), tuple(tuple(x) for x in kzone),
    adj_files, king_flank, king_flank_files, (tuple(trap_b[0]), tuple(trap_b[1])),
  )


FRONT_FILE, PASSED_MASK, BEHIND_ADJ, SHIELD1, SHIELD2, KING_ZONE, ADJACENT_FILES, KING_FLANK, KING_FLANK_FILES, TRAP_BISHOP = _build_eval_masks()
PASSER_ADJ_RANK = tuple(tuple(RANK_BB[r] | (RANK_BB[r + (1 if c else -1)] if 0 <= r + (1 if c else -1) < 8 else 0) for r in range(8)) for c in (BLACK, WHITE))
TRAP_SQ = (1 << 48) | (1 << 55) | (1 << 8) | (1 << 15)
PASSED_MG = (0, 6, 10, 16, 32, 58, 92, 0)
PASSED_EG = (0, 14, 22, 38, 66, 108, 165, 0)
OUTPOST_RANKS = (RANK_BB[2] | RANK_BB[3] | RANK_BB[4], RANK_BB[3] | RANK_BB[4] | RANK_BB[5])
CENTER_FILES_MASK = FILE_BB[2] | FILE_BB[3] | FILE_BB[4] | FILE_BB[5]
SPACE_MASK = ((RANK_BB[1] | RANK_BB[2] | RANK_BB[3]) & CENTER_FILES_MASK, (RANK_BB[4] | RANK_BB[5] | RANK_BB[6]) & CENTER_FILES_MASK)
C_BLK_MASK = (BB_SQ[11] | BB_SQ[12], BB_SQ[51] | BB_SQ[52])

# ---------------------------------------------------------------------------
# Zobrist Hashing & 2-Bucket Packed Transposition Table / Caches
# ---------------------------------------------------------------------------
_z_rng = random.Random(20260960)
Z_PIECE = tuple(tuple(tuple(_z_rng.getrandbits(64) for _ in range(64)) for _ in range(7)) for _ in range(2))
Z_CASTLE_RIGHTS = tuple(_z_rng.getrandbits(64) for _ in range(16))
Z_CASTLE_SQ = tuple(_z_rng.getrandbits(64) for _ in range(64))
Z_EP = tuple(_z_rng.getrandbits(64) for _ in range(8))
Z_SIDE = _z_rng.getrandbits(64)

_TT_SCORE_OFF = 32768
_TT_MASK_16 = 0xFFFF


class SearchTables:
  __slots__ = ("tt_keys", "tt_data", "eval_keys", "eval_vals", "pawn_keys", "pawn_data", "generation")

  def __init__(self):
    self.tt_keys = [0] * TT_SIZE
    self.tt_data = [0] * TT_SIZE
    self.eval_keys = [0] * EVAL_CACHE_SIZE
    self.eval_vals = [NO_EVAL] * EVAL_CACHE_SIZE
    self.pawn_keys = [0] * PAWN_CACHE_SIZE
    self.pawn_data = [None] * PAWN_CACHE_SIZE
    self.generation = 0

  def probe_tt(self, key: int):
    idx = key & TT_MASK
    tk = self.tt_keys
    if tk[idx] == key:
      return self.tt_data[idx]
    idx2 = idx ^ 1
    if tk[idx2] == key:
      return self.tt_data[idx2]
    return 0

  def store_tt(self, key: int, depth: int, flag: int, score: int, move_code: int, static_eval: int, tt_pv: int):
    depth = 0 if depth < 0 else (127 if depth > 127 else depth)
    se = 0 if static_eval == NO_EVAL else (max(-32767, min(32767, static_eval)) + _TT_SCORE_OFF)
    sc = max(-32767, min(32767, score)) + _TT_SCORE_OFF
    gen = self.generation & 63
    packed = (move_code & _TT_MASK_16) | (sc << 16) | (se << 32) | (depth << 48) | (flag << 55) | (gen << 57) | ((tt_pv & 1) << 63)

    idx0 = key & TT_MASK
    idx1 = idx0 ^ 1
    tk, td = self.tt_keys, self.tt_data
    k0 = tk[idx0]
    if k0 == 0 or k0 == key:
      if k0 == key:
        old = td[idx0]
        if move_code == 0:
          packed |= old & _TT_MASK_16
        if flag != TT_EXACT and ((old >> 57) & 63) == gen and depth + 2 < ((old >> 48) & 127):
          return
      tk[idx0] = key
      td[idx0] = packed
      return
    d0 = (td[idx0] >> 48) & 127
    g0 = (td[idx0] >> 57) & 63
    if g0 != gen or depth >= d0:
      tk[idx1], td[idx1] = tk[idx0], td[idx0]
      tk[idx0], td[idx0] = key, packed
    else:
      if tk[idx1] == key:
        old1 = td[idx1]
        if move_code == 0:
          packed |= old1 & _TT_MASK_16
        if flag != TT_EXACT and ((old1 >> 57) & 63) == gen and depth + 2 < ((old1 >> 48) & 127):
          return
      tk[idx1], td[idx1] = key, packed


_TABLES = SearchTables()


# ---------------------------------------------------------------------------
# FastBoard Bitboard Engine (Chess960 + Undo Stack)
# ---------------------------------------------------------------------------
class FastBoard:
  __slots__ = (
    "bb", "occ", "all_occ", "board64", "turn", "ep", "rights", "halfmove",
    "key", "pawn_key", "mg", "eg", "phase", "king_sq", "castle_rooks", "castle_mask", "stack",
  )

  def __init__(self):
    self.bb = [[0] * 7, [0] * 7]; self.occ = [0, 0]; self.all_occ = 0; self.board64 = [0] * 64
    self.turn = WHITE; self.ep = -1; self.rights = self.halfmove = self.key = self.pawn_key = self.mg = self.eg = self.phase = 0
    self.king_sq = [0, 0]; self.castle_rooks = [-1, -1, -1, -1]; self.castle_mask = [15] * 64; self.stack = []

  @classmethod
  def from_chess_board(cls, board: chess.Board):
    fb = cls()
    fb.turn = WHITE if board.turn else BLACK
    fb.halfmove = board.halfmove_clock
    p_boards = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    for c in (BLACK, WHITE):
      own = board.occupied_co[bool(c)]; fb.occ[c] = own; off = 0 if c == WHITE else 6
      for pt, pbb in enumerate(p_boards, 1):
        m = pbb & own; fb.bb[c][pt] = m
        while m:
          lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1; fb.board64[sq] = pt + off
          zk = Z_PIECE[c][pt][sq]; fb.key ^= zk
          if pt == PAWN: fb.pawn_key ^= zk
          elif pt == KING: fb.king_sq[c] = sq
          fb.mg += PSQ_MG[c][pt][sq]; fb.eg += PSQ_EG[c][pt][sq]; fb.phase += PHASE_WEIGHT[pt]
    fb.all_occ = fb.occ[WHITE] | fb.occ[BLACK]

    clean_r = board.clean_castling_rights()
    wk_sq, bk_sq = fb.king_sq[WHITE], fb.king_sq[BLACK]
    rw = clean_r & RANK_BB[0]
    while rw:
      lsb = rw & -rw
      rw ^= lsb
      sq = lsb.bit_length() - 1
      if sq > wk_sq:
        fb.rights |= 1; fb.castle_rooks[0] = sq
      else:
        fb.rights |= 2; fb.castle_rooks[1] = sq
    rb = clean_r & RANK_BB[7]
    while rb:
      lsb = rb & -rb
      rb ^= lsb
      sq = lsb.bit_length() - 1
      if sq > bk_sq:
        fb.rights |= 4; fb.castle_rooks[2] = sq
      else:
        fb.rights |= 8; fb.castle_rooks[3] = sq

    cm = [15] * 64
    if fb.rights & 3:
      cm[wk_sq] &= ~3
      if fb.castle_rooks[0] >= 0: cm[fb.castle_rooks[0]] &= ~1
      if fb.castle_rooks[1] >= 0: cm[fb.castle_rooks[1]] &= ~2
    if fb.rights & 12:
      cm[bk_sq] &= ~12
      if fb.castle_rooks[2] >= 0: cm[fb.castle_rooks[2]] &= ~4
      if fb.castle_rooks[3] >= 0: cm[fb.castle_rooks[3]] &= ~8
    fb.castle_mask = cm
    fb.key ^= Z_CASTLE_RIGHTS[fb.rights]
    if fb.turn == BLACK:
      fb.key ^= Z_SIDE
    ep = board.ep_square
    if ep is not None:
      fb.ep = ep
      if PAWN_ATK[fb.turn ^ 1][ep] & fb.bb[fb.turn][PAWN]:
        fb.key ^= Z_EP[ep & 7]
    return fb

  def is_attacked(self, sq: int, by_color: int, occ: int) -> bool:
    b = self.bb[by_color]
    if (PAWN_ATK[by_color ^ 1][sq] & b[PAWN]) or (KNIGHT_ATK[sq] & b[KNIGHT]) or (KING_ATK[sq] & b[KING]): return True
    if BISHOP_ATK[sq][occ & BISHOP_MASK[sq]] & (b[BISHOP] | b[QUEEN]): return True
    return bool((RANK_ATK[sq][(occ >> RSHIFT[sq]) & 63] | FILE_ATK[sq][occ & FILE_MASK[sq]]) & (b[ROOK] | b[QUEEN]))

  def checkers_only(self, color: int) -> int:
    ksq, occ, eb = self.king_sq[color], self.all_occ, self.bb[color ^ 1]
    return ((PAWN_ATK[color][ksq] & eb[PAWN]) | (KNIGHT_ATK[ksq] & eb[KNIGHT])
      | (BISHOP_ATK[ksq][occ & BISHOP_MASK[ksq]] & (eb[BISHOP] | eb[QUEEN]))
      | ((RANK_ATK[ksq][(occ >> RSHIFT[ksq]) & 63] | FILE_ATK[ksq][occ & FILE_MASK[ksq]]) & (eb[ROOK] | eb[QUEEN])))

  def pins_only(self, color: int) -> int:
    ksq, occ, own_occ, eb = self.king_sq[color], self.all_occ, self.occ[color], self.bb[color ^ 1]
    pinned = 0
    snipers = (DIAG_EMPTY[ksq] & (eb[BISHOP] | eb[QUEEN])) | (ORTH_EMPTY[ksq] & (eb[ROOK] | eb[QUEEN]))
    while snipers:
      lsb = snipers & -snipers; snipers ^= lsb
      bw = BETWEEN_BB[ksq][lsb.bit_length() - 1] & occ
      if bw and (bw & (bw - 1)) == 0 and (bw & own_occ): pinned |= bw
    return pinned

  def checkers_and_pins(self, color: int):
    ksq, occ, own_occ, eb = self.king_sq[color], self.all_occ, self.occ[color], self.bb[color ^ 1]
    ebq, erq = eb[BISHOP] | eb[QUEEN], eb[ROOK] | eb[QUEEN]
    checkers = ((PAWN_ATK[color][ksq] & eb[PAWN]) | (KNIGHT_ATK[ksq] & eb[KNIGHT])
      | (BISHOP_ATK[ksq][occ & BISHOP_MASK[ksq]] & ebq)
      | ((RANK_ATK[ksq][(occ >> RSHIFT[ksq]) & 63] | FILE_ATK[ksq][occ & FILE_MASK[ksq]]) & erq))
    pinned = 0
    snipers = (DIAG_EMPTY[ksq] & ebq) | (ORTH_EMPTY[ksq] & erq)
    while snipers:
      lsb = snipers & -snipers; snipers ^= lsb
      bw = BETWEEN_BB[ksq][lsb.bit_length() - 1] & occ
      if bw and (bw & (bw - 1)) == 0 and (bw & own_occ): pinned |= bw
    return checkers, pinned

  def discovered_checkers(self, color: int) -> int:
    ek, ob, occ, own_occ = self.king_sq[color ^ 1], self.bb[color], self.all_occ, self.occ[color]
    dc = 0
    snipers = (DIAG_EMPTY[ek] & (ob[BISHOP] | ob[QUEEN])) | (ORTH_EMPTY[ek] & (ob[ROOK] | ob[QUEEN]))
    while snipers:
      lsb = snipers & -snipers; snipers ^= lsb
      bw = BETWEEN_BB[ek][lsb.bit_length() - 1] & occ
      if bw and (bw & (bw - 1)) == 0 and (bw & own_occ): dc |= bw
    return dc

  def check_info(self, color: int):
    ek, occ = self.king_sq[color ^ 1], self.all_occ
    ba = BISHOP_ATK[ek][occ & BISHOP_MASK[ek]]
    ra = RANK_ATK[ek][(occ >> RSHIFT[ek]) & 63] | FILE_ATK[ek][occ & FILE_MASK[ek]]
    return (0, PAWN_ATK[color ^ 1][ek], KNIGHT_ATK[ek], ba, ra, ba | ra, 0, self.discovered_checkers(color), ek)

  def gives_check_fast(self, code: int, ci) -> bool:
    frm, to, promo = code & 63, (code >> 6) & 63, (code >> 12) & 7
    pc_code = self.board64[frm]
    piece = pc_code if pc_code <= 6 else pc_code - 6
    if promo or (piece == KING and self.board64[to] != 0 and ((self.board64[to] <= 6) == (self.turn == WHITE))) or (piece == PAWN and to == self.ep):
      return self.gives_check(code, ci[7])
    return bool((BB_SQ[to] & ci[piece]) or ((ci[7] & BB_SQ[frm]) and not (LINE_BB[ci[8]][frm] & BB_SQ[to])))

  def push_null(self):
    self.stack.append((0, 0, 0, self.ep, self.rights, self.halfmove, self.key, self.pawn_key, self.mg, self.eg, self.phase))
    if self.ep != -1:
      if PAWN_ATK[self.turn ^ 1][self.ep] & self.bb[self.turn][PAWN]: self.key ^= Z_EP[self.ep & 7]
      self.ep = -1
    self.turn ^= 1; self.key ^= Z_SIDE; self.halfmove += 1

  def pop_null(self):
    _, _, _, self.ep, self.rights, self.halfmove, self.key, self.pawn_key, self.mg, self.eg, self.phase = self.stack.pop()
    self.turn ^= 1

  def push_code(self, code: int, _bb_sq=BB_SQ, _zp=Z_PIECE, _pmg=PSQ_MG, _peg=PSQ_EG, _pw=PHASE_WEIGHT, _patk=PAWN_ATK, _zep=Z_EP, _zcr=Z_CASTLE_RIGHTS, _zside=Z_SIDE) -> bool:
    frm, to, promo = code & 63, (code >> 6) & 63, (code >> 12) & 7
    us = self.turn; them = us ^ 1; off = 0 if us == WHITE else 6
    b64 = self.board64; pc_code = b64[frm]; piece = pc_code if pc_code <= 6 else pc_code - 6
    cap_code, captured = b64[to], 0
    ep, rights, hm, key, pkey, mg, eg, phase = self.ep, self.rights, self.halfmove, self.key, self.pawn_key, self.mg, self.eg, self.phase
    self.stack.append((code, pc_code, cap_code, ep, rights, hm, key, pkey, mg, eg, phase))
    key ^= _zside; ub, eb = self.bb[us], self.bb[them]
    if ep != -1 and (_patk[them][ep] & ub[PAWN]): key ^= _zep[ep & 7]
    new_ep = -1; occ_arr = self.occ; uocc, eocc = occ_arr[us], occ_arr[them]; fb, tb = _bb_sq[frm], _bb_sq[to]

    if piece == KING and cap_code != 0 and ((cap_code <= 6) == (us == WHITE)):
      kingside = to > frm; base = 0 if us == WHITE else 56
      kto, rto = base + (6 if kingside else 2), base + (5 if kingside else 3); ktb, rtb = _bb_sq[kto], _bb_sq[rto]
      ub[KING] = (ub[KING] ^ fb) | ktb; ub[ROOK] = (ub[ROOK] ^ tb) | rtb; occ_arr[us] = (uocc ^ fb ^ tb) | ktb | rtb
      b64[frm] = 0; b64[to] = 0; b64[kto] = KING + off; b64[rto] = ROOK + off; self.king_sq[us] = kto
      z_u, pmg_u, peg_u = _zp[us], _pmg[us], _peg[us]
      key ^= z_u[KING][frm] ^ z_u[KING][kto] ^ z_u[ROOK][to] ^ z_u[ROOK][rto]
      mg += pmg_u[KING][kto] - pmg_u[KING][frm] + pmg_u[ROOK][rto] - pmg_u[ROOK][to]
      eg += peg_u[KING][kto] - peg_u[KING][frm] + peg_u[ROOK][rto] - peg_u[ROOK][to]
      self.halfmove = hm + 1; zeroing = False
    else:
      if piece == PAWN and to == ep:
        cap_sq = to - 8 if us == WHITE else to + 8; cb = _bb_sq[cap_sq]
        eb[PAWN] ^= cb; occ_arr[them] = eocc ^ cb; b64[cap_sq] = 0
        zp_tp = _zp[them][PAWN][cap_sq]; key ^= zp_tp; pkey ^= zp_tp
        mg -= _pmg[them][PAWN][cap_sq]; eg -= _peg[them][PAWN][cap_sq]; captured = PAWN
      elif cap_code:
        captured = cap_code if cap_code <= 6 else cap_code - 6; eb[captured] ^= tb; occ_arr[them] = eocc ^ tb
        zc = _zp[them][captured][to]; key ^= zc
        if captured == PAWN: pkey ^= zc
        mg -= _pmg[them][captured][to]; eg -= _peg[them][captured][to]; phase -= _pw[captured]
      placed = promo if promo else piece
      ub[piece] ^= fb; ub[placed] ^= tb; occ_arr[us] = uocc ^ fb ^ tb; b64[frm] = 0; b64[to] = placed + off
      z_u, pmg_u, peg_u = _zp[us], _pmg[us], _peg[us]; zf, zt = z_u[piece][frm], z_u[placed][to]; key ^= zf ^ zt
      if piece == PAWN:
        pkey ^= zf
        if not promo:
          pkey ^= zt
          if (to - frm) & 15 == 0:
            new_ep = (frm + to) >> 1
            if _patk[us][new_ep] & eb[PAWN]: key ^= _zep[new_ep & 7]
        else: phase += _pw[placed]
      elif piece == KING: self.king_sq[us] = to
      mg += pmg_u[placed][to] - pmg_u[piece][frm]; eg += peg_u[placed][to] - peg_u[piece][frm]
      zeroing = piece == PAWN or captured != 0; self.halfmove = 0 if zeroing else hm + 1

    self.all_occ = occ_arr[WHITE] | occ_arr[BLACK]
    cm = self.castle_mask; new_rights = rights & cm[frm] & cm[to]
    if new_rights != rights: key ^= _zcr[rights] ^ _zcr[new_rights]; self.rights = new_rights
    self.ep, self.key, self.pawn_key, self.mg, self.eg, self.phase, self.turn = new_ep, key, pkey, mg, eg, phase, them
    return zeroing

  def pop_code(self, _bb_sq=BB_SQ):
    code, pc_code, cap_code, ep, rights, hm, key, pkey, mg, eg, phase = self.stack.pop()
    frm, to, promo = code & 63, (code >> 6) & 63, (code >> 12) & 7
    them = self.turn; us = them ^ 1; off = 0 if us == WHITE else 6
    b64, ub, eb, occ_arr = self.board64, self.bb[us], self.bb[them], self.occ
    piece = pc_code if pc_code <= 6 else pc_code - 6; fb, tb = _bb_sq[frm], _bb_sq[to]

    if piece == KING and cap_code != 0 and ((cap_code <= 6) == (us == WHITE)):
      kingside = to > frm; base = 0 if us == WHITE else 56
      kto, rto = base + (6 if kingside else 2), base + (5 if kingside else 3); ktb, rtb = _bb_sq[kto], _bb_sq[rto]
      ub[KING] = (ub[KING] ^ ktb) | fb; ub[ROOK] = (ub[ROOK] ^ rtb) | tb; occ_arr[us] = (occ_arr[us] ^ ktb ^ rtb) | fb | tb
      b64[kto] = 0; b64[rto] = 0; b64[frm] = KING + off; b64[to] = ROOK + off; self.king_sq[us] = frm
    else:
      placed = promo if promo else piece
      ub[placed] ^= tb; ub[piece] ^= fb; occ_arr[us] ^= fb | tb; b64[frm], b64[to] = pc_code, cap_code
      if piece == KING: self.king_sq[us] = frm
      if piece == PAWN and to == ep:
        cap_sq = to - 8 if us == WHITE else to + 8; cb = _bb_sq[cap_sq]
        eb[PAWN] ^= cb; occ_arr[them] ^= cb; b64[cap_sq] = PAWN + (6 if them == BLACK else 0)
      elif cap_code:
        eb[cap_code if cap_code <= 6 else cap_code - 6] ^= tb; occ_arr[them] ^= tb

    self.all_occ = occ_arr[WHITE] | occ_arr[BLACK]
    self.ep, self.rights, self.halfmove, self.key, self.pawn_key, self.mg, self.eg, self.phase, self.turn = ep, rights, hm, key, pkey, mg, eg, phase, us

  def is_pseudo_legal(self, code: int) -> bool:
    frm, to, promo = code & 63, (code >> 6) & 63, (code >> 12) & 7
    us = self.turn; pc_code = self.board64[frm]
    if pc_code == 0 or ((pc_code <= 6) != (us == WHITE)): return False
    piece = pc_code if pc_code <= 6 else pc_code - 6
    if promo and (piece != PAWN or promo < 2 or promo > 5): return False
    cap_code = self.board64[to]
    if cap_code != 0 and ((cap_code <= 6) == (us == WHITE)):
      if piece != KING or promo: return False
      cr = self.castle_rooks
      if us == WHITE:
        if to == cr[0] and (self.rights & 1): return self._can_castle(True, WHITE)
        if to == cr[1] and (self.rights & 2): return self._can_castle(False, WHITE)
      else:
        if to == cr[2] and (self.rights & 4): return self._can_castle(True, BLACK)
        if to == cr[3] and (self.rights & 8): return self._can_castle(False, BLACK)
      return False
    if piece == PAWN:
      step, rank = (8 if us == WHITE else -8), frm >> 3
      if (rank == (6 if us == WHITE else 1)) != (promo != 0): return False
      diff = to - frm
      if diff == step: return cap_code == 0
      if diff == 2 * step: return rank == (1 if us == WHITE else 6) and cap_code == 0 and self.board64[frm + step] == 0
      if BB_SQ[to] & PAWN_ATK[us][frm]: return cap_code != 0 or to == self.ep
      return False
    if piece == KNIGHT: return bool(BB_SQ[to] & KNIGHT_ATK[frm])
    if piece == BISHOP: return bool(BB_SQ[to] & bishop_attacks(frm, self.all_occ))
    if piece == ROOK: return bool(BB_SQ[to] & rook_attacks(frm, self.all_occ))
    if piece == QUEEN: return bool(BB_SQ[to] & (bishop_attacks(frm, self.all_occ) | rook_attacks(frm, self.all_occ)))
    return bool(BB_SQ[to] & KING_ATK[frm])

  def _can_castle(self, kingside: bool, us: int) -> bool:
    them, ksq = us ^ 1, self.king_sq[us]
    rsq = self.castle_rooks[(0 if us == WHITE else 2) + (0 if kingside else 1)]
    if rsq < 0: return False
    base = 0 if us == WHITE else 56
    kto, rto = base + (6 if kingside else 2), base + (5 if kingside else 3)
    occ_wo = self.all_occ ^ BB_SQ[ksq] ^ BB_SQ[rsq]
    lo_k, hi_k = (ksq, kto) if ksq <= kto else (kto, ksq)
    lo_r, hi_r = (rsq, rto) if rsq <= rto else (rto, rsq)
    for s in range(lo_k, hi_k + 1):
      if occ_wo & BB_SQ[s]: return False
    for s in range(lo_r, hi_r + 1):
      if occ_wo & BB_SQ[s]: return False
    occ_after = occ_wo | BB_SQ[rto]
    for s in range(lo_k, hi_k + 1):
      if self.is_attacked(s, them, occ_after if s == kto else self.all_occ): return False
    return True

  def is_legal_move(self, code: int, checkers: int, pinned: int) -> bool:
    frm, to = code & 63, (code >> 6) & 63
    us = self.turn; ksq = self.king_sq[us]; pc_code = self.board64[frm]
    piece = pc_code if pc_code <= 6 else pc_code - 6
    if piece == KING:
      cap_code = self.board64[to]
      if cap_code != 0 and ((cap_code <= 6) == (us == WHITE)): return True
      return not self.is_attacked(to, us ^ 1, self.all_occ ^ BB_SQ[ksq])
    if piece == PAWN and to == self.ep:
      cap_sq = to - 8 if us == WHITE else to + 8
      return not self.is_attacked(ksq, us ^ 1, (self.all_occ ^ BB_SQ[frm] ^ BB_SQ[cap_sq]) | BB_SQ[to])
    if checkers:
      if (checkers & (checkers - 1)) or (pinned & BB_SQ[frm]): return False
      c_sq = checkers.bit_length() - 1
      return bool(BB_SQ[to] & (BB_SQ[c_sq] | BETWEEN_BB[ksq][c_sq]))
    return not (pinned & BB_SQ[frm]) or bool(LINE_BB[ksq][frm] & BB_SQ[to])

  def gives_check(self, code: int, dc_blockers: int) -> bool:
    frm, to, promo = code & 63, (code >> 6) & 63, (code >> 12) & 7
    us = self.turn; them = us ^ 1; ek = self.king_sq[them]
    pc_code = self.board64[frm]; piece = pc_code if pc_code <= 6 else pc_code - 6; cap_code = self.board64[to]
    if (piece == KING and cap_code != 0 and ((cap_code <= 6) == (us == WHITE))) or (piece == PAWN and to == self.ep):
      self.push_code(code); res = self.is_attacked(ek, us, self.all_occ); self.pop_code(); return res
    placed = promo if promo else piece
    if placed == PAWN:
      if BB_SQ[to] & PAWN_ATK[them][ek]: return True
    elif placed == KNIGHT:
      if BB_SQ[to] & KNIGHT_ATK[ek]: return True
    elif placed == BISHOP:
      if BB_SQ[to] & bishop_attacks(ek, self.all_occ ^ BB_SQ[frm]): return True
    elif placed == ROOK:
      if BB_SQ[to] & rook_attacks(ek, self.all_occ ^ BB_SQ[frm]): return True
    elif placed == QUEEN:
      occ_wo = self.all_occ ^ BB_SQ[frm]
      if BB_SQ[to] & (bishop_attacks(ek, occ_wo) | rook_attacks(ek, occ_wo)): return True
    return bool((dc_blockers & BB_SQ[frm]) and not (LINE_BB[ek][frm] & BB_SQ[to]))

  def generate_noisy(self, checkers: int, pinned: int, include_underpromos: bool = True):
    us = self.turn; them = us ^ 1
    ksq, ub, occ, enemy = self.king_sq[us], self.bb[us], self.all_occ, self.occ[them]
    moves = []
    sq_bb, kn_atk, k_atk = BB_SQ, KNIGHT_ATK, KING_ATK
    b_atk, b_msk, r_atk, f_atk, f_msk, r_sh = BISHOP_ATK, BISHOP_MASK, RANK_ATK, FILE_ATK, FILE_MASK, RSHIFT

    if checkers & (checkers - 1):
      m, occ_wo = k_atk[ksq] & enemy, occ ^ sq_bb[ksq]
      while m:
        lsb = m & -m; m ^= lsb; to = lsb.bit_length() - 1
        if not self.is_attacked(to, them, occ_wo): moves.append(ksq | (to << 6))
      return moves

    if checkers:
      c_sq = checkers.bit_length() - 1; valid_targets, block_mask = sq_bb[c_sq], BETWEEN_BB[ksq][c_sq]
    else:
      valid_targets, block_mask = enemy, ~occ & BB_ALL

    pawns = ub[PAWN]; promo_rank = RANK_BB[6] if us == WHITE else RANK_BB[1]; step = 8 if us == WHITE else -8
    p_no_promo = pawns & ~promo_rank; p_atk_u = PAWN_ATK[us]; line_k = LINE_BB[ksq]

    if not checkers and not (pinned & p_no_promo):
      if us == WHITE: c_l, c_r, dl, dr = ((p_no_promo & NOT_FILE_A) << 7) & enemy, ((p_no_promo & NOT_FILE_H) << 9) & enemy, 7, 9
      else: c_l, c_r, dl, dr = ((p_no_promo & NOT_FILE_A) >> 9) & enemy, ((p_no_promo & NOT_FILE_H) >> 7) & enemy, -9, -7
      while c_l: lsb = c_l & -c_l; c_l ^= lsb; to = lsb.bit_length() - 1; moves.append((to - dl) | (to << 6))
      while c_r: lsb = c_r & -c_r; c_r ^= lsb; to = lsb.bit_length() - 1; moves.append((to - dr) | (to << 6))
    else:
      m = p_no_promo
      while m:
        lsb = m & -m; m ^= lsb; frm = lsb.bit_length() - 1
        if pinned & lsb:
          if checkers: continue
          atk = p_atk_u[frm] & valid_targets & line_k[frm]
        else: atk = p_atk_u[frm] & valid_targets
        while atk: al = atk & -atk; atk ^= al; moves.append(frm | ((al.bit_length() - 1) << 6))

    ep = self.ep
    if ep >= 0:
      ep_m = p_no_promo & PAWN_ATK[them][ep]
      while ep_m:
        lsb = ep_m & -ep_m; ep_m ^= lsb; frm = lsb.bit_length() - 1
        if not self.is_attacked(ksq, them, (occ ^ lsb ^ sq_bb[ep - step]) | sq_bb[ep]): moves.append(frm | (ep << 6))

    m = pawns & promo_rank
    while m:
      lsb = m & -m; m ^= lsb; frm = lsb.bit_length() - 1
      if pinned & lsb:
        if checkers: continue
        pin_line = line_k[frm]
      else: pin_line = BB_ALL
      push_sq = frm + step; pb = sq_bb[push_sq]
      if not (occ & pb) and (pb & block_mask & pin_line):
        base = frm | (push_sq << 6); moves.append(base | (QUEEN << 12))
        if include_underpromos: moves.extend((base | (ROOK << 12), base | (BISHOP << 12), base | (KNIGHT << 12)))
      atk = p_atk_u[frm] & valid_targets & pin_line
      while atk:
        al = atk & -atk; atk ^= al; base = frm | ((al.bit_length() - 1) << 6); moves.append(base | (QUEEN << 12))
        if include_underpromos: moves.extend((base | (ROOK << 12), base | (BISHOP << 12), base | (KNIGHT << 12)))

    m = ub[KNIGHT] & ~pinned
    while m:
      lsb = m & -m; m ^= lsb; frm = lsb.bit_length() - 1; atk = kn_atk[frm] & valid_targets
      while atk: al = atk & -atk; atk ^= al; moves.append(frm | ((al.bit_length() - 1) << 6))

    for m, is_b, is_r in ((ub[BISHOP], 1, 0), (ub[ROOK], 0, 1), (ub[QUEEN], 1, 1)):
      while m:
        lsb = m & -m; m ^= lsb; frm = lsb.bit_length() - 1
        if pinned & lsb:
          if checkers: continue
          vt = valid_targets & line_k[frm]
        else: vt = valid_targets
        atk = ((b_atk[frm][occ & b_msk[frm]] if is_b else 0) | ((r_atk[frm][(occ >> r_sh[frm]) & 63] | f_atk[frm][occ & f_msk[frm]]) if is_r else 0)) & vt
        while atk: al = atk & -atk; atk ^= al; moves.append(frm | ((al.bit_length() - 1) << 6))

    m = k_atk[ksq] & enemy
    if m:
      occ_wo = occ ^ sq_bb[ksq]
      while m:
        lsb = m & -m; m ^= lsb; to = lsb.bit_length() - 1
        if not self.is_attacked(to, them, occ_wo): moves.append(ksq | (to << 6))
    return moves

  def generate_quiets(self, checkers: int, pinned: int):
    us = self.turn; them = us ^ 1
    ksq, ub, occ = self.king_sq[us], self.bb[us], self.all_occ; empty = ~occ & BB_ALL; moves = []
    sq_bb, kn_atk, k_atk = BB_SQ, KNIGHT_ATK, KING_ATK
    b_atk, b_msk, r_atk, f_atk, f_msk, r_sh = BISHOP_ATK, BISHOP_MASK, RANK_ATK, FILE_ATK, FILE_MASK, RSHIFT

    if checkers & (checkers - 1):
      m, occ_wo = k_atk[ksq] & empty, occ ^ sq_bb[ksq]
      while m:
        lsb = m & -m; m ^= lsb; to = lsb.bit_length() - 1
        if not self.is_attacked(to, them, occ_wo): moves.append(ksq | (to << 6))
      return moves

    target_empty = BETWEEN_BB[ksq][checkers.bit_length() - 1] if checkers else empty
    step = 8 if us == WHITE else -8
    start_rank = RANK_BB[1] if us == WHITE else RANK_BB[6]
    promo_rank = RANK_BB[6] if us == WHITE else RANK_BB[1]
    p_no_promo = ub[PAWN] & ~promo_rank; line_k = LINE_BB[ksq]

    if not checkers and not (pinned & p_no_promo):
      if us == WHITE: s1 = (p_no_promo << 8) & empty; s2 = ((s1 & RANK_BB[2]) << 8) & empty
      else: s1 = (p_no_promo >> 8) & empty; s2 = ((s1 & RANK_BB[5]) >> 8) & empty
      step2 = step + step
      while s1: lsb = s1 & -s1; s1 ^= lsb; to = lsb.bit_length() - 1; moves.append((to - step) | (to << 6))
      while s2: lsb = s2 & -s2; s2 ^= lsb; to = lsb.bit_length() - 1; moves.append((to - step2) | (to << 6))
    else:
      m = p_no_promo
      while m:
        lsb = m & -m; m ^= lsb; frm = lsb.bit_length() - 1
        if pinned & lsb:
          if checkers: continue
          pin_line = line_k[frm]
        else: pin_line = BB_ALL
        to1 = frm + step
        if empty & sq_bb[to1]:
          if (target_empty & pin_line) & sq_bb[to1]: moves.append(frm | (to1 << 6))
          if (lsb & start_rank) and ((empty & target_empty & pin_line) & sq_bb[to1 + step]): moves.append(frm | ((to1 + step) << 6))

    m = ub[KNIGHT] & ~pinned
    while m:
      lsb = m & -m; m ^= lsb; frm = lsb.bit_length() - 1; atk = kn_atk[frm] & target_empty
      while atk: al = atk & -atk; atk ^= al; moves.append(frm | ((al.bit_length() - 1) << 6))

    for m, is_b, is_r in ((ub[BISHOP], 1, 0), (ub[ROOK], 0, 1), (ub[QUEEN], 1, 1)):
      while m:
        lsb = m & -m; m ^= lsb; frm = lsb.bit_length() - 1
        if pinned & lsb:
          if checkers: continue
          te = target_empty & line_k[frm]
        else: te = target_empty
        atk = ((b_atk[frm][occ & b_msk[frm]] if is_b else 0) | ((r_atk[frm][(occ >> r_sh[frm]) & 63] | f_atk[frm][occ & f_msk[frm]]) if is_r else 0)) & te
        while atk: al = atk & -atk; atk ^= al; moves.append(frm | ((al.bit_length() - 1) << 6))

    m, occ_wo = k_atk[ksq] & empty, occ ^ sq_bb[ksq]
    while m:
      lsb = m & -m; m ^= lsb; to = lsb.bit_length() - 1
      if not self.is_attacked(to, them, occ_wo): moves.append(ksq | (to << 6))

    if not checkers and self.rights:
      if us == WHITE:
        if (self.rights & 1) and self._can_castle(True, WHITE): moves.append(ksq | (self.castle_rooks[0] << 6))
        if (self.rights & 2) and self._can_castle(False, WHITE): moves.append(ksq | (self.castle_rooks[1] << 6))
      else:
        if (self.rights & 4) and self._can_castle(True, BLACK): moves.append(ksq | (self.castle_rooks[2] << 6))
        if (self.rights & 8) and self._can_castle(False, BLACK): moves.append(ksq | (self.castle_rooks[3] << 6))
    return moves

  def generate_all_legal(self):
    ch, pi = self.checkers_and_pins(self.turn)
    return self.generate_noisy(ch, pi, True) + self.generate_quiets(ch, pi)

  def has_non_pawn_material(self, color: int) -> bool:
    b = self.bb[color]
    return bool(b[KNIGHT] | b[BISHOP] | b[ROOK] | b[QUEEN])

  def is_insufficient_material(self) -> bool:
    b0, b1 = self.bb[BLACK], self.bb[WHITE]
    if b0[PAWN] | b1[PAWN] | b0[ROOK] | b1[ROOK] | b0[QUEEN] | b1[QUEEN]:
      return False
    wn, wb, bn, bb_ = b1[KNIGHT].bit_count(), b1[BISHOP].bit_count(), b0[KNIGHT].bit_count(), b0[BISHOP].bit_count()
    if wn + wb + bn + bb_ <= 1:
      return True
    if wn == 0 and bn == 0 and wb == 1 and bb_ == 1:
      return bool(b1[BISHOP] & LIGHT_SQUARES) == bool(b0[BISHOP] & LIGHT_SQUARES)
    return False

  def see_ge(self, code: int, threshold: int) -> bool:
    frm, to, promo = code & 63, (code >> 6) & 63, (code >> 12) & 7
    b64 = self.board64
    pc_code = b64[frm]
    attacker = pc_code if pc_code <= 6 else pc_code - 6
    cap_code = b64[to]
    if attacker == KING and cap_code != 0 and ((cap_code <= 6) == (self.turn == WHITE)):
      return 0 >= threshold
    victim = (cap_code if cap_code <= 6 else cap_code - 6) if cap_code else (PAWN if (attacker == PAWN and to == self.ep) else 0)
    swap = SEE_VALUE[victim] + (SEE_VALUE[promo] - SEE_VALUE[PAWN] if promo else 0) - threshold
    if swap < 0: return False
    on_sq = SEE_VALUE[promo if promo else attacker]
    swap = on_sq - swap
    if swap <= 0: return True
    eb_p = self.bb[self.turn ^ 1][PAWN]
    if PAWN_ATK[self.turn][to] & eb_p:
      if victim == 0 and attacker >= KNIGHT and threshold > 100 - on_sq:
        return False
      if not promo and attacker > PAWN and SEE_VALUE[victim] - on_sq + 100 < threshold:
        return False

    occ = self.all_occ ^ BB_SQ[frm]
    if attacker == PAWN and to == self.ep:
      occ ^= BB_SQ[to - 8 if self.turn == WHITE else to + 8]

    wb, bb = self.bb[WHITE], self.bb[BLACK]
    bq_all = wb[BISHOP] | wb[QUEEN] | bb[BISHOP] | bb[QUEEN]
    rq_all = wb[ROOK] | wb[QUEEN] | bb[ROOK] | bb[QUEEN]
    atk_all = (
      (PAWN_ATK[BLACK][to] & wb[PAWN]) | (PAWN_ATK[WHITE][to] & bb[PAWN])
      | (KNIGHT_ATK[to] & (wb[KNIGHT] | bb[KNIGHT]))
      | (BISHOP_ATK[to][occ & BISHOP_MASK[to]] & bq_all)
      | ((RANK_ATK[to][(occ >> RSHIFT[to]) & 63] | FILE_ATK[to][occ & FILE_MASK[to]]) & rq_all)
      | (KING_ATK[to] & (wb[KING] | bb[KING]))
    ) & occ

    res = 1
    side = self.turn ^ 1
    while True:
      side_atk = atk_all & self.occ[side] & occ
      if not side_atk:
        break
      res ^= 1
      sb = self.bb[side]
      if side_atk & sb[PAWN]:
        pt, sub = PAWN, side_atk & sb[PAWN]
        swap = SEE_VALUE[PAWN] - swap
        if swap < res: break
      elif side_atk & sb[KNIGHT]:
        pt, sub = KNIGHT, side_atk & sb[KNIGHT]
        swap = SEE_VALUE[KNIGHT] - swap
        if swap < res: break
      elif side_atk & sb[BISHOP]:
        pt, sub = BISHOP, side_atk & sb[BISHOP]
        swap = SEE_VALUE[BISHOP] - swap
        if swap < res: break
      elif side_atk & sb[ROOK]:
        pt, sub = ROOK, side_atk & sb[ROOK]
        swap = SEE_VALUE[ROOK] - swap
        if swap < res: break
      elif side_atk & sb[QUEEN]:
        pt, sub = QUEEN, side_atk & sb[QUEEN]
        swap = SEE_VALUE[QUEEN] - swap
        if swap < res: break
      else:
        return bool(res ^ 1) if (atk_all & self.occ[side ^ 1] & occ) else bool(res)
      occ ^= sub & -sub
      if pt == PAWN or pt == BISHOP or pt == QUEEN:
        atk_all |= BISHOP_ATK[to][occ & BISHOP_MASK[to]] & bq_all
      if pt == ROOK or pt == QUEEN:
        atk_all |= (RANK_ATK[to][(occ >> RSHIFT[to]) & 63] | FILE_ATK[to][occ & FILE_MASK[to]]) & rq_all
      atk_all &= occ
      side ^= 1
    return bool(res)


# ---------------------------------------------------------------------------
# Evaluation (Pawn Cache + Zobrist Eval Cache + Inlined Bitboard Lookups)
# ---------------------------------------------------------------------------
def _pawn_structure_fast(pkey: int, wp: int, bp: int):
  idx = pkey & PAWN_CACHE_MASK
  if _TABLES.pawn_keys[idx] == pkey:
    cached = _TABLES.pawn_data[idx]
    if cached is not None:
      return cached

  mg = eg = w_pass = b_pass = 0
  front_w, front_b = FRONT_FILE[WHITE], FRONT_FILE[BLACK]
  pass_w, pass_b = PASSED_MASK[WHITE], PASSED_MASK[BLACK]
  adj_f = ADJACENT_FILES

  m = wp
  while m:
    lsb = m & -m; m ^= lsb
    sq = lsb.bit_length() - 1
    rank, f = sq >> 3, sq & 7
    doubled = front_w[sq] & wp
    if doubled:
      mg -= 10; eg -= 20
    if not (adj_f[f] & wp):
      mg -= 14; eg -= 16
      if not (front_w[sq] & bp):
        mg -= 8
    elif PAWN_ATK[BLACK][sq] & wp:
      mg += 5 + 2 * rank; eg += 3 + rank
    elif not (BEHIND_ADJ[WHITE][sq] & wp) and (PAWN_ATK[WHITE][sq + 8] & bp):
      mg -= 10; eg -= 12
    if not doubled and not (pass_w[sq] & bp):
      w_pass |= lsb
      mg += PASSED_MG[rank]; eg += PASSED_EG[rank]

  m = bp
  while m:
    lsb = m & -m; m ^= lsb
    sq = lsb.bit_length() - 1
    rank, f = 7 - (sq >> 3), sq & 7
    doubled = front_b[sq] & bp
    if doubled:
      mg += 10; eg += 20
    if not (adj_f[f] & bp):
      mg += 14; eg += 16
      if not (front_b[sq] & wp):
        mg += 8
    elif PAWN_ATK[WHITE][sq] & bp:
      mg -= 5 + 2 * rank; eg -= 3 + rank
    elif not (BEHIND_ADJ[BLACK][sq] & bp) and (PAWN_ATK[BLACK][sq - 8] & wp):
      mg += 10; eg += 12
    if not doubled and not (pass_b[sq] & wp):
      b_pass |= lsb
      mg -= PASSED_MG[rank]; eg -= PASSED_EG[rank]

  w_ph = ((wp & NOT_FILE_H) << 1) & wp
  b_ph = ((bp & NOT_FILE_H) << 1) & bp
  if w_ph:
    c = w_ph.bit_count(); mg += 6 * c; eg += 8 * c
  if b_ph:
    c = b_ph.bit_count(); mg -= 6 * c; eg -= 8 * c

  w_atk = ((wp & NOT_FILE_A) << 7) | ((wp & NOT_FILE_H) << 9)
  b_atk = ((bp & NOT_FILE_A) >> 9) | ((bp & NOT_FILE_H) >> 7)
  w_span = w_atk; w_span |= w_span << 8; w_span |= w_span << 16; w_span = (w_span | (w_span << 32)) & BB_ALL
  b_span = b_atk; b_span |= b_span >> 8; b_span |= b_span >> 16; b_span |= b_span >> 32

  entry = (mg, eg, w_pass, b_pass, w_atk, b_atk, ~b_span & OUTPOST_RANKS[WHITE], ~w_span & OUTPOST_RANKS[BLACK])
  _TABLES.pawn_keys[idx] = pkey
  _TABLES.pawn_data[idx] = entry
  return entry


def _passer_terms_fast(occ: int, turn: int, color: int, passed: int, own_patk: int, own_k: int, enemy_k: int, enemy_has_pieces: bool) -> int:
  bonus = 0; step = 8 if color == WHITE else -8
  front_c, ek_dist, ok_dist = FRONT_FILE[color], SQ_DIST[enemy_k], SQ_DIST[own_k]
  sq_bb, adj_f, adj_r_tbl = BB_SQ, ADJACENT_FILES, PASSER_ADJ_RANK[color]
  m = passed
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1; r = sq >> 3; rank = r if color == WHITE else 7 - r; stop = sq + step
    if lsb & own_patk: bonus += 8 * rank
    if not (front_c[sq] & occ): bonus += 10 * rank
    if rank >= 3:
      w = rank - 2; bonus += w * (5 * ek_dist[stop] - 2 * ok_dist[stop])
      if occ & sq_bb[stop]: bonus -= 12 * w
    if passed & adj_f[sq & 7] & adj_r_tbl[r]: bonus += 13 * rank
    if not enemy_has_pieces and not (front_c[sq] & occ):
      queening = (sq & 7) + (56 if color == WHITE else 0); steps = min(5, 7 - rank)
      if ek_dist[queening] - (1 if turn != color else 0) > steps: bonus += 460 + 25 * rank
  return bonus


def evaluate_fast(fb: FastBoard) -> int:
  key = fb.key
  eidx = key & EVAL_CACHE_MASK
  t = _TABLES
  if t.eval_keys[eidx] == key:
    packed_ev = t.eval_vals[eidx]
    if packed_ev != NO_EVAL:
      sc = (packed_ev & 0xFFFF) - 32768
      ph = packed_ev >> 16
      if fb.halfmove >= 35 and abs(sc) >= 140:
        anti_stall = min(64, 2 * (fb.halfmove - 35))
        sc -= anti_stall if sc > 0 else -anti_stall
      if fb.halfmove >= 48:
        sc = (sc * max(0, 106 - fb.halfmove)) // 58
      return (sc if fb.turn == WHITE else -sc) + 12 + (8 * ph) // MAX_PHASE

  wb, bb = fb.bb[WHITE], fb.bb[BLACK]
  _, wp, wn, wbi, wr, wq, wk_bb = wb
  _, bp, bn, bbi, br, bq, bk_bb = bb
  occ, w_occ, b_occ = fb.all_occ, fb.occ[WHITE], fb.occ[BLACK]
  wk, bk = fb.king_sq[WHITE], fb.king_sq[BLACK]
  mg, eg = fb.mg, fb.eg

  pmg, peg, w_pass, b_pass, w_patk, b_patk, w_out, b_out = _pawn_structure_fast(fb.pawn_key, wp, bp)
  mg += pmg; eg += peg

  # Bishop pair
  if wbi & (wbi - 1): mg += 34; eg += 54
  if bbi & (bbi - 1): mg -= 34; eg -= 54

  # Outposts (knight & bishop)
  if (wn | wbi) & w_out:
    m = wn & w_out
    if m:
      c1 = (m & w_patk).bit_count(); c2 = m.bit_count() - c1
      mg += 22 * c1 + 9 * c2; eg += 10 * c1 + 4 * c2
    mb = wbi & w_out & w_patk
    if mb: c = mb.bit_count(); mg += 14 * c; eg += 10 * c
  if (bn | bbi) & b_out:
    m = bn & b_out
    if m:
      c1 = (m & b_patk).bit_count(); c2 = m.bit_count() - c1
      mg -= 22 * c1 + 9 * c2; eg -= 10 * c1 + 4 * c2
    mb = bbi & b_out & b_patk
    if mb: c = mb.bit_count(); mg -= 14 * c; eg -= 10 * c

  # Trapped corner bishops
  if wbi & TRAP_SQ:
    m = wbi & TRAP_SQ; tb_w = TRAP_BISHOP[WHITE]
    while m:
      lsb = m & -m; m ^= lsb; tb = tb_w[lsb.bit_length() - 1]
      if tb and (bp & tb) == tb: mg -= 110; eg -= 90
  if bbi & TRAP_SQ:
    m = bbi & TRAP_SQ; tb_b = TRAP_BISHOP[BLACK]
    while m:
      lsb = m & -m; m ^= lsb; tb = tb_b[lsb.bit_length() - 1]
      if tb and (wp & tb) == tb: mg += 110; eg += 90

  # Rooks: open/semi-open, doubled, Q battery, 7th rank, behind passer
  f_bb, ff_bb, r_bb = FILE_BB, FRONT_FILE, RANK_BB
  all_pass = w_pass | b_pass
  m = wr
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1; fbb = f_bb[sq & 7]
    if not (fbb & wp):
      if fbb & bp: mg += 14; eg += 8
      else: mg += 25; eg += 14
      if wr & fbb & ~lsb: mg += 12; eg += 8
      if wq & fbb: mg += 8; eg += 6
    if all_pass and (fbb & all_pass):
      if ff_bb[WHITE][sq] & w_pass: mg += 10; eg += 24
      elif ff_bb[BLACK][sq] & b_pass: mg += 6; eg += 16
  m = br
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1; fbb = f_bb[sq & 7]
    if not (fbb & bp):
      if fbb & wp: mg -= 14; eg -= 8
      else: mg -= 25; eg -= 14
      if br & fbb & ~lsb: mg -= 12; eg -= 8
      if bq & fbb: mg -= 8; eg -= 6
    if all_pass and (fbb & all_pass):
      if ff_bb[BLACK][sq] & b_pass: mg -= 10; eg -= 24
      elif ff_bb[WHITE][sq] & w_pass: mg -= 6; eg -= 16

  r7w = wr & r_bb[6]
  if r7w and ((bk_bb & r_bb[7]) or (bp & r_bb[6])): c = r7w.bit_count(); mg += 20 * c; eg += 30 * c
  r7b = br & r_bb[1]
  if r7b and ((wk_bb & r_bb[0]) or (wp & r_bb[1])): c = r7b.bit_count(); mg -= 20 * c; eg -= 30 * c

  # Lightweight mobility & king-zone attackers (fast bitboard: bishops + knights + rooks + queens)
  phase_est = min(MAX_PHASE, max(0, fb.phase))
  b_atk, b_msk, r_atk, f_atk, f_msk, r_sh = BISHOP_ATK, BISHOP_MASK, RANK_ATK, FILE_ATK, FILE_MASK, RSHIFT
  kn_atk, k_atk = KNIGHT_ATK, KING_ATK
  w_safe = ~(w_occ | b_patk)
  b_safe = ~(b_occ | w_patk)

  w_mob_mg = w_mob_eg = b_mob_mg = b_mob_eg = 0
  w_all_atk = w_patk | k_atk[wk]
  b_all_atk = b_patk | k_atk[bk]
  do_w_katk = phase_est >= 5 and bool(wq or (wr and (wn or wbi)))
  do_b_katk = phase_est >= 5 and bool(bq or (br and (bn or bbi)))
  w_zone = KING_ZONE[BLACK][bk] if do_w_katk else 0
  b_zone = KING_ZONE[WHITE][wk] if do_b_katk else 0
  wa_cnt = wa_u = ba_cnt = ba_u = 0

  m = wn
  while m:
    lsb = m & -m; m ^= lsb; atk = kn_atk[lsb.bit_length() - 1]; w_all_atk |= atk
    mob = (atk & w_safe).bit_count() - 4; w_mob_mg += 4 * mob; w_mob_eg += 4 * mob
    if do_w_katk and (atk & w_zone): wa_cnt += 1; wa_u += 2 * (atk & w_zone).bit_count()
  m = bn
  while m:
    lsb = m & -m; m ^= lsb; atk = kn_atk[lsb.bit_length() - 1]; b_all_atk |= atk
    mob = (atk & b_safe).bit_count() - 4; b_mob_mg += 4 * mob; b_mob_eg += 4 * mob
    if do_b_katk and (atk & b_zone): ba_cnt += 1; ba_u += 2 * (atk & b_zone).bit_count()

  m = wbi
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1; atk = b_atk[sq][occ & b_msk[sq]]; w_all_atk |= atk
    mob = (atk & w_safe).bit_count() - 6; w_mob_mg += 5 * mob; w_mob_eg += 5 * mob
    if do_w_katk and (atk & w_zone): wa_cnt += 1; wa_u += 2 * (atk & w_zone).bit_count()
  m = bbi
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1; atk = b_atk[sq][occ & b_msk[sq]]; b_all_atk |= atk
    mob = (atk & b_safe).bit_count() - 6; b_mob_mg += 5 * mob; b_mob_eg += 5 * mob
    if do_b_katk and (atk & b_zone): ba_cnt += 1; ba_u += 2 * (atk & b_zone).bit_count()

  m = wr
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1
    atk = r_atk[sq][(occ >> r_sh[sq]) & 63] | f_atk[sq][occ & f_msk[sq]]; w_all_atk |= atk
    mob = (atk & w_safe).bit_count() - 6; w_mob_mg += 3 * mob; w_mob_eg += 5 * mob
    if do_w_katk and (atk & w_zone): wa_cnt += 1; wa_u += 3 * (atk & w_zone).bit_count()
  m = br
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1
    atk = r_atk[sq][(occ >> r_sh[sq]) & 63] | f_atk[sq][occ & f_msk[sq]]; b_all_atk |= atk
    mob = (atk & b_safe).bit_count() - 6; b_mob_mg += 3 * mob; b_mob_eg += 5 * mob
    if do_b_katk and (atk & b_zone): ba_cnt += 1; ba_u += 3 * (atk & b_zone).bit_count()

  m = wq
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1
    atk = b_atk[sq][occ & b_msk[sq]] | r_atk[sq][(occ >> r_sh[sq]) & 63] | f_atk[sq][occ & f_msk[sq]]; w_all_atk |= atk
    mob = (atk & w_safe).bit_count() - 12; w_mob_mg += 2 * mob; w_mob_eg += 3 * mob
    if do_w_katk and (atk & w_zone): wa_cnt += 1; wa_u += 4 * (atk & w_zone).bit_count()
  m = bq
  while m:
    lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1
    atk = b_atk[sq][occ & b_msk[sq]] | r_atk[sq][(occ >> r_sh[sq]) & 63] | f_atk[sq][occ & f_msk[sq]]; b_all_atk |= atk
    mob = (atk & b_safe).bit_count() - 12; b_mob_mg += 2 * mob; b_mob_eg += 3 * mob
    if do_b_katk and (atk & b_zone): ba_cnt += 1; ba_u += 4 * (atk & b_zone).bit_count()

  mg += w_mob_mg - b_mob_mg; eg += w_mob_eg - b_mob_eg
  if wa_cnt >= 2: mg += min(450, (wa_u * wa_u) // 3)
  if ba_cnt >= 2: mg -= min(450, (ba_u * ba_u) // 3)

  if phase_est >= 5:
    if (wk >> 3) <= 1:
      mg += 13 * (SHIELD1[WHITE][wk] & wp).bit_count() + 6 * (SHIELD2[WHITE][wk] & wp).bit_count()
      for fbb in KING_FLANK_FILES[wk & 7]:
        if not (fbb & wp): mg -= 20 if not (fbb & bp) else 12
    if (bk >> 3) >= 6:
      mg -= 13 * (SHIELD1[BLACK][bk] & bp).bit_count() + 6 * (SHIELD2[BLACK][bk] & bp).bit_count()
      for fbb in KING_FLANK_FILES[bk & 7]:
        if not (fbb & bp): mg += 20 if not (fbb & wp) else 12

  p_hits_w = w_patk & (bn | bbi | br | bq)
  if p_hits_w: c = p_hits_w.bit_count(); mg += 28 * c; eg += 20 * c
  p_hits_b = b_patk & (wn | wbi | wr | wq)
  if p_hits_b: c = p_hits_b.bit_count(); mg -= 28 * c; eg -= 20 * c

  wh = b_occ & ~(bp | bk_bb) & w_all_atk & ~b_all_atk
  bh = w_occ & ~(wp | wk_bb) & b_all_atk & ~w_all_atk
  if wh or bh:
    dh = wh.bit_count() - bh.bit_count()
    mg += 22 * dh; eg += 16 * dh

  if fb.rights:
    mg += 10 * (((fb.rights & 1) + ((fb.rights >> 1) & 1)) - (((fb.rights >> 2) & 1) + ((fb.rights >> 3) & 1)))
  if w_pass: eg += _passer_terms_fast(occ, fb.turn, WHITE, w_pass, w_patk, wk, bk, bool(b_occ & ~(bp | bk_bb)))
  if b_pass: eg -= _passer_terms_fast(occ, fb.turn, BLACK, b_pass, b_patk, bk, wk, bool(w_occ & ~(wp | wk_bb)))

  phase = phase_est
  score = (mg * phase + eg * (MAX_PHASE - phase)) // MAX_PHASE

  if score:
    wp_cnt, bp_cnt = wp.bit_count(), bp.bit_count()
    wn_cnt, bn_cnt = wn.bit_count(), bn.bit_count()
    wb_cnt, bb_cnt = wbi.bit_count(), bbi.bit_count()
    wr_cnt, br_cnt = wr.bit_count(), br.bit_count()
    wq_cnt, bq_cnt = wq.bit_count(), bq.bit_count()
    ls_mask = LIGHT_SQUARES
    if score > 0:
      s_c, s_p, w_p, sk, wk_e, s_pcnt = WHITE, wp, bp, wk, bk, wp_cnt
      sn_cnt, sb_cnt, sr_cnt, sq_cnt = wn_cnt, wb_cnt, wr_cnt, wq_cnt
      wn_e, wb_e, wr_e, wq_e = bn_cnt, bb_cnt, br_cnt, bq_cnt
    else:
      s_c, s_p, w_p, sk, wk_e, s_pcnt = BLACK, bp, wp, bk, wk, bp_cnt
      sn_cnt, sb_cnt, sr_cnt, sq_cnt = bn_cnt, bb_cnt, br_cnt, bq_cnt
      wn_e, wb_e, wr_e, wq_e = wn_cnt, wb_cnt, wr_cnt, wq_cnt
    sb, w_b = fb.bb[s_c], fb.bb[s_c ^ 1]

    if not (wq_cnt | bq_cnt | wn_cnt | bn_cnt) and wb_cnt == 1 and bb_cnt == 1 and bool(wbi & ls_mask) != bool(bbi & ls_mask):
      if not (wr_cnt | br_cnt): score = (score * (42 if (not all_pass or s_pcnt <= 2) else 56)) // 100
      elif wr_cnt == 1 and br_cnt == 1: score = (score * 75) // 100

    if not s_p:
      lead = 325 * (sn_cnt - wn_e) + 335 * (sb_cnt - wb_e) + 500 * (sr_cnt - wr_e) + 950 * (sq_cnt - wq_e)
      if lead < 400 or (not (sb_cnt | sr_cnt | sq_cnt) and not w_p and sn_cnt <= 2):
        score //= 8
      elif not (sq_cnt | wq_e) and sr_cnt == 1 and wr_e == 1 and (sb_cnt + sn_cnt == 1) and not w_p:
        score = (score * (35 if sb_cnt else 28)) // 100
      elif not w_p:
        drive = 14 * CENTER_DIST[wk_e] + 8 * (7 - SQ_DIST[sk][wk_e])
        if not (sr_cnt | sq_cnt) and sb_cnt == 1 and sn_cnt == 1:
          c1, c2 = (56, 7) if (sb[BISHOP] & ls_mask) else (0, 63)
          drive += 16 * (7 - min(SQ_DIST[wk_e][c1], SQ_DIST[wk_e][c2]))
        score += drive if score > 0 else -drive
    else:
      if not (sq_cnt | sr_cnt | sn_cnt | wq_e | wr_e | wn_e | wb_e | w_p) and sb_cnt == 1:
        for af, corner in ((f_bb[0], 56 if s_c == WHITE else 0), (f_bb[7], 63 if s_c == WHITE else 7)):
          if not (s_p & ~af) and bool(sb[BISHOP] & ls_mask) != bool(BB_SQ[corner] & ls_mask) and SQ_DIST[wk_e][corner] <= 2:
            score //= 8; break
      if s_pcnt == 1 and not w_p:
        psq = s_p.bit_length() - 1
        if not (wn_cnt | bn_cnt | wb_cnt | bb_cnt | wr_cnt | br_cnt | wq_cnt | bq_cnt):
          if (ff_bb[s_c][psq] & w_b[KING]) and ((psq & 7) in (0, 7) or (SQ_DIST[wk_e][psq] <= 2 and SQ_DIST[sk][psq] >= SQ_DIST[wk_e][psq])): score //= 4
        elif not (wq_cnt | bq_cnt | wn_cnt | bn_cnt | wb_cnt | bb_cnt) and wr_cnt == 1 and br_cnt == 1 and (ff_bb[s_c][psq] & w_b[KING]):
          score = (score * 45) // 100

  t.eval_keys[eidx] = key
  t.eval_vals[eidx] = (max(-32767, min(32767, score)) + 32768) | (phase << 16)
  if fb.halfmove >= 35 and abs(score) >= 140:
    anti_stall = min(64, 2 * (fb.halfmove - 35))
    score -= anti_stall if score > 0 else -anti_stall
  if fb.halfmove >= 48:
    score = (score * max(0, 106 - fb.halfmove)) // 58

  return (score if fb.turn == WHITE else -score) + 12 + (8 * phase) // MAX_PHASE


# ---------------------------------------------------------------------------
# Fast Search Engine
# ---------------------------------------------------------------------------
LMR_TABLE = tuple(tuple(int(0.75 + math.log(d) * math.log(m) / 2.25) if d and m else 0 for m in range(64)) for d in range(MAX_PLY + 1))


class _Timeout(Exception):
  pass


class FastEngine:
  __slots__ = (
    "fb", "deadline", "nodes", "best_code", "best_depth", "best_score", "last_score",
    "root_turn", "root_contempt", "game_ply", "keys", "root_index",
    "killers", "countermove", "history", "cap_history", "cont_history", "ch_touched",
    "eval_stack", "move_stack", "piece_stack", "seen", "corr",
  )

  def __init__(self):
    self.fb = None; self.deadline = 0.0; self.nodes = 0
    self.best_code = self.best_depth = self.best_score = self.last_score = 0
    self.root_turn = WHITE; self.root_contempt = self.game_ply = self.root_index = 0
    self.keys = []; self.killers = [[0, 0] for _ in range(MAX_PLY + 2)]
    self.countermove = [[0] * 64 for _ in range(13)]
    self.history = [[0] * 4096, [0] * 4096]
    self.cap_history = [[[0] * 7 for _ in range(64)] for _ in range(13)]
    self.cont_history = [[0] * 832 for _ in range(832)]
    self.ch_touched = set()
    self.eval_stack = [0] * (MAX_PLY + 4); self.move_stack = [0] * (MAX_PLY + 4); self.piece_stack = [0] * (MAX_PLY + 4)
    self.seen = {}
    self.corr = [[0] * 16384, [0] * 16384]

  def age_tables(self):
    _TABLES.generation = (_TABLES.generation + 1) & 63
    self.killers = self.killers[2:] + [[0, 0], [0, 0]]
    self.history = [[v >> 1 if v >= 0 else -((-v) >> 1) for v in h] for h in self.history]
    if self.ch_touched:
      ch = self.cont_history; nxt = set()
      for rc in self.ch_touched:
        r, c = rc >> 10, rc & 1023
        v = ch[r][c]; v = v >> 1 if v >= 0 else -((-v) >> 1); ch[r][c] = v
        if v: nxt.add(rc)
      self.ch_touched = nxt

  def update_quiet_stats(self, ply: int, code: int, pc_code: int, depth: int, tried: list):
    k = self.killers[ply]
    if code != k[0]: k[1], k[0] = k[0], code
    if ply > 0 and self.move_stack[ply - 1]:
      self.countermove[self.piece_stack[ply - 1]][(self.move_stack[ply - 1] >> 6) & 63] = code
    bonus = min(depth * depth * 22 + 32 * depth, 2100)
    h = self.history[self.fb.turn]; idx = code & 4095
    h[idx] += bonus - (h[idx] * bonus) // HISTORY_MAX
    cur_idx = pc_code * 64 + ((code >> 6) & 63)
    ch1_row = self.piece_stack[ply - 1] * 64 + ((self.move_stack[ply - 1] >> 6) & 63) if ply >= 1 and self.move_stack[ply - 1] else -1
    ch2_row = self.piece_stack[ply - 2] * 64 + ((self.move_stack[ply - 2] >> 6) & 63) if ply >= 2 and self.move_stack[ply - 2] else -1
    ch1 = self.cont_history[ch1_row] if ch1_row >= 0 else None
    ch2 = self.cont_history[ch2_row] if ch2_row >= 0 else None
    touched = self.ch_touched
    if ch1 is not None: ch1[cur_idx] += bonus - (ch1[cur_idx] * bonus) // HISTORY_MAX; touched.add((ch1_row << 10) | cur_idx)
    if ch2 is not None: ch2[cur_idx] += bonus - (ch2[cur_idx] * bonus) // HISTORY_MAX; touched.add((ch2_row << 10) | cur_idx)
    b64 = self.fb.board64
    for other in tried:
      oidx = other & 4095; h[oidx] -= bonus + (h[oidx] * bonus) // HISTORY_MAX
      o_idx = b64[other & 63] * 64 + ((other >> 6) & 63)
      if ch1 is not None: ch1[o_idx] -= bonus + (ch1[o_idx] * bonus) // HISTORY_MAX; touched.add((ch1_row << 10) | o_idx)
      if ch2 is not None: ch2[o_idx] -= bonus + (ch2[o_idx] * bonus) // HISTORY_MAX; touched.add((ch2_row << 10) | o_idx)

  def draw_score(self, key: int, ply: int):
    fb = self.fb; hm = fb.halfmove
    dval = -self.root_contempt if fb.turn == self.root_turn else self.root_contempt
    if hm >= 100 or self.game_ply + ply >= 200:
      return -MATE + ply if (fb.checkers_only(fb.turn) and not fb.generate_all_legal()) else dval
    if fb.phase <= 2 and fb.is_insufficient_material(): return dval
    if hm >= 4:
      keys = self.keys; n = len(keys); start = max(0, n - hm - 1); rs = max(start, self.root_index)
      for i in range(n - 5, rs - 1, -2):
        if keys[i] == key: return dval
      cnt = 0; i0 = rs - 1 - (((n - 5) ^ (rs - 1)) & 1)
      for i in range(min(n - 5, i0), start - 1, -2):
        if keys[i] == key:
          cnt += 1
          if cnt >= 2: return dval
    return None

  def ordered_moves(self, tt_code: int, ply: int, checkers: int, pinned: int, threat_sq: int = -1):
    fb = self.fb; b64 = fb.board64
    if tt_code and fb.is_pseudo_legal(tt_code) and fb.is_legal_move(tt_code, checkers, pinned):
      yield tt_code
    else: tt_code = 0

    noisy = fb.generate_noisy(checkers, pinned, True)
    good_noisy, bad_noisy = [], []
    cap_hist = self.cap_history
    for code in noisy:
      if code == tt_code: continue
      promo = (code >> 12) & 7
      if promo and promo != QUEEN: bad_noisy.append((-20000 + promo, code)); continue
      frm, to = code & 63, (code >> 6) & 63
      pc_code, cap_code = b64[frm], b64[to]
      att = pc_code if pc_code <= 6 else pc_code - 6
      vic = (cap_code if cap_code <= 6 else cap_code - 6) if cap_code else PAWN
      sc = MG_VALUE[vic] * 16 - att + (cap_hist[pc_code][to][vic] >> 3)
      if promo == QUEEN: good_noisy.append((sc + 18000, code))
      elif att > vic and SEE_VALUE[vic] - SEE_VALUE[att] < -30 and not fb.see_ge(code, -30): bad_noisy.append((sc, code))
      else: good_noisy.append((sc, code))
    good_noisy.sort(reverse=True)
    for _, code in good_noisy: yield code

    k1, k2 = self.killers[ply]
    cm = self.countermove[self.piece_stack[ply - 1]][(self.move_stack[ply - 1] >> 6) & 63] if ply > 0 and self.move_stack[ply - 1] else 0
    seen_sp = {tt_code}
    for sp in (k1, k2, cm):
      if sp and sp not in seen_sp:
        seen_sp.add(sp); frm, to = sp & 63, (sp >> 6) & 63
        if b64[to] == 0 and not ((sp >> 12) & 7) and fb.is_pseudo_legal(sp) and fb.is_legal_move(sp, checkers, pinned):
          if not (b64[frm] in (PAWN, PAWN + 6) and to == fb.ep): yield sp

    quiets = fb.generate_quiets(checkers, pinned)
    us = fb.turn; hist = self.history[us]
    ep_bb = fb.bb[us ^ 1][PAWN]
    e_patk = (((ep_bb & NOT_FILE_A) >> 9) | ((ep_bb & NOT_FILE_H) >> 7)) if us == WHITE else (((ep_bb & NOT_FILE_A) << 7) | ((ep_bb & NOT_FILE_H) << 9))
    ch1 = self.cont_history[self.piece_stack[ply - 1] * 64 + ((self.move_stack[ply - 1] >> 6) & 63)] if ply >= 1 and self.move_stack[ply - 1] else None
    ch2 = self.cont_history[self.piece_stack[ply - 2] * 64 + ((self.move_stack[ply - 2] >> 6) & 63)] if ply >= 2 and self.move_stack[ply - 2] else None
    pst, sign, eg_flag, sq_bb = PSQ_MG[us], (1 if us == WHITE else -1), fb.phase <= 10, BB_SQ
    scored_q = []
    for code in quiets:
      if code in seen_sp: continue
      frm, to = code & 63, (code >> 6) & 63
      pc_code = b64[frm]; pt = pc_code if pc_code <= 6 else pc_code - 6
      sc = hist[code & 4095] + sign * (pst[pt][to] - pst[pt][frm])
      c_idx = pc_code * 64 + to
      if ch1 is not None: sc += ch1[c_idx]
      if ch2 is not None: sc += ch2[c_idx] >> 1
      if 1 < pt < 6:
        if e_patk & sq_bb[to]: sc -= 2800
        if e_patk & sq_bb[frm]: sc += 2000
      if frm == threat_sq: sc += 3500
      if eg_flag and pt == PAWN and ((to >> 3) >= 5 if us == WHITE else (to >> 3) <= 2): sc += 2000
      scored_q.append((sc, code))
    scored_q.sort(reverse=True)
    for _, code in scored_q: yield code

    if bad_noisy:
      bad_noisy.sort(reverse=True)
      for _, code in bad_noisy: yield code

  def quiescence(self, alpha: int, beta: int, ply: int, qply: int = 0) -> int:
    self.nodes += 1
    if not (self.nodes & 31) and time.perf_counter() >= self.deadline: raise _Timeout
    fb = self.fb; key = fb.key
    draw = self.draw_score(key, ply)
    if draw is not None: return draw
    if alpha < -MATE + ply: alpha = -MATE + ply
    if beta > MATE - ply - 1: beta = MATE - ply - 1
    if alpha >= beta: return alpha

    pv_node = beta - alpha > 1
    q_near = fb.halfmove >= 84 or self.game_ply + ply >= 186
    packed = _TABLES.probe_tt(key); tt_code, tt_eval = 0, NO_EVAL
    if packed:
      tt_code = packed & _TT_MASK_16; tt_score = ((packed >> 16) & _TT_MASK_16) - _TT_SCORE_OFF
      raw_ev = (packed >> 32) & _TT_MASK_16
      if raw_ev: tt_eval = raw_ev - _TT_SCORE_OFF
      tt_flag = (packed >> 55) & 3; same_gen = ((packed >> 57) & 63) == (_TABLES.generation & 63)
      if not pv_node and (not q_near or same_gen):
        s = tt_score - ply if tt_score > MATE_BOUND else (tt_score + ply if tt_score < -MATE_BOUND else tt_score)
        if tt_flag == TT_EXACT or (tt_flag == TT_LOWER and s >= beta) or (tt_flag == TT_UPPER and s <= alpha): return s

    checkers = fb.checkers_only(fb.turn); in_check = checkers != 0
    if ply >= MAX_PLY or qply >= 12: return evaluate_fast(fb)

    orig_alpha = alpha
    if in_check:
      pinned = fb.pins_only(fb.turn); static, best = NO_EVAL, -INF
      move_iter = self.ordered_moves(tt_code, ply, checkers, pinned)
    else:
      if tt_eval != NO_EVAL: static = tt_eval
      else:
        eidx = key & EVAL_CACHE_MASK; t = _TABLES
        if t.eval_keys[eidx] == key and t.eval_vals[eidx] != NO_EVAL: static = evaluate_fast(fb)
        else:
          ph = min(MAX_PHASE, max(0, fb.phase))
          if not pv_node and ph >= 6 and fb.halfmove < 35:
            lazy = (fb.mg * ph + fb.eg * (MAX_PHASE - ph)) // MAX_PHASE
            if fb.turn == BLACK: lazy = -lazy
            if lazy - 650 >= beta: return beta
          static = evaluate_fast(fb)
      best = static
      if best >= beta: return best
      if best > alpha: alpha = best
      pinned = fb.pins_only(fb.turn); moves = fb.generate_noisy(checkers, pinned, False)
      if not moves: return best
      if len(moves) == 1: move_iter = moves
      else:
        b64, cap_hist = fb.board64, self.cap_history; scored = []
        for code in moves:
          if code == tt_code: scored.append((1000000, code))
          else:
            pc = b64[code & 63]; to = (code >> 6) & 63; cc = b64[to]
            vic = (cc if cc <= 6 else cc - 6) if cc else PAWN
            scored.append((MG_VALUE[vic] * 16 - (pc if pc <= 6 else pc - 6) + (cap_hist[pc][to][vic] >> 3) + (18000 if ((code >> 12) & 7) == QUEEN else 0), code))
        scored.sort(reverse=True); move_iter = (c for _, c in scored)

    best_code = count = 0; b64 = fb.board64; ci = None
    for code in move_iter:
      count += 1
      if not in_check and not ((code >> 12) & 7):
        cc = b64[(code >> 6) & 63]; vic = (cc if cc <= 6 else cc - 6) if cc else PAWN
        pc = b64[code & 63]; att = pc if pc <= 6 else pc - 6
        if static + SEE_VALUE[vic] + 170 <= alpha:
          if ci is None: ci = fb.check_info(fb.turn)
          if not fb.gives_check_fast(code, ci): continue
        elif att > vic and not fb.see_ge(code, 0):
          if SEE_VALUE[vic] - SEE_VALUE[att] < -120 and not fb.see_ge(code, -120): continue
          if ci is None: ci = fb.check_info(fb.turn)
          if not fb.gives_check_fast(code, ci): continue
      fb.push_code(code); self.keys.append(fb.key)
      score = -self.quiescence(-beta, -alpha, ply + 1, qply + 1)
      self.keys.pop(); fb.pop_code()
      if score > best:
        best = score
        if score > alpha:
          best_code = code; alpha = score
          if alpha >= beta: break

    if in_check and count == 0: return -MATE + ply
    flag = TT_LOWER if best >= beta else (TT_EXACT if best > orig_alpha else TT_UPPER)
    stored = best + ply if best > MATE_BOUND else (best - ply if best < -MATE_BOUND else best)
    _TABLES.store_tt(key, 0, flag, stored, best_code or tt_code, static, 0)
    return best

  def search(self, depth: int, alpha: int, beta: int, ply: int, null_ok: bool, cut_node: bool, excluded: int = 0) -> int:
    self.nodes += 1
    if not (self.nodes & 31) and time.perf_counter() >= self.deadline: raise _Timeout
    fb = self.fb; key = fb.key
    draw = self.draw_score(key, ply) if not excluded else None
    if draw is not None: return draw
    if alpha < -MATE + ply: alpha = -MATE + ply
    if beta > MATE - ply - 1: beta = MATE - ply - 1
    if alpha >= beta: return alpha

    checkers = fb.checkers_only(fb.turn); ci = None; in_check = checkers != 0
    if in_check and ply < MAX_PLY - 4: depth += 1
    if depth <= 0 or ply >= MAX_PLY: return self.quiescence(alpha, beta, ply)

    pv_node = beta - alpha > 1
    near_lim = (fb.halfmove + depth >= 98) or (self.game_ply + ply + depth >= 198)
    packed = _TABLES.probe_tt(key)
    tt_code, tt_eval, tt_pv, tt_depth, tt_flag, tt_s = 0, NO_EVAL, (1 if pv_node else 0), 0, TT_NONE, 0
    if packed:
      tt_code = packed & _TT_MASK_16; tt_score = ((packed >> 16) & _TT_MASK_16) - _TT_SCORE_OFF
      raw_ev = (packed >> 32) & _TT_MASK_16
      if raw_ev: tt_eval = raw_ev - _TT_SCORE_OFF
      tt_depth = (packed >> 48) & 127; tt_flag = (packed >> 55) & 3; tt_pv |= (packed >> 63) & 1
      tt_s = tt_score - ply if tt_score > MATE_BOUND else (tt_score + ply if tt_score < -MATE_BOUND else tt_score)
      same_gen = ((packed >> 57) & 63) == (_TABLES.generation & 63)
      if not excluded and tt_depth >= depth and not pv_node and (same_gen or (fb.halfmove < 84 and self.game_ply + ply < 186)):
        if tt_flag == TT_EXACT or (tt_flag == TT_LOWER and tt_s >= beta) or (tt_flag == TT_UPPER and tt_s <= alpha): return tt_s

    if depth >= (5 if pv_node else 4) and not tt_code and not excluded: depth -= 1

    us = fb.turn; static = NO_EVAL; improving = False; raw = NO_EVAL; cidx = -1
    prunable = not pv_node and not in_check and not excluded and -MATE_BOUND < beta < MATE_BOUND
    if in_check:
      self.eval_stack[ply] = NO_EVAL
    else:
      raw = tt_eval if tt_eval != NO_EVAL else evaluate_fast(fb)
      cidx = fb.pawn_key & 16383
      static = raw + self.corr[us][cidx] // 256
      if static > MATE_BOUND - 1: static = MATE_BOUND - 1
      elif static < -MATE_BOUND + 1: static = -MATE_BOUND + 1
      self.eval_stack[ply] = static
      if ply >= 2 and self.eval_stack[ply - 2] != NO_EVAL: improving = static > self.eval_stack[ply - 2]
      elif ply >= 4 and self.eval_stack[ply - 4] != NO_EVAL: improving = static > self.eval_stack[ply - 4]

    b64 = fb.board64; threat_sq = -1; mate_threat = 0

    if prunable and not near_lim:
      if depth <= 8 and static - (74 * depth + 16 - (34 if improving else 0)) >= beta:
        return (static + beta) >> 1
      if depth == 1 and static + 260 <= alpha:
        qscore = self.quiescence(alpha, alpha + 1, ply)
        if qscore <= alpha: return qscore
      if null_ok and depth >= 3 and static >= beta and fb.has_non_pawn_material(us) and not (tt_flag == TT_UPPER and tt_depth >= depth - 3 and tt_s < beta):
        red = 3 + depth // 4 + min(3, (static - beta) // 175)
        fb.push_null(); self.keys.append(fb.key)
        self.move_stack[ply] = 0; self.piece_stack[ply] = 0
        nscore = -self.search(depth - 1 - red, -beta, -beta + 1, ply + 1, False, not cut_node)
        if nscore < beta:
          if nscore < -MATE_BOUND + 120: mate_threat = 1
          tp = _TABLES.probe_tt(fb.key)
          if tp:
            cand = ((tp & _TT_MASK_16) >> 6) & 63
            if b64[cand] != 0 and ((b64[cand] <= 6) == (us == WHITE)): threat_sq = cand
        self.keys.pop(); fb.pop_null()
        if nscore >= beta:
          if nscore > MATE_BOUND: nscore = beta
          if depth >= 11 or (depth >= 8 and fb.phase <= 4):
            if self.search(depth - 1 - red, beta - 1, beta, ply, False, cut_node) >= beta: return nscore
          else: return nscore

    pinned = fb.pins_only(us)
    orig_alpha, best, best_code, count = alpha, -INF, 0, 0
    tried_q, tried_c = [], []
    killers = self.killers[ply]
    cm = self.countermove[self.piece_stack[ply - 1]][(self.move_stack[ply - 1] >> 6) & 63] if ply > 0 and self.move_stack[ply - 1] else 0
    ch1 = self.cont_history[self.piece_stack[ply - 1] * 64 + ((self.move_stack[ply - 1] >> 6) & 63)] if ply >= 1 and self.move_stack[ply - 1] else None
    ch2 = self.cont_history[self.piece_stack[ply - 2] * 64 + ((self.move_stack[ply - 2] >> 6) & 63)] if ply >= 2 and self.move_stack[ply - 2] else None
    lmp_lim = (3 + depth * depth) >> (0 if improving else 1)

    for code in self.ordered_moves(tt_code, ply, checkers, pinned, threat_sq):
      if code == excluded: continue
      count += 1
      frm, to, promo = code & 63, (code >> 6) & 63, (code >> 12) & 7
      pc_code, cap_code = b64[frm], b64[to]
      pt = pc_code if pc_code <= 6 else pc_code - 6
      is_cap = (cap_code != 0 and ((cap_code <= 6) != (us == WHITE))) or (pt == PAWN and to == fb.ep)
      quiet = not is_cap and not promo
      vic = (cap_code if cap_code <= 6 else cap_code - 6) if cap_code else PAWN
      c_idx = pc_code * 64 + to
      h_tot = self.history[us][code & 4095] + (ch1[c_idx] if ch1 is not None else 0) + ((ch2[c_idx] >> 1) if ch2 is not None else 0)
      evade = frm == threat_sq; is_sp = code == killers[0] or code == killers[1] or code == cm

      gives_chk = -1
      if prunable and not evade and best > -MATE_BOUND and depth <= 6:
        if quiet:
          if count > lmp_lim or (static + 95 * depth + 60 <= alpha) or (depth <= 4 and (pt > PAWN or depth <= 2) and not fb.see_ge(code, -22 * depth * depth)):
            if ci is None: ci = fb.check_info(us)
            gives_chk = 1 if fb.gives_check_fast(code, ci) else 0
            if not gives_chk: continue
        elif depth <= 4 and promo == 0 and pt > vic and SEE_VALUE[vic] - SEE_VALUE[pt] < -95 * depth and not fb.see_ge(code, -95 * depth):
          if ci is None: ci = fb.check_info(us)
          gives_chk = 1 if fb.gives_check_fast(code, ci) else 0
          if not gives_chk: continue

      ext = 0
      if ply > 0 and not excluded and code == tt_code and depth >= 7 and tt_depth >= depth - 3 and (tt_flag & TT_LOWER) and abs(tt_s) < MATE_BOUND:
        s_beta = max(-MATE_BOUND, tt_s - 2 * depth)
        saved_k = self.killers[ply]; self.killers[ply] = [0, 0]
        s_score = self.search((depth - 1) >> 1, s_beta - 1, s_beta, ply, False, cut_node, code)
        self.killers[ply] = saved_k
        if s_score < s_beta: ext = 1
      elif depth <= 10 and pt == PAWN and (to >> 3) == (6 if us == WHITE else 1) and fb.see_ge(code, 0):
        ext = 1
      new_depth = depth - 1 + ext

      self.move_stack[ply] = code; self.piece_stack[ply] = pc_code
      fb.push_code(code); self.keys.append(fb.key)

      if count == 1:
        score = -self.search(new_depth, -beta, -alpha, ply + 1, True, False if pv_node else not cut_node)
      else:
        red = 0
        if depth >= 3 and count > 2 and quiet and not in_check:
          if gives_chk < 0:
            if ci is None: ci = fb.check_info(us)
            gives_chk = 1 if fb.gives_check_fast(code, ci) else 0
          if not gives_chk:
            red = LMR_TABLE[min(depth, 63)][min(count, 63)]
            if tt_pv: red -= 1
            if evade or is_sp or mate_threat: red -= 1
            if not improving: red += 1
            if cut_node: red += 1
            red -= max(-2, min(2, h_tot // 5500))
            red = max(0, min(red, new_depth - 1))

        score = -self.search(new_depth - red, -alpha - 1, -alpha, ply + 1, True, True)
        if red and score > alpha:
          score = -self.search(new_depth, -alpha - 1, -alpha, ply + 1, True, not cut_node)
        if pv_node and alpha < score < beta:
          score = -self.search(new_depth, -beta, -alpha, ply + 1, True, False)

      self.keys.pop(); fb.pop_code()

      if score > best:
        best = score
        if score > alpha:
          best_code = code; alpha = score
          if alpha >= beta:
            if quiet: self.update_quiet_stats(ply, code, pc_code, depth, tried_q)
            elif is_cap:
              vic = (cap_code if cap_code <= 6 else cap_code - 6) if cap_code else PAWN
              bonus = min(depth * depth * 18, 1800); ch = self.cap_history[pc_code][to]
              ch[vic] += bonus - (ch[vic] * bonus) // HISTORY_MAX
            if tried_c and (quiet or is_cap):
              m_c = min(depth * depth * (12 if quiet else 18), 1800)
              for oc, ov in tried_c:
                och = self.cap_history[b64[oc & 63]][(oc >> 6) & 63]
                och[ov] -= m_c + (och[ov] * m_c) // HISTORY_MAX
            break
      if quiet: tried_q.append(code)
      elif is_cap: tried_c.append((code, (cap_code if cap_code <= 6 else cap_code - 6) if cap_code else PAWN))

    if count == 0:
      return -MATE + ply if (excluded or in_check) else (-self.root_contempt if fb.turn == self.root_turn else self.root_contempt)

    if not excluded:
      flag = TT_LOWER if best >= beta else (TT_EXACT if best > orig_alpha else TT_UPPER)
      stored = best + ply if best > MATE_BOUND else (best - ply if best < -MATE_BOUND else best)
      if cidx >= 0 and abs(best) < MATE_BOUND and (best_code == 0 or (b64[(best_code >> 6) & 63] == 0 and not (best_code >> 12) & 7)) and not (flag == TT_LOWER and best <= static) and not (flag == TT_UPPER and best >= static):
        w = depth + 1 if depth < 15 else 16
        tab = self.corr[us]
        c = (tab[cidx] * (256 - w) + (best - raw) * 256 * w) // 256
        tab[cidx] = 16384 if c > 16384 else (-16384 if c < -16384 else c)
      _TABLES.store_tt(key, depth, flag, stored, best_code or tt_code, raw, tt_pv)
    return best

  def search_root(self, moves: list, depth: int, alpha: int, beta: int, in_check: bool) -> int:
    fb, best, b64 = self.fb, -INF, self.fb.board64
    for idx, code in enumerate(moves):
      self.move_stack[0], self.piece_stack[0] = code, b64[code & 63]
      fb.push_code(code); self.keys.append(fb.key)
      if idx == 0: score = -self.search(depth - 1, -beta, -alpha, 1, True, False)
      else:
        score = -self.search(depth - 1, -alpha - 1, -alpha, 1, True, True)
        if score > alpha: score = -self.search(depth - 1, -beta, -alpha, 1, True, False)
      self.keys.pop(); fb.pop_code()
      if score > best: best = score
      if score > alpha:
        alpha = score; moves.insert(0, moves.pop(idx))
        if depth >= 2: self.best_code = moves[0]
        if alpha >= beta: break
    return best

  def deepen(self, moves: list, start: float, time_limit: float, in_check: bool, max_depth: int = MAX_PLY - 1):
    score = prev_score = stable = 0; prev_best = moves[0]
    margin = 0.022 if time_limit <= 0.30 else 0.025
    self.deadline = start + max(0.010, time_limit - margin)
    cur_soft = start + max(0.008, time_limit * 0.94 - margin)
    for depth in range(1, max_depth + 1):
      if depth >= 2 and time.perf_counter() >= cur_soft: break
      delta = 24
      alpha, beta = (score - delta, score + delta) if (depth >= 5 and abs(score) < MATE_BOUND) else (-INF, INF)
      while True:
        result = self.search_root(moves, depth, alpha, beta, in_check)
        if result <= alpha:
          beta = (alpha + beta) >> 1
          alpha = -INF if (delta > 280 or time.perf_counter() >= self.deadline - 0.03) else max(-INF, result - delta)
        elif result >= beta:
          beta = INF if (delta > 280 or time.perf_counter() >= self.deadline - 0.03) else min(INF, result + delta)
        else: break
        delta += delta // 2 + 12
      score = result; self.best_score, self.best_depth, self.best_code = score, depth, moves[0]
      if depth >= 4:
        stable = stable + 1 if (moves[0] == prev_best and score >= prev_score - 15) else 0
        if stable >= 4 and time_limit >= 0.45: cur_soft = start + max(0.008, time_limit * 0.90 - margin)
        elif stable == 0 and (moves[0] != prev_best or score <= prev_score - 20): cur_soft = start + max(0.009, time_limit * 0.96 - margin)
        else: cur_soft = start + max(0.008, time_limit * 0.94 - margin)
        prev_best, prev_score = moves[0], score
      if abs(score) > MATE_BOUND and depth >= MATE - abs(score) + 2: break
      if time.perf_counter() >= cur_soft: break

  def game_history(self, board: chess.Board, fb: FastBoard) -> list:
    hm, ply = board.halfmove_clock, board.ply()
    if self.seen and ply <= max(self.seen) - 2: self.seen.clear(); self.last_score = 0
    self.seen[ply] = fb.key
    if hm == 0: return []
    needed = min(hm, ply)
    if all((ply - i) in self.seen for i in range(1, needed + 1)):
      return [self.seen[p] for p in range(ply - needed, ply)]
    available = min(hm, len(board.move_stack)); history = []
    if available:
      replay = board.copy(stack=available)
      for _ in range(available): replay.pop(); history.append(FastBoard.from_chess_board(replay).key)
      history.reverse()
    elif hm:
      history = [self.seen[p] for p in range(ply - hm, ply) if p in self.seen]
    return history

  def think(self, board: chess.Board, time_limit: float, root_moves: list, root_map: dict, fb=None, start: float = 0.0):
    if start <= 0.0: start = time.perf_counter()
    self.nodes = self.best_depth = self.best_score = 0
    if fb is None: fb = FastBoard.from_chess_board(board)
    self.fb = fb; self.age_tables()
    history = self.game_history(board, fb)
    self.keys = history + [fb.key]; self.root_index = len(history)
    self.root_turn = fb.turn; self.game_ply = board.ply()

    root_static = evaluate_fast(fb)
    if self.game_ply >= 2 and abs(self.last_score) > MATE_BOUND: ref = self.last_score
    else: ref = (self.last_score + root_static) >> 1 if (self.game_ply >= 2 and self.last_score != 0) else root_static
    if ref >= 120: self.root_contempt = 28 if (self.game_ply >= 140 or fb.halfmove >= 55) else 18
    elif ref <= -140: self.root_contempt = -52 if (self.game_ply >= 135 or fb.halfmove >= 50 or ref <= -280) else -28
    else: self.root_contempt = 0

    packed = _TABLES.probe_tt(fb.key); tt_code = packed & _TT_MASK_16 if packed else 0
    ch, pi = fb.checkers_and_pins(fb.turn)
    self.eval_stack[0] = NO_EVAL if ch else root_static
    ordered = list(self.ordered_moves(tt_code, 0, ch, pi))
    if not ordered: return root_moves[0]
    self.best_code = ordered[0]
    if len(ordered) > 1:
      try: self.deepen(ordered, start, time_limit, ch != 0)
      except _Timeout:
        while fb.stack: fb.pop_null() if fb.stack[-1][0] == 0 else fb.pop_code()
    if self.best_depth >= 1: self.last_score = self.best_score
    chosen = root_map.get(self.best_code)
    if chosen is not None:
      fb.push_code(self.best_code); self.seen[board.ply() + 1] = fb.key; return chosen
    return root_moves[0]


# ---------------------------------------------------------------------------
# python-chess Fallback Engine (Finals Rule-Variant Compatibility)
# ---------------------------------------------------------------------------
def _ep_zobrist_chess(board: chess.Board) -> int:
  ep = board.ep_square
  if ep is not None and BB_PAWN_ATTACKS[not board.turn][ep] & board.pawns & board.occupied_co[board.turn]:
    return Z_EP[ep & 7]
  return 0


def _chess_pos_terms(board: chess.Board):
  key = 0 if board.turn else Z_SIDE
  mg = eg = phase = 0
  for color in (chess.WHITE, chess.BLACK):
    own, c = board.occupied_co[color], (1 if color else 0)
    for piece, pbb in enumerate((board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings), 1):
      m = pbb & own
      while m:
        lsb = m & -m; m ^= lsb
        sq = lsb.bit_length() - 1
        key ^= Z_PIECE[c][piece][sq]
        mg += PSQ_MG[c][piece][sq]; eg += PSQ_EG[c][piece][sq]; phase += PHASE_WEIGHT[piece]
  rights = board.clean_castling_rights()
  while rights:
    lsb = rights & -rights; rights ^= lsb
    key ^= Z_CASTLE_SQ[lsb.bit_length() - 1]
  return key ^ _ep_zobrist_chess(board), mg, eg, phase


def _chess_push(board: chess.Board, move: chess.Move, key: int, mg: int, eg: int, phase: int):
  us = 1 if board.turn else 0
  them, frm, to = us ^ 1, move.from_square, move.to_square
  piece = board.piece_type_at(frm) or PAWN
  rights = board.clean_castling_rights()
  key ^= Z_SIDE ^ _ep_zobrist_chess(board)
  if piece == KING and board.is_castling(move):
    ks = board.is_kingside_castling(move)
    base = 0 if us else 56
    rf = to if (BB_SQUARES[to] & board.occupied_co[board.turn]) else (base + (7 if ks else 0))
    kt, rt = base + (6 if ks else 2), base + (5 if ks else 3)
    for knd, old, new in ((KING, frm, kt), (ROOK, rf, rt)):
      key ^= Z_PIECE[us][knd][old] ^ Z_PIECE[us][knd][new]
      mg += PSQ_MG[us][knd][new] - PSQ_MG[us][knd][old]
      eg += PSQ_EG[us][knd][new] - PSQ_EG[us][knd][old]
  else:
    cap = board.piece_type_at(to)
    csq = to
    if cap is None and piece == PAWN and to == board.ep_square:
      cap, csq = PAWN, (to - 8 if us else to + 8)
    if cap is not None:
      key ^= Z_PIECE[them][cap][csq]
      mg -= PSQ_MG[them][cap][csq]; eg -= PSQ_EG[them][cap][csq]; phase -= PHASE_WEIGHT[cap]
    placed = move.promotion or piece
    if placed != piece:
      phase += PHASE_WEIGHT[placed]
    key ^= Z_PIECE[us][piece][frm] ^ Z_PIECE[us][placed][to]
    mg += PSQ_MG[us][placed][to] - PSQ_MG[us][piece][frm]
    eg += PSQ_EG[us][placed][to] - PSQ_EG[us][piece][frm]
  board.push(move)
  changed = rights ^ board.clean_castling_rights()
  while changed:
    lsb = changed & -changed; changed ^= lsb
    key ^= Z_CASTLE_SQ[lsb.bit_length() - 1]
  if board.ep_square is not None:
    key ^= _ep_zobrist_chess(board)
  return key, mg, eg, phase


def _chess_eval(board: chess.Board, key: int, mg: int, eg: int, phase: int) -> int:
  eidx = key & EVAL_CACHE_MASK
  if board.halfmove_clock <= 40 and _TABLES.eval_keys[eidx] == key:
    val = _TABLES.eval_vals[eidx]
    if val != NO_EVAL:
      return val
  occ, white, black = board.occupied, board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
  wp, bp = board.pawns & white, board.pawns & black
  pkey = 0
  m = wp
  while m: lsb = m & -m; m ^= lsb; pkey ^= Z_PIECE[WHITE][PAWN][lsb.bit_length() - 1]
  m = bp
  while m: lsb = m & -m; m ^= lsb; pkey ^= Z_PIECE[BLACK][PAWN][lsb.bit_length() - 1]
  pmg, peg, _, _, w_patk, b_patk, _, _ = _pawn_structure_fast(pkey, wp, bp)
  mg += pmg; eg += peg
  for color, own, epatk in ((WHITE, white, b_patk), (BLACK, black, w_patk)):
    safe = ~(own | epatk)
    smg = seg = 0
    m = board.knights & own
    while m: lsb = m & -m; m ^= lsb; mob = (BB_KNIGHT_ATTACKS[lsb.bit_length() - 1] & safe).bit_count() - 4; smg += 4 * mob; seg += 4 * mob
    m = board.bishops & own
    if m & (m - 1): smg += 32; seg += 52
    while m: lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1; mob = (BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occ] & safe).bit_count() - 6; smg += 5 * mob; seg += 5 * mob
    m = board.rooks & own
    while m: lsb = m & -m; m ^= lsb; sq = lsb.bit_length() - 1; mob = ((BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occ] | BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occ]) & safe).bit_count() - 6; smg += 3 * mob; seg += 5 * mob
    if color: mg += smg; eg += seg
    else: mg -= smg; eg -= seg
  phase = min(MAX_PHASE, max(0, phase))
  final = (((mg * phase + eg * (MAX_PHASE - phase)) // MAX_PHASE) if board.turn else -((mg * phase + eg * (MAX_PHASE - phase)) // MAX_PHASE)) + 12
  if board.halfmove_clock <= 40:
    _TABLES.eval_keys[eidx] = key; _TABLES.eval_vals[eidx] = final
  return final


class FallbackEngine:
  __slots__ = ("board", "deadline", "nodes", "best_move", "keys", "killers", "history", "root_turn", "root_contempt", "last_score", "game_ply")

  def __init__(self):
    self.board = None
    self.deadline = 0.0
    self.nodes = 0
    self.best_move = None
    self.keys = []
    self.killers = [[0, 0] for _ in range(MAX_PLY + 2)]
    self.history = [[0] * 4096, [0] * 4096]
    self.root_turn = chess.WHITE
    self.root_contempt = 0
    self.last_score = 0
    self.game_ply = 0

  def _ordered(self, tt_code: int, ply: int):
    b = self.board
    k1, k2 = self.killers[ply]
    h = self.history[1 if b.turn else 0]
    scored = []
    for mv in b.generate_legal_moves():
      code = mv.from_square | (mv.to_square << 6) | ((mv.promotion or 0) << 12)
      if code == tt_code: sc = 1_000_000
      elif b.is_capture(mv) or mv.promotion:
        sc = 100_000 + MG_VALUE[b.piece_type_at(mv.to_square) or PAWN] * 16 - (b.piece_type_at(mv.from_square) or PAWN) + (18000 if mv.promotion == QUEEN else 0)
      elif code == k1: sc = 90_000
      elif code == k2: sc = 80_000
      else: sc = h[code & 4095]
      scored.append((sc, code, mv))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored

  def _quiescence(self, alpha: int, beta: int, ply: int, key: int, mg: int, eg: int, phase: int) -> int:
    self.nodes += 1
    if not (self.nodes & 31) and time.perf_counter() >= self.deadline: raise _Timeout
    b = self.board
    dval = -self.root_contempt if b.turn == self.root_turn else self.root_contempt
    if b.is_game_over(): return -MATE + ply if b.is_checkmate() else dval
    if self.game_ply + ply >= 200: return dval
    if ply >= MAX_PLY: return _chess_eval(b, key, mg, eg, phase)
    in_check = b.is_check()
    if not in_check:
      stand = _chess_eval(b, key, mg, eg, phase)
      if stand >= beta: return stand
      if stand > alpha: alpha = stand
      moves = list(b.generate_legal_captures())
    else:
      stand = -INF
      moves = [mv for _, _, mv in self._ordered(0, ply)]
    best = stand
    for mv in moves:
      ck, cmg, ceg, cph = _chess_push(b, mv, key, mg, eg, phase)
      sc = -self._quiescence(-beta, -alpha, ply + 1, ck, cmg, ceg, cph)
      b.pop()
      if sc > best:
        best = sc
        if sc > alpha:
          alpha = sc
          if alpha >= beta: break
    return best

  def _search(self, depth: int, alpha: int, beta: int, ply: int, key: int, mg: int, eg: int, phase: int) -> int:
    self.nodes += 1
    if not (self.nodes & 31) and time.perf_counter() >= self.deadline: raise _Timeout
    b = self.board
    dval = -self.root_contempt if b.turn == self.root_turn else self.root_contempt
    if b.halfmove_clock >= 100 or self.game_ply + ply >= 200 or (phase <= 2 and not b.pawns and b.is_insufficient_material()):
      return -MATE + ply if b.is_checkmate() else dval
    if self.keys[:-1].count(key) >= 1: return dval
    if b.is_check(): depth += 1
    if depth <= 0 or ply >= MAX_PLY: return self._quiescence(alpha, beta, ply, key, mg, eg, phase)

    pv = beta - alpha > 1
    packed = _TABLES.probe_tt(key)
    tt_code = packed & _TT_MASK_16 if packed else 0
    if packed and not pv:
      same_gen = ((packed >> 57) & 63) == (_TABLES.generation & 63)
      if same_gen or (b.halfmove_clock < 84 and self.game_ply + ply < 186):
        if ((packed >> 48) & 127) >= depth:
          tf, ts = (packed >> 55) & 3, ((packed >> 16) & _TT_MASK_16) - _TT_SCORE_OFF
          s = ts - ply if ts > MATE_BOUND else (ts + ply if ts < -MATE_BOUND else ts)
          if tf == TT_EXACT or (tf == TT_LOWER and s >= beta) or (tf == TT_UPPER and s <= alpha):
            return s

    ordered = self._ordered(tt_code, ply)
    if not ordered: return -MATE + ply if b.is_check() else dval
    orig_alpha, best, best_code, us = alpha, -INF, 0, (1 if b.turn else 0)
    for idx, (_, code, mv) in enumerate(ordered):
      ck, cmg, ceg, cph = _chess_push(b, mv, key, mg, eg, phase)
      self.keys.append(ck)
      if idx == 0:
        sc = -self._search(depth - 1, -beta, -alpha, ply + 1, ck, cmg, ceg, cph)
      else:
        red = max(0, min(LMR_TABLE[min(depth, 63)][min(idx + 1, 63)], depth - 2)) if (depth >= 3 and idx >= 3 and not b.is_check()) else 0
        sc = -self._search(depth - 1 - red, -alpha - 1, -alpha, ply + 1, ck, cmg, ceg, cph)
        if red and sc > alpha: sc = -self._search(depth - 1, -alpha - 1, -alpha, ply + 1, ck, cmg, ceg, cph)
        if pv and alpha < sc < beta: sc = -self._search(depth - 1, -beta, -alpha, ply + 1, ck, cmg, ceg, cph)
      self.keys.pop(); b.pop()
      if sc > best:
        best = sc
        if sc > alpha:
          best_code, alpha = code, sc
          if alpha >= beta:
            if not mv.promotion and not b.is_capture(mv):
              k = self.killers[ply]
              if code != k[0]: k[1], k[0] = k[0], code
              self.history[us][code & 4095] += min(depth * depth * 16, 1600)
            break
    stored = best + ply if best > MATE_BOUND else (best - ply if best < -MATE_BOUND else best)
    _TABLES.store_tt(key, depth, TT_LOWER if best >= beta else (TT_EXACT if best > orig_alpha else TT_UPPER), stored, best_code or tt_code, NO_EVAL, 1 if pv else 0)
    return best

  def think(self, board: chess.Board, time_limit: float, start: float = 0.0) -> chess.Move:
    if start <= 0.0:
      start = time.perf_counter()
    self.deadline = start + max(0.010, time_limit - 0.025)
    self.board = board.copy(stack=False)
    self.board.castling_rights = self.board.clean_castling_rights()
    self.root_turn = self.board.turn
    self.game_ply = board.ply()
    key, mg, eg, phase = _chess_pos_terms(self.board)
    ev = _chess_eval(self.board, key, mg, eg, phase)
    ref = (self.last_score + ev) >> 1 if (self.game_ply >= 2 and abs(self.last_score) < MATE_BOUND and self.last_score != 0) else ev
    self.root_contempt = (24 if ref >= 120 else (-45 if ref <= -240 else (-24 if ref <= -120 else 0)))
    self.keys = [key]
    moves = [mv for _, _, mv in self._ordered(0, 0)]
    if not moves: return chess.Move.null()
    self.best_move = moves[0]
    if len(moves) == 1: return moves[0]
    try:
      for depth in range(1, MAX_PLY):
        alpha = -INF
        for idx in range(len(moves)):
          mv = moves[idx]
          ck, cmg, ceg, cph = _chess_push(self.board, mv, key, mg, eg, phase)
          self.keys.append(ck)
          sc = -self._search(depth - 1, -INF, -alpha, 1, ck, cmg, ceg, cph)
          self.keys.pop(); self.board.pop()
          if sc > alpha:
            alpha = sc; moves.insert(0, moves.pop(idx))
            if depth >= 2: self.best_move = moves[0]
        self.last_score = alpha; self.best_move = moves[0]
        if time.perf_counter() >= start + max(0.008, time_limit * 0.90 - 0.022): break
    except _Timeout: pass
    return self.best_move


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------
_FAST_ENGINE = FastEngine()
_FALLBACK_ENGINE = FallbackEngine()


def _map_root_moves(board: chess.Board, fb: FastBoard, root_moves: list):
  root_map = {}
  cr, us = fb.castle_rooks, fb.turn
  for mv in root_moves:
    if board.is_castling(mv):
      rsq = cr[(0 if us == WHITE else 2) + (0 if board.is_kingside_castling(mv) else 1)]
      if rsq < 0: return None
      code = mv.from_square | (rsq << 6)
    else:
      code = mv.from_square | (mv.to_square << 6) | ((mv.promotion or 0) << 12)
    root_map[code] = mv
  return root_map


DEBUG = False   # set True during development: failures are re-raised instead of hidden
ERRORS = []     # last few failure descriptions (inspect after a match)


def _note_error(where: str, exc: BaseException) -> None:
  if len(ERRORS) < 20: ERRORS.append(where + ': ' + repr(exc))
  if DEBUG and where != 'lastresort': raise exc


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
  start = time.perf_counter()
  root_moves = list(board.legal_moves)
  if not root_moves: return chess.Move.null()
  if len(root_moves) == 1: return root_moves[0]
  try:
    fb = FastBoard.from_chess_board(board)
    root_map = _map_root_moves(board, fb, root_moves)
    if root_map is not None:
      fast_legal = fb.generate_all_legal()
      if len(fast_legal) == len(root_map) and all(c in root_map for c in fast_legal):
        move = _FAST_ENGINE.think(board, time_limit, root_moves, root_map, fb, start)
        if move in root_moves:
          return move
  except Exception as exc:
    _note_error('fast', exc)
  try:
    move = _FALLBACK_ENGINE.think(board, time_limit, start)
    if move in root_moves:
      return move
  except Exception as exc:
    _note_error('fallback', exc)
  _note_error('lastresort', RuntimeError('returned first legal move'))
  return root_moves[0]