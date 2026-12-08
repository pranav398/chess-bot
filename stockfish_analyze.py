#!/usr/bin/env python3
"""Find where a bot goes wrong, from a match PGN, using Stockfish.

  python stockfish_analyze.py v7_sf2100.pgn --stockfish /path/to/stockfish
Options: --me NAME (default: the player whose name does not start with 'stockfish')
         --depth 10  --games 100 (analyse only N games, random sample; 0 = all)
         --blunder 200 (centipawns)  --out blunders.tsv  --threads 1
"""
import argparse, collections, random, sys
import chess, chess.pgn, chess.engine

ap = argparse.ArgumentParser()
ap.add_argument('pgn'); ap.add_argument('--stockfish', default='stockfish'); ap.add_argument('--me')
ap.add_argument('--depth', type=int, default=10); ap.add_argument('--games', type=int, default=100)
ap.add_argument('--blunder', type=int, default=200); ap.add_argument('--out', default='blunders.tsv')
ap.add_argument('--threads', type=int, default=1); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()

games = []
with open(a.pgn, errors='replace') as h:
    while True:
        g = chess.pgn.read_game(h)
        if g is None: break
        games.append(g)
if not games: sys.exit('no games found in ' + a.pgn)
def side_names(g): return g.headers.get('White', ''), g.headers.get('Black', '')
me = a.me
if not me:
    names = collections.Counter(n for g in games for n in side_names(g) if not n.lower().startswith('stockfish'))
    me = names.most_common(1)[0][0]
print(f'{len(games)} games in file; analysing bot "{me}"')
tot = collections.Counter()
for g in games:
    r = g.headers.get('Result', '*'); w = side_names(g)[0] == me
    tot['W' if (r == '1-0') == w and r != '1/2-1/2' else 'D' if r == '1/2-1/2' else 'L'] += 1
n = sum(tot.values()); print(f'results: +{tot["W"]} -{tot["L"]} ={tot["D"]}  score {(tot["W"]+tot["D"]/2)/n:.3f}')
rnd = random.Random(a.seed)
sel = games if (a.games <= 0 or a.games >= len(games)) else rnd.sample(games, a.games)

sf = chess.engine.SimpleEngine.popen_uci(a.stockfish); sf.configure({'Hash': 128, 'Threads': a.threads})
def ev(b):
    i = sf.analyse(b, chess.engine.Limit(depth=a.depth)); s = i['score'].pov(b.turn)
    pv = i.get('pv'); return max(-1500, min(1500, s.score(mate_score=1500))), (pv[0] if pv else None)
VAL = ((1, 1), (2, 3), (3, 3), (4, 5), (5, 9))
rows, firsts = [], []
for gi, g in enumerate(sel):
    w = side_names(g)[0] == me; r = g.headers.get('Result', '*')
    outcome = 'draw' if r == '1/2-1/2' else ('win' if (r == '1-0') == w else 'loss')
    b = g.board(); b.chess960 = True
    mv = list(g.mainline_moves()); pos = [b.copy()]
    for m in mv: b.push(m); pos.append(b.copy())
    S = [None if p.is_game_over() else ev(p) for p in pos]
    seen_first = False
    for i, m in enumerate(mv):
        if (pos[i].turn == chess.WHITE) != w: continue
        if S[i] is None: continue
        after = -S[i + 1][0] if S[i + 1] is not None else (1500 if pos[i + 1].is_checkmate() else 0)
        loss = max(0, S[i][0] - after); p = pos[i]
        if S[i][1] is not None and S[i][1] == m: loss = 0   # played Stockfish's own best move: any gap is search noise
        row = dict(game=gi, ply=i, loss=loss, before=S[i][0], pt=p.piece_type_at(m.from_square), cap=p.is_capture(m),
                   mat=sum(len(p.pieces(t, c)) * v for t, v in VAL for c in (0, 1)), out=outcome,
                   fen=p.fen(), played=m.uci(), best=S[i][1].uci() if S[i][1] else '', san=p.san(m))
        rows.append(row)
        if outcome == 'loss' and not seen_first and loss >= a.blunder and S[i][0] >= -150:
            firsts.append(row); seen_first = True
    if (gi + 1) % 10 == 0: print(f'  analysed {gi+1}/{len(sel)} games', flush=True)
sf.quit()

def acpl(rs): return sum(min(r['loss'], 1000) for r in rs) / len(rs) if rs else 0
def bl(rs): return 100 * sum(r['loss'] >= a.blunder for r in rs) / len(rs) if rs else 0
def show(name, rs):
    if rs: print(f'  {name:34s} n={len(rs):6d}  ACPL {acpl(rs):6.1f}  blunders {bl(rs):5.2f}%')
print(f'\nStockfish depth {a.depth}; blunder = move losing >= {a.blunder} centipawns')
print('overall / by game result:'); show('all moves', rows)
for o in ('win', 'draw', 'loss'): show('in games that were a ' + o, [r for r in rows if r['out'] == o])
print('by move number:')
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 45), (45, 80), (80, 400)): show(f'moves {lo}-{hi - 1}', [r for r in rows if lo <= r['ply'] // 2 < hi])
print('by piece moved:')
for t, nm in ((1, 'pawn'), (2, 'knight'), (3, 'bishop'), (4, 'rook'), (5, 'queen'), (6, 'king')): show(nm, [r for r in rows if r['pt'] == t])
print('by situation:'); show('captures', [r for r in rows if r['cap']]); show('non-captures', [r for r in rows if not r['cap']])
for lo, hi in ((0, 16), (16, 26), (26, 40), (40, 80)): show(f'non-king material {lo}-{hi - 1}', [r for r in rows if lo <= r['mat'] < hi])
print('by position before the move:')
show('roughly equal (|eval| < 150)', [r for r in rows if abs(r['before']) < 150]); show('ahead (> +150)', [r for r in rows if r['before'] >= 150]); show('behind (< -150)', [r for r in rows if r['before'] <= -150])
nl = len({x['game'] for x in rows if x['out'] == 'loss'})
print(f'\nfirst decisive mistake per lost game (bot was not worse than -150 before it): found in {len(firsts)} of {nl} analysed losses')
with open(a.out, 'w') as f:
    f.write('game\tply\tcp_loss\tsf_eval_before\tresult\tplayed\tsf_best\tfen\n')
    for r in sorted(rows, key=lambda r: -r['loss']):
        if r['loss'] >= a.blunder: f.write(f"{r['game']}\t{r['ply']}\t{r['loss']}\t{r['before']}\t{r['out']}\t{r['played']}\t{r['best']}\t{r['fen']}\n")
print('all blunders written to', a.out)