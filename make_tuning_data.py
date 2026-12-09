#!/usr/bin/env python3
"""Build a labelled position set for tuning the evaluation.

  python make_tuning_data.py --pgn a.pgn b.pgn ... --stockfish /path/to/stockfish --out tuning_data.csv \
         --per-game 6 --max 150000 --depth 9 --procs 4

Samples quiet positions (not in check, last move not a capture) from the games in the PGNs,
labels each with Stockfish's evaluation (centipawns, WHITE's point of view) and records the game result.
Output CSV columns: fen,sf_cp_white,result_white   (result_white: 1, 0.5, 0)
Safe to stop with Ctrl+C: rows already written are kept; rerun with the same --out to continue (it skips FENs already done).
"""
import argparse, csv, os, random, sys, multiprocessing as mp
import chess, chess.pgn, chess.engine

def sample_positions(paths, per_game, seed, ply_lo=10, ply_hi=190):
    rnd = random.Random(seed); out = []; seen = set()
    for p in paths:
        with open(p, errors='replace') as h:
            while True:
                g = chess.pgn.read_game(h)
                if g is None: break
                r = g.headers.get('Result', '*')
                res = {'1-0': 1.0, '0-1': 0.0, '1/2-1/2': 0.5}.get(r)
                if res is None: continue
                b = g.board(); b.chess960 = True; cand = []
                moves = list(g.mainline_moves())
                for i, m in enumerate(moves):
                    cap = b.is_capture(m); b.push(m)
                    if ply_lo <= i + 1 <= min(ply_hi, len(moves) - 2) and not cap and not b.is_check() and not b.is_game_over():
                        cand.append(b.fen())
                rnd.shuffle(cand)
                for f in cand[:per_game]:
                    key = ' '.join(f.split()[:4])
                    if key not in seen: seen.add(key); out.append((f, res))
    rnd.shuffle(out); return out

def worker(args):
    sf_path, depth, items = args
    eng = chess.engine.SimpleEngine.popen_uci(sf_path); eng.configure({'Hash': 64, 'Threads': 1})
    rows = []
    for fen, res in items:
        try:
            b = chess.Board(fen); b.chess960 = True
            s = eng.analyse(b, chess.engine.Limit(depth=depth))['score'].white()
            cp = s.score(mate_score=3000)
            if abs(cp) <= 1500: rows.append((fen, cp, res))
        except Exception:
            pass
    eng.quit(); return rows

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pgn', nargs='+', required=True); ap.add_argument('--stockfish', default='stockfish')
    ap.add_argument('--out', default='tuning_data.csv'); ap.add_argument('--per-game', type=int, default=6)
    ap.add_argument('--max', type=int, default=150000); ap.add_argument('--depth', type=int, default=9)
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1)); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for row in csv.reader(f):
                if row and row[0] != 'fen': done.add(' '.join(row[0].split()[:4]))
    print('sampling positions from PGNs ...', flush=True)
    items = [x for x in sample_positions(a.pgn, a.per_game, a.seed) if ' '.join(x[0].split()[:4]) not in done][:a.max]
    print(f'{len(items)} positions to label ({len(done)} already in {a.out}); using {a.procs} Stockfish process(es)', flush=True)
    new = not os.path.exists(a.out)
    chunks = [items[i:i + 200] for i in range(0, len(items), 200)]
    total = 0
    with open(a.out, 'a', newline='') as f, mp.Pool(a.procs) as pool:
        w = csv.writer(f)
        if new: w.writerow(['fen', 'sf_cp_white', 'result_white'])
        try:
            for rows in pool.imap_unordered(worker, [(a.stockfish, a.depth, c) for c in chunks]):
                w.writerows(rows); f.flush(); total += len(rows)
                print(f'  labelled {total} / {len(items)}', flush=True)
        except KeyboardInterrupt:
            print('stopped; rows written so far are kept.')
    print('done ->', a.out)