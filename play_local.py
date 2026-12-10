
#!/usr/bin/env python3
"""
Play Chess960 games locally against bots or a remote human.

Remote play:
  Player 1 (White bot):
    python play_local.py --vs human --my-color white --position 518

  Player 2 (Black bot):
    python play_local.py --vs human --my-color black --position 518

Exchange moves through chat between computers.
"""

import argparse
import os
import sys
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

if sys.version_info < (3, 10):
    sys.exit("Please use Python 3.10 or newer.")

from core import config, variants
from core.bot_runner import BotProcess, HumanPlayer
from core.positions import pick_positions
from core.referee import play_game

KIT = Path(__file__).resolve().parent

NAMED = {
    "random": KIT / "examples" / "random_bot.py",
    "greedy": KIT / "examples" / "greedy_bot.py",
    "level1": KIT / "house_bots" / "level1.py",
    "level2": KIT / "house_bots" / "level2.py",
    "stockfish-skill0": KIT / "practice" / "stockfish_skill0.py",
    "stockfish1320": KIT / "practice" / "stockfish1320.py",
    "stockfish1500": KIT / "practice" / "stockfish1500.py",
    "stockfish2100": KIT / "practice" / "stockfish2100.py",
    "stockfish2300": KIT / "practice" / "stockfish2300.py",
    "stockfish2500": KIT / "practice" / "stockfish2500.py",
    "stockfish2800": KIT / "practice" / "stockfish2800.py",
}


def make_player(spec, name=None, my_color=None):
    if spec == "human":
        return HumanPlayer(my_color=my_color)

    path = NAMED.get(spec, spec)
    is_stockfish = spec.startswith("stockfish")
    return BotProcess(
        path,
        name=name or (spec if spec in NAMED else None),
        limit_resources=not is_stockfish,
    )


def run_game(job):
    (
        game_number, position_id, me_spec, me_name, opponent_spec, me_white,
        time_limit, variant, show_moves, buffer_moves
    ) = job
    me = make_player(me_spec, me_name)
    opponent = make_player(
        opponent_spec,
        my_color="black" if me_white else "white"
    )
    white, black = (me, opponent) if me_white else (opponent, me)
    move_lines = []

    def show(board, move, secs):
        if show_moves:
            side = "White" if board.turn else "Black"
            line = (
                f"  {board.fullmove_number:>3}"
                f"{'.' if board.turn else '...'} "
                f"{board.san(move):<8} "
                f"({side}, {secs:.3f}s)"
            )
            if buffer_moves:
                move_lines.append(line)
            else:
                print(line)

    result = play_game(
        white,
        black,
        position_id,
        time_limit,
        variant=variant,
        on_move=show
    )
    return game_number, position_id, me_white, me.name, opponent.name, result, move_lines


def report_game(record, show_moves):
    game_number, position_id, me_white, me_name, opponent_name, result, move_lines = record
    white_name, black_name = (me_name, opponent_name) if me_white else (opponent_name, me_name)

    print(
        f"\nGame {game_number + 1}: {white_name} (White) vs {black_name} (Black), "
        f"position #{position_id}"
    )
    print(f"Your bot is {'White' if me_white else 'Black'}.")

    if show_moves and move_lines:
        print("\n".join(move_lines))

    my_points = result.score_for(me_white)
    verdict = {1.0: "WIN", 0.0: "LOSS", 0.5: "DRAW"}[my_points]
    print(
        f"\nResult: {result.result} - {result.reason}, "
        f"{result.plies} plies [{me_name}: {verdict}]"
    )

    my_times = result.think_times.get(me_name, [])
    if my_times:
        print(
            f"Thinking time: avg {sum(my_times) / len(my_times):.3f}s, "
            f"max {max(my_times):.3f}s"
        )

    if result.error:
        print("DETAILS:", result.error.strip())
    return my_points


def main():
    ap = argparse.ArgumentParser(
        description="Play local Chess960 games against bots or a remote human."
    )

    ap.add_argument(
        "--me",
        default=str(KIT / "my_bot"),
        help="your bot folder or bot.py file"
    )

    ap.add_argument(
        "--vs",
        default="level1",
        help="random, greedy, level1, level2, human, or bot path"
    )

    ap.add_argument(
        "--games",
        type=int,
        default=4,
        help="number of games"
    )
    ap.add_argument(
        "--all-960",
        action="store_true",
        help="play every Chess960 position in order, once with each bot colour (1920 games)"
    )
    ap.add_argument(
        "--shards",
        type=int,
        default=1,
        help="number of worker processes for running games in parallel (default: 1)"
    )

    ap.add_argument(
        "--my-color",
        choices=["white", "black"],
        default=None,
        help="your bot's colour in human mode"
    )

    ap.add_argument(
        "--time",
        type=float,
        default=config.DEFAULT_TIME_PER_MOVE,
        help="seconds per bot move"
    )

    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--position", type=int, default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--pgn")
    ap.add_argument("--variant", default="standard")
    ap.add_argument("--list-variants", action="store_true")
    ap.add_argument("--stockfish")

    args = ap.parse_args()

    if args.shards < 1:
        sys.exit("--shards must be at least 1.")

    if args.all_960:
        if args.position is not None:
            sys.exit("--all-960 cannot be combined with --position.")
        if args.vs == "human":
            sys.exit("--all-960 requires a bot opponent.")
        args.games = 960 * 2

    if args.list_variants:
        print("Rule variants:", ", ".join(variants.available()))
        return

    try:
        variants.find(args.variant)
    except ValueError as e:
        sys.exit(str(e))

    if args.vs == "human":
        if args.shards != 1:
            sys.exit("--shards cannot be used with human mode.")
        if args.my_color is None:
            sys.exit(
                "Remote human mode requires --my-color white or --my-color black."
            )

        if args.games != 4:
            if args.games != 1:
                print("Remote human mode: forcing games=1.")

        args.games = 1
        args.show = True

    if args.stockfish:
        os.environ["STOCKFISH_PATH"] = str(
            Path(args.stockfish).expanduser().resolve()
        )

    if args.vs.startswith("stockfish") or args.me.startswith("stockfish"):
        if args.variant != "standard":
            sys.exit("Stockfish practice bots only support standard rules.")

        sys.path.insert(0, str(KIT / "practice"))
        from _stockfish import find_stockfish

        try:
            print(f"Using Stockfish: {find_stockfish()}")
        except RuntimeError as e:
            sys.exit(str(e))

    if args.all_960:
        positions = list(range(960))
    elif args.position is not None:
        if not 0 <= args.position <= 959:
            sys.exit("Chess960 position must be between 0 and 959.")

        positions = [args.position] * ((args.games + 1) // 2)
    else:
        positions = pick_positions(
            (args.games + 1) // 2,
            args.seed if args.seed is not None else random.randrange(10**9)
        )

    me_name = (
        "my_bot"
        if Path(args.me).resolve() == (KIT / "my_bot").resolve()
        else None
    )

    score = {"me": 0.0, "opp": 0.0}
    pgns = [None] * args.games

    rules = "" if args.variant == "standard" else f" with {args.variant} rules"

    print(
        f"Playing {args.games} game(s) of Chess960{rules} "
        f"at {args.time}s per move.\n"
    )

    jobs = []
    for g in range(args.games):
        if args.vs == "human":
            me_white = args.my_color == "white"
        else:
            me_white = (g % 2 == 0)
        jobs.append((
            g,
            positions[g // 2],
            args.me,
            me_name,
            args.vs,
            me_white,
            args.time,
            args.variant,
            args.show,
            args.shards > 1,
        ))

    def collect(record):
        game_number = record[0]
        result = record[5]
        points = report_game(record, args.show)
        score["me"] += points
        score["opp"] += 1 - points
        pgns[game_number] = result.pgn

    if args.shards == 1:
        for job in jobs:
            collect(run_game(job))
    else:
        print(f"Using {args.shards} worker processes.")
        with ProcessPoolExecutor(max_workers=args.shards) as executor:
            futures = [executor.submit(run_game, job) for job in jobs]
            for future in as_completed(futures):
                collect(future.result())

    opponent_name = make_player(args.vs).name

    print(
        f"\nFinal score: {me_name or make_player(args.me).name} "
        f"{score['me']:g} - {score['opp']:g} {opponent_name}"
    )

    if args.pgn:
        Path(args.pgn).write_text(
            "\n\n".join(pgns) + "\n",
            encoding="utf-8"
        )
        print(f"Games saved to {args.pgn}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
