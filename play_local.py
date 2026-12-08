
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
    "stockfish2800": KIT / "practice" / "stockfish2800.py",
}


def make_player(spec, name=None, my_color=None):
    if spec == "human":
        return HumanPlayer(my_color=my_color)

    path = NAMED.get(spec, spec)
    return BotProcess(path, name=name or (spec if spec in NAMED else None))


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
    pgns = []

    rules = "" if args.variant == "standard" else f" with {args.variant} rules"

    print(
        f"Playing {args.games} game(s) of Chess960{rules} "
        f"at {args.time}s per move.\n"
    )

    for g in range(args.games):
        pid = positions[g // 2]

        if args.vs == "human":
            me_white = args.my_color == "white"
        else:
            me_white = (g % 2 == 0)

        me = make_player(args.me, me_name)

        opp = make_player(
            args.vs,
            my_color="black" if me_white else "white"
        )

        white, black = (me, opp) if me_white else (opp, me)

        def show(board, move, secs):
            if args.show:
                side = "White" if board.turn else "Black"
                print(
                    f"  {board.fullmove_number:>3}"
                    f"{'.' if board.turn else '...'} "
                    f"{board.san(move):<8} "
                    f"({side}, {secs:.3f}s)"
                )

        print(
            f"\nGame {g + 1}: "
            f"{white.name} (White) vs {black.name} (Black), "
            f"position #{pid}"
        )

        print(
            f"Your bot is {'White' if me_white else 'Black'}."
        )

        r = play_game(
            white,
            black,
            pid,
            args.time,
            variant=args.variant,
            on_move=show
        )

        my_points = r.score_for(me_white)

        score["me"] += my_points
        score["opp"] += 1 - my_points

        verdict = {
            1.0: "WIN",
            0.0: "LOSS",
            0.5: "DRAW"
        }[my_points]

        print(
            f"\nResult: {r.result} - {r.reason}, "
            f"{r.plies} plies [{me.name}: {verdict}]"
        )

        my_times = r.think_times.get(me.name, [])

        if my_times:
            print(
                f"Thinking time: avg "
                f"{sum(my_times) / len(my_times):.3f}s, "
                f"max {max(my_times):.3f}s"
            )

        if r.error:
            print("DETAILS:", r.error.strip())

        pgns.append(r.pgn)

    print(
        f"\nFinal score: {me.name} "
        f"{score['me']:g} - {score['opp']:g} {opp.name}"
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
