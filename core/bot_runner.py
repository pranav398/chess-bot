
"""
Runs a bot in its own process and asks it for moves,
with a hard time limit.

Also supports a human opponent for remote chess games.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time

from dataclasses import dataclass
from pathlib import Path

from . import config

WORKER = Path(__file__).with_name("worker.py")
MEMORY_LIMIT_BYTES = config.MEMORY_LIMIT_MB * 1024 * 1024


def _limit_bot_process():
    """Apply the competition resource limits to a bot worker process."""
    if os.name == "posix":
        try:
            import resource

            resource.setrlimit(
                resource.RLIMIT_AS,
                (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES),
            )
        except (ImportError, OSError, ValueError):
            pass

        try:
            allowed = os.sched_getaffinity(0)
            if allowed:
                os.sched_setaffinity(0, {min(allowed)})
        except (AttributeError, OSError):
            pass


class BotFailure(Exception):
    """The bot loses the game."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass
class MoveResult:
    uci: str
    seconds: float


def resolve_bot_file(path):
    """Accepts a bot folder or a .py file."""

    p = Path(path).resolve()

    if p.is_dir():
        p = p / "bot.py"

    if not p.is_file():
        raise FileNotFoundError(
            f"No bot found at {path} "
            "(expected a folder with bot.py, or a .py file)"
        )

    return p


class BotProcess:

    def __init__(self, path, name=None, stderr=None, limit_resources=True):
        self.file = resolve_bot_file(path)
        self.limit_resources = limit_resources

        self.name = name or (
            self.file.parent.name
            if self.file.name == "bot.py"
            else self.file.stem
        )

        self._stderr = stderr
        self.proc = None
        self._lines = queue.Queue()

    def start(self):
        """Start the bot process."""

        self._lines = queue.Queue()

        env = dict(
            os.environ,
            PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1"
        )

        self.proc = subprocess.Popen(
            [sys.executable, str(WORKER), str(self.file)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
            preexec_fn=_limit_bot_process if self.limit_resources and os.name == "posix" else None,
        )

        threading.Thread(
            target=self._read_stdout,
            daemon=True
        ).start()

        msg = self._receive(
            config.IMPORT_TIMEOUT,
            what="import bot.py"
        )

        if msg.get("type") != "ready":
            raise BotFailure(
                "load",
                msg.get("message", "bot failed to start")
            )

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(
                    json.dumps({"type": "quit"}) + "\n"
                )
                self.proc.stdin.flush()
                self.proc.wait(timeout=1)

            except Exception:
                pass

            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()

        if self.proc and self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    def request_move(
        self,
        start_fen,
        moves,
        time_limit,
        variant="standard"
    ):

        request = {
            "type": "move",
            "start_fen": start_fen,
            "moves": moves,
            "variant": variant,
            "time_limit": time_limit
        }

        t0 = time.perf_counter()

        try:
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()

        except (BrokenPipeError, OSError):
            raise BotFailure("crash", "bot process has exited")

        msg = self._receive(
            time_limit + config.TIME_TOLERANCE,
            what="move"
        )

        elapsed = time.perf_counter() - t0

        if msg.get("type") == "error":
            raise BotFailure(
                "crash" if "crashed" in msg["message"] else "invalid",
                msg["message"]
            )

        return MoveResult(msg["uci"], elapsed)

    def _read_stdout(self):
        try:
            for line in self.proc.stdout:
                self._lines.put(line)

        except (OSError, ValueError):
            pass

        finally:
            self._lines.put(None)

            try:
                self.proc.stdout.close()
            except OSError:
                pass

    def _receive(self, timeout, what):
        try:
            line = self._lines.get(timeout=timeout)

        except queue.Empty:
            self.proc.kill()

            raise BotFailure(
                "timeout" if what == "move" else "load",
                f"no {what} within {timeout:.2f}s"
                if what == "move"
                else f"bot.py took longer than {timeout:.0f}s to import"
            )

        if line is None:
            code = self.proc.wait()

            raise BotFailure(
                "crash" if what == "move" else "load",
                f"bot process exited unexpectedly (exit code {code})"
            )

        try:
            return json.loads(line)

        except json.JSONDecodeError:
            raise BotFailure(
                "crash",
                f"unreadable message from bot: {line[:200]!r}"
            )


class HumanPlayer:
    """
    Human opponent for remote games.

    Your friend sends a move through chat.
    You enter that move here.
    """

    name = "Remote Friend"

    def __init__(self, my_color=None):
        self.my_color = my_color

    def start(self):
        pass

    def close(self):
        pass

    def request_move(
        self,
        start_fen,
        moves,
        time_limit,
        variant="standard"
    ):

        import chess
        from .positions import board_class

        board = board_class(variant)(
            start_fen,
            chess960=True
        )

        for m in moves:
            board.push_uci(m)

        print("\n" + "=" * 45)
        print("CURRENT BOARD")
        print("=" * 45)

        if self.my_color == "white":
            orientation = chess.WHITE
        elif self.my_color == "black":
            orientation = chess.BLACK
        else:
            orientation = board.turn

        print(
            board.unicode(
                borders=True,
                empty_square="·",
                orientation=orientation
            )
        )

        print(
            "\nMoves played:",
            " ".join(moves) if moves else "(none)"
        )

        print("\nEnter the move received from your friend.")

        while True:
            text = input(
                f"Opponent's move "
                f"({'White' if board.turn else 'Black'}): "
            ).strip()

            try:
                move = board.parse_san(text)

                return MoveResult(move.uci(), 0.0)

            except ValueError:
                try:
                    move = chess.Move.from_uci(text)

                    if move in board.legal_moves:
                        return MoveResult(move.uci(), 0.0)

                except ValueError:
                    pass

            print("\nInvalid move.")

            print(
                "Legal moves:",
                " ".join(
                    board.san(m)
                    for m in board.legal_moves
                )
            )
