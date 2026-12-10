
import argparse
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import chess
import chess.pgn
import chess.engine
import os
import shutil
import math


class Chess960Viewer:

    def __init__(self, root):
        self.root = root
        self.root.title("Chess960 Study Desk")
        self.root.geometry("1280x820")
        self.root.minsize(1100, 720)
        self.root.configure(bg="#F1F4F0")

        self.file_path = None
        self.offsets = []
        self.game_headers = []

        self.game = None
        self.board = None
        self.moves = []
        self.san_moves = []
        self.ply = 0
        self.game_number = 0

        self.selected = None
        self.last_move = None

        self.engine = None
        self.engine_path = None
        self.engine_depth = 12

        self.eval_cache = {}
        self.eval_history = {}

        self.standings = {}
        self.players = set()

        self.square_size = 68
        self.board_size = 544

        self.root.protocol(
            "WM_DELETE_WINDOW", self.close_app
        )

        self.build_ui()
        self.bind_navigation_shortcuts()
        self.draw_board()
        self.find_stockfish()

    def bind_navigation_shortcuts(self):

        shortcuts = {
            "<Left>": self.previous_move,
            "<Right>": self.next_move,
            "<Shift-Left>": self.first_move,
            "<Shift-Right>": self.last_move_position,
            "<Control-Left>": self.previous_game,
            "<Control-Right>": self.next_game,
        }

        for sequence, action in shortcuts.items():
            self.root.bind_all(
                sequence,
                lambda event, action=action: self.handle_navigation_shortcut(
                    event, action
                )
            )

    def handle_navigation_shortcut(self, event, action):

        if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox)):
            return None

        action()
        return "break"

    # ==================================
    # INTERFACE
    # ==================================

    def build_ui(self):

        style = ttk.Style()
        style.theme_use("clam")

        style.configure("TFrame", background="#F1F4F0")
        style.configure(
            "TLabel", background="#F1F4F0", foreground="#263A31",
            font=("DejaVu Sans", 10)
        )
        style.configure(
            "TButton", padding=(9, 6), font=("DejaVu Sans", 9, "bold"),
            background="#E0E9E2", foreground="#263A31"
        )
        style.map(
            "TButton",
            background=[("active", "#D1DFD5"), ("pressed", "#C3D5C9")]
        )
        style.configure(
            "TLabelframe", background="#F1F4F0", bordercolor="#D4DED6",
            relief="solid", borderwidth=1
        )
        style.configure(
            "TLabelframe.Label", background="#F1F4F0", foreground="#426451",
            font=("DejaVu Sans", 9, "bold")
        )
        style.configure(
            "Treeview", rowheight=25, font=("DejaVu Sans", 9),
            background="#FBFCFA", fieldbackground="#FBFCFA",
            foreground="#263A31"
        )
        style.configure(
            "Treeview.Heading", font=("DejaVu Sans", 9, "bold"),
            background="#E3EBE5", foreground="#314A3D"
        )
        style.map(
            "Treeview", background=[("selected", "#D3E3D8")],
            foreground=[("selected", "#20372D")]
        )

        header = ttk.Frame(self.root, padding=10)
        header.pack(fill="x")

        ttk.Label(
            header,
            text="Chess960 Study Desk",
            font=("DejaVu Sans", 17, "bold"),
            foreground="#244B39"
        ).pack(side="left")

        ttk.Button(
            header,
            text="Open PGN",
            command=self.open_file
        ).pack(side="right", padx=5)

        ttk.Button(
            header,
            text="Select Stockfish",
            command=self.select_stockfish
        ).pack(side="right", padx=5)

        self.engine_label = ttk.Label(
            header,
            text="Stockfish: Not connected"
        )
        self.engine_label.pack(side="right", padx=12)

        self.file_label = ttk.Label(
            self.root,
            text="Open a Chess960 PGN to browse games and positions",
            padding=(12, 5),
            foreground="#65766B"
        )
        self.file_label.pack(fill="x")

        main = ttk.Panedwindow(
            self.root,
            orient="horizontal"
        )
        main.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=8
        )

        left = ttk.Frame(main)
        right = ttk.Frame(main)

        main.add(left, weight=3)
        main.add(right, weight=2)

        # BOARD

        ttk.Label(
            left,
            text="BOARD",
            font=("DejaVu Sans", 10, "bold"),
            foreground="#426451"
        ).pack(anchor="w", pady=5)

        self.canvas = tk.Canvas(
            left,
            width=self.board_size,
            height=self.board_size,
            bg="#DDE5DE",
            highlightthickness=0
        )

        self.canvas.pack(anchor="center", pady=5)

        self.canvas.bind(
            "<Button-1>", self.board_click
        )

        # MOVE CONTROLS

        nav = ttk.Frame(left)
        nav.pack(fill="x", pady=8)

        controls = [
            ("|< First", self.first_move),
            ("< Previous", self.previous_move),
            ("Next >", self.next_move),
            ("Last >|", self.last_move_position)
        ]

        for label, command in controls:
            ttk.Button(
                nav,
                text=label,
                command=command
            ).pack(
                side="left",
                expand=True,
                fill="x",
                padx=2
            )

        self.position_label = ttk.Label(
            left,
            text="No game loaded",
            font=("DejaVu Sans", 10, "bold"),
            foreground="#244B39"
        )
        self.position_label.pack(pady=3)

        self.status_label = ttk.Label(
            left,
            text=""
        )
        self.status_label.pack(pady=3)

        # ENGINE EVALUATION

        eval_frame = ttk.LabelFrame(
            left,
            text="Stockfish Evaluation",
            padding=8
        )
        eval_frame.pack(fill="x", pady=8)

        self.eval_label = ttk.Label(
            eval_frame,
            text="Waiting for Stockfish...",
            font=("DejaVu Sans", 12, "bold"),
            foreground="#244B39"
        )
        self.eval_label.pack(
            side="left",
            padx=8
        )

        self.eval_bar = ttk.Progressbar(
            eval_frame,
            maximum=100,
            value=50
        )

        self.eval_bar.pack(
            side="left",
            fill="x",
            expand=True,
            padx=8
        )

        self.analyze_button = ttk.Button(
            eval_frame,
            text="Analyze Entire Game",
            command=self.analyze_game
        )

        self.analyze_button.pack(
            side="right",
            padx=5
        )

        # RIGHT SIDE

        self.game_info = ttk.LabelFrame(
            right,
            text="Game Information",
            padding=8
        )
        self.game_info.pack(fill="x", pady=5)

        self.info_label = ttk.Label(
            self.game_info,
            text="No game loaded",
            justify="left"
        )
        self.info_label.pack(anchor="w")

        # GAME NAVIGATION

        game_nav = ttk.LabelFrame(
            right,
            text="Game Navigation",
            padding=8
        )
        game_nav.pack(fill="x", pady=5)

        self.game_var = tk.StringVar(value="1")

        ttk.Label(
            game_nav,
            text="Game number:"
        ).pack(side="left")

        self.game_entry = ttk.Entry(
            game_nav,
            textvariable=self.game_var,
            width=7
        )

        self.game_entry.pack(
            side="left",
            padx=5
        )

        self.game_entry.bind(
            "<Return>", self.go_game
        )

        ttk.Button(
            game_nav,
            text="Go",
            command=self.go_game
        ).pack(side="left", padx=3)

        ttk.Button(
            game_nav,
            text="Previous Game",
            command=self.previous_game
        ).pack(side="left", padx=3)

        ttk.Button(
            game_nav,
            text="Next Game",
            command=self.next_game
        ).pack(side="left", padx=3)

        # MOVE LIST

        moves_frame = ttk.LabelFrame(
            right,
            text="Move List",
            padding=5
        )

        moves_frame.pack(
            fill="both",
            expand=True,
            pady=5
        )

        move_scroll = ttk.Scrollbar(moves_frame)
        move_scroll.pack(side="right", fill="y")

        self.move_list = tk.Listbox(
            moves_frame,
            font=("DejaVu Sans Mono", 10),
            yscrollcommand=move_scroll.set,
            selectmode="browse",
            height=9,
            background="#FBFCFA",
            foreground="#263A31",
            selectbackground="#D3E3D8",
            selectforeground="#20372D",
            highlightthickness=0,
            borderwidth=0
        )

        self.move_list.pack(
            side="left",
            fill="both",
            expand=True
        )

        move_scroll.config(
            command=self.move_list.yview
        )

        self.move_list.bind(
            "<<ListboxSelect>>",
            self.select_move
        )

        # EVALUATION TABLE

        history_frame = ttk.LabelFrame(
            right,
            text="Move-by-Move Evaluation",
            padding=5
        )

        history_frame.pack(
            fill="both",
            expand=True,
            pady=5
        )

        self.eval_tree = ttk.Treeview(
            history_frame,
            columns=("move", "player", "eval"),
            show="headings",
            height=7
        )

        for col, title in [
            ("move", "Move"),
            ("player", "Played by"),
            ("eval", "White Eval.")
        ]:
            self.eval_tree.heading(
                col, text=title
            )

        self.eval_tree.column(
            "move", width=85, anchor="center"
        )
        self.eval_tree.column(
            "player", width=120
        )
        self.eval_tree.column(
            "eval", width=100, anchor="center"
        )

        eval_scroll = ttk.Scrollbar(
            history_frame,
            command=self.eval_tree.yview
        )

        self.eval_tree.configure(
            yscrollcommand=eval_scroll.set
        )

        self.eval_tree.pack(
            side="left",
            fill="both",
            expand=True
        )

        eval_scroll.pack(
            side="right",
            fill="y"
        )

        self.eval_tree.bind(
            "<<TreeviewSelect>>",
            self.select_eval_row
        )

        # GLOBAL STANDINGS

        standings_frame = ttk.LabelFrame(
            right,
            text="Global Tournament Standings",
            padding=5
        )

        standings_frame.pack(
            fill="both",
            expand=True,
            pady=5
        )

        self.standings_tree = ttk.Treeview(
            standings_frame,
            columns=(
                "rank", "player", "played",
                "wins", "draws", "losses", "points"
            ),
            show="headings",
            height=7
        )

        headings = {
            "rank": "#",
            "player": "Player",
            "played": "Games",
            "wins": "W",
            "draws": "D",
            "losses": "L",
            "points": "Points"
        }

        widths = {
            "rank": 35,
            "player": 145,
            "played": 55,
            "wins": 45,
            "draws": 45,
            "losses": 45,
            "points": 65
        }

        for col, title in headings.items():
            self.standings_tree.heading(
                col, text=title
            )
            self.standings_tree.column(
                col,
                width=widths[col],
                anchor="center"
            )

        self.standings_tree.pack(
            fill="both",
            expand=True
        )

        self.total_label = ttk.Label(
            standings_frame,
            text="Total games: 0",
            font=("Arial", 10, "bold")
        )
        self.total_label.pack(
            anchor="w",
            pady=4
        )

    # ==================================
    # STOCKFISH CONNECTION
    # ==================================

    def find_stockfish(self):

        candidates = [
            shutil.which("stockfish"),
            shutil.which("stockfish.exe")
        ]

        for path in candidates:
            if path and os.path.isfile(path):
                self.engine_path = path
                self.engine_label.config(
                    text="Stockfish found; connect to analyze"
                )
                return

        self.engine_label.config(
            text="Stockfish: Select executable"
        )

    def select_stockfish(self):

        options = {
            "title": "Select Stockfish executable",
            "filetypes": [
                ("Executable", "*.exe"),
                ("All files", "*.*")
            ]
        }
        if self.engine_path:
            options["initialdir"] = os.path.dirname(self.engine_path)
            options["initialfile"] = os.path.basename(self.engine_path)

        path = filedialog.askopenfilename(
            **options
        )

        if path:
            self.start_engine(path)

    def start_engine(self, path):

        try:
            if self.engine:
                self.engine.quit()

            self.engine = chess.engine.SimpleEngine.popen_uci(
                path
            )

            self.engine_path = path

            options = self.engine.options
            settings = {}

            if "Threads" in options:
                settings["Threads"] = 2

            if "Hash" in options:
                settings["Hash"] = 256

            if settings:
                self.engine.configure(settings)

            self.engine_label.config(
                text="Stockfish: Connected"
            )

            self.eval_cache.clear()
            self.eval_history.clear()

            if self.board:
                self.update_position()

        except Exception as e:
            self.engine = None

            self.engine_label.config(
                text="Stockfish: Connection failed"
            )

            messagebox.showerror(
                "Stockfish Error", str(e)
            )

    # ==================================
    # PGN FILE LOADING
    # ==================================

    def open_file(self):

        test_dir = Path(__file__).resolve().parent / "test"
        initial_dir = test_dir if test_dir.is_dir() else Path(__file__).resolve().parent

        path = filedialog.askopenfilename(
            title="Open PGN",
            initialdir=str(initial_dir),
            filetypes=[
                ("PGN files", "*.pgn"),
                ("All files", "*.*")
            ]
        )

        if path:
            self.index_file(path)

    def add_player(self, name):

        if name not in self.standings:
            self.standings[name] = {
                "points": 0.0,
                "wins": 0,
                "draws": 0,
                "losses": 0
            }

    def index_file(self, path):

        self.file_path = path
        self.offsets = []
        self.game_headers = []

        self.standings = {}
        self.players = set()

        try:
            with open(
                path,
                "r",
                encoding="utf-8-sig",
                errors="replace"
            ) as f:

                while True:

                    offset = f.tell()
                    game = chess.pgn.read_game(f)

                    if game is None:
                        break

                    self.offsets.append(offset)

                    h = dict(game.headers)
                    self.game_headers.append(h)

                    white = h.get("White", "Unknown")
                    black = h.get("Black", "Unknown")
                    result = h.get("Result", "*")

                    self.players.add(white)
                    self.players.add(black)

                    self.add_player(white)
                    self.add_player(black)

                    # Points follow player names,
                    # not board colors.

                    if result == "1-0":

                        self.standings[white]["points"] += 1
                        self.standings[white]["wins"] += 1

                        self.standings[black]["losses"] += 1

                    elif result == "0-1":

                        self.standings[black]["points"] += 1
                        self.standings[black]["wins"] += 1

                        self.standings[white]["losses"] += 1

                    elif result == "1/2-1/2":

                        self.standings[white]["points"] += 0.5
                        self.standings[black]["points"] += 0.5

                        self.standings[white]["draws"] += 1
                        self.standings[black]["draws"] += 1

        except Exception as e:

            messagebox.showerror(
                "PGN Error", str(e)
            )
            return

        if not self.offsets:

            messagebox.showwarning(
                "Empty PGN",
                "No games found."
            )
            return

        net_scores = " | ".join(
            f"{name}: {data['points']:g}"
            for name, data in sorted(
                self.standings.items(),
                key=lambda item: (-item[1]["points"], item[0].lower())
            )
        )
        self.file_label.config(
            text=f"{os.path.basename(path)} | {len(self.offsets)} games\n"
                 f"Net score: {net_scores}"
        )

        self.eval_cache.clear()
        self.eval_history.clear()

        self.update_standings()
        self.load_game(0)

    # ==================================
    # GLOBAL TOURNAMENT STANDINGS
    # ==================================

    def update_standings(self):

        for item in self.standings_tree.get_children():
            self.standings_tree.delete(item)

        sorted_players = sorted(
            self.standings.items(),
            key=lambda x: (
                -x[1]["points"],
                x[0].lower()
            )
        )

        for rank, (name, data) in enumerate(
            sorted_players, 1
        ):

            played = (
                data["wins"] +
                data["draws"] +
                data["losses"]
            )

            self.standings_tree.insert(
                "",
                "end",
                values=(
                    rank,
                    name,
                    played,
                    data["wins"],
                    data["draws"],
                    data["losses"],
                    f'{data["points"]:.1f}'
                )
            )

        self.total_label.config(
            text=f"Total games: {len(self.offsets)}"
        )

    # ==================================
    # LOAD A GAME
    # ==================================

    def load_game(self, number):

        if not 0 <= number < len(self.offsets):
            messagebox.showwarning(
                "Invalid game",
                "Game number is outside the available range."
            )
            return

        try:

            with open(
                self.file_path,
                "r",
                encoding="utf-8-sig",
                errors="replace"
            ) as f:

                f.seek(self.offsets[number])
                game = chess.pgn.read_game(f)

            if game is None:
                raise ValueError("Unable to read game.")

            self.game = game
            self.board = game.board()

            self.moves = list(game.mainline_moves())
            self.san_moves = []

            temp = self.board.copy()

            for move in self.moves:

                self.san_moves.append(
                    temp.san(move)
                )

                temp.push(move)

            self.ply = 0
            self.game_number = number

            self.selected = None
            self.last_move = None

            self.eval_history = {}

            self.game_var.set(str(number + 1))

            self.update_game_info()
            self.update_move_list()
            self.update_eval_table()
            self.update_position()

        except Exception as e:

            messagebox.showerror(
                "Game Error", str(e)
            )

    def go_game(self, event=None):

        try:

            number = int(self.game_var.get()) - 1

            self.load_game(number)

        except ValueError:

            messagebox.showwarning(
                "Invalid game",
                "Enter a valid game number."
            )

    def previous_game(self):

        if self.game_number > 0:
            self.load_game(self.game_number - 1)

    def next_game(self):

        if self.game_number < len(self.offsets) - 1:
            self.load_game(self.game_number + 1)

    # ==================================
    # GAME INFORMATION
    # ==================================

    def update_game_info(self):

        h = self.game.headers

        text = (
            f"Game {self.game_number + 1} / {len(self.offsets)}\n"
            f"White: {h.get('White', '?')}\n"
            f"Black: {h.get('Black', '?')}\n"
            f"Event: {h.get('Event', '?')}\n"
            f"Date: {h.get('Date', '?')}\n"
            f"Result: {h.get('Result', '*')}\n"
            f"Variant: {h.get('Variant', 'Standard')}\n"
            f"Chess960: {'Yes' if self.board.chess960 else 'No'}"
        )

        self.info_label.config(text=text)

    # ==================================
    # MOVE LIST
    # ==================================

    def update_move_list(self):

        self.move_list.delete(0, tk.END)

        for i, san in enumerate(self.san_moves):

            number = i // 2 + 1

            if i % 2 == 0:
                label = f"{number}. {san}"
            else:
                label = f"{number}... {san}"

            self.move_list.insert(
                tk.END, label
            )

    def select_move(self, event=None):

        selection = self.move_list.curselection()

        if selection:
            self.goto_ply(selection[0] + 1)

    # ==================================
    # MOVE NAVIGATION
    # ==================================

    def goto_ply(self, ply):

        if self.game is None:
            return

        self.ply = max(
            0,
            min(ply, len(self.moves))
        )

        self.board = self.game.board()

        for move in self.moves[:self.ply]:
            self.board.push(move)

        self.last_move = (
            self.moves[self.ply - 1]
            if self.ply > 0 else None
        )

        self.selected = None

        self.update_position()

    def first_move(self):

        if self.game:
            self.goto_ply(0)

    def previous_move(self):

        if self.game and self.ply > 0:
            self.goto_ply(self.ply - 1)

    def next_move(self):

        if self.game and self.ply < len(self.moves):
            self.goto_ply(self.ply + 1)

    def last_move_position(self):

        if self.game:
            self.goto_ply(len(self.moves))

    # ==================================
    # EVALUATION TABLE
    # ==================================

    def update_eval_table(self):

        for item in self.eval_tree.get_children():
            self.eval_tree.delete(item)

        if self.game is None:
            return

        for ply, result in sorted(self.eval_history.items()):

            if ply == 0:

                move_label = "Start"
                player = "-"

            else:

                number = (ply + 1) // 2

                if ply % 2 == 1:

                    player = self.game.headers.get(
                        "White", "White"
                    )

                    move_label = f"{number}. White"

                else:

                    player = self.game.headers.get(
                        "Black", "Black"
                    )

                    move_label = f"{number}. Black"

            display, cp = result

            self.eval_tree.insert(
                "",
                "end",
                iid=str(ply),
                values=(
                    move_label,
                    player,
                    display
                )
            )

        if str(self.ply) in self.eval_tree.get_children():

            self.eval_tree.selection_set(
                str(self.ply)
            )

            self.eval_tree.see(
                str(self.ply)
            )

    def select_eval_row(self, event=None):

        selection = self.eval_tree.selection()

        if selection:

            try:
                self.goto_ply(int(selection[0]))
            except ValueError:
                pass

    # ==================================
    # STOCKFISH EVALUATION
    # ==================================

    def evaluate_position(self, board):

        if self.engine is None:
            return None

        # Include variant and full position state in cache key.
        key = (
            board.chess960,
            board.fen(shredder=board.chess960)
        )

        if key in self.eval_cache:
            return self.eval_cache[key]

        try:

            info = self.engine.analyse(
                board,
                chess.engine.Limit(
                    depth=self.engine_depth
                )
            )

            score = info["score"].white()

            if score.is_mate():

                mate = score.mate()
                result = ("M" + str(mate), None)

            else:

                cp = score.score()
                result = (f"{cp / 100:+.2f}", cp)

            self.eval_cache[key] = result

            return result

        except Exception as e:

            self.status_label.config(
                text=f"Engine error: {e}"
            )

            return None

    def update_evaluation(self):

        if self.engine is None:

            self.eval_label.config(
                text="Stockfish not connected"
            )

            return

        if self.ply in self.eval_history:
            result = self.eval_history[self.ply]
        else:
            self.eval_label.config(
                text="Evaluating..."
            )

            self.root.update_idletasks()

            result = self.evaluate_position(
                self.board
            )

            if result is not None:
                self.eval_history[self.ply] = result

        if result is None:
            self.eval_label.config(
                text="Evaluation unavailable"
            )
            return

        display, cp = result

        if cp is None:

            self.eval_label.config(
                text=f"White evaluation: {display}"
            )

            self.eval_bar["value"] = 50

        else:

            self.eval_label.config(
                text=f"White: {display} pawns"
            )

            probability = 100 / (
                1 + math.exp(
                    -max(-10000, min(10000, cp)) / 400
                )
            )

            self.eval_bar["value"] = probability

        self.update_eval_table()

    # ==================================
    # ANALYZE ENTIRE GAME
    # ==================================

    def analyze_game(self):

        if self.game is None:
            return

        if self.engine is None:

            messagebox.showwarning(
                "Stockfish missing",
                "Select the Stockfish executable first."
            )

            return

        if not messagebox.askyesno(
            "Analyze game",
            "Analyze every position in this game?\n\n"
            "This may take some time."
        ):
            return

        saved_ply = self.ply

        board = self.game.board()

        result = self.evaluate_position(board)

        if result is not None:
            self.eval_history[0] = result

        total = len(self.moves)

        self.analyze_button.config(state="disabled")

        try:

            for i, move in enumerate(self.moves, 1):

                board.push(move)

                result = self.evaluate_position(board)

                if result is not None:
                    self.eval_history[i] = result

                self.status_label.config(
                    text=f"Analyzing position {i} / {total}..."
                )

                if i % 5 == 0 or i == total:
                    self.update_eval_table()
                    self.root.update_idletasks()

            self.goto_ply(saved_ply)

            self.status_label.config(
                text="Full game analysis completed."
            )

        finally:

            self.analyze_button.config(
                state="normal"
            )

    # ==================================
    # CHESSBOARD
    # ==================================

    def draw_board(self):

        self.canvas.delete("all")

        if self.board is None:
            self.canvas.create_text(
                self.board_size / 2,
                self.board_size / 2 - 18,
                text="Open a PGN to begin",
                font=("DejaVu Sans", 17, "bold"),
                fill="#426451"
            )
            self.canvas.create_text(
                self.board_size / 2,
                self.board_size / 2 + 16,
                text="Chess960 games will appear here",
                font=("DejaVu Sans", 10),
                fill="#718077"
            )
            return

        size = self.square_size

        light = "#EEEED2"
        dark = "#769656"

        targets = []

        if self.selected is not None:

            targets = [
                m.to_square
                for m in self.board.legal_moves
                if m.from_square == self.selected
            ]

        for row in range(8):

            for col in range(8):

                square = chess.square(
                    col, 7 - row
                )

                x1 = col * size
                y1 = row * size
                x2 = x1 + size
                y2 = y1 + size

                color = (
                    light if (row + col) % 2 == 0
                    else dark
                )

                self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=color,
                    outline=color
                )

                # Last move highlight

                if self.last_move and square in (
                    self.last_move.from_square,
                    self.last_move.to_square
                ):

                    self.canvas.create_rectangle(
                        x1, y1, x2, y2,
                        fill="#F6F669",
                        stipple="gray50",
                        outline=""
                    )

                # Selected square

                if square == self.selected:

                    self.canvas.create_rectangle(
                        x1, y1, x2, y2,
                        fill="#F6F669",
                        stipple="gray50",
                        outline=""
                    )

                # Legal destinations

                if square in targets:

                    if self.board.piece_at(square):

                        self.canvas.create_oval(
                            x1 + 5, y1 + 5,
                            x2 - 5, y2 - 5,
                            outline="#176B37",
                            width=4
                        )

                    else:

                        self.canvas.create_oval(
                            x1 + 25, y1 + 25,
                            x1 + 43, y1 + 43,
                            fill="#176B37",
                            outline=""
                        )

                piece = self.board.piece_at(square)

                if piece:
                    center_x = x1 + size / 2
                    center_y = y1 + size / 2
                    symbol = piece.unicode_symbol()
                    piece_font = ("DejaVu Sans", 41, "bold")
                    fill = "#FFF9E8" if piece.color else "#17231D"
                    edge = "#20372D" if piece.color else "#F4E8C9"

                    for offset_x, offset_y in (
                        (-1, 0), (1, 0), (0, -1), (0, 1),
                        (-1, -1), (1, -1), (-1, 1), (1, 1)
                    ):
                        self.canvas.create_text(
                            center_x + offset_x,
                            center_y + offset_y,
                            text=symbol,
                            font=piece_font,
                            fill=edge
                        )

                    self.canvas.create_text(
                        center_x,
                        center_y,
                        text=symbol,
                        font=piece_font,
                        fill=fill
                    )

                # Coordinates

                if col == 0:

                    self.canvas.create_text(
                        x1 + 5, y1 + 5,
                        text=str(8 - row),
                        anchor="nw",
                        font=("Arial", 9, "bold"),
                        fill="#444444"
                    )

                if row == 7:

                    self.canvas.create_text(
                        x2 - 5, y2 - 5,
                        text=chess.FILE_NAMES[col],
                        anchor="se",
                        font=("Arial", 9, "bold"),
                        fill="#444444"
                    )

    # ==================================
    # PLAY MOVES ON BOARD
    # ==================================

    def board_click(self, event):

        if self.board is None:
            return

        col = event.x // self.square_size
        row = event.y // self.square_size

        if not (0 <= col < 8 and 0 <= row < 8):
            return

        square = chess.square(
            col, 7 - row
        )

        piece = self.board.piece_at(square)

        if self.selected is None:

            if piece and piece.color == self.board.turn:

                self.selected = square
                self.draw_board()

            return

        if square == self.selected:

            self.selected = None
            self.draw_board()
            return

        candidates = [
            m for m in self.board.legal_moves
            if m.from_square == self.selected
            and m.to_square == square
        ]

        if not candidates and piece and piece.color == self.board.turn:

            self.selected = square
            self.draw_board()
            return

        if not candidates:

            self.selected = None
            self.draw_board()
            return

        move = candidates[0]

        # Promotion

        if len(candidates) > 1:

            choice = simpledialog.askstring(
                "Promotion",
                "Choose q, r, b or n:",
                initialvalue="q",
                parent=self.root
            )

            if not choice:

                self.selected = None
                self.draw_board()
                return

            choice = choice.strip().lower()

            if choice not in ("q", "r", "b", "n"):

                messagebox.showwarning(
                    "Invalid choice",
                    "Choose q, r, b or n."
                )

                return

            piece_type = chess.Piece.from_symbol(
                choice
            ).piece_type

            move = next(
                (
                    m for m in candidates
                    if m.promotion == piece_type
                ),
                None
            )

            if move is None:
                return

        # Create a new continuation.

        self.moves = self.moves[:self.ply]
        self.san_moves = self.san_moves[:self.ply]

        self.eval_history = {
            p: value
            for p, value in self.eval_history.items()
            if p <= self.ply
        }

        san = self.board.san(move)

        self.board.push(move)

        self.moves.append(move)
        self.san_moves.append(san)

        self.ply += 1

        self.last_move = move
        self.selected = None

        self.update_move_list()
        self.update_position()

    # ==================================
    # REFRESH DISPLAY
    # ==================================

    def update_position(self):

        if self.board is None:
            return

        self.draw_board()

        move_number = (self.ply + 1) // 2

        turn = (
            "White" if self.board.turn
            else "Black"
        )

        if self.board.is_checkmate():

            status = "CHECKMATE"

        elif self.board.is_stalemate():

            status = "STALEMATE"

        elif self.board.is_check():

            status = f"{turn} to move — CHECK"

        else:

            status = f"{turn} to move"

        self.position_label.config(
            text=f"Move {move_number} | "
                 f"Position {self.ply} / {len(self.moves)}"
        )

        self.status_label.config(
            text=status
        )

        if self.ply > 0:

            self.move_list.selection_clear(
                0, tk.END
            )

            self.move_list.selection_set(
                self.ply - 1
            )

            self.move_list.see(
                self.ply - 1
            )

        else:

            self.move_list.selection_clear(
                0, tk.END
            )

        self.update_evaluation()

    # ==================================
    # CLOSE APPLICATION
    # ==================================

    def close_app(self):

        try:

            if self.engine:
                self.engine.quit()

        except Exception:
            pass

        self.root.destroy()


# ======================================
# START APPLICATION
# ======================================

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Browse Chess960 PGN games."
    )
    parser.add_argument(
        "pgn", nargs="?",
        help="open a PGN directly, e.g. test/v1.sf2100.pgn"
    )
    args = parser.parse_args(argv)

    root = tk.Tk()
    app = Chess960Viewer(root)

    if args.pgn:
        pgn_path = Path(args.pgn).expanduser().resolve()
        root.after(200, lambda: app.index_file(str(pgn_path)))

    root.mainloop()


if __name__ == "__main__":
    main()
