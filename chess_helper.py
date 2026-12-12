"""Watches a chess board on your screen and prints Stockfish's best move.

For games against bots, practice and analysis. Using it in live games against
people breaks the rules of every major chess site.

    python chess_helper.py                 start (finds the board by itself)
    python chess_helper.py --time 3        let the engine think 3 seconds per move
    python chess_helper.py --fen "..."     start from a position other than move 1
    python chess_helper.py --setup         point out the board yourself
"""
import argparse
import ctypes
import sys
import time
from pathlib import Path

import chess
import chess.engine
import mss
import numpy as np

from game import Game, next_positions, read_position
from vision import Reader, cut_squares, find_board, identify, is_aligned

HERE = Path(__file__).resolve().parent
PIECE_FILE = HERE / "pieces.npz"    # what your pieces looked like last time
POLL = 0.15             # seconds between screenshots
SEARCH_PAUSE = 0.5      # seconds between full-screen searches
STILL = 1.5             # frames closer than this count as "nothing is moving"
RESYNC_AFTER = 2.5      # seconds without understanding before starting afresh
WARN_AFTER = 5          # seconds without a board before saying so


# ---------------------------------------------------------------- screen

class Watcher:
    """Keeps track of where the board is and takes steady pictures of it."""

    def __init__(self, screen, region=None):
        self.screen = screen
        self.region = region            # left, top, width, height
        self.fixed = region is not None # pointed out by hand, so never search
        self.previous = None
        self.relocated = False          # board found somewhere new since last asked

    def grab(self, region):
        left, top, width, height = region
        shot = self.screen.grab({"left": left, "top": top, "width": width, "height": height})
        return np.array(shot)[:, :, :3]

    def search(self):
        """Look for the biggest board on every monitor."""
        best = None
        for monitor in self.screen.monitors[1:]:
            area = (monitor["left"], monitor["top"], monitor["width"], monitor["height"])
            found = find_board(self.grab(area))
            if found and (best is None or found[2] > best[2]):
                best = (found[0] + area[0], found[1] + area[1], found[2], found[3])
        return best

    def look(self):
        """Returns (state, squares). state: "ready", "moving" or "missing"."""
        if self.region is None:
            self.previous = None
            self.region = self.search()
            if self.region is None:
                return "missing", None
            self.relocated = True
        image = self.grab(self.region)
        patches, backs = cut_squares(image)
        if not self.fixed and not is_aligned(image, backs):
            self.region = None      # moved, resized or covered: search next time
            return "moving", None
        previous, self.previous = self.previous, patches
        if previous is None or np.abs(patches - previous).mean(axis=(1, 2, 3)).max() > STILL:
            return "moving", None
        return "ready", (patches, backs)


def cursor():
    point = (ctypes.c_long * 2)()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
    return point[0], point[1]


def point_out_board():
    print("\nKeep this window beside the board. Don't click the board, just hover.")
    while True:
        input("  1. Hover over the MIDDLE of the TOP-LEFT square, then press Enter ")
        x1, y1 = cursor()
        input("  2. Hover over the MIDDLE of the BOTTOM-RIGHT square, then press Enter ")
        x2, y2 = cursor()
        w, h = (x2 - x1) / 7, (y2 - y1) / 7
        if w >= 20 and h >= 20 and abs(w - h) <= 0.1 * max(w, h):
            side = (w + h) / 2
            return (round(x1 - side / 2), round(y1 - side / 2), round(side * 8), round(side * 8))
        print("  Those two points don't make a square board. Let's try again.")


# ---------------------------------------------------------------- starting up

def recognise(squares, start, saved):
    """First look at a board -> (Game, sure_of_turn), or None."""
    found = identify(*squares, next_positions(start))
    if found:
        board, white_bottom = found
        reader = Reader.learn(*squares, board, white_bottom)
        if reader.complete:
            reader.save(PIECE_FILE)
        return Game(board, white_bottom, reader), True
    if saved:
        result = read_position(saved, *squares)
        if result:
            board, white_bottom, sure = result
            return Game(board, white_bottom, saved), sure
    return None


def connect(watcher, start):
    saved = Reader.load(PIECE_FILE)
    began, told = time.time(), None
    print("\nLooking for a chess board on your screen...")
    while True:
        state, squares = watcher.look()
        if state == "ready":
            result = recognise(squares, start, saved)
            if result:
                return result
        if time.time() - began > WARN_AFTER:
            problem = "position" if state == "ready" else "board" if state == "missing" else told
            if problem != told:
                told = problem
                if problem == "position":
                    print("  I see a board but don't know these pieces yet. Start a new game once,")
                    print("  so I can learn what they look like.")
                else:
                    print("  No board yet. Make sure the whole board is visible and not covered.")
                    print("  If it is, restart with --setup to point it out yourself.")
        time.sleep(SEARCH_PAUSE if state == "missing" else POLL)


# ---------------------------------------------------------------- output

def score_text(score):
    if score.is_mate():
        n = score.mate()
        return f"mate in {n}" if n > 0 else f"getting mated in {-n}"
    return f"{score.score() / 100:+.1f}"


def advise(engine, game, seconds):
    board = game.board
    if board.is_game_over():
        print(f"\nGame over: {board.result()}. Start a new game and I'll pick it up.")
    elif game.my_turn:
        info = engine.analyse(board, chess.engine.Limit(time=seconds))
        line = info["pv"]
        move = line[0]
        squares = f"{chess.square_name(move.from_square)} -> {chess.square_name(move.to_square)}"
        print(f"\n  >>> BEST MOVE: {board.san(move)}   ({squares})"
              f"   eval for you: {score_text(info['score'].pov(board.turn))}")
        print(f"      expected: {board.variation_san(line[:5])}\n")
    else:
        print("  waiting for opponent...")


def announce(game, sure=True):
    print(f"\nBoard found. You are {'White' if game.my_colour else 'Black'}.")
    if not sure:
        print("  I can't tell whose turn it is, so I'm assuming it's yours.")
    if game.board.move_stack:
        before = game.board.copy()
        move = before.pop()
        print(f"  First move already played: {before.san(move)}")


def find_engine():
    engines = sorted((HERE / "engine").rglob("stockfish*.exe"))
    if not engines:
        sys.exit("Stockfish not found. Run setup.bat first.")
    return str(engines[0])


def watch(watcher, engine, start, seconds):
    game, sure = connect(watcher, start)
    announce(game, sure)
    advise(engine, game, seconds)
    watcher.relocated = False
    last_good, warned = time.time(), False
    while True:
        state, squares = watcher.look()
        if state == "ready":
            if watcher.relocated:
                watcher.relocated = False
                print("  (board moved or was covered; found it again)")
            event, data = game.update(*squares)
            if game.lost and time.time() - last_good > RESYNC_AFTER:
                if game.resync(*squares):
                    event = "resync"
            if event == "moves":
                for colour, san in data:
                    print(f"  {'You' if colour == game.my_colour else 'Opponent'} played {san}")
            elif event == "undo":
                print(f"  {data} move(s) taken back")
            elif event == "new":
                print("\n--- New game ---")
                announce(game)
            elif event == "resync":
                print("  I missed something, so I read the position again from the screen.")
            if event in ("moves", "undo", "new", "resync"):
                advise(engine, game, seconds)
            if not game.lost:
                last_good, warned = time.time(), False
                if event == "new" and game.reader.complete:
                    game.reader.save(PIECE_FILE)
        if not warned and time.time() - last_good > WARN_AFTER:
            print("  I can't follow the board right now. Is something covering it?")
            print("  I'll carry on as soon as I can see it.")
            warned = True
        time.sleep(SEARCH_PAUSE if state == "missing" else POLL)


def main():
    parser = argparse.ArgumentParser(description="Prints the best chess move for the board on screen.")
    parser.add_argument("--time", type=float, default=1.0, help="engine seconds per move (default 1)")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="position to start from")
    parser.add_argument("--setup", action="store_true",
                        help="point out the board yourself, if it isn't found")
    args = parser.parse_args()
    try:
        start = chess.Board(args.fen)
    except ValueError as problem:
        sys.exit(f"That FEN is not valid: {problem}")

    # Makes mouse and screenshot coordinates agree when Windows scaling is on.
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    print("Chess helper: for bots, practice and analysis, not live games against people.")
    print("Press Ctrl+C to stop.")
    with mss.MSS() as screen, chess.engine.SimpleEngine.popen_uci(find_engine()) as engine:
        region = point_out_board() if args.setup else None
        watch(Watcher(screen, region), engine, start, args.time)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
