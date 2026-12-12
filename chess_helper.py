"""Watches a chess board on your screen and prints Stockfish's best move.

For games against bots, practice and analysis. Using it in live games against
people breaks the rules of every major chess site.

    python chess_helper.py                 start (finds the board you set last time)
    python chess_helper.py --setup         point out the board again
    python chess_helper.py --time 3        let the engine think 3 seconds per move
    python chess_helper.py --fen "..."     start from a position other than move 1
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import chess
import chess.engine
import mss
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "board.json"
PATCH = 24          # every square is shrunk to PATCH x PATCH pixels
POLL = 0.15         # seconds between screenshots
STILL = 1.5         # frames closer than this count as "nothing is moving"
MAX_PLIES = 3       # most moves that can be missed between two readings


# ---------------------------------------------------------------- vision

def shrink(img, size):
    """Resize an image to size x size by averaging blocks of pixels."""
    ys = np.linspace(0, img.shape[0], size + 1).astype(int)[:-1]
    xs = np.linspace(0, img.shape[1], size + 1).astype(int)[:-1]
    total = np.add.reduceat(np.add.reduceat(img, ys, axis=0), xs, axis=1)
    h = np.diff(np.append(ys, img.shape[0]))[:, None, None]
    w = np.diff(np.append(xs, img.shape[1]))[None, :, None]
    return total / (h * w)


def cut_squares(img):
    """Board image -> (patches, backgrounds), one per square, top-left first."""
    img = img.astype(np.float32)
    h, w = img.shape[0] / 8, img.shape[1] / 8
    patches, backs = [], []
    for row in range(8):
        for col in range(8):
            sq = img[round(row * h):round((row + 1) * h),
                     round(col * w):round((col + 1) * w)]
            a, b = sq.shape[0], sq.shape[1]
            # The rim of a square shows its own colour, even when highlighted.
            lo_y, hi_y = round(a * .04), round(a * .09) + 1
            lo_x, hi_x = round(b * .04), round(b * .09) + 1
            rim = np.concatenate([
                sq[lo_y:hi_y].reshape(-1, 3), sq[-hi_y:-lo_y or None].reshape(-1, 3),
                sq[:, lo_x:hi_x].reshape(-1, 3), sq[:, -hi_x:-lo_x or None].reshape(-1, 3)])
            backs.append(np.median(rim, axis=0))
            m_y, m_x = round(a * .12), round(b * .12)
            patches.append(shrink(sq[m_y:a - m_y, m_x:b - m_x], PATCH))
    return np.array(patches), np.array(backs)


def square_at(index, white_bottom):
    """Screen position (0 = top-left) -> chess square."""
    row, col = divmod(index, 8)
    return chess.square(col, 7 - row) if white_bottom else chess.square(7 - col, row)


class Reader:
    """Recognises pieces using what they look like in one known position."""

    def __init__(self, patches, backs, board, white_bottom):
        self.symbols, masks, colours = [], [], []
        for i in range(64):
            piece = board.piece_at(square_at(i, white_bottom))
            if piece:
                self.symbols.append(piece.symbol())
                masks.append(np.abs(patches[i] - backs[i]).max(axis=-1) > 12)
                colours.append(patches[i])
        self.masks = np.array(masks)[..., None]
        self.colours = np.array(colours)

    def errors(self, patches, backs):
        """Per screen square: how badly each piece (or nothing) explains it."""
        bg = backs[:, None, None, :]
        out = {".": np.abs(patches - bg).mean(axis=(1, 2, 3))}
        for k, symbol in enumerate(self.symbols):
            guess = np.where(self.masks[k], self.colours[k], bg)
            err = np.abs(patches - guess).mean(axis=(1, 2, 3))
            out[symbol] = np.minimum(out[symbol], err) if symbol in out else err
        return out


def occupancy(errors, white_bottom):
    """Errors -> (white bitboard, black bitboard)."""
    def best(symbols):
        return np.min([errors[s] for s in symbols], axis=0)
    white = best([s for s in errors if s.isupper()])
    black = best([s for s in errors if s.islower()])
    w = b = 0
    for i in range(64):
        low = min(errors["."][i], white[i], black[i])
        if low == errors["."][i]:
            continue
        bit = chess.BB_SQUARES[square_at(i, white_bottom)]
        if low == white[i]:
            w |= bit
        else:
            b |= bit
    return w, b


def identify(patches, backs, boards):
    """Find which known position is on screen, and which side is at the bottom.

    Returns (board, white_bottom), or None if the picture fits none of them.
    """
    detail = np.abs(patches - backs[:, None, None, :]).max(axis=-1)
    busy = detail.mean(axis=(1, 2))
    grey = patches.mean(axis=-1)
    masks = detail > 12
    tone = np.array([grey[i][masks[i]].mean() if masks[i].any() else 0 for i in range(64)])
    best, best_gap = None, 1.4      # pieces must stand out clearly from empty squares
    for board in boards:
        for white_bottom in (True, False):
            pieces = [board.piece_at(square_at(i, white_bottom)) for i in range(64)]
            white = np.array([p is not None and p.color for p in pieces])
            black = np.array([p is not None and not p.color for p in pieces])
            full = white | black
            if tone[white].mean() <= tone[black].mean() + 15:
                continue
            gap = busy[full].min() / (busy[~full].max() + 1)
            if gap > best_gap:
                best, best_gap = (board, white_bottom), gap
    return best


# ---------------------------------------------------------------- game logic

def same(board, seen):
    return (board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]) == seen


def fit(board, errors, white_bottom):
    """Total error if the screen showed exactly this position."""
    total = 0.0
    for i in range(64):
        piece = board.piece_at(square_at(i, white_bottom))
        symbol = piece.symbol() if piece else "."
        if symbol in errors:
            total += errors[symbol][i]
        else:   # a piece type we have never seen; compare by colour only
            total += min(e[i] for s, e in errors.items()
                         if s != "." and s.isupper() == symbol.isupper()) + 1
    return total


def find_moves(board, seen, errors, white_bottom, depths):
    """Shortest list of legal moves leading to what is on screen, or None."""
    for depth in depths:
        found, work = [], board.copy(stack=False)

        def search(left, path):
            for move in list(work.legal_moves):
                work.push(move)
                if left == 1:
                    if same(work, seen):
                        found.append((fit(work, errors, white_bottom), path + [move]))
                else:
                    search(left - 1, path + [move])
                work.pop()

        search(depth, [])
        if found:
            return min(found, key=lambda f: f[0])[1]
    return None


def openings(start):
    """The start position, plus every position one move later."""
    boards = [start.copy()]
    for move in start.legal_moves:
        nxt = start.copy()
        nxt.push(move)
        boards.append(nxt)
    return boards


class Game:
    """Follows one game from a stream of board pictures."""

    def __init__(self, board, white_bottom, reader):
        self.board, self.white_bottom, self.reader = board, white_bottom, reader
        self.last_seen = None

    @property
    def my_turn(self):
        return self.board.turn == self.white_bottom     # you sit at the bottom

    def follow(self, seen, errors, depths):
        """Play the moves that explain the screen. Returns [(colour, san)]."""
        names = []
        for move in find_moves(self.board, seen, errors, self.white_bottom, depths) or []:
            names.append((self.board.turn, self.board.san(move)))
            self.board.push(move)
        return names

    def update(self, patches, backs):
        """Returns (event, data). event: None, moves, undo, new, lost."""
        errors = self.reader.errors(patches, backs)
        seen = occupancy(errors, self.white_bottom)
        if seen == self.last_seen:
            return None, None
        self.last_seen = seen
        if same(self.board, seen):
            return None, None

        # One new move is the usual case. Check for a takeback before assuming
        # several moves were missed, since moving back and forth looks the same.
        moves = self.follow(seen, errors, [1])
        if moves:
            return "moves", moves

        back = self.board.copy()
        for count in range(1, min(4, len(back.move_stack)) + 1):
            back.pop()
            if same(back, seen):
                self.board = back
                return "undo", count

        moves = self.follow(seen, errors, range(2, MAX_PLIES + 1))
        if moves:
            return "moves", moves

        for white_bottom in (self.white_bottom, not self.white_bottom):
            view = occupancy(errors, white_bottom)
            for board in openings(chess.Board()):
                if same(board, view):
                    self.board, self.white_bottom = board, white_bottom
                    self.last_seen = view
                    return "new", None
        return "lost", None


# ---------------------------------------------------------------- screen

def cursor():
    point = (ctypes.c_long * 2)()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
    return point[0], point[1]


def setup_region():
    print("\nShow the tool where the board is. Keep this window in front, beside the board.")
    input("  1. Hover the mouse over the MIDDLE of the TOP-LEFT square, then press Enter ")
    x1, y1 = cursor()
    input("  2. Hover the mouse over the MIDDLE of the BOTTOM-RIGHT square, then press Enter ")
    x2, y2 = cursor()
    w, h = (x2 - x1) / 7, (y2 - y1) / 7
    if w < 20 or h < 20 or abs(w - h) > 0.1 * max(w, h):
        print("  Those two points don't make a square board. Let's try again.")
        return setup_region()
    side = (w + h) / 2
    return {"left": round(x1 - side / 2), "top": round(y1 - side / 2),
            "width": round(side * 8), "height": round(side * 8)}


def grab(screen, region):
    return np.array(screen.grab(region))[:, :, :3]


def grab_still(screen, region):
    """Wait until nothing on the board is moving, then return the squares."""
    previous = None
    while True:
        patches, backs = cut_squares(grab(screen, region))
        if previous is not None and np.abs(patches - previous).mean(axis=(1, 2, 3)).max() < STILL:
            return patches, backs
        previous = patches
        time.sleep(POLL)


def connect(screen, start, force_setup):
    """Locate the board and work out the position. Returns a Game."""
    region = None
    if CONFIG.exists() and not force_setup:
        region = json.loads(CONFIG.read_text())
    while True:
        if region is None:
            region = setup_region()
        patches, backs = grab_still(screen, region)
        found = identify(patches, backs, openings(start))
        if found:
            CONFIG.write_text(json.dumps(region))
            board, white_bottom = found
            return Game(board, white_bottom, Reader(patches, backs, board, white_bottom)), region
        print("\nI can't see the expected position there. Check that the board is fully")
        print("visible and the game is at its start (or use --fen for a later position).")
        region = None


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


def announce(game):
    print(f"\nBoard found. You are {'White' if game.white_bottom else 'Black'} (bottom side).")
    if game.board.move_stack:
        before = game.board.copy()
        move = before.pop()
        print(f"  First move already played: {before.san(move)}")


def find_engine():
    engines = sorted((HERE / "engine").rglob("stockfish*.exe"))
    if not engines:
        sys.exit("Stockfish not found. Put its .exe inside the 'engine' folder.")
    return str(engines[0])


def main():
    parser = argparse.ArgumentParser(description="Prints the best chess move for the board on screen.")
    parser.add_argument("--setup", action="store_true", help="point out the board again")
    parser.add_argument("--time", type=float, default=1.0, help="engine seconds per move (default 1)")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="position to start from")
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
        game, region = connect(screen, start, args.setup)
        announce(game)
        advise(engine, game, args.time)
        lost_since, warned = None, False
        while True:
            event, data = game.update(*grab_still(screen, region))
            if event == "lost":
                lost_since = lost_since or time.time()
            elif event or same(game.board, game.last_seen):
                lost_since, warned = None, False
            if event == "moves":
                for colour, san in data:
                    who = "You" if colour == game.white_bottom else "Opponent"
                    print(f"  {who} played {san}")
                advise(engine, game, args.time)
            elif event == "undo":
                print(f"  {data} move(s) taken back")
                advise(engine, game, args.time)
            elif event == "new":
                print("\n--- New game ---")
                announce(game)
                advise(engine, game, args.time)
            if lost_since and not warned and time.time() - lost_since > 4:
                print("  I can't follow the board. Is something covering it, or did it move?")
                print("  I'll carry on once it's back. If it moved, restart with --setup.")
                warned = True
            time.sleep(POLL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
