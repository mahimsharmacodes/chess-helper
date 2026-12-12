"""Follows a chess game from a stream of board pictures."""
import chess
import numpy as np

from vision import Reader, checker_score, identify, last_mover, occupancy, square_at

MAX_PLIES = 3       # most moves that can be missed between two readings
MIN_CHECKER = 57    # squares that must fit the light/dark pattern to trust a reading
MAX_ERROR = 28      # a square explained worse than this was not recognised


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


def next_positions(start):
    """A position, plus every position one move later."""
    boards = [start.copy()]
    for move in start.legal_moves:
        nxt = start.copy()
        nxt.push(move)
        boards.append(nxt)
    return boards


def other_turn(board):
    """The same position with the other side to move, or None if impossible."""
    flipped = board.copy()
    flipped.turn = not flipped.turn
    flipped.ep_square = None
    return flipped if flipped.is_valid() else None


def read_position(reader, patches, backs, my_colour=None):
    """Read a position straight from the picture, with no game history.

    Returns (board, white_bottom, sure_of_turn) or None.
    """
    if not reader.complete or checker_score(backs) < MIN_CHECKER:
        return None
    errors = reader.errors(patches, backs)
    symbols = list(errors)
    table = np.array([errors[s] for s in symbols])
    if table.min(axis=0).max() > MAX_ERROR:
        return None
    names = [symbols[k] for k in table.argmin(axis=0)]
    if names.count("K") != 1 or names.count("k") != 1:
        return None

    # White's pieces and pawns normally sit nearer White's side.
    rows = {True: [], False: []}
    for i, name in enumerate(names):
        if name != ".":
            rows[name.isupper()].append(i // 8)
    white_bottom = bool(np.mean(rows[True]) >= np.mean(rows[False]))
    if my_colour is not None:
        white_bottom = my_colour

    board = chess.Board(None)
    for i, name in enumerate(names):
        if name != ".":
            board.set_piece_at(square_at(i, white_bottom), chess.Piece.from_symbol(name))
    for colour, rank in ((chess.WHITE, 0), (chess.BLACK, 7)):
        if board.king(colour) == chess.square(4, rank):
            board.castling_rights |= (board.pieces_mask(chess.ROOK, colour)
                                      & (chess.BB_CORNERS & chess.BB_RANKS[rank]))
    mover = last_mover(backs, board, white_bottom)
    board.turn = white_bottom if mover is None else not mover
    if not board.is_valid():
        flipped = other_turn(board)
        if flipped is None:
            return None
        return flipped, white_bottom, True      # only one side can be to move
    return board, white_bottom, mover is not None


class Game:
    def __init__(self, board, white_bottom, reader):
        self.board, self.white_bottom, self.reader = board, white_bottom, reader
        self.my_colour = white_bottom       # you sit at the bottom
        self.last_seen = None
        self.lost = False

    @property
    def my_turn(self):
        return self.board.turn == self.my_colour

    def follow(self, seen, errors, depths):
        """Play the moves that explain the screen. Returns [(colour, san)]."""
        names = []
        for move in find_moves(self.board, seen, errors, self.white_bottom, depths) or []:
            names.append((self.board.turn, self.board.san(move)))
            self.board.push(move)
        return names

    def update(self, patches, backs):
        """Returns (event, data). event: None, moves, undo, flipped, new, lost."""
        errors = self.reader.errors(patches, backs)
        seen = occupancy(errors, self.white_bottom)
        if seen == self.last_seen:
            return None, None
        self.last_seen = seen
        event = self._explain(seen, errors, patches, backs)
        self.lost = event[0] == "lost"
        return event

    def _explain(self, seen, errors, patches, backs):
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

        # If we had the turn wrong, one move by the other side explains it.
        flipped = other_turn(self.board)
        if flipped:
            original, self.board = self.board, flipped
            moves = self.follow(seen, errors, [1])
            if moves:
                return "moves", moves
            self.board = original

        moves = self.follow(seen, errors, range(2, MAX_PLIES + 1))
        if moves:
            self._trust_highlight(backs)
            return "moves", moves

        # The board was turned around: same game, seen from the other side.
        if same(self.board, occupancy(errors, not self.white_bottom)):
            self.white_bottom = not self.white_bottom
            self.last_seen = occupancy(errors, self.white_bottom)
            return "flipped", None

        for white_bottom in (self.white_bottom, not self.white_bottom):
            view = occupancy(errors, white_bottom)
            for board in next_positions(chess.Board()):
                if same(board, view):
                    self._restart(board, white_bottom, view)
                    return "new", None

        return self._relearn(patches, backs)

    def _restart(self, board, white_bottom, seen):
        self.board, self.white_bottom, self.last_seen = board, white_bottom, seen
        self.my_colour = white_bottom

    def _trust_highlight(self, backs):
        """After missed moves, let the highlighted move settle whose turn it is."""
        if last_mover(backs, self.board, self.white_bottom) == self.board.turn:
            self.board = other_turn(self.board) or self.board

    def _relearn(self, patches, backs):
        """The piece or board style may have changed while the game went on."""
        current = next_positions(self.board)
        found = identify(patches, backs, current + next_positions(chess.Board()))
        if not found:
            return "lost", None
        board, white_bottom = found
        self.reader = Reader.learn(patches, backs, board, white_bottom)
        seen = occupancy(self.reader.errors(patches, backs), white_bottom)
        if not any(board is b for b in current):
            self._restart(board, white_bottom, seen)
            return "new", None
        moved = board is not current[0]
        before, self.board = self.board, board
        self.white_bottom, self.last_seen = white_bottom, seen
        if moved:
            return "moves", [(before.turn, before.san(board.peek()))]
        return None, None

    def resync(self, patches, backs):
        """Give up on the history and read the position as it stands."""
        for side in (self.white_bottom, not self.white_bottom):
            result = read_position(self.reader, patches, backs, side)
            if result:
                self.board, self.white_bottom, sure = result
                self.last_seen = occupancy(self.reader.errors(patches, backs), side)
                if not sure and not self.my_turn:
                    self.board = other_turn(self.board) or self.board
                self.lost = False
                return True
        return False
