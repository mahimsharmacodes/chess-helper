"""Finds a chess board in a screenshot and recognises the pieces on it."""
import chess
import numpy as np

PATCH = 24              # every square is shrunk to PATCH x PATCH pixels
EDGE = 16               # colour change that counts as an edge
MIN_SQUARE = 22         # smallest square size searched for, in pixels
PIECES = "PNBRQKpnbrqk"


# ---------------------------------------------------------------- finding the board

def _edges(img):
    """Where colour changes sideways and downwards, as two True/False images."""
    img = img.astype(np.int16)
    across = np.zeros(img.shape[:2], bool)
    down = np.zeros(img.shape[:2], bool)
    across[:, 1:-1] = np.abs(img[:, 2:] - img[:, :-2]).max(axis=2) > EDGE
    down[1:-1] = np.abs(img[2:] - img[:-2]).max(axis=2) > EDGE
    return across, down


def _widen(counts):
    """Forgive lines that are a pixel off."""
    padded = np.pad(counts, (2, 1))
    return np.max([padded[i:i + len(counts)] for i in range(4)], axis=0)


def _grid_lines(counts, sizes, need):
    """Find 7 evenly spaced lines, each almost as long as the board.

    Returns a list of (quality, start, square size).
    """
    wide = _widen(counts)
    found = []
    for size in sizes:
        last = len(counts) - int(np.ceil(8 * size))
        if last < 0:
            continue
        starts = np.flatnonzero(wide[round(size):round(size) + last + 1] > 8 * size * need / 2)
        if not len(starts):
            continue
        lines = np.round(starts[:, None] + size * np.arange(1, 8)).astype(int)
        quality = np.minimum(wide[lines] / (8 * size), 1)
        average = quality.mean(axis=1)
        good = (average > need) & (quality.min(axis=1) > need / 2)
        found += [(a, int(s), float(size)) for a, s in zip(average[good], starts[good])]
    return found


def _thin(candidates, limit):
    """Keep the best of each group of near-identical candidates."""
    kept, seen = [], set()
    for quality, start, size in sorted(candidates, reverse=True):
        key = (round(start / 4), round(size))
        if key not in seen:
            seen.add(key)
            kept.append((quality, start, size))
    return kept[:limit]


def _refine(counts, start, size):
    """Exact start and size near a rough guess, using all 9 board lines."""
    padded = np.pad(counts, 8)
    ds, dx = np.meshgrid(np.arange(-0.5, 0.51, 0.0625), np.arange(-3, 3.1, 0.25))
    ds, dx = ds.ravel(), dx.ravel()
    lines = np.round(start + dx[:, None] + (size + ds[:, None]) * np.arange(9)).astype(int) + 8
    lines = np.clip(lines, 1, len(padded) - 1)
    scores = (padded[lines].astype(int) + padded[lines - 1]).sum(axis=1)
    top = scores == scores.max()        # many tie, so take the middle of them
    return int(scores.max()), start + dx[top].mean(), size + ds[top].mean()


def _quick_colours(img, left, top, size):
    """Rough colour of each square from four points near its corners."""
    inset = size * np.array([0.07, 0.93])
    ys = np.clip(top + size * np.arange(8)[:, None] + inset, 0, img.shape[0] - 1).astype(int)
    xs = np.clip(left + size * np.arange(8)[:, None] + inset, 0, img.shape[1] - 1).astype(int)
    points = img[ys[:, None, :, None], xs[None, :, None, :]]        # row, col, 2, 2, colour
    return np.median(points.reshape(64, 4, 3), axis=1)


def checker_score(backs):
    """How many of the 64 square colours fit a light/dark checker pattern."""
    parity = np.add.outer(np.arange(8), np.arange(8)).ravel() % 2
    light, dark = (np.median(backs[parity == p], axis=0) for p in (0, 1))
    apart = np.abs(light - dark).max()
    if apart < EDGE:
        return 0
    own = np.where(parity[:, None] == 0, light, dark)
    return int((np.abs(backs - own).max(axis=1) < 0.35 * apart).sum())


def find_board(img):
    """Largest chess board in a screenshot: (left, top, width, height) or None."""
    height, width = img.shape[:2]
    across, down = _edges(img)
    # Running totals make it cheap to count edges inside any strip.
    down_total = np.pad(down.cumsum(axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    across_total = np.pad(across.cumsum(axis=0, dtype=np.int32), ((1, 0), (0, 0)))

    sizes = np.arange(MIN_SQUARE, min(height, width) / 8 + 0.01, 0.25)
    best, best_size, best_fit = None, 0, None
    for _, left, size in _thin(_grid_lines(across.sum(axis=0), sizes, 0.7), 150):
        right = min(width, round(left + 8 * size))
        rows = down_total[:, right] - down_total[:, left]
        near = np.arange(size - 0.5, size + 0.51, 0.125)
        for _, top, size_y in _thin(_grid_lines(rows, near, 0.7), 20):
            bottom = min(height, round(top + 8 * size_y))
            columns = across_total[bottom] - across_total[top]
            score_x, x, sx = _refine(columns, left, size)
            score_y, y, sy = _refine(rows, top, size_y)
            sx = (sx + sy) / 2
            if checker_score(_quick_colours(img, x, y, sx)) < 44:
                continue
            x, y, w = max(0, round(x)), max(0, round(y)), round(8 * sx)
            h = w
            board = img[y:y + h, x:x + w]
            if board.shape[0] < h - 2 or board.shape[1] < w - 2:
                continue
            fits = checker_score(square_colours(board))
            if fits < 52:
                continue
            # A clearly bigger board wins. Otherwise these are versions of the same
            # board, perhaps a column off, so the one that fits best wins.
            fit = (fits, score_x + score_y)
            if sx > 1.15 * best_size or (sx > best_size / 1.15 and fit > best_fit):
                best, best_size, best_fit = (x, y, board.shape[1], board.shape[0]), sx, fit
    return best


def is_aligned(board_img, backs):
    """Cheap check that a cropped image is still exactly one chess board."""
    if checker_score(backs) < 44:
        return False
    across, down = _edges(board_img)
    total = 0
    for counts in (across.mean(axis=0), down.mean(axis=1)):
        lines = np.round(len(counts) / 8 * np.arange(1, 8)).astype(int)
        total += _widen(counts)[lines].mean()
    return total / 2 > 0.65


# ---------------------------------------------------------------- reading squares

def shrink(img, size):
    """Resize an image to size x size by averaging blocks of pixels."""
    if min(img.shape[:2]) < size:       # tiny squares: enlarge first
        ys = np.arange(size * 2) * img.shape[0] // (size * 2)
        xs = np.arange(size * 2) * img.shape[1] // (size * 2)
        img = img[ys][:, xs]
    ys = np.linspace(0, img.shape[0], size + 1).astype(int)[:-1]
    xs = np.linspace(0, img.shape[1], size + 1).astype(int)[:-1]
    total = np.add.reduceat(np.add.reduceat(img, ys, axis=0), xs, axis=1)
    h = np.diff(np.append(ys, img.shape[0]))[:, None, None]
    w = np.diff(np.append(xs, img.shape[1]))[None, :, None]
    return total / (h * w)


def _squares(img):
    h, w = img.shape[0] / 8, img.shape[1] / 8
    for row in range(8):
        for col in range(8):
            yield img[round(row * h):round((row + 1) * h),
                      round(col * w):round((col + 1) * w)]


def _rim_colour(sq):
    """The rim of a square shows its own colour, even when highlighted."""
    a, b = sq.shape[:2]
    lo_y, hi_y = max(1, round(a * .04)), round(a * .09) + 1
    lo_x, hi_x = max(1, round(b * .04)), round(b * .09) + 1
    return np.median(np.concatenate([
        sq[lo_y:hi_y].reshape(-1, 3), sq[-hi_y:-lo_y].reshape(-1, 3),
        sq[:, lo_x:hi_x].reshape(-1, 3), sq[:, -hi_x:-lo_x].reshape(-1, 3)]), axis=0)


def square_colours(img):
    return np.array([_rim_colour(sq) for sq in _squares(img)], np.float32)


def cut_squares(img):
    """Board image -> (patches, background colours), top-left square first."""
    img = img.astype(np.float32)
    patches = []
    for sq in _squares(img):
        y, x = round(sq.shape[0] * .12), round(sq.shape[1] * .12)
        patches.append(shrink(sq[y:sq.shape[0] - y, x:sq.shape[1] - x], PATCH))
    return np.array(patches), square_colours(img)


def square_at(index, white_bottom):
    """Screen position (0 = top-left) -> chess square."""
    row, col = divmod(index, 8)
    return chess.square(col, 7 - row) if white_bottom else chess.square(7 - col, row)


# ---------------------------------------------------------------- recognising pieces

def _solid(mask):
    """Fill the inside of an outline, so a white piece on a light square counts."""
    outside = np.pad(~mask, 1, constant_values=True)
    reach = np.zeros_like(outside)
    reach[0] = reach[-1] = True
    reach[:, 0] = reach[:, -1] = True
    while True:
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= outside
        if (grown == reach).all():
            return ~reach[1:-1, 1:-1]
        reach = grown


def _soften(images):
    """Blur a stack of patches, so thin outlines matter less than shapes."""
    padded = np.pad(images, ((0, 0), (2, 2), (2, 2), (0, 0)), mode="edge")
    rows = sum(padded[:, i:i + PATCH] for i in range(5)) / 5
    return sum(rows[:, :, i:i + PATCH] for i in range(5)) / 5


class Reader:
    """Recognises pieces using what they look like in one known position.

    Each piece is kept as its colours and how solid it is at each pixel, so it
    can be drawn onto any square colour and compared with the screen.
    """

    def __init__(self, symbols, solid, colours):
        self.symbols, self.solid, self.colours = list(symbols), solid, colours

    @classmethod
    def learn(cls, patches, backs, board, white_bottom):
        symbols, masks, colours = [], [], []
        for i in range(64):
            piece = board.piece_at(square_at(i, white_bottom))
            if piece:
                symbols.append(piece.symbol())
                masks.append(_solid(np.abs(patches[i] - backs[i]).max(axis=-1) > 12))
                colours.append(patches[i])
        masks = np.array(masks, np.float32)[..., None]
        return cls(symbols, _soften(masks), _soften(masks * np.array(colours, np.float32)))

    @property
    def complete(self):
        return set(self.symbols) == set(PIECES)

    def save(self, path):
        np.savez_compressed(path, symbols=np.array(self.symbols),
                            solid=self.solid, colours=self.colours)

    @classmethod
    def load(cls, path):
        try:
            with np.load(path) as data:
                return cls(data["symbols"].tolist(), data["solid"], data["colours"])
        except (OSError, KeyError, ValueError):
            return None

    def errors(self, patches, backs):
        """Per screen square: how badly each piece (or nothing, '.') explains it."""
        bg = backs[:, None, None, :]
        soft = _soften(patches)
        out = {".": np.abs(soft - bg).mean(axis=(1, 2, 3))}
        for symbol, solid, colour in zip(self.symbols, self.solid, self.colours):
            err = np.abs(soft - colour - (1 - solid) * bg).mean(axis=(1, 2, 3))
            out[symbol] = np.minimum(out[symbol], err) if symbol in out else err
        return out


def occupancy(errors, white_bottom):
    """Errors -> (white bitboard, black bitboard)."""
    white = np.min([e for s, e in errors.items() if s.isupper()], axis=0)
    black = np.min([e for s, e in errors.items() if s.islower()], axis=0)
    kind = np.argmin([errors["."], white, black], axis=0)
    sides = [0, 0, 0]
    for i in range(64):
        sides[kind[i]] |= chess.BB_SQUARES[square_at(i, white_bottom)]
    return sides[1], sides[2]


def identify(patches, backs, boards):
    """Find which known position is on screen, without knowing the piece style.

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


def last_mover(backs, board, white_bottom):
    """Colour that moved last, judged from the site's move highlight, or None."""
    parity = np.add.outer(np.arange(8), np.arange(8)).ravel() % 2
    light, dark = (np.median(backs[parity == p], axis=0) for p in (0, 1))
    own = np.where(parity[:, None] == 0, light, dark)
    off = np.abs(backs - own).max(axis=1) > 0.3 * np.abs(light - dark).max()
    pieces = [board.piece_at(square_at(i, white_bottom)) for i in np.flatnonzero(off)]
    moved = [p for p in pieces if p]
    if len(moved) == 1 and len(pieces) == 2:
        return moved[0].color
    return None
