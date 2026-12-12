"""Reads simulated boards, so no screen, browser or engine is needed."""
import sys
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chess_helper import Watcher  # noqa: E402
from game import Game, next_positions, read_position  # noqa: E402
from vision import Reader, cut_squares, find_board, identify, square_at  # noqa: E402

BROWN = ((181, 217, 240), (99, 136, 181), (80, 200, 205))
GREEN = ((208, 236, 235), (82, 149, 115), (125, 245, 245))


def picture(board, white_bottom=True, size=60, style=BROWN, shade=0):
    """A plain board where each piece type is a different blocky shape."""
    light, dark, highlight = style
    img = np.zeros((8 * size, 8 * size, 3), np.uint8)
    last = board.peek() if board.move_stack else None
    unit = size / 60
    for i in range(64):
        row, col = divmod(i, 8)
        square = square_at(i, white_bottom)
        cell = img[row * size:(row + 1) * size, col * size:(col + 1) * size]
        cell[:] = light if (row + col) % 2 == 0 else dark
        if last and square in (last.from_square, last.to_square):
            cell[:] = highlight
        piece = board.piece_at(square)
        if piece:
            fill, edge = (250 - shade, 30) if piece.color else (50 + shade, 10)
            half = 8 + 2 * piece.piece_type
            top = 44 - 5 * piece.piece_type
            for grow, colour in ((2, edge), (0, fill)):
                y1, y2, x1, x2 = (round(v * unit) for v in (
                    top - grow, 50 + grow, 30 - half - grow, 30 + half + grow))
                cell[y1:y2, x1:x2] = colour
    return img


def draw(board, white_bottom=True, **look):
    return cut_squares(picture(board, white_bottom, **look))


def noise():
    return np.random.default_rng(0).integers(0, 255, (480, 480, 3)).astype(np.uint8)


def start_game(board=None):
    board = board or chess.Board()
    return Game(board.copy(), True, Reader.learn(*draw(board), board, True))


def play(*sans, fen=chess.STARTING_FEN):
    board = chess.Board(fen)
    for san in sans:
        board.push_san(san)
    return board


class FakeScreen:
    """A 1280x800 desktop with windows on it, and perhaps a chess board."""

    monitors = [None, {"left": 0, "top": 0, "width": 1280, "height": 800}]

    def __init__(self):
        self.show(None)

    def show(self, board_picture, left=0, top=0):
        self.image = np.full((800, 1280, 3), 40, np.uint8)
        self.image[90:300, 700:1200] = (200, 180, 60)
        self.image[350:700:12, 650:1250] = 220      # lines of text
        if board_picture is not None:
            h, w = board_picture.shape[:2]
            self.image[top:top + h, left:left + w] = board_picture

    def grab(self, area):
        y, x = area["top"], area["left"]
        return self.image[y:y + area["height"], x:x + area["width"]]


class FindBoard(unittest.TestCase):
    def test_any_size_and_place(self):
        for size, left, top in ((25, 900, 30), (41, 333, 207), (60, 0, 0), (97, 501, 13)):
            with self.subTest(size=size):
                screen = FakeScreen()
                screen.show(picture(play("e4"), size=size), left, top)
                self.assertEqual(find_board(screen.image), (left, top, 8 * size, 8 * size))

    def test_sizes_that_do_not_divide_by_eight(self):
        full = picture(play("d4", "e5", "dxe5"), size=80)
        for side in range(392, 409):
            with self.subTest(side=side):
                pick = np.arange(side) * 640 // side
                screen = FakeScreen()
                screen.show(full[pick][:, pick], 205, 37)
                left, top, width, height = find_board(screen.image)
                self.assertLessEqual(max(abs(left - 205), abs(top - 37)), 1)
                self.assertLessEqual(max(abs(width - side), abs(height - side)), 2)

    def test_no_board(self):
        self.assertIsNone(find_board(FakeScreen().image))
        self.assertIsNone(find_board(noise()))

    def test_biggest_board_wins(self):
        screen = FakeScreen()
        screen.show(picture(chess.Board(), size=70), 10, 20)
        screen.image[100:340, 800:1040] = picture(chess.Board(), size=30)
        self.assertEqual(find_board(screen.image), (10, 20, 560, 560))


class RecognisePosition(unittest.TestCase):
    def check(self, board, white_bottom):
        found = identify(*draw(board, white_bottom), next_positions(chess.Board()))
        self.assertIsNotNone(found)
        self.assertEqual(found[0].epd(), board.epd())
        self.assertEqual(found[1], white_bottom)

    def test_start_from_both_sides(self):
        self.check(chess.Board(), True)
        self.check(chess.Board(), False)

    def test_white_already_moved(self):
        self.check(play("e4"), False)

    def test_noise_is_not_a_position(self):
        self.assertIsNone(identify(*cut_squares(noise()), next_positions(chess.Board())))

    def test_read_middle_of_game_with_saved_pieces(self):
        reader = Reader.learn(*draw(chess.Board()), chess.Board(), True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pieces.npz"
            reader.save(path)
            reader = Reader.load(path)
        board = play(*"e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6 O-O".split())
        for white_bottom in (True, False):
            for size in (45, 60, 88):
                with self.subTest(white_bottom=white_bottom, size=size):
                    read = read_position(reader, *draw(board, white_bottom, size=size))
                    self.assertIsNotNone(read)
                    self.assertEqual(read[0].epd(), board.epd())
                    self.assertEqual(read[1], white_bottom)


class FollowGame(unittest.TestCase):
    def follow(self, sans, fen=chess.STARTING_FEN, step=1):
        game = start_game(chess.Board(fen))
        for n in range(step, len(sans) + 1, step):
            target = play(*sans[:n], fen=fen)
            event, _ = game.update(*draw(target))
            self.assertEqual(event, "moves")
            self.assertEqual(game.board.epd(), target.epd())

    def test_castling_and_captures(self):
        self.follow("e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6 O-O Bg4".split())

    def test_several_moves_between_readings(self):
        for step in (2, 3):
            with self.subTest(step=step):
                self.follow("e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6 O-O Bg4".split(), step=step)

    def test_en_passant(self):
        self.follow("e4 a6 e5 d5 exd6".split())

    def test_promotion(self):
        fen = "r1bqkbnr/pP1ppppp/8/8/8/8/1PPPPPPP/RNBQKBNR w KQkq - 0 1"
        for san in ("bxa8=Q", "bxa8=N"):
            with self.subTest(san):
                self.follow([san], fen=fen)

    def test_takeback(self):
        game = start_game()
        game.update(*draw(play("Nf3")))
        game.update(*draw(play("Nf3", "Nf6")))
        self.assertEqual(game.update(*draw(chess.Board())), ("undo", 2))

    def test_new_game_with_other_colour(self):
        game = start_game()
        sans = "e4 e5 Nf3 Nc6 Bb5 a6".split()
        for n in range(1, len(sans) + 1):
            game.update(*draw(play(*sans[:n])))
        event, _ = game.update(*draw(play("d4"), white_bottom=False))
        self.assertEqual(event, "new")
        self.assertEqual(game.board.epd(), play("d4").epd())
        self.assertFalse(game.my_colour)
        self.assertTrue(game.my_turn)


class Recover(unittest.TestCase):
    def test_board_flipped_mid_game(self):
        game = start_game()
        game.update(*draw(play("e4")))
        self.assertEqual(game.update(*draw(play("e4"), white_bottom=False))[0], "flipped")
        self.assertTrue(game.my_colour)         # still playing White
        self.assertEqual(game.update(*draw(play("e4", "c5"), False))[0], "moves")
        self.assertEqual(game.board.epd(), play("e4", "c5").epd())

    def test_wrong_turn_heals_after_one_move(self):
        game = start_game()
        game.update(*draw(play("e4")))
        game.board.turn = chess.WHITE           # as if we had lost count
        self.assertEqual(game.update(*draw(play("e4", "c5")))[0], "moves")
        self.assertEqual(game.board.epd(), play("e4", "c5").epd())

    def test_piece_and_board_style_changed(self):
        game = start_game()
        game.update(*draw(play("e4")))
        for sans in (("e4", "c5"), ("e4", "c5", "Nf3")):
            game.update(*draw(play(*sans), style=GREEN, shade=90))
            self.assertEqual(game.board.epd(), play(*sans).epd())

    def test_many_moves_missed(self):
        game = start_game()
        target = play(*"e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6 O-O".split())
        squares = draw(target)
        self.assertEqual(game.update(*squares)[0], "lost")
        self.assertTrue(game.resync(*squares))
        self.assertEqual(game.board.epd(), target.epd())

    def test_board_moved_resized_and_covered(self):
        screen = FakeScreen()
        watcher, game = Watcher(screen), start_game()
        sans = "e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6".split()
        places = [(60, 5, 5), (60, 9, 5), (44, 300, 100), (90, 200, 40), (90, 203, 44),
                  None, (30, 20, 500), (71, 600, 180)]
        done = 0
        for place in places:
            if place is None:                   # something covers the whole board
                screen.show(None)
                states = [watcher.look()[0] for _ in range(4)]
                self.assertEqual(states[-1], "missing")
                continue
            done += 1
            size, left, top = place
            screen.show(picture(play(*sans[:done]), size=size), left, top)
            for _ in range(5):
                state, squares = watcher.look()
                if state == "ready":
                    break
            self.assertEqual(state, "ready", place)
            game.update(*squares)
            self.assertEqual(game.board.epd(), play(*sans[:done]).epd(), place)


if __name__ == "__main__":
    unittest.main()
