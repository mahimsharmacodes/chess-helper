"""Reads simulated boards, so no screen, browser or engine is needed."""
import sys
import unittest
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess_helper as helper  # noqa: E402

SIZE = 60
LIGHT, DARK, HIGHLIGHT = (181, 217, 240), (99, 136, 181), (80, 200, 205)


def draw(board, white_bottom=True):
    """A plain board where each piece type is a different blocky shape."""
    img = np.zeros((8 * SIZE, 8 * SIZE, 3), np.uint8)
    last = board.peek() if board.move_stack else None
    for i in range(64):
        row, col = divmod(i, 8)
        square = helper.square_at(i, white_bottom)
        cell = img[row * SIZE:(row + 1) * SIZE, col * SIZE:(col + 1) * SIZE]
        cell[:] = LIGHT if (row + col) % 2 == 0 else DARK
        if last and square in (last.from_square, last.to_square):
            cell[:] = HIGHLIGHT
        piece = board.piece_at(square)
        if piece:
            fill, edge = (250, 30) if piece.color else (50, 10)
            half = 8 + 2 * piece.piece_type
            top = 44 - 5 * piece.piece_type
            cell[top - 2:52, 30 - half - 2:30 + half + 2] = edge
            cell[top:50, 30 - half:30 + half] = fill
    return helper.cut_squares(img)


def noise():
    img = np.random.default_rng(0).integers(0, 255, (8 * SIZE, 8 * SIZE, 3))
    return helper.cut_squares(img)


def start_game(board=None):
    board = board or chess.Board()
    patches, backs = draw(board)
    return helper.Game(board.copy(), True, helper.Reader(patches, backs, board, True))


def play(*sans, fen=chess.STARTING_FEN):
    board = chess.Board(fen)
    for san in sans:
        board.push_san(san)
    return board


class FindBoard(unittest.TestCase):
    def check(self, board, white_bottom):
        found = helper.identify(*draw(board, white_bottom), helper.openings(chess.Board()))
        self.assertIsNotNone(found)
        self.assertEqual(found[0].epd(), board.epd())
        self.assertEqual(found[1], white_bottom)

    def test_start_from_both_sides(self):
        self.check(chess.Board(), True)
        self.check(chess.Board(), False)

    def test_white_already_moved(self):
        self.check(play("e4"), False)

    def test_noise_is_not_a_board(self):
        self.assertIsNone(helper.identify(*noise(), helper.openings(chess.Board())))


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

    def test_two_moves_between_readings(self):
        self.follow("e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6 O-O Bg4".split(), step=2)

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
        self.assertFalse(game.white_bottom)
        self.assertTrue(game.my_turn)

    def test_covered_board_then_recovers(self):
        game = start_game()
        self.assertEqual(game.update(*noise())[0], "lost")
        self.assertEqual(game.update(*draw(play("e4")))[0], "moves")


if __name__ == "__main__":
    unittest.main()
