# Chess Helper

A command-line chess assistant for Windows. It watches the chess board on your screen,
follows the game as it is played, and prints Stockfish's best move when it's your turn.

It only looks at the screen: no browser extension, no site login, and it never moves
the pieces for you. It is designed to work with any site or app that shows a normal
2D board.

> **Fair play:** this is for games against bots, practice and analysis. Using an engine
> in live games against people is cheating on every major chess site and can get your
> account banned.

```
Board found. You are Black (bottom side).
  waiting for opponent...
  Opponent played c4

  >>> BEST MOVE: e5   (e7 -> e5)   eval for you: -0.2
      expected: 1... e5 2. g3
```

## Install

You need 64-bit Windows 10 or 11 and [Python](https://www.python.org/downloads/) 3.10 or newer.

1. Download this repository (**Code > Download ZIP**) and extract it, or clone it.
2. Double-click `setup.bat`. It installs the Python packages and downloads Stockfish 19
   from its official release, about 100 MB in total, all inside this folder.

## Use

1. Open a new game in your browser, with the whole board visible.
2. Double-click `start.bat` and place its window beside the board, not on top of it.
3. The first time, point out the board. Don't click it, just hover and press Enter:
   - the middle of the **top-left square**, then Enter
   - the middle of the **bottom-right square**, then Enter

You are always the side at the bottom of the board. Start the helper at the beginning of
the game, with at most one move played. It notices takebacks and new games by itself.
Press Ctrl+C to stop.

| Option | What it does |
|---|---|
| `start.bat --setup` | Point out the board again after moving it, zooming or changing site |
| `start.bat --time 3` | Think longer per move (default: 1 second) |
| `start.bat --fen "..."` | Start from a later position |

## How it works

1. **Capture:** takes a screenshot of the board area several times a second and waits
   until nothing is moving.
2. **Learn:** the starting position is known, so it learns what each piece looks like
   from your own board. That lets it adapt to different piece styles and colours.
3. **Follow:** searches for the legal moves that explain what changed, which covers
   castling, en passant and promotion.
4. **Advise:** sends the position to Stockfish and prints the best move.

## Limits

- 2D boards only, and the board and piece style must stay the same during a game.
- If three moves are played almost at once, it can lose track of whose turn it is.
  Restart it with `--fen` and the current position.

## Tests

The tests read simulated boards, so they need no browser or engine:

```
.venv\Scripts\python -m unittest discover tests
```

## Licence

[GPL-3.0](LICENSE). Built with [Stockfish](https://stockfishchess.org),
[python-chess](https://github.com/niklasf/python-chess),
[mss](https://github.com/BoboTiG/python-mss) and [NumPy](https://numpy.org).
Stockfish is downloaded separately and is not included in this repository.
