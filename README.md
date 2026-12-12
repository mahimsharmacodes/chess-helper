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

That's it. The helper finds the board by itself, and finds it again if you move, resize
or zoom the window. You are the side at the bottom of the board when it starts.
Press Ctrl+C to stop.

The first time you use a new piece style, start at the beginning of a game so it can
learn what the pieces look like. After that it can also join a game halfway.

| Option | What it does |
|---|---|
| `start.bat --time 3` | Think longer per move (default: 1 second) |
| `start.bat --fen "..."` | Start from a later position |
| `start.bat --setup` | Point out the board by hand, if it can't be found |

## What it copes with

- The board moving, changing size or going to another monitor
- The board being covered for a while, even if moves were played meanwhile
- Takebacks, new games, and turning the board around
- Changing the board or piece style during a game

## How it works

1. **Find:** searches the screen for evenly spaced lines with a light/dark checker
   pattern between them, and keeps checking that the board is still there.
2. **Learn:** the starting position is known, so it learns what each piece looks like
   from your own board.
3. **Follow:** searches for the legal moves that explain what changed. If nothing does,
   it reads the whole position from the screen again.
4. **Advise:** sends the position to Stockfish and prints the best move.

| File | Contents |
|---|---|
| `chess_helper.py` | The program: screen capture, engine and output |
| `vision.py` | Finding the board and recognising pieces |
| `game.py` | Following the game and recovering when moves are missed |

## Limits

- 2D boards only, at least about 180 pixels wide, and the whole board must be visible.
- If several boards are on screen, it follows the biggest one.
- After reading a position from scratch it can't know earlier moves, so it may be wrong
  about castling rights. If it can't tell whose turn it is, it assumes it's yours.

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
