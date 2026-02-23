# Chess Bot – Pygame + Minimax AI (Depth 5)

A fully functional Chess Bot built using **Python**, **Pygame**, and **python-chess**, featuring a graphical interface, smooth animations, and an optimized depth-5 AI engine using classical game search techniques.

---

## Project Overview

This project implements a complete chess game with:

- Interactive **Pygame GUI**
- Advanced **Minimax AI (Depth 5)**
- Alpha-Beta pruning
- Move ordering using MVV-LVA
- Quiescence search
- Transposition table (Zobrist hashing)
- Full chess rule support
- Undo/Redo functionality
- Endgame detection and messaging

The project demonstrates strong understanding of:
- Game tree search algorithms
- Optimization techniques
- Data structures (hash tables, stacks)
- AI evaluation heuristics
- GUI programming with Pygame

---

## GUI Features

- 8×8 chess board rendered using Pygame
- Click-to-move interface
- Legal move highlighting
- Smooth piece animation
- Undo / Redo support (Keyboard controlled)
- Endgame overlay with result display

---

## AI Engine Features

### 1️. Minimax with Alpha-Beta Pruning
Reduces unnecessary branch exploration and improves search efficiency.

### 2️. Depth-5 Search
Explores the game tree up to 5 plies deep. (At this label some lagging occure, so it is recommad to go with depth = 3)

### 3️. MVV-LVA Move Ordering
Prioritizes captures using:
> Most Valuable Victim – Least Valuable Attacker

Improves pruning effectiveness.

### 4️. Quiescence Search
Extends search on tactical positions (captures/promotions) to avoid horizon effect.

### 5️. Transposition Table
- Uses Zobrist hashing (`chess.polyglot.zobrist_hash`)
- Stores previously evaluated positions
- Reduces redundant computation

---

## Full Chess Rule Support

Implemented using `python-chess`:

- Castling
- En passant
- Pawn promotion (auto-queen)
- Checkmate detection
- Stalemate
- Threefold repetition
- Fifty-move rule
- Insufficient material detection

---

### Install Dependencies

``` 
pip install pygame python-chess
```

### Run the Game

```
python chess_game.py
```

---
## Controls

| Key          | Action               |
|--------------|----------------------|
| Mouse Click  | Select / Move Piece  |
| U            | Undo Move            |
| R            | Redo Move            |
| Esc          | Exit Game            |

---

## Future Improvements

- Add difficulty levels

- Add sound effects

- Implement opening book support

- Add move history panel

- Improve animation smoothnes (Some lagging occures at depth = 5, so it is recommand to use depth = 3)