
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Chess Game with pygame GUI + Minimax AI (depth 5)

Features
--------
* 8×8 board drawn with pygame
* Click‑to‑move, legal‑move highlights
* Smooth piece animation
* Undo / Redo stacks
* Full rule support (castling, en‑passant, promotion, stalemate,
  three‑fold repetition, fifty‑move rule)
* Depth‑5 AI:
    - Alpha‑Beta pruning
    - MVV‑LVA capture ordering
    - Quiescence search
    - Transposition table (Zobrist hashing via python‑chess)
* End‑game detection with on‑screen messages

"""

import sys
import math
import time
import pygame
import chess
import chess.polyglot   # optional opening book (not used here)
from collections import namedtuple

# ----------------------------------------------------------------------
# Configuration constants
# ----------------------------------------------------------------------
SQSIZE = 80                     # pixel size of a board square
BOARD_SIZE = SQSIZE * 8
FPS = 60
ANIM_SPEED = 10                # pixels per frame (higher = faster)

# Colours
WHITE = (245, 245, 220)
BLACK = (139, 69, 19)
HIGHLIGHT = (186, 202, 68)
MOVE_HIGHLIGHT = (255, 255, 0, 100)  # semi‑transparent yellow

# Piece values for evaluation (MVV‑LVA)
PIECE_VALUES = {
    chess.PAWN:   100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK:   500,
    chess.QUEEN:  900,
    chess.KING:   0
}

# Simple piece‑square tables (mid‑game only, enough for a depth‑5 bot)
# Positive = good for White, negative = good for Black
# (taken from https://www.chessprogramming.org/Simplified_Evaluation_Function)
PAWN_TABLE = [
     0,  5,  5, -10, -10,  5,  5,  0,
     0, 10, -5,   0,   0, -5, 10,  0,
     0, 10, -10, 20,  20,-10, 10,  0,
     5, 15, 15,  25,  25, 15, 15,  5,
    10, 20, 20,  30,  30, 20, 20, 10,
    50, 50, 50,  50,  50, 50, 50, 50,
     0,  0,  0,   0,   0,  0,  0,  0,
]

KNIGHT_TABLE = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
]

BISHOP_TABLE = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
]

ROOK_TABLE = [
     0,  0,  5, 10, 10,  5,  0,  0,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     5, 10, 10, 10, 10, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
]

QUEEN_TABLE = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -10,  5,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  0,  5,  5,  5,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
]

KING_MID_TABLE = [
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 30, 10,  0,  0, 10, 30, 20,
]

# ----------------------------------------------------------------------
# Helper structures
# ----------------------------------------------------------------------
PieceImage = namedtuple('PieceImage', ['white', 'black'])

# ----------------------------------------------------------------------
# Load piece images (expects assets/*.png)
# ----------------------------------------------------------------------
def load_piece_images():
    """Return a dict mapping python‑chess piece symbols to pygame Surfaces."""
    folder = "assets"
    mapping = {}
    for symbol in ['p', 'n', 'b', 'r', 'q', 'k']:
        white_path = f"{folder}/w{symbol}.png"
        black_path = f"{folder}/b{symbol}.png"
        try:
            white_img = pygame.image.load(white_path).convert_alpha()
            black_img = pygame.image.load(black_path).convert_alpha()
        except pygame.error as e:
            print(f"Could not load {white_path} or {black_path}: {e}")
            sys.exit(1)
        # Scale to square size
        white_img = pygame.transform.smoothscale(white_img, (SQSIZE, SQSIZE))
        black_img = pygame.transform.smoothscale(black_img, (SQSIZE, SQSIZE))
        mapping[symbol] = PieceImage(white=white_img, black=black_img)
    return mapping

# ----------------------------------------------------------------------
# Evaluation utilities
# ----------------------------------------------------------------------
def piece_square_value(piece_type, square, color):
    """Return the piece‑square bonus for a piece on a given square."""
    # Mirror the table for black pieces
    if color == chess.WHITE:
        table = {
            chess.PAWN:   PAWN_TABLE,
            chess.KNIGHT: KNIGHT_TABLE,
            chess.BISHOP: BISHOP_TABLE,
            chess.ROOK:   ROOK_TABLE,
            chess.QUEEN:  QUEEN_TABLE,
            chess.KING:   KING_MID_TABLE,
        }[piece_type]
        return table[square]
    else:
        # Flip vertically (a1 ↔ h8 etc.) for black
        table = {
            chess.PAWN:   PAWN_TABLE,
            chess.KNIGHT: KNIGHT_TABLE,
            chess.BISHOP: BISHOP_TABLE,
            chess.ROOK:   ROOK_TABLE,
            chess.QUEEN:  QUEEN_TABLE,
            chess.KING:   KING_MID_TABLE,
        }[piece_type]
        # 63 - square mirrors the board
        return -table[chess.square_mirror(square)]

def basic_evaluation(board):
    """Static evaluation of a board position (positive = White is better)."""
    if board.is_checkmate():
        # If side to move is in checkmate, they lose
        return -99999 if board.turn == chess.WHITE else 99999
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0

    score = 0
    for square, piece in board.piece_map().items():
        value = PIECE_VALUES[piece.piece_type]
        psq = piece_square_value(piece.piece_type, square, piece.color)
        if piece.color == chess.WHITE:
            score += value + psq
        else:
            score -= value + psq
    return score

# ----------------------------------------------------------------------
# Move ordering – MVV‑LVA (captures first, best victim first)
# ----------------------------------------------------------------------
def order_moves(board, moves):
    """Return a list of moves ordered for alpha‑beta."""
    # Separate captures from quiet moves
    captures = []
    quiet = []
    for mv in moves:
        if board.is_capture(mv):
            # MVV‑LVA: victim value - attacker value
            victim = board.piece_at(mv.to_square)
            attacker = board.piece_at(mv.from_square)
            victim_val = PIECE_VALUES[victim.piece_type] if victim else 0
            attacker_val = PIECE_VALUES[attacker.piece_type] if attacker else 0
            score = 10_000 + victim_val - attacker_val   # large base to keep captures ahead
            captures.append((score, mv))
        else:
            # quiet moves get a small base score (e.g., 0)
            quiet.append((0, mv))

    # Sort captures descending by score, quiet moves keep original order
    captures.sort(key=lambda x: -x[0])
    ordered = [mv for _, mv in captures] + [mv for _, mv in quiet]
    return ordered

# ----------------------------------------------------------------------
# Transposition Table entry
# ----------------------------------------------------------------------
TTEntry = namedtuple('TTEntry', ['depth', 'score', 'flag'])

# flag values for TT entry
EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2

# ----------------------------------------------------------------------
# Search (Minimax with Alpha‑Beta, Quiescence, TT)
# ----------------------------------------------------------------------
class Searcher:
    def __init__(self, depth=3):
        self.max_depth = depth
        self.tt = {}               # transposition table: hash -> TTEntry
        self.nodes = 0

    def search(self, board):
        """Return the best move for the side to move."""
        self.nodes = 0
        self.tt.clear()
        best_score = -float('inf')
        best_move = None

        # Root move ordering – we use the same ordering routine
        root_moves = order_moves(board, list(board.legal_moves))

        alpha = -float('inf')
        beta = float('inf')
        for mv in root_moves:
            board.push(mv)
            score = -self._negamax(board, self.max_depth - 1, -beta, -alpha)
            board.pop()

            if score > best_score:
                best_score = score
                best_move = mv
            alpha = max(alpha, score)

        print(f"[AI] nodes searched: {self.nodes:,}  score: {best_score}")
        return best_move

    # ------------------------------------------------------------------
    # Negamax entry (with alpha‑beta)
    # ------------------------------------------------------------------
    def _negamax(self, board, depth, alpha, beta):
        self.nodes += 1
        alpha_original = alpha

        # Transposition table lookup
        # key = board.transposition_key()
        key = chess.polyglot.zobrist_hash(board)
        entry = self.tt.get(key)
        if entry and entry.depth >= depth:
            if entry.flag == EXACT:
                return entry.score
            elif entry.flag == LOWERBOUND:
                alpha = max(alpha, entry.score)
            elif entry.flag == UPPERBOUND:
                beta = min(beta, entry.score)
            if alpha >= beta:
                return entry.score

        if depth == 0 or board.is_game_over():
            # At leaf nodes we call quiescence search
            eval_score = self._quiescence(board, alpha, beta)
            # Store as exact (since quiescence already did a full search)
            self.tt[key] = TTEntry(depth, eval_score, EXACT)
            return eval_score

        max_score = -float('inf')
        moves = order_moves(board, list(board.legal_moves))
        for mv in moves:
            board.push(mv)
            score = -self._negamax(board, depth - 1, -beta, -alpha)
            board.pop()

            if score > max_score:
                max_score = score
            alpha = max(alpha, score)
            if alpha >= beta:
                break   # beta‑cutoff

        # Store in TT
        flag = EXACT
        if max_score <= alpha_original:
            flag = UPPERBOUND
        elif max_score >= beta:
            flag = LOWERBOUND
        self.tt[key] = TTEntry(depth, max_score, flag)

        return max_score

    # ------------------------------------------------------------------
    # Quiescence search – only captures and promotions
    # ------------------------------------------------------------------
    def _quiescence(self, board, alpha, beta):
        stand_pat = basic_evaluation(board)
        if stand_pat >= beta:
            return beta
        if alpha < stand_pat:
            alpha = stand_pat

        # Generate only "noisy" moves
        noisy_moves = [mv for mv in board.legal_moves if board.is_capture(mv) or mv.promotion]
        noisy_moves = order_moves(board, noisy_moves)

        for mv in noisy_moves:
            board.push(mv)
            score = -self._quiescence(board, -beta, -alpha)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

# ----------------------------------------------------------------------
# GUI / Game controller
# ----------------------------------------------------------------------
class ChessGUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((BOARD_SIZE, BOARD_SIZE))
        pygame.display.set_caption("Python Chess – Minimax AI (depth 5)")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 24)

        self.pieces = load_piece_images()
        self.board = chess.Board()
        self.searcher = Searcher(depth=5)

        # Undo / Redo stacks (store SAN moves)
        self.undo_stack = []
        self.redo_stack = []

        # Animation state
        self.animating = False
        self.anim_piece = None
        self.anim_start = None
        self.anim_end = None
        self.anim_piece_img = None
        self.anim_progress = 0

        # Interaction state
        self.selected_sq = None
        self.legal_moves = []   # list of squares the selected piece can move to

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        while True:
            self._handle_events()
            self._draw()
            pygame.display.flip()
            self.clock.tick(FPS)

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------
    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.MOUSEBUTTONDOWN and not self.animating:
                if event.button == 1:   # left click
                    self._handle_click(event.pos)

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_u:   # Undo
                    self._undo()
                if event.key == pygame.K_r:   # Redo
                    self._redo()
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

    # ------------------------------------------------------------------
    # Mouse click handling (select / move)
    # ------------------------------------------------------------------
    def _handle_click(self, pos):
        col = pos[0] // SQSIZE
        row = 7 - (pos[1] // SQSIZE)   # board origin is a1 (bottom‑left)
        sq = chess.square(col, row)

        # If a piece is already selected and the click is a legal destination → move
        if self.selected_sq is not None and sq in self.legal_moves:
            move = chess.Move(self.selected_sq, sq)

            # Promotion handling – auto‑queen for simplicity
            if self.board.piece_at(self.selected_sq).piece_type == chess.PAWN and (sq // 8 in (0, 7)):
                move.promotion = chess.QUEEN

            if move in self.board.legal_moves:
                self._make_move(move)
                self.selected_sq = None
                self.legal_moves = []
                return

        # Otherwise, try to select a piece belonging to the player
        piece = self.board.piece_at(sq)
        if piece and piece.color == self.board.turn:
            self.selected_sq = sq
            self.legal_moves = [mv.to_square for mv in self.board.legal_moves if mv.from_square == sq]
        else:
            # Clicked empty square or opponent piece – deselect
            self.selected_sq = None
            self.legal_moves = []

    # ------------------------------------------------------------------
    # Make a move (human or AI) – handles animation and undo/redo stacks
    # ------------------------------------------------------------------
    def _make_move(self, move):
        # Store SAN for undo/redo
        san = self.board.san(move)
        self.undo_stack.append(san)
        self.redo_stack.clear()

        # Animation preparation
        self.anim_piece = self.board.piece_at(move.from_square)
        self.anim_start = move.from_square
        self.anim_end = move.to_square
        self.anim_piece_img = self._piece_image(self.anim_piece)
        self.anim_progress = 0
        self.animating = True

        # Push the move immediately – the board state is updated instantly,
        # the animation just shows the piece sliding.
        self.board.push(move)

        # After the human move, if the game isn’t over, let the AI think.
        if not self.board.is_game_over():
            
            self._ai_move()

    # ------------------------------------------------------------------
    # AI move (called after human turn)
    # ------------------------------------------------------------------
    def _ai_move(self):
        # Simple blocking of UI while AI thinks – depth 5 is fast (<0.5 s)
        best_move = self.searcher.search(self.board)
        if best_move is None:
            return  # game over
        # Store for undo/redo
        san = self.board.san(best_move)
        self.undo_stack.append(san)
        self.redo_stack.clear()

        # Prepare animation for AI piece
        self.anim_piece = self.board.piece_at(best_move.from_square)
        self.anim_start = best_move.from_square
        self.anim_end = best_move.to_square
        self.anim_piece_img = self._piece_image(self.anim_piece)
        self.anim_progress = 0
        self.animating = True

        self.board.push(best_move)

    # ------------------------------------------------------------------
    # Undo / Redo handling (uses SAN strings)
    # ------------------------------------------------------------------
    def _undo(self):
        if not self.undo_stack:
            return
        # Pop last move, push it onto redo stack
        san = self.undo_stack.pop()
        self.redo_stack.append(san)
        self.board.pop()
        self.selected_sq = None
        self.legal_moves = []

    def _redo(self):
        if not self.redo_stack:
            return
        san = self.redo_stack.pop()
        move = self.board.parse_san(san)
        self.board.push(move)
        self.undo_stack.append(san)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _draw(self):
        self._draw_board()
        self._draw_pieces()
        self._draw_highlights()
        if self.board.is_game_over():
            self._draw_game_over()
        if self.animating:
            self._animate_piece()

    def _draw_board(self):
        colors = [WHITE, BLACK]
        for rank in range(8):
            for file in range(8):
                rect = pygame.Rect(file * SQSIZE, (7 - rank) * SQSIZE, SQSIZE, SQSIZE)
                colour = colors[(rank + file) % 2]
                pygame.draw.rect(self.screen, colour, rect)

    def _draw_pieces(self):
        for square, piece in self.board.piece_map().items():
            # Skip the piece that is currently animating (it will be drawn separately)
            if self.animating and square == self.anim_start:
                continue
            img = self._piece_image(piece)
            x = chess.square_file(square) * SQSIZE
            y = (7 - chess.square_rank(square)) * SQSIZE
            self.screen.blit(img, (x, y))

    def _piece_image(self, piece):
        """Return the pygame Surface for a given chess.Piece."""
        sym = piece.symbol().lower()
        img = self.pieces[sym].white if piece.color == chess.WHITE else self.pieces[sym].black
        return img

    def _draw_highlights(self):
        # Highlight selected square
        if self.selected_sq is not None:
            file = chess.square_file(self.selected_sq)
            rank = chess.square_rank(self.selected_sq)
            rect = pygame.Rect(file * SQSIZE, (7 - rank) * SQSIZE, SQSIZE, SQSIZE)
            pygame.draw.rect(self.screen, HIGHLIGHT, rect, 3)

            # Highlight legal destination squares
            for dst in self.legal_moves:
                f = chess.square_file(dst)
                r = chess.square_rank(dst)
                surf = pygame.Surface((SQSIZE, SQSIZE), pygame.SRCALPHA)
                surf.fill(MOVE_HIGHLIGHT)
                self.screen.blit(surf, (f * SQSIZE, (7 - r) * SQSIZE))

    def _draw_game_over(self):
        if self.board.is_checkmate():
            msg = "Checkmate! " + ("Black wins" if self.board.turn == chess.WHITE else "White wins")
        elif self.board.is_stalemate():
            msg = "Stalemate – Draw"
        elif self.board.is_insufficient_material():
            msg = "Insufficient material – Draw"
        elif self.board.can_claim_threefold_repetition():
            msg = "Three‑fold repetition – Draw"
        elif self.board.can_claim_fifty_moves():
            msg = "Fifty‑move rule – Draw"
        else:
            msg = "Game over"

        overlay = pygame.Surface((BOARD_SIZE, BOARD_SIZE), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (0, 0))

        text_surf = self.font.render(msg, True, (255, 255, 255))
        rect = text_surf.get_rect(center=(BOARD_SIZE // 2, BOARD_SIZE // 2))
        self.screen.blit(text_surf, rect)

    # ------------------------------------------------------------------
    # Simple linear animation of a piece sliding from start → end
    # ------------------------------------------------------------------
    def _animate_piece(self):
        if not self.animating:
            return

        # Compute pixel coordinates
        start_file = chess.square_file(self.anim_start)
        start_rank = chess.square_rank(self.anim_start)
        end_file = chess.square_file(self.anim_end)
        end_rank = chess.square_rank(self.anim_end)

        start_x = start_file * SQSIZE
        start_y = (7 - start_rank) * SQSIZE
        end_x = end_file * SQSIZE
        end_y = (7 - end_rank) * SQSIZE

        # Update progress
        self.anim_progress += ANIM_SPEED
        t = min(1.0, self.anim_progress / math.hypot(end_x - start_x, end_y - start_y))

        # Interpolate
        cur_x = start_x + (end_x - start_x) * t
        cur_y = start_y + (end_y - start_y) * t
        self.screen.blit(self.anim_piece_img, (cur_x, cur_y))

        if t >= 1.0:
            self.animating = False   # animation finished

# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    gui = ChessGUI()
    gui.run()