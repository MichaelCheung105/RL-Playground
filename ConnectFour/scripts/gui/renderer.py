"""Pygame-based renderer for Connect 4 board"""

import pygame
import numpy as np


class Connect4Renderer:
    """Handles all rendering logic for the Connect 4 GUI"""

    # Board dimensions
    CELL_SIZE = 100
    BOARD_WIDTH = 7 * CELL_SIZE  # 700
    BOARD_HEIGHT = 6 * CELL_SIZE  # 600
    HEADER_HEIGHT = 100
    WINDOW_WIDTH = BOARD_WIDTH
    WINDOW_HEIGHT = HEADER_HEIGHT + BOARD_HEIGHT  # 700

    # Colors (RGB)
    COLOR_BLUE = (0, 102, 204)      # Board background
    COLOR_BLACK = (0, 0, 0)         # Grid lines
    COLOR_WHITE = (255, 255, 255)   # Empty cells
    COLOR_RED = (255, 0, 0)         # Player 1
    COLOR_YELLOW = (255, 255, 0)    # Player 2
    COLOR_HOVER = (200, 200, 200)   # Hover indicator

    # Piece properties
    PIECE_RADIUS = 40

    def __init__(self):
        """Initialize Pygame and create window"""
        pygame.init()
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        pygame.display.set_caption("Connect 4")
        self.font = pygame.font.Font(None, 48)
        self.small_font = pygame.font.Font(None, 32)
        self.clock = pygame.time.Clock()

    def _get_piece_color(self, player):
        """Get color for player's pieces"""
        if player == 1:
            return self.COLOR_RED
        elif player == 2:
            return self.COLOR_YELLOW
        return self.COLOR_WHITE

    def _get_piece_position(self, row, col):
        """Get pixel coordinates for piece center"""
        x = col * self.CELL_SIZE + self.CELL_SIZE // 2
        y = self.HEADER_HEIGHT + row * self.CELL_SIZE + self.CELL_SIZE // 2
        return (x, y)

    def draw_board(self, board_state, current_player):
        """Draw the complete board state"""
        # Fill background
        self.screen.fill(self.COLOR_WHITE)

        # Draw header background
        pygame.draw.rect(self.screen, self.COLOR_BLUE,
                        (0, 0, self.WINDOW_WIDTH, self.HEADER_HEIGHT))

        # Draw board background
        pygame.draw.rect(self.screen, self.COLOR_BLUE,
                        (0, self.HEADER_HEIGHT, self.BOARD_WIDTH, self.BOARD_HEIGHT))

        # Draw all pieces
        for row in range(6):
            for col in range(7):
                cell_value = board_state[row, col]
                x, y = self._get_piece_position(row, col)

                if cell_value == 0:
                    # Empty cell - white circle
                    pygame.draw.circle(self.screen, self.COLOR_WHITE, (x, y), self.PIECE_RADIUS)
                else:
                    # Player piece
                    color = self._get_piece_color(cell_value)
                    pygame.draw.circle(self.screen, color, (x, y), self.PIECE_RADIUS)

        # Draw grid lines
        for row in range(7):
            y = self.HEADER_HEIGHT + row * self.CELL_SIZE
            pygame.draw.line(self.screen, self.COLOR_BLACK,
                           (0, y), (self.BOARD_WIDTH, y), 2)

        for col in range(8):
            x = col * self.CELL_SIZE
            pygame.draw.line(self.screen, self.COLOR_BLACK,
                           (x, self.HEADER_HEIGHT), (x, self.WINDOW_HEIGHT), 2)

    def draw_piece(self, row, col, player, alpha=255):
        """Draw a single piece at board position"""
        x, y = self._get_piece_position(row, col)
        color = self._get_piece_color(player)

        if alpha < 255:
            # Draw with transparency
            surface = pygame.Surface((self.CELL_SIZE, self.CELL_SIZE), pygame.SRCALPHA)
            pygame.draw.circle(surface, (*color, alpha),
                             (self.CELL_SIZE // 2, self.CELL_SIZE // 2), self.PIECE_RADIUS)
            self.screen.blit(surface, (col * self.CELL_SIZE,
                                       self.HEADER_HEIGHT + row * self.CELL_SIZE))
        else:
            pygame.draw.circle(self.screen, color, (x, y), self.PIECE_RADIUS)

    def draw_hover_indicator(self, col, player):
        """Draw semi-transparent piece preview at column top"""
        # Draw at row 0 with 50% transparency
        surface = pygame.Surface((self.CELL_SIZE, self.CELL_SIZE), pygame.SRCALPHA)
        color = self._get_piece_color(player)
        pygame.draw.circle(surface, (*color, 128),
                         (self.CELL_SIZE // 2, self.CELL_SIZE // 2), self.PIECE_RADIUS)
        self.screen.blit(surface, (col * self.CELL_SIZE, self.HEADER_HEIGHT))

    def draw_header(self, text, player=None):
        """Draw status message in header area"""
        # Clear header
        pygame.draw.rect(self.screen, self.COLOR_BLUE,
                        (0, 0, self.WINDOW_WIDTH, self.HEADER_HEIGHT))

        # Draw text
        text_surface = self.font.render(text, True, self.COLOR_WHITE)
        text_rect = text_surface.get_rect(center=(self.WINDOW_WIDTH // 2, self.HEADER_HEIGHT // 2))
        self.screen.blit(text_surface, text_rect)

    def animate_drop(self, col, target_row, player, board_state):
        """Animate piece dropping into position"""
        start_y = self.HEADER_HEIGHT + self.CELL_SIZE // 2
        end_y = self.HEADER_HEIGHT + target_row * self.CELL_SIZE + self.CELL_SIZE // 2
        duration = 500  # milliseconds
        start_time = pygame.time.get_ticks()

        x = col * self.CELL_SIZE + self.CELL_SIZE // 2
        color = self._get_piece_color(player)

        while True:
            elapsed = pygame.time.get_ticks() - start_time
            if elapsed >= duration:
                break

            # Calculate progress with ease-out quadratic
            progress = min(1.0, elapsed / duration)
            eased = 1 - (1 - progress) ** 2
            current_y = start_y + (end_y - start_y) * eased

            # Redraw board
            self.draw_board(board_state, player)

            # Draw falling piece
            pygame.draw.circle(self.screen, color, (int(x), int(current_y)), self.PIECE_RADIUS)

            pygame.display.flip()
            self.clock.tick(60)

        # Final draw at target position
        self.draw_board(board_state, player)
        pygame.display.flip()

    def close(self):
        """Clean up Pygame resources"""
        pygame.quit()
