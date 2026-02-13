"""
Interactive Connect 4 Game - GUI version with mouse clicks

This script allows you to play Connect 4 with a graphical interface against:
1. A trained RL agent (if a model file exists)
2. A random agent (fallback)

Usage:
    python -m ConnectFour.scripts.play_gui [model_path]

Examples:
    python -m ConnectFour.scripts.play_gui                    # Play against random agent
    python -m ConnectFour.scripts.play_gui connect4_dqn_model # Play against trained DQN agent
"""

import sys
import os
import pygame
import numpy as np
from ConnectFour.src.connect4_env import Connect4Env
from ConnectFour.scripts.play import InteractiveGame
from ConnectFour.scripts.gui.renderer import Connect4Renderer
from ConnectFour.scripts.gui.input_handler import InputHandler


class GUIGame(InteractiveGame):
    """Pygame-based Connect 4 game (extends InteractiveGame)"""

    def __init__(self, model_path=None):
        """
        Initialize GUI game

        Args:
            model_path: Path to trained model (optional)
        """
        # Initialize Pygame
        pygame.init()

        # Create environment without render_mode (we handle rendering)
        self.env = Connect4Env()

        # Initialize GUI components
        self.renderer = Connect4Renderer()
        self.input_handler = InputHandler(self.renderer)

        # Load model (reuse parent logic)
        self.model = None
        self.model_type = "random"
        if model_path:
            self.model = self._load_model(model_path)

        # Game state
        self.clock = pygame.time.Clock()
        self.fps = 30

    def _get_drop_row(self, col):
        """
        Calculate landing row without modifying board

        Args:
            col: Column index

        Returns:
            Row index where piece will land, or -1 if column is full
        """
        for row in range(5, -1, -1):
            if self.env.board[row, col] == 0:
                return row
        return -1

    def _get_human_move_gui(self, valid_moves, current_player):
        """
        Get move from human player via mouse clicks

        Args:
            valid_moves: List of valid column indices
            current_player: Current player number (1 or 2)

        Returns:
            Column index (0-6) or None if user quit
        """
        while True:
            # Handle events
            event_type, data = self.input_handler.handle_events()

            if event_type == 'quit':
                return None

            if event_type == 'click':
                col = data
                if col in valid_moves:
                    return col
                else:
                    # Invalid column - show error briefly
                    self.renderer.draw_board(self.env.board, current_player)
                    self.renderer.draw_header(f"Column {col} is full! Choose another.", current_player)
                    pygame.display.flip()
                    pygame.time.wait(1000)

            # Render with hover effect
            self._render_with_hover(valid_moves, current_player)

            self.clock.tick(self.fps)

    def _render_with_hover(self, valid_moves, current_player):
        """
        Render board with hover indicator

        Args:
            valid_moves: List of valid column indices
            current_player: Current player number
        """
        # Draw board
        self.renderer.draw_board(self.env.board, current_player)

        # Draw hover indicator if over valid column
        hovered_col = self.input_handler.get_hovered_column()
        if hovered_col is not None and hovered_col in valid_moves:
            self.renderer.draw_hover_indicator(hovered_col, current_player)

        pygame.display.flip()

    def _display_welcome(self):
        """Display welcome message"""
        self.renderer.draw_board(np.zeros((6, 7), dtype=np.int8), 1)
        self.renderer.draw_header(f"Connect 4 vs {self.model_type.upper()}", None)
        pygame.display.flip()
        pygame.time.wait(1500)

    def _display_result_gui(self, winner, human_player):
        """
        Display game result in GUI

        Args:
            winner: Winner (0=draw, 1=player1, 2=player2)
            human_player: Human player number
        """
        if winner == 0:
            message = "DRAW! Well played!"
        elif winner == human_player:
            message = "YOU WIN! Congratulations!"
        else:
            message = "AGENT WINS! Better luck next time!"

        self.renderer.draw_header(message, winner if winner != 0 else None)
        pygame.display.flip()
        pygame.time.wait(2000)

    def play_game(self, human_player=None):
        """
        Play a single game with GUI

        Args:
            human_player: 1 or 2 (which player is human), or None to ask

        Returns:
            Winner (0=draw, 1/2=player) or None if quit
        """
        # Ask which player the human wants to be
        if human_player is None:
            human_player = self._ask_player_selection_gui()
            if human_player is None:
                return None

        agent_player = 3 - human_player  # 1->2 or 2->1

        # Start the game
        obs, info = self.env.reset()
        done = False
        move_count = 0

        # Initial render
        self.renderer.draw_board(self.env.board, info['current_player'])
        self.renderer.draw_header(f"Player {human_player} (You) vs Agent", None)
        pygame.display.flip()
        pygame.time.wait(1000)

        while not done:
            current_player = info['current_player']
            valid_moves = info['valid_moves']

            if not valid_moves:
                break

            # Get move based on current player
            if current_player == human_player:
                self.renderer.draw_header(f"Your turn (Player {human_player})", human_player)
                pygame.display.flip()
                action = self._get_human_move_gui(valid_moves, current_player)

                if action is None:  # User quit
                    self.renderer.close()
                    return None

            else:
                self.renderer.draw_header("Agent thinking...", agent_player)
                pygame.display.flip()
                pygame.time.wait(500)  # Dramatic pause

                action = self._get_agent_move(obs, valid_moves)

            # Find target row for animation
            target_row = self._get_drop_row(action)

            # Animate drop
            self.renderer.animate_drop(action, target_row, current_player, self.env.board)

            # Execute move
            obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            move_count += 1

            # Render new state
            self.renderer.draw_board(self.env.board, info['current_player'])
            pygame.display.flip()

        # Display result
        winner = info.get('winner')
        self._display_result_gui(winner, human_player)

        return winner

    def _ask_player_selection_gui(self):
        """
        Ask player selection using GUI

        Returns:
            1 or 2 for player selection, or None if quit
        """
        self.renderer.draw_board(np.zeros((6, 7), dtype=np.int8), 1)
        self.renderer.draw_header("Press 1 (first) or 2 (second)", None)
        pygame.display.flip()

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_1:
                        return 1
                    elif event.key == pygame.K_2:
                        return 2

            self.clock.tick(30)

    def play_multiple_games(self):
        """Play multiple games with statistics"""
        self._display_welcome()

        # Ask which player the human wants to be
        human_player = self._ask_player_selection_gui()
        if human_player is None:
            self.renderer.close()
            return

        wins = 0
        losses = 0
        draws = 0
        games_played = 0

        while True:
            winner = self.play_game(human_player)

            if winner is None:  # User quit during game
                break

            # Update statistics
            games_played += 1
            if winner == human_player:
                wins += 1
            elif winner == 0:
                draws += 1
            else:
                losses += 1

            # Display statistics
            stats_text = f"Games: {games_played} | W: {wins} L: {losses} D: {draws}"
            self.renderer.draw_board(self.env.board, 1)
            self.renderer.draw_header(stats_text, None)
            pygame.display.flip()

            # Ask to play again
            play_again = self._ask_play_again_gui()
            if not play_again:
                break

        # Close pygame
        self.renderer.close()

    def _ask_play_again_gui(self):
        """
        Ask if user wants to play again

        Returns:
            True to play again, False to quit
        """
        self.renderer.draw_header("Press Y (play again) or N (quit)", None)
        pygame.display.flip()

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_y:
                        return True
                    elif event.key == pygame.K_n:
                        return False

            self.clock.tick(30)


def main():
    """Main function"""
    # Parse command line arguments
    model_path = None
    if len(sys.argv) > 1:
        model_path = sys.argv[1]

        # Check if model file exists
        if not os.path.exists(model_path) and not os.path.exists(f"{model_path}.zip"):
            print(f"Warning: Model file '{model_path}' not found")
            print("Starting with random agent instead\n")
            model_path = None

    # Create and run the game
    game = GUIGame(model_path)
    game.play_multiple_games()


if __name__ == "__main__":
    main()
