import numpy as np
import gymnasium as gym
from gymnasium import spaces


class Connect4Env(gym.Env):
    """
    Connect 4 Gym Environment

    The board is a 6x7 grid where:
    - 0 represents an empty cell
    - 1 represents Player 1's piece
    - 2 represents Player 2's piece

    The goal is to get 4 pieces in a row (horizontally, vertically, or diagonally).
    """

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 1}

    def __init__(self, render_mode=None):
        super().__init__()

        # Board dimensions
        self.rows = 6
        self.cols = 7
        self.connect = 4

        # Action space: choose which column to drop the piece (0-6)
        self.action_space = spaces.Discrete(self.cols)

        # Observation space: 6x7 board with values 0, 1, or 2
        self.observation_space = spaces.Box(
            low=0, high=2, shape=(self.rows, self.cols), dtype=np.int8
        )

        self.render_mode = render_mode

        # Game state
        self.board = None
        self.current_player = 1
        self.done = False
        self.winner = None

    def reset(self, seed=None, options=None):
        """Reset the environment to initial state"""
        super().reset(seed=seed)

        self.board = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.current_player = 1
        self.done = False
        self.winner = None

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return observation, info

    def _get_obs(self):
        """Get current observation"""
        return self.board.copy()

    def _get_info(self):
        """Get additional info"""
        return {
            'current_player': self.current_player,
            'winner': self.winner,
            'valid_moves': self.get_valid_moves()
        }

    def get_valid_moves(self):
        """Return list of valid column indices"""
        return [col for col in range(self.cols) if self.board[0, col] == 0]

    def is_valid_move(self, col):
        """Check if a move is valid"""
        return 0 <= col < self.cols and self.board[0, col] == 0

    def _drop_piece(self, col):
        """Drop a piece in the specified column. Returns the row where it landed."""
        for row in range(self.rows - 1, -1, -1):
            if self.board[row, col] == 0:
                self.board[row, col] = self.current_player
                return row
        return -1  # Should never happen if move is valid

    def _check_win(self, row, col):
        """Check if the last move at (row, col) resulted in a win"""
        player = self.board[row, col]

        # Directions: horizontal, vertical, diagonal /, diagonal \
        directions = [
            [(0, 1), (0, -1)],   # Horizontal
            [(1, 0), (-1, 0)],   # Vertical
            [(1, 1), (-1, -1)],  # Diagonal /
            [(1, -1), (-1, 1)]   # Diagonal \
        ]

        for direction_pair in directions:
            count = 1  # Count the piece just placed

            # Check both directions
            for dr, dc in direction_pair:
                r, c = row + dr, col + dc
                while 0 <= r < self.rows and 0 <= c < self.cols and self.board[r, c] == player:
                    count += 1
                    r += dr
                    c += dc

            if count >= self.connect:
                return True

        return False

    def _is_board_full(self):
        """Check if the board is full (draw)"""
        return np.all(self.board != 0)

    def step(self, action):
        """Execute one step in the environment"""
        if self.done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        col = action

        # Check if move is valid
        if not self.is_valid_move(col):
            # Invalid move: penalize and end episode
            observation = self._get_obs()
            reward = -10  # Heavy penalty for invalid move
            self.done = True
            info = self._get_info()
            info['invalid_move'] = True

            if self.render_mode == "human":
                self.render()

            return observation, reward, True, False, info

        # Drop the piece
        row = self._drop_piece(col)

        # Check for win
        if self._check_win(row, col):
            self.done = True
            self.winner = self.current_player
            reward = 1  # Current player wins
            terminated = True
        # Check for draw
        elif self._is_board_full():
            self.done = True
            self.winner = 0  # Draw
            reward = 0
            terminated = True
        # Game continues
        else:
            reward = 0
            terminated = False
            # Switch player
            self.current_player = 3 - self.current_player  # Switches between 1 and 2

        observation = self._get_obs()
        info = self._get_info()
        truncated = False

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def render(self):
        """Render the current board state"""
        if self.render_mode == "human":
            print("\n" + "=" * 29)
            print("  0   1   2   3   4   5   6")
            print("=" * 29)

            for row in range(self.rows):
                row_str = "| "
                for col in range(self.cols):
                    cell = self.board[row, col]
                    if cell == 0:
                        row_str += "  | "
                    elif cell == 1:
                        row_str += "X | "
                    else:  # cell == 2
                        row_str += "O | "
                print(row_str)
                print("-" * 29)

            print("=" * 29)

            if self.done:
                if self.winner == 1:
                    print("Player 1 (X) wins!")
                elif self.winner == 2:
                    print("Player 2 (O) wins!")
                else:
                    print("Draw!")
            else:
                print(f"Current player: {self.current_player}")

        elif self.render_mode == "rgb_array":
            # For rendering as RGB array (useful for video recording)
            # Simple implementation: white=empty, red=player1, yellow=player2
            img = np.ones((self.rows * 100, self.cols * 100, 3), dtype=np.uint8) * 255

            for row in range(self.rows):
                for col in range(self.cols):
                    y = row * 100
                    x = col * 100

                    if self.board[row, col] == 1:
                        # Red for player 1
                        img[y:y+100, x:x+100] = [255, 0, 0]
                    elif self.board[row, col] == 2:
                        # Yellow for player 2
                        img[y:y+100, x:x+100] = [255, 255, 0]

            return img

    def close(self):
        """Clean up resources"""
        pass


# Helper function to play against random opponent or another agent
def play_against_random(env, agent_player=1, num_episodes=10):
    """
    Helper function to test an agent against a random opponent

    Args:
        env: Connect4Env instance
        agent_player: Which player the agent is (1 or 2)
        num_episodes: Number of games to play

    Returns:
        wins, losses, draws
    """
    wins = 0
    losses = 0
    draws = 0

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False

        while not done:
            current_player = info['current_player']
            valid_moves = info['valid_moves']

            if not valid_moves:
                break

            # Random opponent chooses randomly
            if current_player != agent_player:
                action = np.random.choice(valid_moves)
            else:
                # Agent would choose here - for now, also random
                action = np.random.choice(valid_moves)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        # Check outcome
        winner = info.get('winner')
        if winner == agent_player:
            wins += 1
        elif winner == 0:
            draws += 1
        else:
            losses += 1

    return wins, losses, draws
