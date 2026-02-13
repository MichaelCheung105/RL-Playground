"""
Interactive Connect 4 Game - Play against a trained agent or random opponent

This script allows you to play Connect 4 against:
1. A trained RL agent (if a model file exists)
2. A random agent (fallback)

Usage:
    python play_interactive.py [model_path]

Examples:
    python play_interactive.py                    # Play against random agent
    python play_interactive.py connect4_dqn_model # Play against trained DQN agent
"""

import sys
import os
import numpy as np
from ConnectFour.src.connect4_env import Connect4Env


class InteractiveGame:
    """Interactive Connect 4 game handler"""

    def __init__(self, model_path=None):
        """
        Initialize the game

        Args:
            model_path: Path to trained model (optional)
        """
        self.env = Connect4Env(render_mode="human")
        self.model = None
        self.model_type = "random"

        # Try to load the model if path provided
        if model_path:
            self.model = self._load_model(model_path)

    def _load_model(self, model_path):
        """Load a trained model"""
        try:
            from stable_baselines3 import DQN, PPO, A2C

            # Try different model types
            model_classes = [
                ("DQN", DQN),
                ("PPO", PPO),
                ("A2C", A2C)
            ]

            for name, model_class in model_classes:
                try:
                    model = model_class.load(model_path)
                    self.model_type = name
                    print(f"✓ Loaded {name} model from '{model_path}'")
                    return model
                except Exception:
                    continue

            print(f"✗ Could not load model from '{model_path}'")
            print("  Falling back to random agent")
            return None

        except ImportError:
            print("✗ Stable-Baselines3 not installed")
            print("  Falling back to random agent")
            return None

    def _get_human_move(self, valid_moves):
        """Get move from human player"""
        while True:
            try:
                print(f"\nValid columns: {valid_moves}")
                move = input("Enter column number (0-6) or 'q' to quit: ").strip()

                if move.lower() == 'q':
                    return None

                move = int(move)

                if move in valid_moves:
                    return move
                else:
                    print(f"❌ Invalid move! Column {move} is not available.")

            except ValueError:
                print("❌ Please enter a valid number (0-6) or 'q' to quit")
            except KeyboardInterrupt:
                print("\n\nGame interrupted!")
                return None

    def _get_agent_move(self, obs, valid_moves):
        """Get move from agent"""
        if self.model is not None:
            # Use trained model
            action, _states = self.model.predict(obs, deterministic=True)

            # Fallback to random if model suggests invalid move
            if action not in valid_moves:
                print(f"⚠️  Agent suggested invalid move {action}, choosing randomly...")
                action = np.random.choice(valid_moves)

            return action
        else:
            # Random agent
            return np.random.choice(valid_moves)

    def _print_separator(self):
        """Print a decorative separator"""
        print("\n" + "=" * 60)

    def _display_welcome(self):
        """Display welcome message"""
        self._print_separator()
        print("  🎮  CONNECT 4 - INTERACTIVE GAME  🎮")
        self._print_separator()
        print(f"\nOpponent: {self.model_type.upper()} Agent")
        print("\nGoal: Get 4 pieces in a row (horizontal, vertical, or diagonal)")
        print("You play as 'X', Agent plays as 'O'")
        self._print_separator()

    def _display_result(self, winner, human_player):
        """Display game result"""
        self._print_separator()

        if winner == 0:
            print("  🤝  DRAW! Well played!")
        elif winner == human_player:
            print("  🎉  YOU WIN! Congratulations! 🎉")
        else:
            print("  🤖  AGENT WINS! Better luck next time!")

        self._print_separator()

    def play_game(self, human_player=None):
        """
        Play a single game

        Args:
            human_player: 1 or 2 (which player is human), or None to ask
        """
        # Ask which player the human wants to be
        if human_player is None:
            while True:
                choice = input("\nDo you want to go first (1) or second (2)? [1/2]: ").strip()
                if choice == "1":
                    human_player = 1
                    break
                elif choice == "2":
                    human_player = 2
                    break
                else:
                    print("Please enter 1 or 2")

        agent_player = 3 - human_player  # 1->2 or 2->1

        print(f"\nYou are Player {human_player} (X)")
        print(f"Agent is Player {agent_player} (O)")

        # Start the game
        obs, info = self.env.reset()
        done = False
        move_count = 0

        while not done:
            current_player = info['current_player']
            valid_moves = info['valid_moves']

            if not valid_moves:
                break

            # Get move based on current player
            if current_player == human_player:
                print(f"\n--- Your turn (Player {human_player}) ---")
                action = self._get_human_move(valid_moves)

                if action is None:  # User quit
                    print("\nGame cancelled.")
                    return None

            else:
                print(f"\n--- Agent's turn (Player {agent_player}) ---")
                action = self._get_agent_move(obs, valid_moves)
                print(f"Agent chose column {action}")

            # Execute move
            obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            move_count += 1

        # Display result
        winner = info.get('winner')
        self._display_result(winner, human_player)

        return winner

    def play_multiple_games(self):
        """Play multiple games with statistics"""
        self._display_welcome()

        # Ask which player the human wants to be
        while True:
            choice = input("\nDo you want to go first (1) or second (2)? [1/2]: ").strip()
            if choice == "1":
                human_player = 1
                break
            elif choice == "2":
                human_player = 2
                break
            else:
                print("Please enter 1 or 2")

        wins = 0
        losses = 0
        draws = 0
        games_played = 0

        while True:
            print(f"\n{'='*60}")
            print(f"  GAME {games_played + 1}")
            print(f"{'='*60}")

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
            print(f"\n📊 Statistics:")
            print(f"   Games played: {games_played}")
            print(f"   Wins: {wins} ({wins/games_played*100:.1f}%)")
            print(f"   Losses: {losses} ({losses/games_played*100:.1f}%)")
            print(f"   Draws: {draws} ({draws/games_played*100:.1f}%)")

            # Ask to play again
            play_again = input("\nPlay again? [y/n]: ").strip().lower()
            if play_again not in ['y', 'yes']:
                break

        # Final statistics
        if games_played > 0:
            print(f"\n{'='*60}")
            print("  FINAL STATISTICS")
            print(f"{'='*60}")
            print(f"Total games: {games_played}")
            print(f"Wins: {wins} ({wins/games_played*100:.1f}%)")
            print(f"Losses: {losses} ({losses/games_played*100:.1f}%)")
            print(f"Draws: {draws} ({draws/games_played*100:.1f}%)")
            print(f"{'='*60}")

        print("\nThanks for playing! 👋")
        self.env.close()


def main():
    """Main function"""
    # Parse command line arguments
    model_path = None
    if len(sys.argv) > 1:
        model_path = sys.argv[1]

        # Check if model file exists
        if not os.path.exists(model_path) and not os.path.exists(f"{model_path}.zip"):
            print(f"⚠️  Warning: Model file '{model_path}' not found")
            print("   Starting with random agent instead\n")
            model_path = None

    # Create and run the game
    game = InteractiveGame(model_path)
    game.play_multiple_games()


if __name__ == "__main__":
    main()
