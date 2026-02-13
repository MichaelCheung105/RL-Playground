"""
Example training script for Connect 4 RL agent

This demonstrates:
1. Basic environment usage
2. Random agent baseline
3. Simple training loop structure
4. Integration with Stable-Baselines3 (optional)
"""

import os
import numpy as np
from ConnectFour.src.connect4_env import Connect4Env, play_against_random

# Get the ConnectFour directory (parent of examples/)
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_random_agents():
    """Test two random agents playing against each other"""
    print("\n" + "="*50)
    print("Testing: Two Random Agents")
    print("="*50)

    env = Connect4Env(render_mode="human")
    num_episodes = 5

    player1_wins = 0
    player2_wins = 0
    draws = 0

    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes}")
        obs, info = env.reset()
        done = False

        while not done:
            valid_moves = info['valid_moves']
            if not valid_moves:
                break

            # Random action from valid moves
            action = np.random.choice(valid_moves)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        # Count results
        winner = info.get('winner')
        if winner == 1:
            player1_wins += 1
        elif winner == 2:
            player2_wins += 1
        else:
            draws += 1

    print(f"\nResults after {num_episodes} games:")
    print(f"Player 1 wins: {player1_wins}")
    print(f"Player 2 wins: {player2_wins}")
    print(f"Draws: {draws}")

    env.close()


def train_with_stable_baselines3():
    """
    Example training with Stable-Baselines3 DQN

    Note: This requires stable-baselines3 to be installed
    pip install stable-baselines3
    """
    try:
        from stable_baselines3 import DQN
        from stable_baselines3.common.callbacks import BaseCallback

        class Connect4Callback(BaseCallback):
            """Custom callback for logging and evaluation"""
            def __init__(self, eval_freq=1000, verbose=0):
                super().__init__(verbose)
                self.eval_freq = eval_freq

            def _on_step(self):
                if self.n_calls % self.eval_freq == 0:
                    print(f"\nStep {self.n_calls}: Evaluating...")
                return True

        print("\n" + "="*50)
        print("Training DQN Agent with Stable-Baselines3")
        print("="*50)

        # Create environment
        env = Connect4Env()

        # Create DQN model
        tensorboard_dir = os.path.join(SCRIPT_DIR, "tensorboard_logs")
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-3,
            buffer_size=50000,
            learning_starts=1000,
            batch_size=32,
            tau=1.0,
            gamma=0.99,
            train_freq=4,
            target_update_interval=1000,
            exploration_fraction=0.1,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            verbose=1,
            tensorboard_log=tensorboard_dir
        )

        # Train the model
        print("\nStarting training...")
        total_timesteps = 50000
        model.learn(
            total_timesteps=total_timesteps,
            callback=Connect4Callback(eval_freq=5000),
            progress_bar=True
        )

        # Save the model
        model_path = os.path.join(SCRIPT_DIR, "models", "connect4_dqn_model")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        model.save(model_path)
        print(f"\nModel saved to '{model_path}.zip'")

        # Test the trained model
        print("\nTesting trained model...")
        obs, info = env.reset()
        done = False
        moves = 0

        while not done and moves < 42:  # Max 42 moves in Connect 4
            # Agent's turn (player 1)
            if info['current_player'] == 1:
                action, _states = model.predict(obs, deterministic=True)

                # Fallback to random if action is invalid
                if action not in info['valid_moves']:
                    action = np.random.choice(info['valid_moves'])
            else:
                # Random opponent (player 2)
                action = np.random.choice(info['valid_moves'])

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            moves += 1

        winner = info.get('winner')
        if winner == 1:
            print("Agent (Player 1) wins!")
        elif winner == 2:
            print("Random opponent (Player 2) wins!")
        else:
            print("Draw!")

        env.close()

    except Exception as e:
        print(f"\nError during DQN training: {type(e).__name__}: {e}")
        print("\nStable-Baselines3 not installed.")
        print("Install with: pip install stable-baselines3")
        print("Skipping DQN training example.")


def train_custom_q_learning():
    """
    Example of a simple custom Q-learning implementation

    Note: This is a simplified version for demonstration.
    For better performance, use DQN or other advanced methods.
    """
    print("\n" + "="*50)
    print("Training Custom Q-Learning Agent")
    print("="*50)

    env = Connect4Env()

    # Q-learning parameters
    learning_rate = 0.1
    discount_factor = 0.95
    epsilon = 1.0
    epsilon_decay = 0.9995
    epsilon_min = 0.01
    num_episodes = 10000

    # Simple state representation: flatten board
    # For a real implementation, you'd want a better state representation
    # and a neural network instead of a Q-table

    print(f"\nTraining for {num_episodes} episodes...")
    print("Note: This is a simplified example. For real training, use DQN.")

    wins = 0
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            current_player = info['current_player']
            valid_moves = info['valid_moves']

            if not valid_moves:
                break

            # Simple epsilon-greedy policy
            if np.random.random() < epsilon:
                action = np.random.choice(valid_moves)
            else:
                # For simplicity, just choose randomly among valid moves
                # A real implementation would use Q-values
                action = np.random.choice(valid_moves)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward

        # Decay epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Track wins (when playing as player 1)
        if info.get('winner') == 1:
            wins += 1

        # Print progress
        if (episode + 1) % 1000 == 0:
            win_rate = wins / (episode + 1)
            print(f"Episode {episode + 1}/{num_episodes} - Win rate: {win_rate:.2%} - Epsilon: {epsilon:.4f}")

    env.close()


def main():
    """Run all examples"""
    print("\n" + "="*70)
    print(" Connect 4 RL Training Examples")
    print("="*70)

    # 1. Test random agents
    test_random_agents()

    # 2. Try Stable-Baselines3 (if available)
    train_with_stable_baselines3()

    # 3. Custom Q-learning example
    # Uncomment to run (takes a while)
    # train_custom_q_learning()

    print("\n" + "="*70)
    print(" Examples completed!")
    print("="*70)


if __name__ == "__main__":
    main()
