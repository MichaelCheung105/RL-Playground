"""
Self-Play Training for Connect 4 DQN

Training strategy:
1. Train vs random agent (50k steps) - Learn basics
2. Save checkpoint
3. Train vs self (50k steps) - Improve strategy
4. Save checkpoint
5. Repeat self-play 3 more times (4 iterations total)

Total: 200k steps with progressive difficulty
"""

import os
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from ConnectFour.src.connect4_env import Connect4Env
import gymnasium as gym
from gymnasium import spaces


class SelfPlayEnv(gym.Env):
    """
    Environment wrapper for self-play training

    The agent plays against a fixed opponent (previous version of itself)
    """

    def __init__(self, base_env, opponent_model=None):
        """
        Args:
            base_env: Connect4Env instance
            opponent_model: DQN model to use as opponent (None = random)
        """
        super().__init__()
        self.base_env = base_env
        self.opponent_model = opponent_model

        # Copy spaces from base environment
        self.action_space = base_env.action_space
        self.observation_space = base_env.observation_space

    def reset(self, seed=None, options=None):
        """Reset environment"""
        obs, info = self.base_env.reset(seed=seed, options=options)
        return obs, info

    def step(self, action):
        """
        Execute one step

        If opponent's turn, automatically make opponent's move
        """
        # Execute player's action
        obs, reward, terminated, truncated, info = self.base_env.step(action)

        # If game not done and it's opponent's turn, make opponent move
        while not (terminated or truncated) and info['current_player'] == 2:
            valid_moves = info['valid_moves']

            if not valid_moves:
                break

            # Get opponent's action
            if self.opponent_model is not None:
                # Use trained model as opponent
                opponent_action, _ = self.opponent_model.predict(obs, deterministic=True)

                # Fallback to random if invalid
                if opponent_action not in valid_moves:
                    opponent_action = np.random.choice(valid_moves)
            else:
                # Random opponent
                opponent_action = np.random.choice(valid_moves)

            # Execute opponent's action
            obs, opp_reward, terminated, truncated, info = self.base_env.step(opponent_action)

            # Flip reward (opponent's loss is our gain)
            reward = -opp_reward

        return obs, reward, terminated, truncated, info

    def render(self):
        """Render environment"""
        return self.base_env.render()

    def close(self):
        """Close environment"""
        return self.base_env.close()


class ProgressCallback(BaseCallback):
    """Callback to track training progress"""

    def __init__(self, phase_name, total_timesteps, eval_freq=5000):
        super().__init__()
        self.phase_name = phase_name
        self.total_timesteps = total_timesteps
        self.eval_freq = eval_freq

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            progress = (self.n_calls / self.total_timesteps) * 100
            print(f"  [{self.phase_name}] Step {self.n_calls}/{self.total_timesteps} ({progress:.1f}%)")
        return True


def evaluate_model(model, num_games=20):
    """
    Evaluate model against random opponent

    Args:
        model: DQN model to evaluate
        num_games: Number of games to play

    Returns:
        (wins, losses, draws) tuple
    """
    env = Connect4Env()
    wins = 0
    losses = 0
    draws = 0

    for _ in range(num_games):
        obs, info = env.reset()
        done = False

        while not done:
            if info['current_player'] == 1:
                # Model's turn
                action, _ = model.predict(obs, deterministic=True)
                if action not in info['valid_moves']:
                    action = np.random.choice(info['valid_moves'])
            else:
                # Random opponent
                action = np.random.choice(info['valid_moves'])

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        winner = info.get('winner')
        if winner == 1:
            wins += 1
        elif winner == 2:
            losses += 1
        else:
            draws += 1

    env.close()
    return wins, losses, draws


def train_phase(phase_num, opponent_model, previous_model_path=None, total_phases=5):
    """
    Train one phase of the curriculum

    Args:
        phase_num: Phase number (0-4)
        opponent_model: Model to use as opponent (None for random)
        previous_model_path: Path to previous checkpoint (for continuing training)
        total_phases: Total number of phases

    Returns:
        Trained model
    """
    timesteps_per_phase = 50000

    # Determine phase type
    if phase_num == 0:
        phase_name = "Phase 1: vs Random"
        opponent_name = "Random"
    else:
        phase_name = f"Phase {phase_num + 1}: Self-Play {phase_num}"
        opponent_name = "Previous Self"

    print("\n" + "="*70)
    print(f"{phase_name}")
    print("="*70)
    print(f"Opponent: {opponent_name}")
    print(f"Training steps: {timesteps_per_phase:,}")
    print(f"Progress: Phase {phase_num + 1}/{total_phases}")

    # Create environment
    base_env = Connect4Env()

    if opponent_model is not None:
        # Self-play environment
        env = SelfPlayEnv(base_env, opponent_model)
        print("Environment: Self-Play (agent vs previous version)")
    else:
        # Regular environment (random opponent via environment's built-in alternation)
        env = SelfPlayEnv(base_env, opponent_model=None)
        print("Environment: Standard (agent vs random)")

    # Create or load model
    if previous_model_path and os.path.exists(f"{previous_model_path}.zip"):
        print(f"Loading previous checkpoint: {previous_model_path}")
        model = DQN.load(previous_model_path, env=env)
        # Update learning rate to continue training
        model.learning_rate = 1e-3
    else:
        print("Creating new DQN model")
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
            exploration_fraction=0.2,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            verbose=1,
            tensorboard_log="ConnectFour/tensorboard_logs"
        )

    # Train
    print(f"\nStarting training...")
    callback = ProgressCallback(phase_name, timesteps_per_phase, eval_freq=5000)
    model.learn(
        total_timesteps=timesteps_per_phase,
        callback=callback,
        progress_bar=True,
        reset_num_timesteps=False  # Don't reset timesteps (for tensorboard continuity)
    )

    # Save checkpoint
    checkpoint_path = f"ConnectFour/models/connect4_phase_{phase_num + 1}"
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    model.save(checkpoint_path)
    print(f"\n✓ Checkpoint saved: {checkpoint_path}.zip")

    # Evaluate
    print(f"\nEvaluating against random opponent (20 games)...")
    wins, losses, draws = evaluate_model(model, num_games=20)
    win_rate = (wins / 20) * 100
    print(f"Results: {wins}W / {losses}L / {draws}D (Win rate: {win_rate:.1f}%)")

    env.close()

    return model, checkpoint_path


def main():
    """Main training loop with self-play curriculum"""
    print("\n" + "="*70)
    print("CONNECT 4 SELF-PLAY TRAINING")
    print("="*70)
    print("\nTraining Strategy:")
    print("  Phase 1: Train vs Random (50k steps)")
    print("  Phase 2-5: Train vs Self (50k steps each)")
    print("  Total: 250k steps")
    print("\nThis creates a curriculum of increasing difficulty!")
    print("="*70)

    total_phases = 5
    current_model = None
    previous_checkpoint = None
    opponent_model = None

    # Track performance across phases
    performance_history = []

    for phase in range(total_phases):
        # Phase 0: vs random
        # Phase 1-4: vs previous self

        if phase > 0:
            # Load previous checkpoint as opponent
            print(f"\nLoading Phase {phase} model as opponent...")
            opponent_env = Connect4Env()
            opponent_model = DQN.load(previous_checkpoint, env=opponent_env)
            print(f"✓ Opponent loaded from: {previous_checkpoint}")

        # Train this phase
        current_model, checkpoint_path = train_phase(
            phase_num=phase,
            opponent_model=opponent_model,
            previous_model_path=previous_checkpoint if phase > 0 else None,
            total_phases=total_phases
        )

        # Update for next iteration
        previous_checkpoint = checkpoint_path

        # Evaluate and track
        wins, losses, draws = evaluate_model(current_model, num_games=20)
        win_rate = (wins / 20) * 100
        performance_history.append({
            'phase': phase + 1,
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'win_rate': win_rate
        })

    # Final summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)

    print("\nPerformance History (vs Random Opponent):")
    print("-" * 70)
    for perf in performance_history:
        print(f"  Phase {perf['phase']}: {perf['wins']}W / {perf['losses']}L / {perf['draws']}D "
              f"(Win Rate: {perf['win_rate']:.1f}%)")

    print("\n" + "="*70)
    print("Final Model Saved:")
    print(f"  {previous_checkpoint}.zip")
    print("\nTo play against the trained agent:")
    print(f"  python -m ConnectFour.scripts.play_gui {previous_checkpoint}")
    print("="*70)


if __name__ == "__main__":
    main()
