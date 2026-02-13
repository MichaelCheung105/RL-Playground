# Connect 4 RL Playground

A reinforcement learning environment for training agents to play Connect 4, built with OpenAI Gymnasium.

## Features

- **Custom Gym Environment**: Fully compliant with Gymnasium API
- **Connect 4 Game Logic**: Complete implementation with win detection
- **Flexible Training**: Works with any RL algorithm (DQN, PPO, A2C, etc.)
- **Example Scripts**: Ready-to-run training examples
- **Interactive Play**: Play against trained agents or random opponents
- **Invalid Move Handling**: Automatic penalty for invalid actions

## Project Structure

```
ConnectFour/
├── src/                    # Core environment (reusable library)
│   ├── __init__.py
│   └── connect4_env.py    # Main Connect 4 Gym environment
├── examples/               # Usage examples
│   ├── __init__.py
│   ├── train.py           # Training examples & demos
│   └── play.py            # Interactive play against agents
├── models/                 # Trained models (gitignored)
├── tensorboard_logs/       # Training logs (gitignored)
├── __init__.py            # Package initialization
├── requirements.txt       # Python dependencies
└── README.md             # This documentation
```

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

For minimal setup (just the environment):
```bash
pip install numpy gymnasium
```

For full training capabilities with Stable-Baselines3:
```bash
pip install numpy gymnasium stable-baselines3 tensorboard
```

## Environment Details

### Observation Space

- **Type**: `Box(6, 7, dtype=int8)`
- **Values**:
  - `0`: Empty cell
  - `1`: Player 1's piece
  - `2`: Player 2's piece

### Action Space

- **Type**: `Discrete(7)`
- **Values**: Column index (0-6) where the piece will be dropped

### Rewards

- `+1`: Agent wins
- `-1`: Opponent wins (implicit in self-play)
- `0`: Draw or game continues
- `-10`: Invalid move penalty

### Episode Termination

- A player gets 4 pieces in a row (horizontal, vertical, or diagonal)
- The board is full (draw)
- An invalid move is made

## Usage

### Basic Usage

```python
from ConnectFour import Connect4Env

# Create environment
env = Connect4Env(render_mode="human")

# Reset environment
obs, info = env.reset()

# Take actions
action = 3  # Drop piece in column 3
obs, reward, terminated, truncated, info = env.step(action)

# Render the board
env.render()

# Clean up
env.close()
```

### Running Examples

Test with random agents and DQN training:
```bash
python3 -m ConnectFour.examples.train
```

### Playing Interactively 🎮

Play Connect 4 against a trained agent or random opponent:

```bash
# Play against random agent
python3 -m ConnectFour.examples.play

# Play against a trained model
python3 -m ConnectFour.examples.play ConnectFour/models/connect4_dqn_model
```

Features:
- Choose to play as Player 1 (go first) or Player 2 (go second)
- Clear board visualization with 'X' for you and 'O' for the agent
- Input validation and helpful prompts
- Play multiple games with statistics tracking
- Win/loss/draw tracking across games

The interactive game will:
1. Ask if you want to go first or second
2. Display the board after each move
3. Show valid moves you can make
4. Track your performance across multiple games
5. Allow you to quit anytime with 'q'

### Training with Stable-Baselines3

```python
from stable_baselines3 import DQN
from ConnectFour import Connect4Env

# Create environment
env = Connect4Env()

# Create and train DQN model
model = DQN("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=50000)

# Save the model
model.save("connect4_agent")

# Load and use the model
model = DQN.load("connect4_agent")
obs, info = env.reset()
action, _states = model.predict(obs)
```

### Self-Play Training

For proper Connect 4 training, you'll want to implement self-play where the agent plays against itself or previous versions. Here's a basic structure:

```python
from ConnectFour import Connect4Env
import numpy as np

env = Connect4Env()

for episode in range(1000):
    obs, info = env.reset()
    done = False

    while not done:
        # Get valid moves
        valid_moves = info['valid_moves']

        # Your agent's policy here
        action = your_agent.select_action(obs, valid_moves)

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Handle opponent's turn if game continues
        # Train your agent based on the outcome
```

## Advanced Usage

### Custom Reward Shaping

You can modify the environment to add custom rewards:

```python
from ConnectFour import Connect4Env

class CustomConnect4Env(Connect4Env):
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        # Add custom reward shaping
        # Example: reward for center control
        if not terminated and action == 3:
            reward += 0.1

        return obs, reward, terminated, truncated, info
```

### Opponent Policies

The environment alternates between players. You can implement different opponent strategies:

```python
from ConnectFour import Connect4Env
import numpy as np

env = Connect4Env()
obs, info = env.reset()
done = False

while not done:
    valid_moves = info['valid_moves']

    if info['current_player'] == 1:
        # Your trained agent
        action = agent.predict(obs)
    else:
        # Random opponent
        action = np.random.choice(valid_moves)

    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

## Tips for Training

1. **Self-Play**: Train agents against themselves for best results
2. **Curriculum Learning**: Start against random opponents, then progressively stronger ones
3. **Reward Shaping**: Consider adding intermediate rewards for strategic positions
4. **Invalid Move Masking**: Use `info['valid_moves']` to mask invalid actions
5. **Exploration**: Use sufficient exploration (epsilon-greedy, entropy bonus) to discover winning strategies

## Algorithms to Try

- **DQN**: Good starting point for discrete action spaces
- **PPO**: Often more stable than DQN
- **A2C/A3C**: Fast training with multiple environments
- **AlphaZero-style**: Self-play with Monte Carlo Tree Search

## Known Limitations

- Basic state representation (raw board)
- No built-in self-play mechanism
- Rewards are sparse (only at game end)

Consider implementing:
- Neural network feature extraction
- Self-play training loop
- Reward shaping for intermediate moves
- Monte Carlo Tree Search for planning

## Contributing

Feel free to extend this environment with:
- Better state representations
- Built-in self-play
- Opponent difficulty levels
- Game history tracking
- More sophisticated rendering

## License

This project is open source and available for educational purposes.
