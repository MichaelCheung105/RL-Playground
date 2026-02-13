# RL Playground

A collection of reinforcement learning environments for training and testing RL agents on classic games.

## Overview

This repository contains multiple game environments built with OpenAI Gymnasium, designed for experimenting with various reinforcement learning algorithms. Each game is self-contained in its own directory with dedicated documentation, training scripts, and interactive play modes.

## Available Games

### 🔴 [ConnectFour](ConnectFour/)

A complete Connect 4 environment with:
- Full Gymnasium-compliant environment
- Training examples with Stable-Baselines3 (DQN, PPO, A2C)
- Interactive play mode against trained agents
- Self-play training support

**Quick Start:**
```bash
cd ConnectFour
pip3 install -r requirements.txt
python3 -m ConnectFour.play_interactive
```

See [ConnectFour/README.md](ConnectFour/README.md) for detailed documentation.

## Project Structure

```
.
├── ConnectFour/          # Connect 4 game environment
│   ├── README.md         # Connect 4 documentation
│   ├── requirements.txt  # Connect 4 dependencies
│   ├── connect4_env.py   # Environment implementation
│   ├── main.py          # Training examples
│   └── play_interactive.py  # Interactive play
├── .gitignore           # Git ignore rules
└── README.md           # This file
```

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

Each game has its own dependencies. Navigate to the game directory and install requirements:

```bash
cd ConnectFour
pip3 install -r requirements.txt
```

### Usage

Each game directory contains:
- **README.md**: Detailed documentation for the game
- **requirements.txt**: Python dependencies
- **Environment file**: The Gym environment implementation
- **Training scripts**: Examples using various RL algorithms
- **Interactive play**: Play against trained agents

## Development

### Adding a New Game

To add a new game environment:

1. Create a new directory: `mkdir NewGame`
2. Implement the Gymnasium environment
3. Add training examples and interactive play
4. Create game-specific README.md and requirements.txt
5. Update this main README with a link to your game

### Project Standards

- All environments should follow the Gymnasium API
- Include both training examples and interactive play modes
- Provide clear documentation in each game's README
- Keep dependencies isolated per game

## Features

- ✅ **Modular Design**: Each game is self-contained
- ✅ **Gymnasium Compatible**: Standard RL interface
- ✅ **Interactive Play**: Test agents by playing against them
- ✅ **Multiple Algorithms**: Examples with DQN, PPO, A2C, and more
- ✅ **Easy Extension**: Simple structure for adding new games

## Roadmap

Future games to add:
- 🎯 Tic-Tac-Toe
- ♟️ Chess (simplified)
- 🎲 Backgammon
- 🃏 Poker variants
- 🎮 Atari-style games

## Contributing

Feel free to:
- Add new game environments
- Improve existing implementations
- Add new training algorithms
- Enhance documentation
- Report bugs or suggest features

## Resources

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book.html)

## License

This project is open source and available for educational purposes.

---

**Happy Learning! 🤖🎮**
