"""
ConnectFour Package

A reinforcement learning environment for Connect 4 built with OpenAI Gymnasium.

Structure:
- src/: Core environment code (the reusable library)
- examples/: Example usage scripts (training, interactive play)

Usage:
    from ConnectFour import Connect4Env

    env = Connect4Env()
    obs, info = env.reset()
"""

from .src import Connect4Env, play_against_random

__version__ = "1.0.0"
__author__ = "RL-Playground"

__all__ = [
    "Connect4Env",
    "play_against_random",
]
