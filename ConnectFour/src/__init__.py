"""
ConnectFour Core Environment

This module contains the main Connect 4 Gymnasium environment.
"""

from .connect4_env import Connect4Env, play_against_random

__all__ = ["Connect4Env", "play_against_random"]
