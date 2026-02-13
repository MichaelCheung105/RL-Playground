"""Setup file for RL-Playground package"""
from setuptools import setup, find_packages

setup(
    name="rl-playground",
    version="0.1.0",
    description="Reinforcement Learning Playground with Connect Four",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "gymnasium>=0.29.0",
    ],
    extras_require={
        "training": [
            "stable-baselines3>=2.0.0",
            "tensorboard>=2.10.0",
            "tqdm>=4.65.0",
        ],
    },
)
