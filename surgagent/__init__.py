"""
SurgAgentGym: An OpenAI Gym-style agentic environment for surgical AI research.

Quick start:
    import surgagent
    env = surgagent.make("SurgAgentGym/ExampleEnv-v0")
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)
"""

from surgagent.core.env import SurgEnv
from surgagent.core.registry import make, register, registry, spec
from surgagent.core import spaces

__version__ = "0.1.0"

__all__ = [
    "SurgEnv",
    "make",
    "register",
    "registry",
    "spec",
    "spaces",
]
