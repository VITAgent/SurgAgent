"""
Built-in SurgAgentGym environments.

Environments are auto-registered when this package is imported.
"""

from envs.surgagentgym.env import SurgAgentGymEnv, SurgAgentGymNoToolEnv
from surgagent.core.registry import register

register(
    id="SurgAgentGym/SurgAgentGymEnv-v0",
    entry_point="envs.surgagentgym.env:SurgAgentGymEnv",
    max_steps=10,
)

register(
    id="SurgAgentGym/SurgAgentGymNoToolEnv-v0",
    entry_point="envs.surgagentgym.env:SurgAgentGymNoToolEnv",
    max_steps=1,
)

__all__ = ["SurgAgentGymEnv", "SurgAgentGymNoToolEnv"]
