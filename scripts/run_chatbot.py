#!/usr/bin/env python3
"""
CLI script: interactive chatbot-style case handling.

Usage (human drives the episode)::

    python scripts/run_chatbot.py --env SurgAgentGym/SurgAgentGymEnv-v0

Usage (agent drives, human watches)::

    python scripts/run_chatbot.py \
        --env SurgAgentGym/SurgAgentGymEnv-v0 \
        --agent openai \
        --model gpt-4o

Or via the installed entry-point::

    surgagent-chatbot --env SurgAgentGym/SurgAgentGymEnv-v0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import envs  # noqa: F401 – registers built-in environments

import surgagent
from surgagent.runners.chatbot import ChatbotRunner


def build_agent(agent_type: str | None, config: dict):
    if agent_type is None:
        return None
    if agent_type == "openai":
        from surgagent.agents.openai_agent import OpenAIAgent
        return OpenAIAgent(config=config)
    elif agent_type == "claude":
        from surgagent.agents.claude_agent import ClaudeAgent
        return ClaudeAgent(config=config)
    elif agent_type == "vllm":
        from surgagent.agents.vllm_agent import VLLMAgent
        return VLLMAgent(config=config)
    elif agent_type == "hf":
        from surgagent.agents.hf_agent import HFAgent
        return HFAgent(config=config)
    else:
        raise ValueError(f"Unknown agent type '{agent_type}'.")


def parse_args():
    p = argparse.ArgumentParser(description="SurgAgentGym interactive chatbot")
    p.add_argument("--env", default="SurgAgentGym/SurgAgentGymEnv-v0", help="Environment id")
    p.add_argument("--agent", default=None, choices=["openai", "claude", "vllm", "hf"],
                   help="Agent backend (omit for human mode)")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--show-chat", action="store_true", help="Print full chat history after each step")
    p.add_argument(
        "--no-tool",
        action="store_true",
        help="Use the no-tool baseline environment and direct-answer agent mode",
    )
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    return p.parse_args()


def main():
    args = parse_args()

    env_id = args.env
    if args.no_tool and env_id == "SurgAgentGym/SurgAgentGymEnv-v0":
        env_id = "SurgAgentGym/SurgAgentGymNoToolEnv-v0"

    env = surgagent.make(env_id)

    agent_config = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "no_tool": args.no_tool,
    }
    if args.model is not None:
        agent_config["model"] = args.model
    if args.base_url:
        agent_config["base_url"] = args.base_url
    if args.api_key:
        agent_config["api_key"] = args.api_key

    if args.agent is not None and not agent_config.get("model"):
        raise ValueError(
            f"Model is required for agent backend '{args.agent}'. "
            "Pass --model when running the chatbot with an agent."
        )

    agent = build_agent(args.agent, agent_config)

    runner = ChatbotRunner(env=env, agent=agent, show_chat=args.show_chat)
    result = runner.run()

    print(f"\nFinal reward: {result['reward']:.4f}  |  Steps: {result['steps']}")


if __name__ == "__main__":
    main()
