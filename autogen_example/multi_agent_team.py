"""Generic multi-agent example with AutoGen (autogen-agentchat >= 0.4).

Three agents collaborate in a round-robin team:

    planner  ->  writer  ->  reviewer

The reviewer ends the conversation by replying with the word APPROVED.

Run offline (scripted replies, no API key needed):
    python multi_agent_team.py

Run with a real model (any OpenAI-compatible endpoint):
    set OPENAI_API_KEY=...            (PowerShell: $env:OPENAI_API_KEY="...")
    set MODEL_NAME=gpt-4o-mini        (optional)
    set OPENAI_BASE_URL=https://...   (optional, for compatible providers)
    python multi_agent_team.py
"""

from __future__ import annotations

import asyncio
import os

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_core.models import ChatCompletionClient
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.replay import ReplayChatCompletionClient

TASK = "Write a short paragraph explaining why unit tests are useful."

# Scripted replies used when no API key is configured.
SCRIPTED_REPLIES = {
    "planner": [
        "Plan: 1) define unit tests; 2) list two benefits "
        "(catch regressions early, safer refactoring); 3) close with a practical tip."
    ],
    "writer": [
        "Unit tests check small pieces of code in isolation. They catch regressions "
        "early and make refactoring safer, because any broken behavior shows up "
        "immediately. Start by testing the functions that change most often."
    ],
    "reviewer": ["The paragraph follows the plan and is clear and concise. APPROVED"],
}


def build_model_client(agent_name: str) -> ChatCompletionClient:
    """Return a real OpenAI-compatible client, or a scripted one for offline runs."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return ReplayChatCompletionClient(SCRIPTED_REPLIES[agent_name])

    kwargs: dict = {"model": os.getenv("MODEL_NAME", "gpt-4o-mini"), "api_key": api_key}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        # Non-OpenAI providers need an explicit description of the model capabilities.
        kwargs["base_url"] = base_url
        kwargs["model_info"] = {
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "structured_output": False,
            "family": "unknown",
        }
    return OpenAIChatCompletionClient(**kwargs)


async def main() -> None:
    planner = AssistantAgent(
        name="planner",
        model_client=build_model_client("planner"),
        system_message="You are a planner. Break the task into a short numbered plan. Do not write the final text.",
    )
    writer = AssistantAgent(
        name="writer",
        model_client=build_model_client("writer"),
        system_message="You are a writer. Follow the planner's plan and write the requested text.",
    )
    reviewer = AssistantAgent(
        name="reviewer",
        model_client=build_model_client("reviewer"),
        system_message=(
            "You are a reviewer. Check the writer's text against the plan. "
            "Suggest fixes if needed; otherwise reply with APPROVED."
        ),
    )

    termination = TextMentionTermination("APPROVED") | MaxMessageTermination(10)
    team = RoundRobinGroupChat([planner, writer, reviewer], termination_condition=termination)

    await Console(team.run_stream(task=TASK))


if __name__ == "__main__":
    asyncio.run(main())
