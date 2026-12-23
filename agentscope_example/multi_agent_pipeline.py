"""Generic multi-agent example with AgentScope (agentscope >= 1.0).

Three agents share a MsgHub (every message is broadcast to all participants)
and speak in a fixed order with a sequential pipeline:

    planner  ->  writer  ->  reviewer

Run offline (scripted replies, no API key needed):
    python multi_agent_pipeline.py

Run with a real model (any OpenAI-compatible endpoint):
    set OPENAI_API_KEY=...            (PowerShell: $env:OPENAI_API_KEY="...")
    set MODEL_NAME=gpt-4o-mini        (optional)
    set OPENAI_BASE_URL=https://...   (optional, for compatible providers)
    python multi_agent_pipeline.py
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from agentscope.agent import ReActAgent
from agentscope.formatter import OpenAIMultiAgentFormatter
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg, TextBlock
from agentscope.model import ChatModelBase, ChatResponse, OpenAIChatModel
from agentscope.pipeline import MsgHub, sequential_pipeline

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


class ScriptedChatModel(ChatModelBase):
    """Minimal offline model that returns predefined replies in order."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__(model_name="scripted", stream=False)
        self._replies = iter(replies)

    async def __call__(self, messages: list[dict], **kwargs: Any) -> ChatResponse:
        text = next(self._replies, "Nothing else to add.")
        return ChatResponse(content=[TextBlock(type="text", text=text)])


def build_model(agent_name: str) -> ChatModelBase:
    """Return a real OpenAI-compatible model, or a scripted one for offline runs."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return ScriptedChatModel(SCRIPTED_REPLIES[agent_name])

    base_url = os.getenv("OPENAI_BASE_URL")
    return OpenAIChatModel(
        model_name=os.getenv("MODEL_NAME", "gpt-4o-mini"),
        api_key=api_key,
        client_args={"base_url": base_url} if base_url else None,
        stream=False,
    )


def build_agent(name: str, sys_prompt: str) -> ReActAgent:
    return ReActAgent(
        name=name,
        sys_prompt=sys_prompt,
        model=build_model(name),
        # Multi-agent formatter keeps track of who said what in the shared conversation.
        formatter=OpenAIMultiAgentFormatter(),
        memory=InMemoryMemory(),
    )


async def main() -> None:
    planner = build_agent(
        "planner",
        "You are a planner. Break the task into a short numbered plan. Do not write the final text.",
    )
    writer = build_agent(
        "writer",
        "You are a writer. Follow the planner's plan and write the requested text.",
    )
    reviewer = build_agent(
        "reviewer",
        "You are a reviewer. Check the writer's text against the plan. "
        "Suggest fixes if needed; otherwise reply with APPROVED.",
    )

    async with MsgHub(
        participants=[planner, writer, reviewer],
        announcement=Msg("user", TASK, "user"),
    ):
        final_msg = await sequential_pipeline([planner, writer, reviewer])

    print("\nFinal message:", final_msg.get_text_content())


if __name__ == "__main__":
    asyncio.run(main())
