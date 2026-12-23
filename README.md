# Multi-Agent Examples

Two minimal, self-contained examples of the same multi-agent workflow built with
[AutoGen](https://github.com/microsoft/autogen) and [AgentScope](https://github.com/agentscope-ai/agentscope).

Both examples use three agents that collaborate on a simple writing task:

```
planner  ->  writer  ->  reviewer
```

- **planner** breaks the task into a short plan
- **writer** produces the text following the plan
- **reviewer** checks the result and replies `APPROVED`

| Framework  | File | Main primitives |
|------------|------|-----------------|
| AutoGen    | [autogen_example/multi_agent_team.py](autogen_example/multi_agent_team.py) | `AssistantAgent`, `RoundRobinGroupChat`, termination conditions |
| AgentScope | [agentscope_example/multi_agent_pipeline.py](agentscope_example/multi_agent_pipeline.py) | `ReActAgent`, `MsgHub`, `sequential_pipeline` |

## Running

Each framework has its own dependencies, so use a separate virtual environment for each one.

```bash
# AutoGen
python -m venv .venv-autogen
.venv-autogen/Scripts/activate        # Linux/macOS: source .venv-autogen/bin/activate
pip install -r autogen_example/requirements.txt
python autogen_example/multi_agent_team.py

# AgentScope
python -m venv .venv-agentscope
.venv-agentscope/Scripts/activate     # Linux/macOS: source .venv-agentscope/bin/activate
pip install -r agentscope_example/requirements.txt
python agentscope_example/multi_agent_pipeline.py
```

### Offline vs. real model

Without an API key, both examples run **offline** with scripted replies, so you can
see the orchestration working without any cost.

To use a real LLM, set the environment variables below (any OpenAI-compatible endpoint works):

| Variable | Required | Default |
|----------|----------|---------|
| `OPENAI_API_KEY`  | yes | – |
| `MODEL_NAME`      | no  | `gpt-4o-mini` |
| `OPENAI_BASE_URL` | no  | OpenAI API |

## Key differences

| | AutoGen | AgentScope |
|---|---|---|
| Who speaks next | The team (`RoundRobinGroupChat`) picks the next agent | The pipeline (`sequential_pipeline`) calls agents in order |
| Shared context | Managed by the team | `MsgHub` broadcasts each message to all participants |
| Stopping | Termination conditions (`TextMentionTermination`, `MaxMessageTermination`) | The pipeline ends after the last agent |
