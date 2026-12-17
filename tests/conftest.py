import pytest
from langchain_core.messages import AIMessage


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    """Tests never reach a real provider, whatever keys the environment or .env holds."""
    monkeypatch.setenv("LLM_PROVIDER", "none")


def tool_call(name: str, args: dict | None = None, call_id: str = "c") -> dict:
    return {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}


class ScriptedModel:
    """Stand-in chat model for loop mechanics: replays a fixed list of responses. A response
    may be a callable taking the message history, so a script can react to tool results.
    It exercises the investigation loop, not model quality."""

    model_name = "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.histories: list[list] = []
        self.tool_names: list[str] = []

    def bind_tools(self, tools):
        self.tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.histories.append(list(messages))
        step = self.script.pop(0) if self.script else AIMessage(content="")
        msg = step(messages) if callable(step) else step
        msg.usage_metadata = {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050}
        return msg


def say(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{**c, "id": f"{c['name']}-{i}"} for i, c in enumerate(calls)])
