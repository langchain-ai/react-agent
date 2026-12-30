from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from react_agent.context import Context
from react_agent.graph import call_model
from react_agent.state import State


@pytest.mark.anyio
@pytest.mark.parametrize(
    "example", ['{"answer": {"value": 1}}', "{}", "unmatched {", "{topic}", "{{topic}}"]
)
async def test_system_prompt_braces(example: str) -> None:
    context = Context(system_prompt=example + " at {system_time}")
    with patch("react_agent.graph.load_chat_model") as load:
        invoke = AsyncMock(return_value=AIMessage(content="ok"))
        load.return_value.bind_tools.return_value.ainvoke = invoke
        await call_model(State(), Runtime(context=context))

    assert invoke.await_args is not None
    message = invoke.await_args.args[0][0]
    text, timestamp = message["content"].split(" at ")
    assert text == ("{topic}" if example == "{{topic}}" else example)
    assert datetime.fromisoformat(timestamp).tzinfo is not None
