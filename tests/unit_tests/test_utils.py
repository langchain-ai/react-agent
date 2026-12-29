from unittest.mock import patch

import pytest

from react_agent.utils import load_chat_model


@pytest.mark.parametrize("name", ["claude-sonnet-4-5-20250929", "gpt-4o"])
def test_load_chat_model_infers_provider(name: str) -> None:
    with patch("react_agent.utils.init_chat_model") as init:
        assert load_chat_model(name) is init.return_value
        init.assert_called_once_with(name)


def test_load_chat_model_preserves_nested_model_name() -> None:
    with patch("react_agent.utils.init_chat_model") as init:
        load_chat_model("fireworks/accounts/fireworks/models/example")
        init.assert_called_once_with(
            "accounts/fireworks/models/example", model_provider="fireworks"
        )
