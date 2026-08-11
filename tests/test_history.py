from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from mfp_agent.config import AgentSettings, AppConfig, set_config
from mfp_agent.history import compact_history, get_history_turn_limit, trim_history


def test_trim_history_keeps_complete_recent_turns():
    messages = [
        HumanMessage(content="first"),
        AIMessage(content="", tool_calls=[{"name": "tool", "args": {}, "id": "1"}]),
        ToolMessage(content="result", tool_call_id="1"),
        AIMessage(content="first answer"),
        HumanMessage(content="second"),
        AIMessage(content="second answer"),
        HumanMessage(content="third"),
        AIMessage(content="third answer"),
    ]

    trimmed = trim_history(messages, max_turns=2)

    assert [message.content for message in trimmed] == [
        "second",
        "second answer",
        "third",
        "third answer",
    ]


def test_compact_history_drops_tool_calls_and_results():
    messages = [
        HumanMessage(content="Log an apple"),
        AIMessage(
            content="",
            tool_calls=[{"name": "mfp_search_food", "args": {}, "id": "call-1"}],
        ),
        ToolMessage(content="large search payload", tool_call_id="call-1"),
        AIMessage(content="Added one apple."),
    ]

    assert compact_history(messages) == [messages[0], messages[3]]


def test_history_turn_limit_comes_from_the_configuration():
    set_config(AppConfig(agent=AgentSettings(history_turns=4)))
    assert get_history_turn_limit() == 4
