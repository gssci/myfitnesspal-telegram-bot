import json
import logging
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from mfp_agent.tracing import AgentTraceCallback, ToolCallLogger, _safe, extract_usage


def _result(prompt: int, cached: int, completion: int) -> LLMResult:
    """One model response carrying usage the way LangChain normalises it."""
    message = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": prompt,
            "output_tokens": completion,
            "total_tokens": prompt + completion,
            "input_token_details": {"cache_read": cached},
        },
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_audio_data_is_always_redacted_from_traces():
    value = {
        "type": "input_audio",
        "input_audio": {"data": "base64 audio", "format": "wav"},
    }

    assert _safe(value) == {
        "type": "input_audio",
        "input_audio": {"data": "[REDACTED AUDIO]", "format": "wav"},
    }


def test_tool_calls_are_written_as_json_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    callback = AgentTraceCallback(path)
    run_id = uuid4()
    callback.on_tool_start(
        {"name": "mfp_add_food_to_diary"},
        "",
        run_id=run_id,
        inputs={"params": {"amount": 250, "unit": "g"}},
    )
    callback.on_tool_end(
        ToolMessage(content='{"success": true}', tool_call_id="call-1"),
        run_id=run_id,
    )

    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["event"] for record in records] == ["tool_start", "tool_end"]
    assert records[0]["inputs"]["params"] == {"amount": 250, "unit": "g"}
    assert records[1]["output"]["content"] == '{"success": true}'


def test_sensitive_fields_are_redacted(tmp_path):
    path = tmp_path / "trace.jsonl"
    callback = AgentTraceCallback(path)
    callback.on_tool_start(
        {"name": "example"},
        "",
        run_id=uuid4(),
        inputs={"password": "secret", "value": "safe"},
    )
    record = json.loads(path.read_text())
    assert record["inputs"] == {"password": "[REDACTED]", "value": "safe"}


def test_tool_call_logger_logs_name_args_and_result(caplog):
    caplog.set_level(logging.INFO, logger="mfp_agent.tools")
    callback = ToolCallLogger()
    run_id = uuid4()

    callback.on_tool_start(
        {"name": "mfp_add_food_to_diary"},
        "",
        run_id=run_id,
        inputs={"params": {"mfp_id": "abc123", "meal": "Breakfast", "amount": 250, "unit": "g"}},
    )
    callback.on_tool_end(
        ToolMessage(content="Successfully added 250 g of Banana to Breakfast", tool_call_id="call-1"),
        run_id=run_id,
    )

    messages = [record.message for record in caplog.records]
    assert any(
        "mfp_add_food_to_diary(mfp_id=abc123, meal=Breakfast, amount=250, unit=g)" in msg
        for msg in messages
    )
    assert any("Successfully added 250 g of Banana to Breakfast" in msg for msg in messages)


def test_usage_is_read_from_the_normalised_message_metadata():
    assert extract_usage(_result(prompt=2700, cached=2400, completion=90)) == {
        "prompt_tokens": 2700,
        "cached_tokens": 2400,
        "completion_tokens": 90,
    }


def test_usage_falls_back_to_the_raw_token_usage_block():
    # Not every OpenAI-compatible server fills in what LangChain normalises.
    response = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
        llm_output={
            "token_usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 1024},
            }
        },
    )

    assert extract_usage(response) == {
        "prompt_tokens": 1200,
        "cached_tokens": 1024,
        "completion_tokens": 40,
    }


def test_a_server_reporting_no_usage_is_not_an_error():
    response = LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]])

    assert extract_usage(response) is None
    logger = ToolCallLogger()
    logger.on_llm_end(response, run_id=uuid4())
    assert logger.usage_summary() == ""


def test_usage_adds_up_across_the_turns_of_one_request():
    # What a request costs is the sum over its turns, not any single prompt:
    # this is the number that shows whether the prefix is being reused.
    logger = ToolCallLogger()
    logger.on_llm_end(_result(prompt=2700, cached=0, completion=60), run_id=uuid4())
    logger.on_llm_end(_result(prompt=2900, cached=2700, completion=40), run_id=uuid4())

    assert logger.model_calls == 2
    assert (logger.prompt_tokens, logger.cached_tokens) == (5600, 2700)
    assert logger.completion_tokens == 100
    summary = logger.usage_summary()
    assert "2 model turns" in summary
    assert "5600 prompt tokens" in summary
    assert "2700 cached" in summary
    assert "48% of prompt reused" in summary


def test_the_trace_records_usage_per_model_call(tmp_path):
    path = tmp_path / "trace.jsonl"
    callback = AgentTraceCallback(path)

    callback.on_llm_end(_result(prompt=2700, cached=2400, completion=90), run_id=uuid4())

    record = json.loads(path.read_text())
    assert record["event"] == "model_end"
    assert record["usage"] == {
        "prompt_tokens": 2700,
        "cached_tokens": 2400,
        "completion_tokens": 90,
    }


def test_tool_call_logger_redacts_and_reports_errors(caplog):
    caplog.set_level(logging.INFO, logger="mfp_agent.tools")
    callback = ToolCallLogger()
    run_id = uuid4()

    callback.on_tool_start(
        {"name": "refresh_browser_cookies"},
        "",
        run_id=run_id,
        inputs={"params": {"token": "super-secret"}},
    )
    callback.on_tool_error(RuntimeError("session expired"), run_id=run_id)

    messages = [record.message for record in caplog.records]
    assert not any("super-secret" in msg for msg in messages)
    assert any("[REDACTED]" in msg for msg in messages)
    error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any("refresh_browser_cookies" in r.message and "session expired" in r.message for r in error_records)
