import json

import pytest

from mfp_agent.calculator import calculator, evaluate_expression


def test_quantity_calculation():
    assert evaluate_expression("250 / 60") == pytest.approx(4.1666666667)


def test_unit_conversion():
    assert evaluate_expression("0.25 * 1000") == 250


def test_tool_returns_structured_json():
    payload = json.loads(calculator.invoke({"expression": "(138 / 60) * 250"}))
    assert payload == {"expression": "(138 / 60) * 250", "result": 575}


@pytest.mark.parametrize(
    "expression",
    ["__import__('os')", "open('/tmp/file')", "1 / 0", "2 ** 100"],
)
def test_unsafe_or_invalid_expressions_are_rejected(expression):
    with pytest.raises(ValueError):
        evaluate_expression(expression)


def test_the_description_is_not_carried_twice_in_the_schema():
    # Without an explicit args_schema the docstring lands on both the tool and
    # its parameter schema, and the tool listing is read on every model call.
    schema = calculator.args_schema.model_json_schema()
    assert calculator.description
    assert "description" not in schema
    assert schema["properties"]["expression"]["description"]
