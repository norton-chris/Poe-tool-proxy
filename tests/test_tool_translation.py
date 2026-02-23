"""Tests for tool calling translation logic."""
import pytest
from tool_handler import (
    convert_tools_to_xml,
    create_tool_calling_system_message,
    inject_tools_into_messages,
    parse_response_for_tool_calls,
    convert_to_openai_tool_response,
    should_translate_tools
)


def test_convert_tools_to_xml(sample_tools):
    """Test converting tool definitions to XML format."""
    xml = convert_tools_to_xml(sample_tools)

    assert "<tools>" in xml
    assert "</tools>" in xml
    assert 'name="get_weather"' in xml
    assert 'name="search_web"' in xml
    assert "<description>" in xml
    assert "<parameters>" in xml
    assert 'required="true"' in xml  # location is required
    assert 'required="false"' in xml  # unit is optional


def test_create_tool_calling_system_message(sample_tools):
    """Test creating system message with tool instructions."""
    message = create_tool_calling_system_message(sample_tools)

    assert "You have access to the following tools:" in message
    assert "<tools>" in message
    assert "tool_calls" in message
    assert "Example" in message
    assert "get_weather" in message


def test_inject_tools_into_messages_no_system(sample_tools, sample_messages):
    """Test injecting tools when there's no existing system message."""
    result = inject_tools_into_messages(sample_messages, sample_tools)

    # Should have added a system message at the beginning
    assert len(result) == len(sample_messages) + 1
    assert result[0]["role"] == "system"
    assert "<tools>" in result[0]["content"]
    assert result[1] == sample_messages[0]  # Original message preserved


def test_inject_tools_into_messages_with_system(sample_tools, sample_messages_with_system):
    """Test injecting tools when there's already a system message."""
    result = inject_tools_into_messages(sample_messages_with_system, sample_tools)

    # Should not add a new message, just modify the first one
    assert len(result) == len(sample_messages_with_system)
    assert result[0]["role"] == "system"
    assert "<tools>" in result[0]["content"]
    assert "You are a helpful assistant." in result[0]["content"]  # Original preserved


def test_inject_tools_empty_list(sample_messages):
    """Test that empty tools list returns messages unchanged."""
    result = inject_tools_into_messages(sample_messages, [])
    assert result == sample_messages


def test_parse_response_single_tool_call(sample_tools):
    """Test parsing a response with a single tool call."""
    response = """I'll check the weather for you.
{"tool_calls": [{"id": "call_1", "name": "get_weather", "arguments": {"location": "San Francisco", "unit": "celsius"}}]}
"""
    tool_calls, remaining_text = parse_response_for_tool_calls(response, sample_tools)

    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0]["name"] == "get_weather"
    assert tool_calls[0]["arguments"]["location"] == "San Francisco"
    assert tool_calls[0]["arguments"]["unit"] == "celsius"
    assert remaining_text is None  # Per OpenAI spec, content is null when tool_calls are present


def test_parse_response_multiple_tool_calls(sample_tools):
    """Test parsing a response with multiple tool calls."""
    response = """{"tool_calls": [
        {"id": "call_1", "name": "get_weather", "arguments": {"location": "SF"}},
        {"id": "call_2", "name": "search_web", "arguments": {"query": "SF weather"}}
    ]}"""

    tool_calls, remaining_text = parse_response_for_tool_calls(response, sample_tools)

    assert tool_calls is not None
    assert len(tool_calls) == 2
    assert tool_calls[0]["name"] == "get_weather"
    assert tool_calls[1]["name"] == "search_web"


def test_parse_response_no_tool_calls(sample_tools):
    """Test parsing a response with no tool calls."""
    response = "The weather in San Francisco is sunny and 72°F."

    tool_calls, remaining_text = parse_response_for_tool_calls(response, sample_tools)

    assert tool_calls is None
    assert remaining_text == response


def test_parse_response_invalid_tool_name(sample_tools):
    """Test parsing a response with an invalid tool name."""
    response = '{"tool_calls": [{"id": "call_1", "name": "invalid_tool", "arguments": {}}]}'

    tool_calls, remaining_text = parse_response_for_tool_calls(response, sample_tools)

    # Should reject invalid tool names
    assert tool_calls is None or len(tool_calls) == 0


def test_parse_response_auto_generate_id(sample_tools):
    """Test that missing IDs are auto-generated."""
    response = '{"tool_calls": [{"name": "get_weather", "arguments": {"location": "NYC"}}]}'

    tool_calls, remaining_text = parse_response_for_tool_calls(response, sample_tools)

    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert "id" in tool_calls[0]  # Should have auto-generated ID
    assert tool_calls[0]["id"].startswith("call_")


def test_convert_to_openai_tool_response_with_tools():
    """Test converting tool calls to OpenAI format."""
    tool_calls = [
        {
            "id": "call_1",
            "name": "get_weather",
            "arguments": {"location": "SF"}
        }
    ]

    response = convert_to_openai_tool_response(
        tool_calls=tool_calls,
        text_content=None,
        request_id="test123",
        model_name="Minimax"
    )

    assert response["id"] == "chatcmpl-test123"
    assert response["model"] == "Minimax"
    assert len(response["choices"]) == 1
    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert response["choices"][0]["message"]["role"] == "assistant"
    assert len(response["choices"][0]["message"]["tool_calls"]) == 1
    assert response["choices"][0]["message"]["tool_calls"][0]["type"] == "function"


def test_convert_to_openai_tool_response_text_only():
    """Test converting text-only response to OpenAI format."""
    response = convert_to_openai_tool_response(
        tool_calls=None,
        text_content="The weather is sunny.",
        request_id="test123",
        model_name="Minimax"
    )

    assert response["choices"][0]["finish_reason"] == "stop"
    assert response["choices"][0]["message"]["content"] == "The weather is sunny."
    assert "tool_calls" not in response["choices"][0]["message"]


def test_should_translate_tools_no_native_support():
    """Test should_translate_tools returns True for models without native support."""
    model_cfg = {"tool_calling_support": False}
    assert should_translate_tools(model_cfg, has_tools=True) is True


def test_should_translate_tools_with_native_support():
    """Test should_translate_tools returns False for models with native support."""
    model_cfg = {"tool_calling_support": True}
    assert should_translate_tools(model_cfg, has_tools=True) is False


def test_should_translate_tools_no_tools():
    """Test should_translate_tools returns False when no tools provided."""
    model_cfg = {"tool_calling_support": False}
    assert should_translate_tools(model_cfg, has_tools=False) is False


def test_create_system_message_with_required_tool_choice(sample_tools):
    """Test that tool_choice='required' adds mandatory instruction."""
    message = create_tool_calling_system_message(sample_tools, tool_choice="required")

    assert "CRITICAL REQUIREMENT" in message
    assert "MUST call at least one" in message
    assert "<tools>" in message
    assert "get_weather" in message


def test_create_system_message_with_specific_function_choice(sample_tools):
    """Test that tool_choice with specific function works."""
    tool_choice = {
        "type": "function",
        "function": {"name": "get_weather"}
    }
    message = create_tool_calling_system_message(sample_tools, tool_choice=tool_choice)

    assert "CRITICAL REQUIREMENT" in message
    assert "MUST call the 'get_weather' tool" in message
    assert "<tools>" in message


def test_create_system_message_with_auto_tool_choice(sample_tools):
    """Test that tool_choice='auto' behaves like default."""
    message = create_tool_calling_system_message(sample_tools, tool_choice="auto")

    assert "If you don't need to call any tools" in message
    assert "CRITICAL" not in message


def test_inject_tools_with_required_choice(sample_tools, sample_messages):
    """Test injecting tools with tool_choice='required'."""
    result = inject_tools_into_messages(sample_messages, sample_tools, tool_choice="required")

    assert len(result) == len(sample_messages) + 1
    assert result[0]["role"] == "system"
    assert "CRITICAL REQUIREMENT" in result[0]["content"]
    assert "<tools>" in result[0]["content"]
