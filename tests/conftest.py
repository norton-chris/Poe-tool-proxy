"""Test configuration and fixtures for tool-poe proxy tests."""
import pytest
import os


@pytest.fixture
def mock_poe_api_key():
    """Provide a mock Poe API key for testing."""
    os.environ["POE_API_KEY"] = "test_key_12345"
    yield "test_key_12345"
    os.environ.pop("POE_API_KEY", None)


@pytest.fixture
def sample_tools():
    """Sample tool definitions in OpenAI format."""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City name"
                        },
                        "unit": {
                            "type": "string",
                            "description": "Temperature unit (celsius/fahrenheit)",
                            "enum": ["celsius", "fahrenheit"]
                        }
                    },
                    "required": ["location"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "Search the web for information",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query"
                        }
                    },
                    "required": ["query"]
                }
            }
        }
    ]


@pytest.fixture
def sample_messages():
    """Sample message list."""
    return [
        {"role": "user", "content": "What's the weather in San Francisco?"}
    ]


@pytest.fixture
def sample_messages_with_system():
    """Sample message list with system prompt."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What's the weather in SF?"}
    ]
