#!/usr/bin/env python3
"""
Test client to reproduce the Roo Code issue.
"""
import requests
import json
import os

# Load API key from .env
def load_env():
    env_file = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()

load_env()

POE_API_KEY = os.getenv('POE_API_KEY') or os.getenv('POE_TOKEN')
if not POE_API_KEY:
    print("Error: POE_API_KEY or POE_TOKEN not found in .env")
    exit(1)

# Test configuration
BASE_URL = "http://localhost:9877/v1"
MODEL = "minimax-m2.1"  # Model without native tool support

def test_tool_calling():
    """Test if tool calling works correctly."""
    print(f"Testing tool calling with {MODEL}...\n")

    tools = [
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
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit"
                        }
                    },
                    "required": ["location"]
                }
            }
        }
    ]

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "What's the weather in San Francisco?"}
        ],
        "tools": tools,
        "stream": False
    }

    headers = {
        "Authorization": f"Bearer {POE_API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )

        print(f"Status Code: {response.status_code}\n")

        if response.status_code == 200:
            data = response.json()
            print("Response:")
            print(json.dumps(data, indent=2))

            # Check for tool calls
            if data.get("choices"):
                choice = data["choices"][0]
                message = choice.get("message", {})

                if message.get("tool_calls"):
                    print("\n✓ Tool calls detected!")
                    print(f"Number of tool calls: {len(message['tool_calls'])}")
                    for tc in message["tool_calls"]:
                        print(f"  - {tc['function']['name']}: {tc['function']['arguments']}")
                else:
                    print("\n✗ NO TOOL CALLS - Model responded with text only")
                    print(f"Content: {message.get('content', 'EMPTY')}")
                    print(f"Finish reason: {choice.get('finish_reason')}")
        else:
            print(f"Error: {response.text}")

    except Exception as e:
        print(f"Exception: {e}")

def test_empty_response():
    """Test edge case: what if model returns empty response?"""
    print("\n" + "="*60)
    print("Testing with a simple query that might not need tools...\n")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Perform a calculation",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string"}
                    },
                    "required": ["expression"]
                }
            }
        }
    ]

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "Say hello"}
        ],
        "tools": tools,
        "stream": False
    }

    headers = {
        "Authorization": f"Bearer {POE_API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )

        print(f"Status Code: {response.status_code}\n")

        if response.status_code == 200:
            data = response.json()
            choice = data["choices"][0]
            message = choice.get("message", {})

            print(f"Content: {message.get('content', 'EMPTY')}")
            print(f"Finish reason: {choice.get('finish_reason')}")
            print(f"Has tool_calls: {bool(message.get('tool_calls'))}")
        else:
            print(f"Error: {response.text}")

    except Exception as e:
        print(f"Exception: {e}")

if __name__ == "__main__":
    test_tool_calling()
    test_empty_response()
