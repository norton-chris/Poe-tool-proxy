# Tool-Calling Poe Proxy

An OpenAI-compatible proxy for Poe that enables tool calling support for models that don't natively support it.

## Problem

Clients like Roo Code and other OpenAI-compatible tools send tool calling requests, but Poe returns 400 errors for models that don't natively support tool calling (like Minimax, DeepSeek-V3, GLM-4.6, etc.). Currently, only Claude and Gemini support native tool calling on Poe.

## Solution

This proxy acts as a compatibility layer that:
- **For models WITHOUT native tool calling support**: Translates tool definitions into system prompts, parses model responses for tool calls, and returns them in OpenAI format
- **For models WITH native tool calling support** (Claude, Gemini): Passes requests through unchanged

## How It Works

### For Non-Supporting Models (e.g., Minimax)

1. **Request Translation**:
   - Extracts tool definitions from the request
   - Converts them to XML format and injects into system prompt
   - Removes `tools` and `tool_choice` parameters (to avoid 400 error from Poe)
   - Sends modified request to Poe

2. **Response Parsing**:
   - Buffers the model's response
   - Searches for JSON tool call patterns
   - Validates tool names against provided definitions
   - Converts to OpenAI tool calling format
   - Returns with `finish_reason: "tool_calls"`

### Example Flow

**Client Request**:
```json
{
  "model": "Minimax",
  "messages": [{"role": "user", "content": "What's the weather in SF?"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}
    }
  }]
}
```

**What Gets Sent to Poe**:
```json
{
  "model": "Minimax",
  "messages": [
    {
      "role": "system",
      "content": "<tools>...</tools>\nTo call a tool, respond with JSON: {\"tool_calls\": [...]}"
    },
    {"role": "user", "content": "What's the weather in SF?"}
  ]
}
```

**Model Response**:
```
I'll check the weather for you. {"tool_calls": [{"id": "call_1", "name": "get_weather", "arguments": {"location": "San Francisco"}}]}
```

**Client Receives**:
```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "I'll check the weather for you.",
      "tool_calls": [{
        "id": "call_1",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"location\": \"San Francisco\"}"
        }
      }]
    },
    "finish_reason": "tool_calls"
  }]
}
```

## Installation

### Using Docker (Recommended)

1. Clone this repository and navigate to the directory:
```bash
cd /path/to/tool-poe
```

2. Create a `.env` file with your Poe API key:
```bash
cp .env.example .env
# Edit .env and add your POE_API_KEY
```

3. Build and run:
```bash
docker compose up --build -d
```

The proxy will be available at `http://localhost:9877`

### Local Development

1. Install Python 3.10+

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set environment variables:
```bash
export POE_API_KEY=your_poe_api_key_here
export MODELS_FILE=./models.yaml
```

4. Run the proxy:
```bash
python proxy.py
```

## Configuration

### Environment Variables

- `POE_API_KEY` or `POE_TOKEN` (required) - Your Poe API key
- `POE_BASE_URL` (optional) - Poe API base URL (default: https://api.poe.com)
- `MODELS_FILE` (optional) - Path to model configuration (default: /app/models.yaml)

### Model Configuration (models.yaml)

Each model is configured with a `tool_calling_support` flag:

```yaml
models:
  text:
    # Models with native tool calling support
    - poe_name: Claude-3.5-Sonnet
      tool_calling_support: true
    - poe_name: Gemini-2.5-Pro
      tool_calling_support: true

    # Models requiring tool calling translation
    - poe_name: Minimax
      tool_calling_support: false
    - poe_name: DeepSeek-V3
      tool_calling_support: false
```

To add a new model:
1. Add it to `models.yaml` under the appropriate modality
2. Set `tool_calling_support: true` if it natively supports tool calling, `false` otherwise

## Usage

### With Roo Code or Other OpenAI Clients

Configure your client to use this proxy:

```
Base URL: http://localhost:9877/v1
API Key: (your Poe API key)
```

Then use tool calling as you normally would!

### Example with curl

```bash
curl -X POST http://localhost:9877/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_POE_API_KEY" \
  -d '{
    "model": "Minimax",
    "messages": [
      {"role": "user", "content": "What is the weather in San Francisco?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get current weather",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {"type": "string", "description": "City name"}
            },
            "required": ["location"]
          }
        }
      }
    ]
  }'
```

### Example with Python

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:9877/v1",
    api_key="your_poe_api_key"
)

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"}
                },
                "required": ["location"]
            }
        }
    }
]

response = client.chat.completions.create(
    model="Minimax",
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
    tools=tools
)

print(response.choices[0].message)
```

## Testing

Run tests locally:
```bash
pytest -v tests/
```

Or with Docker:
```bash
docker compose run --rm tool-poe-tests
```

## Supported Models

### Native Tool Calling Support
- Claude-3.5-Sonnet
- Claude-Haiku-4.5
- Claude-Sonnet-4.5
- Gemini-2.5-Flash
- Gemini-2.5-Pro

### Tool Calling via Translation
- Minimax
- DeepSeek-V3 / DeepSeek-R1
- GPT-4.1 / GPT-5-Chat / GPT-4.1-mini
- o4-mini / o3-mini-high
- Mistral-Small-3.1 / Mistral-Large-2
- GLM-4.6
- Kimi-K2-Instruct
- Perplexity-Sonar
- Qwen3-Coder
- And more...

## Architecture

### Files

- `proxy.py` - Main FastAPI application
- `tool_handler.py` - Tool calling translation logic
- `models.yaml` - Model registry with tool support flags
- `tests/` - Test suite

### Key Components

1. **ModelRegistry**: Loads and manages model configurations
2. **Tool Translation**: Converts tool definitions to/from prompts
3. **Request Routing**: Determines whether to translate or pass through
4. **Response Parsing**: Detects and formats tool calls

## Limitations

- **Streaming**: For non-native models, responses are buffered before parsing (needed to detect tool calls)
- **Model Accuracy**: Translation quality depends on the model's ability to follow instructions and format JSON correctly
- **Prompt Overhead**: Tool definitions consume input tokens

## Troubleshooting

### 400 Error from Poe
- Check that the model exists in `models.yaml`
- Verify your Poe API key is correct

### Tool Calls Not Detected
- Check logs for parsing errors
- Ensure the model is responding with the correct JSON format
- Try adding examples to the system prompt in `tool_handler.py`

### Model Not Found (404)
- Add the model to `models.yaml`
- Set `tool_calling_support` to `true` or `false`

## Contributing

To add support for a new model:
1. Add it to `models.yaml` with the appropriate `tool_calling_support` flag
2. Test with your use case
3. Submit a PR!

## License

This project is licensed under the GNU Lesser General Public License v3.0 - see the [LICENSE.md](LICENSE.md) file for details.

## Credits

Built on top of [Poe API](https://poe.com/) and inspired by the need for universal tool calling support across AI models.
