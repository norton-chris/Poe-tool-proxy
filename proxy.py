"""
OpenAI-compatible proxy for Poe with tool calling translation.

Enables tool calling for models that don't natively support it by:
1. Converting tool definitions to prompts
2. Parsing responses for tool calls
3. Returning in OpenAI format
"""
import os
import json
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from functools import lru_cache
import uvicorn
import logging
import time
from typing import Optional, Dict, Any, Union, AsyncGenerator, List
from uuid import uuid4
import traceback
import yaml
import httpx

# Import tool handling logic
from tool_handler import (
    inject_tools_into_messages,
    parse_response_for_tool_calls,
    convert_to_openai_tool_response,
    should_translate_tools
)

# Logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_FILE = os.getenv("MODELS_FILE", "models.yaml")
POE_API_BASE = os.getenv("POE_BASE_URL", "https://api.poe.com")

# Error "when it happens" map per Poe docs
ERROR_WHEN_MAP = {
    400: ("invalid_request_error", "Malformed JSON or missing fields"),
    401: ("authentication_error", "Bad or expired API key"),
    402: ("insufficient_credits", "Balance ≤ 0"),
    403: ("moderation_error", "Permission denied or authorization issues"),
    404: ("not_found_error", "Wrong endpoint or model"),
    408: ("timeout_error", "Model didn't start in a reasonable time"),
    413: ("request_too_large", "Tokens > context window"),
    429: ("rate_limit_error", "RPM/TPM cap hit"),
    502: ("upstream_error", "Model backend not working"),
    529: ("overloaded_error", "Transient traffic spike"),
}

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


class ModelRegistry:
    """
    Loads and manages model configurations from models.yaml.

    Each model can have:
    - poe_name: The model name on Poe
    - tool_calling_support: Whether the model natively supports tool calling
    - context_limit: Optional token limit for context trimming
    - modality: text, image, video, or audio
    """
    def __init__(self, path: str):
        self.path = path
        self.defaults: Dict[str, Any] = {
            "text_max_tokens": 200000
        }
        self.models: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self):
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Model config file not found: {self.path}")
        with open(self.path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        defaults = data.get("defaults") or {}
        if "text_max_tokens" in defaults:
            self.defaults["text_max_tokens"] = int(defaults["text_max_tokens"])

        self.models.clear()
        grouped = (data.get("models") or {})
        for modality in ("text", "image", "video", "audio"):
            for item in grouped.get(modality, []) or []:
                if isinstance(item, str):
                    poe_name = item
                    model_cfg = {
                        "poe_name": poe_name,
                        "modality": modality,
                        "tool_calling_support": False  # Default: no native support
                    }
                elif isinstance(item, dict):
                    poe_name = item.get("poe_name")
                    if not poe_name:
                        raise ValueError(f"Missing poe_name in models.{modality} entry: {item}")
                    model_cfg = {
                        "poe_name": poe_name,
                        "modality": modality,
                        "tool_calling_support": item.get("tool_calling_support", False)
                    }
                    if "context_limit" in item:
                        try:
                            model_cfg["context_limit"] = int(item["context_limit"])
                        except Exception:
                            logger.warning(f"Ignoring non-int context_limit for {poe_name}")
                    if "max_tokens" in item:
                        try:
                            model_cfg["max_tokens"] = int(item["max_tokens"])
                        except Exception:
                            logger.warning(f"Ignoring non-int max_tokens for {poe_name}")
                else:
                    raise ValueError(f"Invalid entry in models.{modality}: {item}")
                self.models[poe_name] = model_cfg

        logger.info(f"Loaded {len(self.models)} models from {self.path}")

    def get(self, model_id: str) -> Dict[str, Any]:
        if model_id not in self.models:
            raise KeyError(f"Model '{model_id}' not found")
        return self.models[model_id]

    def list_ids(self) -> List[str]:
        return list(self.models.keys())

    def get_default_text_max_tokens(self) -> int:
        return int(self.defaults["text_max_tokens"])


try:
    REGISTRY = ModelRegistry(MODELS_FILE)
except Exception as e:
    logger.error(f"Failed to load model registry: {e}")
    raise


@lru_cache()
def get_poe_api_key() -> str:
    api_key = os.getenv("POE_API_KEY") or os.getenv("POE_TOKEN")
    if not api_key:
        raise ValueError("POE_API_KEY or POE_TOKEN environment variable not set")
    return api_key


def make_clear_error_message(status_code: int, api_error: Optional[Dict[str, Any]]) -> str:
    mapped_type, when = ERROR_WHEN_MAP.get(status_code, ("unknown_error", "Unknown error"))
    e_type = api_error.get("type") if api_error and api_error.get("type") else mapped_type
    e_code = api_error.get("code") if api_error and api_error.get("code") else status_code
    e_msg = api_error.get("message") if api_error else "No message"
    return f"[Poe API Error] code={e_code}, type={e_type}, when='{when}', message='{e_msg}'"


def sanitize_messages(messages):
    """Sanitize message list to ensure valid roles and content."""
    cleaned = []
    for msg in messages:
        if not isinstance(msg, dict):
            cleaned.append({"role": "user", "content": str(msg)})
            continue

        role = msg.get("role", "user").lower()
        if role not in ALLOWED_ROLES:
            role = "user"

        content = msg.get("content", "")

        # Build base message
        sanitized = {"role": role}

        # KEEP content lists (including images)
        if isinstance(content, list):
            sanitized["content"] = content
        else:
            sanitized["content"] = str(content) if content is not None else ""

        # Preserve tool_calls for assistant messages
        if role == "assistant" and "tool_calls" in msg:
            sanitized["tool_calls"] = msg["tool_calls"]

        # Preserve tool message metadata
        if role == "tool":
            if "tool_call_id" in msg:
                sanitized["tool_call_id"] = msg["tool_call_id"]
            if "name" in msg:
                sanitized["name"] = msg["name"]

        cleaned.append(sanitized)

    if not cleaned:
        cleaned = [{"role": "user", "content": ""}]
    return cleaned


async def call_poe_api(
    payload: Dict[str, Any],
    stream: bool
) -> Union[AsyncGenerator[Dict[str, Any], None], Dict[str, Any]]:
    """
    Call Poe's OpenAI-compatible API with retry logic.

    Implements 4-tier retry ladder for 400 errors:
    1. Try as-is
    2. Remove max_tokens/max_completion_tokens
    3. Lowercase model name
    4. Lowercase + remove max_tokens
    """
    api_key = get_poe_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_url = POE_API_BASE.rstrip("/")
    url = f"{base_url}/v1/chat/completions"

    def redact_payload_for_log(p: Dict[str, Any]) -> str:
        try:
            meta = {k: p[k] for k in p if k != "messages"}
            return json.dumps(meta, ensure_ascii=False)
        except Exception:
            return "{}"

    # Build retry attempts
    attempts: List[Dict[str, Any]] = []
    base_payload = dict(payload)
    attempts.append(base_payload)

    p2 = dict(base_payload)
    p2.pop("max_tokens", None)
    p2.pop("max_completion_tokens", None)
    attempts.append(p2)

    p3 = dict(base_payload)
    if isinstance(p3.get("model"), str):
        p3["model"] = p3["model"].lower()
    attempts.append(p3)

    p4 = dict(p3)
    p4.pop("max_tokens", None)
    p4.pop("max_completion_tokens", None)
    attempts.append(p4)

    if stream:
        async def stream_attempt(ap: Dict[str, Any]) -> AsyncGenerator[Dict[str, Any], None]:
            timeout = httpx.Timeout(300.0, connect=30.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", url, headers=headers, json=ap) as resp:
                    if resp.status_code >= 400:
                        if resp.status_code == 400:
                            try:
                                logger.error(f"Poe 400 payload debug (model={ap.get('model')}): {redact_payload_for_log(ap)}; messages_count={len(ap.get('messages', []))}")
                            except Exception:
                                pass
                        try:
                            err = resp.json()
                        except Exception:
                            err = None
                        yield {"type": "error", "text": make_clear_error_message(resp.status_code, err.get("error") if isinstance(err, dict) else None)}
                        return

                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_line = line[len("data:"):].strip()
                        if data_line == "[DONE]":
                            yield {"type": "done"}
                            return
                        try:
                            evt = json.loads(data_line)
                            yield {"type": "chunk", "data": evt}
                        except Exception:
                            continue

        async def orchestrator():
            for ap in attempts:
                first_event: Optional[Dict[str, Any]] = None
                first_yielded = False
                async for evt in stream_attempt(ap):
                    if not first_yielded:
                        first_event = evt
                        first_yielded = True
                        if evt.get("type") == "error":
                            break  # Try next attempt
                        else:
                            yield evt
                    else:
                        yield evt
                if first_event and first_event.get("type") != "error":
                    return
            yield {"type": "error", "text": "[All streaming attempts failed]"}

        return orchestrator()

    else:
        # Non-streaming
        timeout = httpx.Timeout(300.0, connect=30.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            last_err = None
            for ap in attempts:
                resp = await client.post(url, headers=headers, json=ap)
                if resp.status_code >= 400:
                    if resp.status_code == 400:
                        try:
                            logger.error(f"Poe 400 payload debug (model={ap.get('model')}): {redact_payload_for_log(ap)}; messages_count={len(ap.get('messages', []))}")
                        except Exception:
                            pass
                    try:
                        err = resp.json()
                    except Exception:
                        err = None
                    last_err = make_clear_error_message(resp.status_code, err.get("error") if isinstance(err, dict) else None)
                    continue
                return resp.json()
            raise HTTPException(status_code=400, detail=last_err or "Bad Request")


def format_sse_chunk(data_dict: Dict, request_id: str, model_name: str, finish_reason: Optional[str] = None) -> str:
    """Format a chunk in OpenAI SSE format."""
    sse_payload = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": data_dict,
            "finish_reason": finish_reason
        }]
    }
    return f"data: {json.dumps(sse_payload)}\n\n"


async def stream_with_tool_translation(
    payload: Dict[str, Any],
    tools: List[Dict[str, Any]],
    request_id: str
) -> AsyncGenerator[str, None]:
    """
    Stream response for models requiring tool translation.

    Buffers the entire response, parses for tool calls, then returns.
    """
    model_id = payload.get("model", "unknown")
    gen = await call_poe_api(payload, stream=True)

    # Buffer entire response
    content_parts = []

    async for evt in gen:
        if evt["type"] == "error":
            yield format_sse_chunk(
                data_dict={"content": f"\n\n{evt['text']}"},
                request_id=request_id,
                model_name=model_id,
                finish_reason="error"
            )
            yield "data: [DONE]\n\n"
            return

        if evt["type"] == "chunk":
            data = evt["data"]
            choices = data.get("choices", [{}])
            delta = choices[0].get("delta", {}) if choices else {}

            if delta.get("content"):
                content_parts.append(delta["content"])

        if evt["type"] == "done":
            # Parse complete response for tool calls
            full_content = "".join(content_parts)

            # Handle empty responses
            if not full_content or not full_content.strip():
                logger.warning("Received empty response from model")
                # Return empty assistant message
                yield format_sse_chunk(
                    data_dict={"role": "assistant", "content": ""},
                    request_id=request_id,
                    model_name=model_id
                )
                yield format_sse_chunk(
                    data_dict={},
                    request_id=request_id,
                    model_name=model_id,
                    finish_reason="stop"
                )
                yield "data: [DONE]\n\n"
                return

            tool_calls, remaining_text = parse_response_for_tool_calls(full_content, tools)

            if tool_calls:
                # Return tool calls in OpenAI format
                logger.info(f"Detected {len(tool_calls)} tool call(s) in response")

                # First chunk: send role
                yield format_sse_chunk(
                    data_dict={"role": "assistant"},
                    request_id=request_id,
                    model_name=model_id
                )

                # Send the remaining text if any
                if remaining_text:
                    yield format_sse_chunk(
                        data_dict={"content": remaining_text},
                        request_id=request_id,
                        model_name=model_id
                    )

                # Send tool calls
                for call in tool_calls:
                    yield format_sse_chunk(
                        data_dict={
                            "tool_calls": [{
                                "index": 0,
                                "id": call["id"],
                                "type": "function",
                                "function": {
                                    "name": call["name"],
                                    "arguments": json.dumps(call["arguments"], ensure_ascii=False)
                                }
                            }]
                        },
                        request_id=request_id,
                        model_name=model_id
                    )

                # Final chunk with finish_reason
                yield format_sse_chunk(
                    data_dict={},
                    request_id=request_id,
                    model_name=model_id,
                    finish_reason="tool_calls"
                )
            else:
                # No tool calls, just return the text
                # First chunk: send role and content
                delta_dict = {"role": "assistant"}
                if full_content:
                    delta_dict["content"] = full_content

                first_chunk = format_sse_chunk(
                    data_dict=delta_dict,
                    request_id=request_id,
                    model_name=model_id
                )
                logger.info(f"Streaming first chunk (no tools): {first_chunk[:200]}")
                yield first_chunk

                # Final chunk with finish_reason
                yield format_sse_chunk(
                    data_dict={},
                    request_id=request_id,
                    model_name=model_id,
                    finish_reason="stop"
                )

            yield "data: [DONE]\n\n"
            return


async def stream_passthrough(
    payload: Dict[str, Any],
    request_id: str
) -> AsyncGenerator[str, None]:
    """
    Stream response for models with native tool calling support.

    Passes through the response as-is.
    """
    model_id = payload.get("model", "unknown")
    gen = await call_poe_api(payload, stream=True)

    async for evt in gen:
        if evt["type"] == "error":
            yield format_sse_chunk(
                data_dict={"content": f"\n\n{evt['text']}"},
                request_id=request_id,
                model_name=model_id,
                finish_reason="error"
            )
            yield "data: [DONE]\n\n"
            return

        if evt["type"] == "chunk":
            data = evt["data"]
            # Pass through the SSE data as-is
            yield f"data: {json.dumps(data)}\n\n"

        if evt["type"] == "done":
            yield "data: [DONE]\n\n"
            return


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint with tool calling support.

    For models with native tool calling support: passes through
    For models without: translates tool calls via prompts
    """
    try:
        body = await request.body()
        data = json.loads(body.decode())

        model_id = data.get("model")
        if not model_id:
            raise HTTPException(status_code=400, detail="Missing 'model'")

        try:
            model_cfg = REGISTRY.get(model_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

        # Extract request parameters
        messages = data.get("messages", [])
        tools = data.get("tools", [])
        tool_choice = data.get("tool_choice")
        is_stream = bool(data.get("stream", False))

        # Debug: log message roles
        logger.debug(f"Received {len(messages)} messages with roles: {[m.get('role') for m in messages]}")

        # Sanitize messages
        sanitized_messages = sanitize_messages(messages)
        logger.debug(f"After sanitization: {len(sanitized_messages)} messages with roles: {[m.get('role') for m in sanitized_messages]}")

        # Determine if we need to translate tool calls
        needs_translation = should_translate_tools(model_cfg, bool(tools))

        if needs_translation:
            logger.info(f"Translating tool calls for model {model_id} (no native support)")
            if tool_choice:
                logger.info(f"Tool choice specified: {tool_choice}")

            # Inject tools into messages with tool_choice
            modified_messages = inject_tools_into_messages(sanitized_messages, tools, tool_choice)

            # Build payload WITHOUT tools/tool_choice (to avoid 400 error from Poe)
            payload = {
                "model": model_id,
                "messages": modified_messages,
                "stream": is_stream,
            }

            # Pass through other parameters (except tools/tool_choice)
            passthrough_fields = [
                "max_tokens", "max_completion_tokens",
                "top_p", "stop", "temperature", "n", "stream_options"
            ]
            for f in passthrough_fields:
                if f in data:
                    payload[f] = data[f]

            if is_stream:
                return StreamingResponse(
                    stream_with_tool_translation(payload, tools, request_id=str(uuid4())),
                    media_type="text/event-stream"
                )
            else:
                # Non-streaming with translation
                response = await call_poe_api(payload, stream=False)

                # Validate response structure
                if not response or not response.get("choices"):
                    logger.error("Malformed response from Poe API: missing choices")
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": {
                                "code": 502,
                                "type": "upstream_error",
                                "message": "Malformed response from upstream API",
                                "metadata": {}
                            }
                        }
                    )

                # Parse response for tool calls
                content = ""
                if response["choices"][0].get("message"):
                    content = response["choices"][0]["message"].get("content", "")

                # Handle empty responses
                if not content or not content.strip():
                    logger.warning("Received empty response from model in non-streaming mode")
                    # Return as-is, but ensure content is empty string not None
                    if "message" in response["choices"][0]:
                        response["choices"][0]["message"]["content"] = ""
                    return response

                tool_calls, remaining_text = parse_response_for_tool_calls(content, tools)

                if tool_calls:
                    logger.info(f"Detected {len(tool_calls)} tool call(s) in response")
                    response["choices"][0]["message"]["tool_calls"] = [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["arguments"], ensure_ascii=False)
                            }
                        }
                        for call in tool_calls
                    ]
                    # Set content to None per OpenAI spec (remaining_text is now always None when tool calls exist)
                    response["choices"][0]["message"]["content"] = remaining_text
                    response["choices"][0]["finish_reason"] = "tool_calls"

                return response
        else:
            # Native tool calling support or no tools - pass through
            if tools:
                logger.info(f"Using native tool calling for model {model_id}")

            # Build payload with tools (model supports them natively)
            payload = {
                "model": model_id,
                "messages": sanitized_messages,
                "stream": is_stream,
            }

            passthrough_fields = [
                "max_tokens", "max_completion_tokens",
                "top_p", "tools", "tool_choice", "parallel_tool_calls",
                "stop", "temperature", "n", "stream_options"
            ]
            for f in passthrough_fields:
                if f in data:
                    payload[f] = data[f]

            if is_stream:
                return StreamingResponse(
                    stream_passthrough(payload, request_id=str(uuid4())),
                    media_type="text/event-stream"
                )
            else:
                response = await call_poe_api(payload, stream=False)
                return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unhandled error: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=502,
            detail={
                "error": {
                    "code": 502,
                    "type": "upstream_error",
                    "message": str(e),
                    "metadata": {}
                }
            }
        )


@app.get("/v1/models")
async def list_models_endpoint():
    """List available models."""
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": int(time.time()), "owned_by": "poe"}
            for mid in REGISTRY.list_ids()
        ]
    }


if __name__ == "__main__":
    logger.info("Starting Tool-Calling Poe Proxy Server")
    if not os.getenv("POE_TOKEN") and not os.getenv("POE_API_KEY"):
        logger.error("FATAL: POE_TOKEN or POE_API_KEY environment variable not set. Exiting.")
        exit(1)
    else:
        logger.info(f"Available model ids: {REGISTRY.list_ids()}")
    uvicorn.run(app, host="0.0.0.0", port=8080, log_config=None)
