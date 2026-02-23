"""
Tool calling translation for models that don't natively support it.

Converts OpenAI tool calling format to/from prompt-based tool calling.
"""
import json
import re
from typing import List, Dict, Any, Optional, Tuple, Union
from uuid import uuid4
import logging

logger = logging.getLogger(__name__)


def convert_tools_to_xml(tools: List[Dict[str, Any]]) -> str:
    """
    Convert OpenAI tool definitions to XML format for injection into prompts.

    Args:
        tools: List of tool definitions in OpenAI format

    Returns:
        XML string describing the tools
    """
    xml_parts = ["<tools>"]

    for tool in tools:
        if tool.get("type") != "function":
            continue

        func = tool.get("function", {})
        name = func.get("name", "")
        description = func.get("description", "")
        parameters = func.get("parameters", {})

        xml_parts.append(f'  <tool name="{name}">')
        xml_parts.append(f'    <description>{description}</description>')

        # Parse parameters
        if parameters and parameters.get("type") == "object":
            properties = parameters.get("properties", {})
            required = parameters.get("required", [])

            if properties:
                xml_parts.append('    <parameters>')
                for param_name, param_info in properties.items():
                    param_type = param_info.get("type", "string")
                    param_desc = param_info.get("description", "")
                    is_required = param_name in required

                    xml_parts.append(
                        f'      <parameter name="{param_name}" type="{param_type}" '
                        f'required="{str(is_required).lower()}">'
                    )
                    xml_parts.append(f'        {param_desc}')
                    xml_parts.append('      </parameter>')
                xml_parts.append('    </parameters>')

        xml_parts.append('  </tool>')

    xml_parts.append('</tools>')
    return '\n'.join(xml_parts)


def create_tool_calling_system_message(
    tools: List[Dict[str, Any]],
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
) -> str:
    """
    Create a system message that instructs the model how to use tools.

    Args:
        tools: List of tool definitions in OpenAI format
        tool_choice: Optional tool choice directive ("auto", "required", or specific function)

    Returns:
        System message content with tool definitions and instructions
    """
    tools_xml = convert_tools_to_xml(tools)

    # Handle tool_choice parameter - put requirement at the TOP for maximum visibility
    requirement = ""
    if tool_choice == "required":
        requirement = """**CRITICAL REQUIREMENT: You MUST call at least one of the tools below for this request.**
**Do NOT respond with plain text only. You are REQUIRED to use a tool.**

"""
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        # Specific function required
        func_name = tool_choice.get("function", {}).get("name")
        if func_name:
            requirement = f"""**CRITICAL REQUIREMENT: You MUST call the '{func_name}' tool for this request.**
**You are REQUIRED to use this specific tool. Do not respond without calling it.**

"""

    # Base instruction
    instruction = requirement + """You have access to the following tools:

{tools_xml}

To call one or more tools, respond with a JSON object in this EXACT format:
{{
  "tool_calls": [
    {{
      "id": "call_1",
      "name": "tool_name",
      "arguments": {{"param1": "value1", "param2": "value2"}}
    }}
  ]
}}

Important guidelines:
- You can call multiple tools in one response by including multiple objects in the tool_calls array
- Each tool call must have a unique id (e.g., "call_1", "call_2", etc.)
- The arguments must be a valid JSON object matching the tool's parameter schema
- Only call tools that are defined above"""

    # Add optional text instruction only if not required
    if not requirement:
        instruction += "\n- If you don't need to call any tools, respond normally with text"

    instruction += """

Example of calling a single tool:
{{"tool_calls": [{{"id": "call_1", "name": "get_weather", "arguments": {{"location": "San Francisco"}}}}]}}

Example of calling multiple tools:
{{"tool_calls": [{{"id": "call_1", "name": "get_weather", "arguments": {{"location": "SF"}}}}, {{"id": "call_2", "name": "get_time", "arguments": {{"timezone": "PST"}}}}]}}
"""

    return instruction.format(tools_xml=tools_xml)


def inject_tools_into_messages(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """
    Inject tool definitions into the message list.

    If there's already a system message, prepend tool instructions to it.
    Otherwise, create a new system message at the beginning.

    For models without native tool support, also converts any assistant messages
    with tool_calls and tool result messages back to text format.

    Args:
        messages: Original message list
        tools: Tool definitions
        tool_choice: Optional tool choice directive

    Returns:
        Modified message list with tool instructions
    """
    if not tools:
        return messages

    tool_instruction = create_tool_calling_system_message(tools, tool_choice)
    modified_messages = []

    # First pass: convert tool calls and results back to text for non-supporting models
    for i, msg in enumerate(messages):
        role = msg.get("role", "")

        # Convert assistant messages with tool_calls to JSON format
        if role == "assistant" and "tool_calls" in msg:
            logger.debug(f"Converting assistant message with {len(msg['tool_calls'])} tool_calls to text format")
            tool_calls = msg["tool_calls"]
            # Convert tool_calls to the JSON array format
            tool_calls_array = []
            for tc in tool_calls:
                # Handle both OpenAI format and our internal format
                if "function" in tc:
                    # OpenAI format: {"id": "...", "type": "function", "function": {"name": "...", "arguments": "{...}"}}
                    func = tc["function"]
                    try:
                        arguments = json.loads(func["arguments"]) if isinstance(func["arguments"], str) else func["arguments"]
                    except:
                        arguments = {}
                    tool_calls_array.append({
                        "id": tc["id"],
                        "name": func["name"],
                        "arguments": arguments
                    })
                else:
                    # Our internal format: {"id": "...", "name": "...", "arguments": {...}}
                    tool_calls_array.append(tc)

            # Convert to JSON text (trying both formats - XML wrapper and plain JSON)
            tool_call_json = json.dumps({"tool_calls": tool_calls_array}, ensure_ascii=False, indent=2)

            # Combine existing content (if any) with tool calls
            existing_content = msg.get("content", "")
            if existing_content:
                combined_content = f"{existing_content}\n\n{tool_call_json}"
            else:
                combined_content = tool_call_json

            modified_messages.append({
                "role": "assistant",
                "content": combined_content
            })

        # Convert tool result messages to user messages
        elif role == "tool":
            tool_name = msg.get("name", "unknown_tool")
            tool_result = msg.get("content", "")
            logger.debug(f"Converting tool result message (tool={tool_name}) to user message")
            modified_messages.append({
                "role": "user",
                "content": f"[Tool {tool_name} returned: {tool_result}]"
            })

        else:
            # Keep other messages as-is
            modified_messages.append(msg)

    # Second pass: inject tool instructions into system message
    if modified_messages and modified_messages[0].get("role") == "system":
        # Prepend tool instructions to existing system message
        existing_content = modified_messages[0].get("content", "")
        modified_messages[0] = {
            "role": "system",
            "content": f"{tool_instruction}\n\n{existing_content}"
        }
    else:
        # Insert new system message at the beginning
        modified_messages.insert(0, {
            "role": "system",
            "content": tool_instruction
        })

    return modified_messages


def parse_response_for_tool_calls(
    content: str,
    tools: List[Dict[str, Any]]
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """
    Parse model response for tool calls.

    Looks for JSON objects matching the tool call format and validates them.

    Args:
        content: Model response content
        tools: Available tool definitions (for validation)

    Returns:
        Tuple of (tool_calls, remaining_text)
        - tool_calls: List of tool call dicts if found, None otherwise
        - remaining_text: Any text content that's not part of tool calls
    """
    if not content:
        return None, content

    # Debug logging
    logger.debug(f"Parsing response content (first 200 chars): {content[:200]}")
    logger.debug(f"Looking for tool_calls pattern in content of length {len(content)}")

    # Build set of valid tool names
    valid_tool_names = set()
    for tool in tools:
        if tool.get("type") == "function":
            func = tool.get("function", {})
            if func.get("name"):
                valid_tool_names.add(func["name"])

    # Try to extract tool calls from XML format first: <tool_calls>[...]</tool_calls>
    xml_match = re.search(r'<tool_calls>\s*(\[.*?\])\s*</tool_calls>', content, re.DOTALL)
    if xml_match:
        logger.debug("Found XML-wrapped tool_calls")
        try:
            tool_calls_data = json.loads(xml_match.group(1))
            if isinstance(tool_calls_data, list) and tool_calls_data:
                # Validate tool calls
                validated_calls = []
                for call in tool_calls_data:
                    if not isinstance(call, dict):
                        continue

                    name = call.get("name")
                    if not name or name not in valid_tool_names:
                        logger.warning(f"Invalid tool name in XML response: {name}")
                        continue

                    # Ensure we have an id
                    call_id = call.get("id")
                    if not call_id:
                        call_id = f"call_{uuid4().hex[:8]}"

                    # Ensure arguments is a dict
                    arguments = call.get("arguments", {})
                    if not isinstance(arguments, dict):
                        try:
                            arguments = json.loads(arguments) if isinstance(arguments, str) else {}
                        except:
                            arguments = {}

                    validated_calls.append({
                        "id": call_id,
                        "name": name,
                        "arguments": arguments
                    })

                if validated_calls:
                    # When tool calls are detected, strip ALL text per OpenAI spec
                    # (content should be null when finish_reason is "tool_calls")
                    logger.debug(f"Successfully parsed {len(validated_calls)} tool call(s) from XML")
                    logger.debug("Stripping all text content per OpenAI spec (content=null for tool_calls)")
                    return validated_calls, None
        except json.JSONDecodeError as e:
            logger.debug(f"Failed to parse XML tool_calls array: {e}")

    # Try to find JSON objects in the response
    # Look for {"tool_calls": [...]} pattern using regex for flexible whitespace
    # This handles any amount of whitespace/newlines between { and "tool_calls"

    import re as regex_module

    # Use regex to find {"tool_calls" with flexible whitespace
    # Pattern: { followed by optional whitespace, then "tool_calls"
    pattern = r'\{\s*"tool_calls"'

    search_start = 0
    for match in regex_module.finditer(pattern, content):
        start_idx = match.start()
        logger.debug(f"Found potential tool_calls JSON at index {start_idx}")

        # Use brace matching to find the end of the JSON object
        brace_count = 0
        end_idx = start_idx
        in_string = False
        escape_next = False

        for i, char in enumerate(content[start_idx:]):
            if escape_next:
                escape_next = False
                continue

            if char == '\\':
                escape_next = True
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                continue

            if not in_string:
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = start_idx + i + 1
                        break

        if end_idx > start_idx:
            json_str = content[start_idx:end_idx]
        else:
            # Couldn't find matching brace, skip
            search_start = start_idx + 1
            continue

        try:
            data = json.loads(json_str)
            tool_calls_data = data.get("tool_calls", [])

            if not isinstance(tool_calls_data, list) or not tool_calls_data:
                continue

            # Validate tool calls
            validated_calls = []
            for call in tool_calls_data:
                if not isinstance(call, dict):
                    continue

                name = call.get("name")
                if not name or name not in valid_tool_names:
                    logger.warning(f"Invalid tool name in response: {name}")
                    continue

                # Ensure we have an id
                call_id = call.get("id")
                if not call_id:
                    call_id = f"call_{uuid4().hex[:8]}"

                # Ensure arguments is a dict
                arguments = call.get("arguments", {})
                if not isinstance(arguments, dict):
                    try:
                        # Try to parse if it's a string
                        arguments = json.loads(arguments) if isinstance(arguments, str) else {}
                    except:
                        arguments = {}

                validated_calls.append({
                    "id": call_id,
                    "name": name,
                    "arguments": arguments
                })

            if validated_calls:
                # When tool calls are detected, strip ALL text per OpenAI spec
                # (content should be null when finish_reason is "tool_calls")
                logger.debug(f"Successfully parsed {len(validated_calls)} tool call(s) from JSON")
                logger.debug("Stripping all text content per OpenAI spec (content=null for tool_calls)")
                return validated_calls, None

        except json.JSONDecodeError as e:
            logger.debug(f"JSON decode error at position {start_idx}: {e}")

        # Move to next potential match
        search_start = start_idx + 1

    # No valid tool calls found
    logger.debug("No valid tool calls found in response")
    return None, content


def convert_to_openai_tool_response(
    tool_calls: Optional[List[Dict[str, Any]]],
    text_content: Optional[str],
    request_id: str,
    model_name: str,
    finish_reason: str = "stop"
) -> Dict[str, Any]:
    """
    Convert parsed tool calls to OpenAI chat completion format.

    Args:
        tool_calls: Parsed tool calls (if any)
        text_content: Text content (if any)
        request_id: Request ID
        model_name: Model name
        finish_reason: Finish reason ("stop" or "tool_calls")

    Returns:
        OpenAI-format chat completion response
    """
    import time

    message: Dict[str, Any] = {"role": "assistant"}

    if tool_calls:
        # Format tool calls in OpenAI format
        formatted_calls = []
        for call in tool_calls:
            formatted_calls.append({
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"], ensure_ascii=False)
                }
            })

        message["tool_calls"] = formatted_calls
        message["content"] = text_content  # Can be None or text
        finish_reason = "tool_calls"
    else:
        message["content"] = text_content or ""
        finish_reason = "stop"

    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        }
    }


def should_translate_tools(
    model_config: Dict[str, Any],
    has_tools: bool
) -> bool:
    """
    Determine if tool translation is needed for this model.

    Args:
        model_config: Model configuration dict
        has_tools: Whether the request includes tools

    Returns:
        True if translation needed, False if native support or no tools
    """
    if not has_tools:
        return False

    # Check if model has native tool calling support
    has_native_support = model_config.get("tool_calling_support", False)

    return not has_native_support
