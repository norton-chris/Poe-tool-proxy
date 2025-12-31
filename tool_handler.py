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
    modified_messages = list(messages)  # Create a copy

    # Check if first message is a system message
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

    # Build set of valid tool names
    valid_tool_names = set()
    for tool in tools:
        if tool.get("type") == "function":
            func = tool.get("function", {})
            if func.get("name"):
                valid_tool_names.add(func["name"])

    # Try to find JSON objects in the response
    # Look for {"tool_calls": [...]} pattern
    tool_call_pattern = r'\{[\s\n]*"tool_calls"[\s\n]*:[\s\n]*\[.*?\][\s\n]*\}'

    matches = list(re.finditer(tool_call_pattern, content, re.DOTALL))

    for match in matches:
        json_str = match.group(0)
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
                # Extract text before/after the tool call JSON
                text_before = content[:match.start()].strip()
                text_after = content[match.end():].strip()
                remaining_text = f"{text_before} {text_after}".strip() or None

                return validated_calls, remaining_text

        except json.JSONDecodeError:
            continue

    # No valid tool calls found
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
