# Changelog

## [Unreleased] - 2025-12-28

### Fixed
- **Critical Fix #1 - tool_choice support**: Added support for `tool_choice` parameter in tool translation
  - Previously, when using models without native tool calling support (e.g., minimax-m2.1, DeepSeek-V3), the `tool_choice` parameter was being ignored
  - This caused issues with Roo Code and other clients that use `tool_choice="required"` to enforce tool usage
  - The proxy now properly handles:
    - `tool_choice="required"`: Instructs the model it MUST call at least one tool
    - `tool_choice={"type": "function", "function": {"name": "tool_name"}}`: Instructs the model it MUST call a specific tool
    - `tool_choice="auto"` or no tool_choice: Model decides whether to use tools (default behavior)

- **Critical Fix #2 - Missing role in streaming responses**: Fixed "No assistant messages" error in Roo Code
  - The first chunk in streaming mode was missing the required `role: "assistant"` field in the delta
  - According to OpenAI's SSE spec, the first chunk MUST include the assistant role
  - This caused Roo Code and other clients to reject responses with "The model returned no assistant messages"
  - Fixed by ensuring the first streaming chunk always includes `role: "assistant"` in the delta

### Implementation Details
- Modified `tool_handler.py`:
  - Updated `create_tool_calling_system_message()` to accept `tool_choice` parameter
  - When `tool_choice="required"`, adds prominent "CRITICAL REQUIREMENT" instruction at the top of the system message
  - Updated `inject_tools_into_messages()` to pass through `tool_choice`
- Modified `proxy.py`:
  - Extracts `tool_choice` from incoming requests
  - Passes `tool_choice` to tool injection logic
  - Logs when tool_choice is specified for debugging

### Testing
- Added 4 new test cases for tool_choice functionality:
  - `test_create_system_message_with_required_tool_choice`
  - `test_create_system_message_with_specific_function_choice`
  - `test_create_system_message_with_auto_tool_choice`
  - `test_inject_tools_with_required_choice`
- All 19 tests pass (15 original + 4 new)

### Known Limitations
- The effectiveness of `tool_choice="required"` depends on the model's ability to follow instructions
- Some models may still decline to call tools if the user query is completely unrelated to available tools
- For best results, ensure the available tools are relevant to potential user queries

### Upgrade Notes
- No breaking changes
- Existing deployments will automatically benefit from this fix after rebuilding the Docker container
- To rebuild: `docker compose build tool-poe-proxy && docker compose restart tool-poe-proxy`
