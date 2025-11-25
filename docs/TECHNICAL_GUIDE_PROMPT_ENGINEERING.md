# Technical Guide: LLM Prompt Engineering in AutoAgent

## Overview

This guide provides detailed technical documentation on how AutoAgent implements prompt engineering strategies to effectively guide LLM behavior. It covers the complete prompt construction pipeline, from static templates to dynamic context-aware instructions.

---

## 1. Prompt Architecture Layers

AutoAgent's prompt system consists of four hierarchical layers:

```
┌─────────────────────────────────────────────────────────────┐
│                    Layer 4: User Query                       │
│         Current user input and task description              │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                 Layer 3: Conversation History                │
│      Previous messages, tool calls, and their results        │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│              Layer 2: Few-Shot Examples                      │
│     Dynamic examples showing expected tool usage             │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│              Layer 1: System Instructions                    │
│        Agent identity, capabilities, and constraints         │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. System Instruction Patterns

### 2.1 Static vs Dynamic Instructions

**Static Instructions (Simple)**
```python
# Not recommended for complex agents
agent = Agent(
    name="Simple Agent",
    instructions="You are a helpful assistant."
)
```

**Dynamic Instructions (Recommended)**
```python
# Recommended: Context-aware instructions
def instructions(context_variables):
    code_env = context_variables.get("code_env", LocalEnv())
    user_name = context_variables.get("user_name", "User")

    return f"""You are a helpful programming assistant for {user_name}.
You are working in the folder: `{code_env.docker_workplace}`.

Available tools and their purposes:
1. `create_file` - Create new files with content
2. `read_file` - Read existing file contents
3. `execute_command` - Run shell commands

Constraints:
- Only access files within your working directory
- Always read files before modifying them
- Provide clear explanations for each action
"""

agent = Agent(
    name="Coding Agent",
    instructions=instructions  # Callable!
)
```

### 2.2 Instruction Structure Template

```python
def instructions(context_variables):
    env = context_variables.get("code_env")

    return f"""
[IDENTITY]
You are a {agent_role} assistant specialized in {domain}.

[ENVIRONMENT]
- Working directory: {env.docker_workplace}
- Available resources: {list_resources(context_variables)}

[CAPABILITIES]
Your available tools include:
1. {tool_1_name} - {tool_1_description}
2. {tool_2_name} - {tool_2_description}
...

[WORKFLOW]
For each task, follow this workflow:
1. Analyze the user's request
2. Plan the sequence of actions
3. Execute tools step by step
4. Verify results before proceeding

[CONSTRAINTS]
- {constraint_1}
- {constraint_2}

[COMPLETION]
When the task is complete, use `{completion_tool}` to signal completion.
"""
```

---

## 3. Capability Enumeration Patterns

### 3.1 Explicit Tool Documentation

```python
def instructions(context_variables):
    return """Your available capabilities include:

1. **File Operations**
   - `create_file(path, content)` - Create a new file with initial content
   - `write_file(path, content)` - Overwrite existing file
   - `read_file(file_path)` - Read file contents
   - `list_files(path)` - List directory contents

2. **Code Execution**
   - `run_python(code_path, cwd, env_vars)` - Execute Python scripts
   - `execute_command(command)` - Run shell commands

3. **Project Navigation**
   - `gen_code_tree_structure(directory)` - Generate directory tree
   - `terminal_page_up/down/to` - Navigate long outputs

Best Practices:
- Always use `run_python` for Python scripts, not `execute_command`
- Read files before modifying to preserve existing content
- Use absolute paths starting with '/'
"""
```

### 3.2 Conditional Capability Exposure

```python
def instructions(context_variables):
    base_instructions = "You are a helpful assistant."

    capabilities = []

    if context_variables.get("enable_web"):
        capabilities.append("- Web browsing: Use `browse_url` to access websites")

    if context_variables.get("enable_code_execution"):
        capabilities.append("- Code execution: Use `execute_command` for shell commands")

    if context_variables.get("enable_file_ops"):
        capabilities.append("- File operations: Use `read_file`, `write_file`, etc.")

    if capabilities:
        return base_instructions + "\n\nYour capabilities:\n" + "\n".join(capabilities)

    return base_instructions
```

---

## 4. Few-Shot Learning Implementation

### 4.1 Dynamic Example Generation

```python
def examples(context_variables):
    working_dir = context_variables.get("working_dir", "workplace")
    examples_list = []

    # Example 1: User request
    examples_list.extend(make_message('user',
        "Create a simple Flask web app that displays 'Hello World'"))

    # Example 2: Assistant reasoning
    examples_list.extend(make_message('assistant',
        "I'll create a Flask application. Let me first create the app.py file."))

    # Example 3: Tool call with dynamic path
    examples_list.extend(make_tool_message(
        create_file,
        {'path': f"/{working_dir}/app.py", 'content': '''
from flask import Flask
app = Flask(__name__)

@app.route('/')
def hello():
    return 'Hello World!'

if __name__ == '__main__':
    app.run(port=5000)
'''},
        f"File created at: /{working_dir}/app.py"
    ))

    # Example 4: Follow-up action
    examples_list.extend(make_message('assistant',
        "Now let me run the application to verify it works."))

    # Example 5: Execution with error
    examples_list.extend(make_tool_message(
        run_python,
        {'code_path': f"/{working_dir}/app.py"},
        "ModuleNotFoundError: No module named 'flask'"
    ))

    # Example 6: Error handling
    examples_list.extend(make_message('assistant',
        "Flask is not installed. Let me install it first."))

    examples_list.extend(make_tool_message(
        execute_command,
        {'command': 'pip install flask'},
        "Successfully installed flask-3.0.3"
    ))

    # Example 7: Success
    examples_list.extend(make_message('assistant',
        "Flask installed. Now let me run the application again."))

    examples_list.extend(make_tool_message(
        run_python,
        {'code_path': f"/{working_dir}/app.py"},
        "* Running on http://127.0.0.1:5000"
    ))

    examples_list.extend(make_message('assistant',
        "The Flask application is now running on port 5000."))

    return examples_list
```

### 4.2 Message Construction Utilities

```python
# From: autoagent/util.py

def make_message(role: str, content: str):
    """Create a simple message."""
    return [{'role': role, 'content': content}]

def make_tool_message(tool_func: Callable, args: dict, tool_content: str) -> List[Dict]:
    """Create tool call and response message pair."""
    tool_calls = [{
        "type": "function",
        "function": {
            "name": tool_func.__name__,
            "arguments": json.dumps(args)
        },
        "id": str(uuid.uuid4()).replace('-', '')[:9]
    }]

    return [
        {'role': 'assistant', 'tool_calls': tool_calls},
        {'role': 'tool', 'content': tool_content, 'name': tool_func.__name__,
         'tool_call_id': tool_calls[0]['id']}
    ]
```

---

## 5. Non-Function Calling Mode

### 5.1 XML-Based Function Call Format

For models without native function calling, AutoAgent uses XML syntax:

```
If you choose to call a function ONLY reply in the following format:

<function=function_name>
<parameter=param1>value1</parameter>
<parameter=param2>
Multi-line
value
</parameter>
</function>
```

### 5.2 Tool Description Conversion

```python
def convert_tools_to_description(tools: list[dict]) -> str:
    """Convert JSON tool schemas to human-readable descriptions."""
    ret = ''
    for i, tool in enumerate(tools):
        fn = tool['function']
        ret += f"---- BEGIN FUNCTION #{i+1}: {fn['name']} ----\n"
        ret += f"Description: {fn['description']}\n"

        if 'parameters' in fn:
            ret += 'Parameters:\n'
            properties = fn['parameters'].get('properties', {})
            required_params = set(fn['parameters'].get('required', []))

            for j, (param_name, param_info) in enumerate(properties.items()):
                is_required = param_name in required_params
                param_status = 'required' if is_required else 'optional'
                param_type = param_info.get('type', 'string')
                desc = param_info.get('description', 'No description')

                # Handle enum values
                if 'enum' in param_info:
                    enum_values = ', '.join(f'`{v}`' for v in param_info['enum'])
                    desc += f'\nAllowed values: [{enum_values}]'

                ret += f'  ({j+1}) {param_name} ({param_type}, {param_status}): {desc}\n'

        ret += f'---- END FUNCTION #{i+1} ----\n'

    return ret
```

### 5.3 Parsing XML Function Calls

```python
# Regular expressions for parsing
FN_REGEX_PATTERN = r'<function=([^>]+)>\n(.*?)</function>'
FN_PARAM_REGEX_PATTERN = r'<parameter=([^>]+)>(.*?)</parameter>'

def parse_function_call(content: str, tools: list) -> dict:
    """Parse XML function call from model output."""
    fn_match = re.search(FN_REGEX_PATTERN, content, re.DOTALL)

    if fn_match:
        fn_name = fn_match.group(1)
        fn_body = fn_match.group(2)

        # Validate function exists
        matching_tool = next(
            (t['function'] for t in tools if t['function']['name'] == fn_name),
            None
        )
        if not matching_tool:
            raise FunctionCallValidationError(f"Function '{fn_name}' not found")

        # Parse parameters
        param_matches = re.finditer(FN_PARAM_REGEX_PATTERN, fn_body, re.DOTALL)
        params = {}
        for match in param_matches:
            param_name = match.group(1)
            param_value = match.group(2).strip()
            params[param_name] = param_value

        return {
            'function': {'name': fn_name, 'arguments': json.dumps(params)},
            'type': 'function',
            'id': f'toolu_{uuid.uuid4().hex[:8]}'
        }

    return None
```

---

## 6. Prompt Injection Protection

### 6.1 Context Variable Hiding

```python
# From: autoagent/core.py

__CTX_VARS_NAME__ = "context_variables"

# In get_chat_completion():
for tool in tools:
    params = tool["function"]["parameters"]
    # Remove context_variables from visible parameters
    params["properties"].pop(__CTX_VARS_NAME__, None)
    if __CTX_VARS_NAME__ in params["required"]:
        params["required"].remove(__CTX_VARS_NAME__)
```

### 6.2 Input Sanitization

```python
def sanitize_user_input(user_input: str) -> str:
    """Basic input sanitization."""
    # Remove potential injection patterns
    dangerous_patterns = [
        r'<function=',
        r'</function>',
        r'SYSTEM:',
        r'\[INST\]',
    ]

    sanitized = user_input
    for pattern in dangerous_patterns:
        sanitized = re.sub(pattern, '', sanitized, flags=re.IGNORECASE)

    return sanitized
```

---

## 7. Multi-Agent Prompt Design

### 7.1 Triage Agent Instructions

```python
def get_triage_instructions(agents: dict):
    agent_descriptions = "\n".join([
        f"- `transfer_to_{name.lower().replace(' ', '_')}`: {agent.instructions[:100]}..."
        for name, agent in agents.items()
    ])

    return f"""You are a task routing assistant. Your job is to analyze user requests
and transfer them to the most appropriate specialized agent.

Available agents:
{agent_descriptions}

Decision Guidelines:
1. For file reading/browsing tasks -> File Surfer Agent
2. For web browsing tasks -> Web Surfer Agent
3. For coding/programming tasks -> Coding Agent

Always provide a clear sub-task description when transferring.
Continue transferring until the task is fully resolved.
"""
```

### 7.2 Sub-Agent Transfer Back

```python
def get_sub_agent_instructions(context_variables):
    return f"""...[main instructions]...

[IMPORTANT - Task Completion]
When you have completed your sub-task:
1. Summarize what was accomplished
2. Use `transfer_back_to_triage_agent(task_status)` to report back
3. The status should clearly describe:
   - What was done
   - What results were achieved
   - Any issues encountered
"""
```

---

## 8. Debugging and Testing Prompts

### 8.1 Prompt Inspection

```python
def debug_prompt_construction(agent, history, context_variables):
    """Debug helper to inspect final prompt."""

    # Generate instructions
    if callable(agent.instructions):
        instructions = agent.instructions(context_variables)
    else:
        instructions = agent.instructions

    # Generate examples
    if agent.examples:
        if callable(agent.examples):
            examples = agent.examples(context_variables)
        else:
            examples = agent.examples
    else:
        examples = []

    # Final message array
    messages = [{"role": "system", "content": instructions}] + examples + history

    print("=" * 50)
    print("PROMPT DEBUG")
    print("=" * 50)
    print(f"System prompt length: {len(instructions)} chars")
    print(f"Number of examples: {len(examples)}")
    print(f"History length: {len(history)}")
    print(f"Total messages: {len(messages)}")
    print("=" * 50)

    return messages
```

### 8.2 Prompt Testing Framework

```python
def test_prompt_response(agent, test_cases):
    """Test agent prompts with predefined scenarios."""

    results = []
    for case in test_cases:
        context_variables = case.get("context", {})
        user_message = case["user_message"]
        expected_tool = case.get("expected_tool")

        # Run single turn
        response = chain.run(
            agent=agent,
            messages=[{"role": "user", "content": user_message}],
            context_variables=context_variables,
            max_turns=1
        )

        # Check if expected tool was called
        tool_calls = response.messages[0].get("tool_calls", [])
        actual_tool = tool_calls[0]["function"]["name"] if tool_calls else None

        results.append({
            "case": case["name"],
            "passed": actual_tool == expected_tool,
            "expected": expected_tool,
            "actual": actual_tool
        })

    return results
```

---

## 9. Best Practices Checklist

### Prompt Design
- [ ] Use callable instructions for dynamic content
- [ ] Include environment context (working directory, available resources)
- [ ] Enumerate capabilities explicitly
- [ ] Define clear constraints and boundaries
- [ ] Specify task completion criteria

### Few-Shot Examples
- [ ] Use dynamic paths from context_variables
- [ ] Include error handling scenarios
- [ ] Show multi-turn interactions
- [ ] Demonstrate proper tool usage

### Security
- [ ] Hide internal context_variables from LLM
- [ ] Validate tool existence before execution
- [ ] Sanitize user inputs when necessary
- [ ] Use isolated execution environments

### Testing
- [ ] Test prompts with edge cases
- [ ] Verify tool call generation
- [ ] Check context variable injection
- [ ] Validate multi-agent transitions

---

*Document Version: 1.0*
*Technical Guide for AutoAgent Prompt Engineering*
