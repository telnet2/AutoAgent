# AutoAgent: A Comprehensive White Paper on LLM Agent Architecture

## Executive Summary

AutoAgent is a sophisticated LLM-powered autonomous agent framework that enables intelligent task execution through carefully engineered prompts, context management, and tool orchestration. This white paper provides an in-depth technical analysis of the framework's core architectural components, focusing on three critical pillars: **LLM Prompt Engineering**, **Context Engineering**, and **Tool Management & Execution**.

The framework demonstrates a production-ready approach to building autonomous agents that can dynamically create tools, switch between specialized sub-agents, and execute complex multi-step tasks while maintaining coherent conversation state.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Architecture Overview](#2-architecture-overview)
3. [LLM Prompt Engineering](#3-llm-prompt-engineering)
4. [Context Engineering](#4-context-engineering)
5. [Tool Management & Execution](#5-tool-management--execution)
6. [Agent Orchestration](#6-agent-orchestration)
7. [Execution Environments](#7-execution-environments)
8. [Best Practices & Design Patterns](#8-best-practices--design-patterns)
9. [Conclusion](#9-conclusion)

---

## 1. Introduction

### 1.1 Problem Statement

Building reliable LLM agents requires solving several complex challenges:

1. **Prompt Engineering**: Crafting instructions that consistently guide LLM behavior
2. **Context Management**: Efficiently managing limited context windows while preserving essential information
3. **Tool Integration**: Seamlessly converting between natural language and structured function calls
4. **Execution Safety**: Isolating code execution while maintaining system integrity
5. **Agent Coordination**: Orchestrating multiple specialized agents for complex tasks

### 1.2 AutoAgent's Approach

AutoAgent addresses these challenges through a modular, extensible architecture that separates concerns while maintaining tight integration between components. The framework supports:

- **Multiple LLM Providers**: OpenAI GPT, Anthropic Claude, Google Gemini, DeepSeek, and more
- **Dual Function Calling Modes**: Native function calling and XML-based fallback for unsupported models
- **Dynamic Agent Creation**: Meta-agents that can create new tools and agents at runtime
- **Isolated Execution**: Docker-based sandboxing for secure code execution

---

## 2. Architecture Overview

### 2.1 Core Components

```
AutoAgent Architecture
======================

┌─────────────────────────────────────────────────────────────────┐
│                         MetaChain Core                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │   Agent     │  │   Message   │  │     Tool Registry       │ │
│  │ Definition  │  │   History   │  │  (Tools, Agents, etc.)  │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    LLM Communication Layer                       │
│  ┌─────────────────────┐    ┌─────────────────────────────────┐ │
│  │  Function Calling   │    │   Non-Function Calling Mode     │ │
│  │  (Native Support)   │    │   (XML-based Conversion)        │ │
│  └─────────────────────┘    └─────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Execution Layer                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │  DockerEnv  │  │  LocalEnv   │  │     BrowserEnv          │ │
│  │ (Isolated)  │  │  (Direct)   │  │   (Web Automation)      │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Data Flow

```
User Query
    │
    ▼
┌───────────────────┐
│  System Triage    │◄─────────────────────────────┐
│     Agent         │                              │
└───────────────────┘                              │
    │                                              │
    ▼                                              │
┌───────────────────┐                              │
│  Build Messages   │  System Prompt + History     │
│  + Tool Schemas   │  + Examples + Tools          │
└───────────────────┘                              │
    │                                              │
    ▼                                              │
┌───────────────────┐                              │
│   LLM API Call    │  (Function Calling or XML)   │
└───────────────────┘                              │
    │                                              │
    ▼                                              │
┌───────────────────┐                              │
│  Handle Response  │                              │
│  Execute Tools    │──────────────────────────────┘
└───────────────────┘  (Loop until termination)
    │
    ▼
┌───────────────────┐
│   Final Result    │
└───────────────────┘
```

---

## 3. LLM Prompt Engineering

### 3.1 System Prompt Architecture

AutoAgent employs a sophisticated prompt engineering strategy with multiple layers:

#### 3.1.1 Dynamic Instruction Generation

System prompts are not static strings but **callable functions** that generate context-aware instructions:

```python
# From: autoagent/agents/system_agent/programming_agent.py

def instructions(context_variables):
    code_env: Union[DockerEnv, LocalEnv] = context_variables.get("code_env", LocalEnv())
    return f"""You are a helpful programming assistant that can write and execute code.
You are working in the folder: `{code_env.docker_workplace}`, and you can only access
the files in this folder.

Your can leverage your capabilities by using the specific functions listed below:

1. Creating project structures based on the user requirement using function `create_directory`.
2. Writing clean, efficient, and well-documented code using function `create_file` and `write_file`.
3. You must run python scripts using function `run_python` rather than using the `execute_command` function.
...
"""
```

**Key Design Patterns:**

1. **Environment-Aware**: Prompts dynamically include the current working directory
2. **Capability Enumeration**: Explicit listing of available tools and their purposes
3. **Behavioral Constraints**: Clear rules about what the agent can and cannot do
4. **Exit Conditions**: Instructions for task completion and handoff

#### 3.1.2 Hierarchical Agent Instructions

The System Triage Agent demonstrates hierarchical prompt design:

```python
# From: autoagent/agents/system_agent/system_triage_agent.py

instructions = f"""You are a helpful assistant that can help the user with their request.
Based on the state of solving user's task, your responsibility is to determine which agent
is best suited to handle the user's request under the current context, and transfer the
conversation to that agent.

There are three agents you can transfer to:
1. use `transfer_to_filesurfer_agent` to transfer to {filesurfer_agent.name}
2. use `transfer_to_websurfer_agent` to transfer to {websurfer_agent.name}
3. use `transfer_to_coding_agent` to transfer to {coding_agent.name}
"""
```

### 3.2 Few-Shot Learning with Dynamic Examples

AutoAgent implements in-context learning through dynamic example generation:

```python
# From: autoagent/agents/system_agent/programming_agent.py

def examples(context_variables):
    working_dir = context_variables.get("working_dir", None)
    examples_list = []

    # User query example
    examples_list.extend(make_message('user',
        "Create a list of numbers from 1 to 10, and display them in a web page at port 5000."))

    # Assistant reasoning
    examples_list.extend(make_message('assistant',
        "I should first use create_file to write the python code into a file named 'app.py'"))

    # Tool call example with dynamic path
    examples_list.extend(make_tool_message(create_file, {
        'path': f"/{working_dir}/app.py",
        'content': """from flask import Flask..."""
    }, f"File created at: /{working_dir}/app.py"))

    # Continue with more examples showing error handling, recovery, etc.
    return examples_list
```

**Design Principles:**

1. **Context-Dependent Paths**: Examples use dynamic paths from `context_variables`
2. **Multi-Turn Demonstrations**: Show complete task flows including errors and recovery
3. **Tool Call Format**: Examples include properly formatted tool calls and responses
4. **Realistic Scenarios**: Examples cover common patterns like dependency installation

### 3.3 Non-Function Calling Prompt Engineering

For models without native function calling, AutoAgent uses XML-based prompts:

```python
# From: autoagent/fn_call_converter.py

SYSTEM_PROMPT_SUFFIX_TEMPLATE = """
You have access to the following functions:

{description}

If you choose to call a function ONLY reply in the following format with NO suffix:

<function=example_function_name>
<parameter=example_parameter_1>value_1</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format, start with <function= and end with </function>
- Required parameters MUST be specified
- Only call one function at a time
- You may provide optional reasoning for your function call in natural language BEFORE the function call
"""
```

The system converts tool definitions to human-readable descriptions:

```python
def convert_tools_to_description(tools: list[dict]) -> str:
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
                desc = param_info.get('description', 'No description provided')

                ret += f'  ({j+1}) {param_name} ({param_type}, {param_status}): {desc}\n'

        ret += f'---- END FUNCTION #{i+1} ----\n'
    return ret
```

### 3.4 In-Context Learning Examples for Non-Function Calling

The framework includes comprehensive in-context learning examples:

```python
IN_CONTEXT_LEARNING_EXAMPLE_PREFIX = """
Here's a running example of how to perform a task with the provided tools.

--------------------- START OF EXAMPLE ---------------------

USER: Create a list of numbers from 1 to 10, and display them in a web page at port 5000.

ASSISTANT: Sure! Let me first check the current directory:
<function=execute_bash>
<parameter=command>pwd && ls</parameter>
</function>

USER: EXECUTION RESULT of [execute_bash]:
/workspace
openhands@runtime:~/workspace$

ASSISTANT: There is no `app.py` file in the current directory. Let me create a Python file:
<function=str_replace_editor>
<parameter=command>create</parameter>
<parameter=path>/workspace/app.py</parameter>
<parameter=file_text>
from flask import Flask
app = Flask(__name__)
...
</parameter>
</function>

--------------------- END OF EXAMPLE ---------------------
"""
```

---

## 4. Context Engineering

### 4.1 Context Variable Management

AutoAgent uses a `context_variables` dictionary to maintain state across tool calls:

```python
# From: autoagent/core.py

__CTX_VARS_NAME__ = "context_variables"

def get_chat_completion(self, agent, history, context_variables, ...):
    # Convert to defaultdict to handle missing keys gracefully
    context_variables = defaultdict(str, context_variables)

    # Dynamic instruction generation with context
    instructions = (
        agent.instructions(context_variables)
        if callable(agent.instructions)
        else agent.instructions
    )
```

**Context Variables Typical Contents:**

```python
context_variables = {
    "code_env": DockerEnv(...),      # Execution environment
    "web_env": BrowserEnv(...),      # Browser automation environment
    "working_dir": "workplace",       # Current working directory
    "task_description": "...",        # Original user task
    # ... additional state
}
```

### 4.2 Context Variable Hiding

A critical security feature is hiding `context_variables` from the LLM:

```python
# From: autoagent/core.py

# hide context_variables from model
for tool in tools:
    params = tool["function"]["parameters"]
    params["properties"].pop(__CTX_VARS_NAME__, None)
    if __CTX_VARS_NAME__ in params["required"]:
        params["required"].remove(__CTX_VARS_NAME__)
```

This ensures:
1. **Security**: Internal state is not exposed to the model
2. **Clean Interface**: Model only sees relevant parameters
3. **Injection Protection**: Prevents prompt injection via context manipulation

### 4.3 Message History Management

#### 4.3.1 Message Construction

```python
# From: autoagent/core.py

def get_chat_completion(self, agent, history, context_variables, ...):
    # Prepend examples if available
    if agent.examples:
        examples = agent.examples(context_variables) if callable(agent.examples) else agent.examples
        history = examples + history

    # Construct final message array
    messages = [{"role": "system", "content": instructions}] + history
```

**Message Array Structure:**
```
[
    {"role": "system", "content": "<dynamic instructions>"},
    {"role": "user", "content": "<example query>"},           # Optional examples
    {"role": "assistant", "content": "...", "tool_calls": [...]}
    {"role": "tool", "content": "...", "tool_call_id": "..."},
    ...                                                        # Actual history
    {"role": "user", "content": "<current query>"}
]
```

#### 4.3.2 Token-Based Truncation

```python
# From: autoagent/registry.py

MAX_OUTPUT_LENGTH = 12000

def truncate_output(output: str, max_length: int = MAX_OUTPUT_LENGTH) -> str:
    """Truncate output if it exceeds max_length"""
    tokens = encode_string_by_tiktoken(output)
    if len(tokens) > max_length:
        return decode_tokens_by_tiktoken(tokens[:max_length]) + \
            f"\n\n[TOOL WARNING] Output truncated, exceeded {max_length} tokens)\n" + \
            "[TOOL SUGGESTION] Maybe this tool with direct output is not an optimal choice..."
    return output
```

**Truncation Strategy:**
1. **Token Counting**: Uses tiktoken for accurate token measurement
2. **Graceful Degradation**: Provides warning when truncation occurs
3. **Guidance**: Suggests alternative approaches (e.g., saving to file)

### 4.4 Viewport-Based Content Management

For long terminal outputs, AutoAgent implements pagination:

```python
# From: autoagent/tools/terminal_tools.py

def _get_browser_state(env: RequestsMarkdownBrowser) -> Tuple[str, str]:
    current_page = env.viewport_current_page
    total_pages = len(env.viewport_pages)

    header = f"Terminal viewport position: Showing page {current_page+1} of {total_pages}.\n"
    if total_pages > 1:
        header += "[NOTE] You can use `terminal_page_up` to scroll up and " + \
                  "`terminal_page_down` to scroll down..."

    return (header, env.viewport)

@register_tool("terminal_page_to")
def terminal_page_to(page_idx: int):
    """Move the viewport to the specified page index."""
    terminal_env.page_to(page_idx - 1)
    header, content = _get_browser_state(terminal_env)
    return header + "\n" + content
```

### 4.5 Model-Specific Adaptations

AutoAgent handles different model requirements:

```python
# From: autoagent/core.py

# Handle models that don't support 'sender' field
NOT_SUPPORT_SENDER = ["mistral", "groq"]

NO_SENDER_MODE = any(model in create_model for model in NOT_SUPPORT_SENDER)
if NO_SENDER_MODE:
    for message in messages:
        if 'sender' in message:
            del message['sender']

# Handle models requiring user message interleaving
MUST_ADD_USER = ["deepseek-reasoner", "o1-mini", "deepseek-r1"]

if ADD_USER and messages[-1]["role"] != "user":
    messages = interleave_user_into_messages(messages)
```

```python
# From: autoagent/fn_call_converter.py

def interleave_user_into_messages(messages: list[dict]) -> list[dict]:
    """Insert user messages between consecutive assistant messages."""
    new_messages = []
    for idx, message in enumerate(messages):
        if message["role"] == "assistant" and messages[idx-1]["role"] == "assistant":
            new_messages.append({
                "role": "user",
                "content": "Please think twice and take the next action..."
            })
        new_messages.append(message.copy())
    return new_messages
```

---

## 5. Tool Management & Execution

### 5.1 Tool Registration System

AutoAgent uses a singleton registry pattern for tool management:

```python
# From: autoagent/registry.py

class Registry:
    _instance = None
    _registry: Dict[str, Dict[str, Callable]] = {
        "tools": {},           # Built-in tools
        "agents": {},          # Built-in agents
        "plugin_tools": {},    # User-created tools
        "plugin_agents": {},   # User-created agents
        "workflows": {}        # Workflow definitions
    }

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
```

#### 5.1.1 Registration Decorators

```python
# Convenient registration decorators
def register_tool(name: str = None):
    func_name = name
    return registry.register(type="tool", name=name, func_name=func_name)

def register_agent(name: str = None, func_name: str = None):
    return registry.register(type="agent", name=name, func_name=func_name)

def register_plugin_tool(name: str = None):
    func_name = name
    return registry.register(type="plugin_tool", name=name, func_name=func_name)
```

#### 5.1.2 Metadata Collection

```python
@dataclass
class FunctionInfo:
    name: str
    func_name: str
    func: Callable
    args: List[str]
    docstring: Optional[str]
    body: str
    return_type: Optional[str]
    file_path: Optional[str]
```

The registry automatically extracts:
- Function signature and parameter types
- Docstrings for descriptions
- Source code for introspection
- File paths for debugging

### 5.2 Function-to-JSON Schema Conversion

AutoAgent converts Python functions to OpenAI-compatible JSON schemas:

```python
# From: autoagent/util.py

def function_to_json(func) -> dict:
    """
    Converts a Python function into a JSON-serializable dictionary
    that describes the function's signature.
    """
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        type(None): "null",
    }

    signature = inspect.signature(func)
    parameters = {}

    for param in signature.parameters.values():
        if param.name == "context_variables":
            continue  # Skip internal parameter
        param_info = get_type_info(param.annotation, type_map)
        parameters[param.name] = param_info

    required = [
        param.name
        for param in signature.parameters.values()
        if param.default == inspect._empty
    ]

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": func.__doc__ or "",
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": required,
            },
        },
    }
```

#### 5.2.1 Complex Type Handling

```python
def get_type_info(annotation, base_type_map):
    origin = get_origin(annotation)

    # Handle List types
    if origin is list or origin is List:
        item_type = get_args(annotation)[0]
        return {
            "type": "array",
            "items": get_type_info(item_type, base_type_map)
        }

    # Handle Dict types
    elif origin is dict or origin is Dict:
        key_type, value_type = get_args(annotation)
        return {
            "type": "object",
            "additionalProperties": get_type_info(value_type, base_type_map)
        }

    # Handle Union types
    elif origin is Union:
        types = [get_type_info(arg, base_type_map) for arg in get_args(annotation)]
        return {"oneOf": types}

    # Handle Pydantic models
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        schema = annotation.model_json_schema()
        return {
            "type": "object",
            "properties": schema.get("properties", {}),
            "required": schema.get("required", [])
        }

    return {"type": "string"}  # Default fallback
```

### 5.3 Tool Execution Pipeline

#### 5.3.1 Tool Call Handling

```python
# From: autoagent/core.py

def handle_tool_calls(self, tool_calls, functions, context_variables, debug, handle_mm_func=None):
    function_map = {f.__name__: f for f in functions}
    partial_response = Response(messages=[], agent=None, context_variables={})

    for tool_call in tool_calls:
        name = tool_call.function.name

        # Handle missing tool
        if name not in function_map:
            partial_response.messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": name,
                "content": f"Error: Tool {name} not found."
            })
            continue

        # Parse arguments
        args = json.loads(tool_call.function.arguments)
        func = function_map[name]

        # Inject context_variables if needed
        if "context_variables" in inspect.signature(func).parameters.keys():
            args["context_variables"] = context_variables

        # Execute the tool
        raw_result = function_map[name](**args)
        result = self.handle_function_result(raw_result, debug)

        # Add result to response
        partial_response.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": name,
            "content": result.value,
        })

        # Handle multimodal results (images)
        if result.image:
            partial_response.messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": handle_mm_func(name, tool_call.function.arguments)},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{result.image}"}}
                ]
            })

        # Handle context updates and agent switching
        partial_response.context_variables.update(result.context_variables)
        if result.agent:
            partial_response.agent = result.agent

    return partial_response
```

#### 5.3.2 Result Types

```python
# From: autoagent/types.py

class Result(BaseModel):
    """Encapsulates the possible return values for an agent function."""
    value: str = ""                    # Text result
    agent: Optional[Agent] = None      # Agent to switch to
    context_variables: dict = {}       # Context updates
    image: Optional[str] = None        # Base64 encoded image
```

Tools can return:
1. **String**: Simple text output
2. **Result object**: Rich response with context updates
3. **Agent object**: Triggers agent switching

### 5.4 Tool Definition Patterns

#### 5.4.1 Standard Tool with Context Variables

```python
# From: autoagent/tools/terminal_tools.py

@register_tool("read_file")
@process_terminal_response
def read_file(file_path: str, context_variables) -> str:
    """
    Read the contents of a file and return it as a string.

    Args:
        file_path: The path of the file to read.
    Returns:
        A string representation of the contents of the file.
    """
    env: Union[DockerEnv, LocalEnv] = context_variables.get("code_env", LocalEnv())
    command = f"cat {file_path}"
    response = env.run_command(command)
    return response
```

#### 5.4.2 Tool with Response Processing Decorator

```python
def process_terminal_response(func):
    """Decorator for processing command execution responses."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)

        if isinstance(result, dict) and 'status' in result:
            res_output = result['result'] or " "
            if result['status'] != 0:
                res_output = f"[ERROR] {res_output}"
            else:
                res_output = f"[SUCCESS] {res_output}"

            # Save to temporary file for viewport pagination
            tmp_file = os.path.join(os.getcwd(), "terminal_tmp",
                f"terminal_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}___{func.__name__}.txt")
            with open(tmp_file, "w") as f:
                f.write(res_output)

            return open_local_terminal_output(tmp_file)

        return result
    return wrapper
```

### 5.5 Dynamic Tool Creation (Meta-Tools)

AutoAgent supports creating new tools at runtime:

```python
# From: autoagent/tools/meta/edit_tools.py

@register_tool("create_tool")
def create_tool(tool_name: str, tool_code: str, context_variables):
    """
    Create a plugin tool dynamically.

    Args:
        tool_name: The name of the tool.
        tool_code: The code of creating the tool.
    """
    env = context_variables.get("code_env", LocalEnv())

    # Protect built-in tools
    protect_tools(tool_name)

    # Get installation path
    path = get_metachain_path(env)
    tools_dir = path + "/autoagent/tools"

    # Ensure proper imports
    if "from autoagent.registry import register_plugin_tool" not in tool_code:
        tool_code = "from autoagent.registry import register_plugin_tool\n" + tool_code

    # Write tool file
    tool_path = tools_dir + "/" + tool_name + ".py"
    create_file(tool_path, tool_code, context_variables)

    # Validate by executing
    results = env.run_command(f'cd {path} && python {tool_path}')
    if results['status'] != 0:
        return "[ERROR] Failed to create tool: " + results['result']

    return "[SUCCESS] Successfully created tool: " + tool_name
```

### 5.6 Model-Specific Tool Adaptations

#### 5.6.1 Gemini Compatibility

```python
# From: autoagent/core.py

def adapt_tools_for_gemini(tools):
    """Ensure all OBJECT type parameters have non-empty properties for Gemini."""
    adapted_tools = []
    for tool in tools:
        adapted_tool = copy.deepcopy(tool)

        if "parameters" in adapted_tool["function"]:
            params = adapted_tool["function"]["parameters"]

            # Handle empty object types
            if params.get("type") == "object":
                if "properties" not in params or not params["properties"]:
                    params["properties"] = {
                        "dummy": {
                            "type": "string",
                            "description": "Dummy property for Gemini compatibility"
                        }
                    }

        adapted_tools.append(adapted_tool)
    return adapted_tools
```

---

## 6. Agent Orchestration

### 6.1 Agent Type Definition

```python
# From: autoagent/types.py

class Agent(BaseModel):
    name: str = "Agent"
    model: str = "gpt-4o"
    instructions: Union[str, Callable[[], str]] = "You are a helpful agent."
    functions: List[AgentFunction] = []
    tool_choice: str = None              # None or "required"
    parallel_tool_calls: bool = False
    examples: Union[List[Tuple[dict, str]], Callable[[], str]] = []
    handle_mm_func: Callable[[], str] = None  # Multimodal handler
    agent_teams: Dict[str, Callable] = {}      # Sub-agent registry
```

### 6.2 Main Execution Loop

```python
# From: autoagent/core.py

def run(self, agent, messages, context_variables={}, model_override=None,
        stream=False, debug=True, max_turns=float("inf"), execute_tools=True):

    active_agent = agent
    enter_agent = agent
    context_variables = copy.copy(context_variables)
    history = copy.deepcopy(messages)
    init_len = len(messages)

    while len(history) - init_len < max_turns and active_agent:

        # 1. Get LLM completion
        completion = self.get_chat_completion(
            agent=active_agent,
            history=history,
            context_variables=context_variables,
            model_override=model_override,
            stream=stream,
            debug=debug,
        )

        message = completion.choices[0].message
        message.sender = active_agent.name
        history.append(json.loads(message.model_dump_json()))

        # 2. Check termination conditions
        if enter_agent.tool_choice != "required":
            if not message.tool_calls and active_agent.name == enter_agent.name:
                break  # No tool calls, end turn
        else:
            # Check for explicit termination tools
            if message.tool_calls and message.tool_calls[0].function.name == "case_resolved":
                # Execute final tool and break
                partial_response = self.handle_tool_calls(...)
                history.extend(partial_response.messages)
                break

        # 3. Execute tool calls
        if message.tool_calls:
            partial_response = self.handle_tool_calls(
                message.tool_calls, active_agent.functions,
                context_variables, debug, handle_mm_func=active_agent.handle_mm_func
            )
            history.extend(partial_response.messages)
            context_variables.update(partial_response.context_variables)

            # 4. Handle agent switching
            if partial_response.agent:
                active_agent = partial_response.agent

    return Response(
        messages=history[init_len:],
        agent=active_agent,
        context_variables=context_variables,
    )
```

### 6.3 Agent Switching Mechanism

```python
# From: autoagent/agents/system_agent/system_triage_agent.py

def get_system_triage_agent(model: str, **kwargs):
    # Create sub-agents
    filesurfer_agent = get_filesurfer_agent(model)
    websurfer_agent = get_websurfer_agent(model)
    coding_agent = get_coding_agent(model)

    system_triage_agent = Agent(
        name="System Triage Agent",
        model=model,
        instructions=instructions,
        functions=[case_resolved, case_not_resolved],
        tool_choice="required",
    )

    # Define transfer functions
    def transfer_to_filesurfer_agent(sub_task_description: str):
        """Transfer to File Surfer Agent."""
        return Result(value=sub_task_description, agent=filesurfer_agent)

    def transfer_to_coding_agent(sub_task_description: str):
        """Transfer to Coding Agent."""
        return Result(value=sub_task_description, agent=coding_agent)

    def transfer_back_to_triage_agent(task_status: str):
        """Transfer back after completing sub-task."""
        return Result(value=task_status, agent=system_triage_agent)

    # Register transfer functions
    system_triage_agent.functions.extend([
        transfer_to_filesurfer_agent,
        transfer_to_websurfer_agent,
        transfer_to_coding_agent
    ])

    # Allow sub-agents to transfer back
    filesurfer_agent.functions.append(transfer_back_to_triage_agent)
    websurfer_agent.functions.append(transfer_back_to_triage_agent)
    coding_agent.functions.append(transfer_back_to_triage_agent)

    return system_triage_agent
```

### 6.4 Termination Conditions

```python
# Required tool_choice mode termination
if enter_agent.tool_choice == "required":
    # Explicit case resolution
    if message.tool_calls and message.tool_calls[0].function.name == "case_resolved":
        self.logger.info("Ending turn with case resolved.")
        break

    # Explicit case not resolved
    elif message.tool_calls and message.tool_calls[0].function.name == "case_not_resolved":
        self.logger.info("Ending turn with case not resolved.")
        break

    # No tool calls (unexpected)
    elif not message.tool_calls:
        self.logger.info("Ending turn with no tool calls.")
        break

# Optional tool_choice mode termination
else:
    if not message.tool_calls and active_agent.name == enter_agent.name:
        self.logger.info("Ending turn.")
        break
```

---

## 7. Execution Environments

### 7.1 Docker Environment

```python
# From: autoagent/environment/docker_env.py

@dataclass
class DockerConfig:
    container_name: str
    workplace_name: str
    communication_port: int      # TCP port (default 12345)
    conda_path: str              # Path to conda
    test_pull_name: str = 'main'
    task_name: Optional[str] = None
    git_clone: bool = False
    setup_package: Optional[str] = None
    local_root: str = os.getcwd()

class DockerEnv:
    def __init__(self, config: Union[DockerConfig, Dict]):
        self.workplace_name = config.workplace_name
        self.local_workplace = osp.join(config.local_root, config.workplace_name)
        self.docker_workplace = f"/{config.workplace_name}"
        self.container_name = config.container_name
        self.communication_port = config.communication_port

    def run_command(self, command, stream_callback=None):
        """Execute command in Docker container via TCP."""
        hostname = 'localhost'
        port = self.communication_port

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((hostname, port))
            s.sendall(command.encode())

            partial_line = ""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break

                data = partial_line + chunk.decode('utf-8')
                lines = data.split('\n')

                for line in lines[:-1]:
                    if line:
                        response = json.loads(line)
                        if response['type'] == 'chunk':
                            if stream_callback:
                                stream_callback(response['data'])
                        elif response['type'] == 'final':
                            return {
                                'status': response['status'],
                                'result': response['result']
                            }

                partial_line = lines[-1]

        return {'status': -1, 'result': 'Connection closed without response'}
```

### 7.2 Local Environment

```python
# From: autoagent/environment/local_env.py

class LocalEnv:
    def __init__(self, workplace_name: str = "workplace"):
        self.workplace_name = workplace_name
        self.local_workplace = os.path.join(os.getcwd(), workplace_name)
        self.docker_workplace = self.local_workplace

    def run_command(self, command, stream_callback=None):
        """Execute command locally using subprocess."""
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True
        )
        return {
            'status': result.returncode,
            'result': result.stdout + result.stderr
        }
```

### 7.3 Environment Injection Pattern

```python
def with_env(env: DockerEnv):
    """Decorator to inject environment into tool functions."""
    def decorator(func):
        def wrapped(*args, **kwargs):
            return func(env=env, *args, **kwargs)

        update_wrapper(wrapped, func)
        # Modify signature to remove env parameter from public interface
        wrapped.__signature__ = signature(func).replace(
            parameters=[p for p in signature(func).parameters.values() if p.name != 'env']
        )
        return wrapped
    return decorator
```

---

## 8. Best Practices & Design Patterns

### 8.1 Prompt Engineering Best Practices

1. **Dynamic Over Static**: Use callable instructions that adapt to context
2. **Enumerate Capabilities**: Explicitly list available tools and their purposes
3. **Set Boundaries**: Clearly define what the agent can and cannot do
4. **Provide Examples**: Use few-shot learning with realistic scenarios
5. **Handle Errors**: Include error recovery patterns in examples

### 8.2 Context Engineering Best Practices

1. **Token Budget Awareness**: Implement truncation strategies with warnings
2. **State Isolation**: Hide internal state from the LLM
3. **Viewport Pagination**: Handle long outputs with scrollable views
4. **Model Compatibility**: Abstract model-specific requirements

### 8.3 Tool Design Best Practices

1. **Single Responsibility**: Each tool should do one thing well
2. **Rich Documentation**: Comprehensive docstrings become tool descriptions
3. **Type Annotations**: Enable automatic schema generation
4. **Graceful Failures**: Return informative error messages
5. **Context Awareness**: Accept `context_variables` for environment access

### 8.4 Agent Design Best Practices

1. **Hierarchical Organization**: Use triage agents for task routing
2. **Clear Handoffs**: Define explicit transfer mechanisms between agents
3. **Termination Signals**: Provide clear task completion indicators
4. **State Preservation**: Pass context through agent transitions

---

## 9. Conclusion

AutoAgent demonstrates a mature approach to building LLM-powered autonomous agents. The framework's key innovations include:

1. **Unified Function Calling**: Seamless support for both native and XML-based function calling
2. **Dynamic Prompt Engineering**: Context-aware instruction generation
3. **Robust Context Management**: Token-aware truncation and viewport pagination
4. **Flexible Tool System**: Decorator-based registration with automatic schema generation
5. **Multi-Agent Orchestration**: Clean agent switching with state preservation
6. **Secure Execution**: Docker-based isolation for code execution

These patterns provide a solid foundation for building production-ready AI agents that can handle complex, multi-step tasks while maintaining reliability and security.

---

## Appendix A: Configuration Reference

```python
# Environment Variables (from constant.py)

DOCKER_WORKPLACE_NAME = "workplace"     # Docker working directory
GITHUB_AI_TOKEN = None                  # GitHub access token
LOCAL_ROOT = os.getcwd()                # Local root directory

DEBUG = False                           # Debug mode
DEFAULT_LOG = False                     # Default logging
LOG_PATH = None                         # Log file path
EVAL_MODE = False                       # Evaluation mode

BASE_IMAGES = "tjbtech1/metachain:latest"  # Docker base image
COMPLETION_MODEL = "claude-3-5-sonnet-20241022"  # Default LLM
EMBEDDING_MODEL = "text-embedding-3-small"       # Default embeddings

MC_MODE = True                          # MetaChain mode (styled output)
FN_CALL = True                          # Use function calling
API_BASE_URL = None                     # Custom API endpoint

# Models with special requirements
NOT_SUPPORT_SENDER = ["mistral", "groq"]
MUST_ADD_USER = ["deepseek-reasoner", "o1-mini", "deepseek-r1"]
NOT_USE_FN_CALL = ["deepseek-chat", "o1-mini", "deepseek-reasoner", "deepseek-r1", "llama", "grok-2"]
```

## Appendix B: Quick Reference Card

### Tool Registration
```python
@register_tool("tool_name")
def my_tool(arg1: str, arg2: int, context_variables) -> str:
    """Tool description for LLM."""
    env = context_variables.get("code_env", LocalEnv())
    return result
```

### Agent Definition
```python
@register_agent(name="My Agent", func_name="get_my_agent")
def get_my_agent(model: str, **kwargs):
    def instructions(context_variables):
        return f"Dynamic instructions..."

    return Agent(
        name="My Agent",
        model=model,
        instructions=instructions,
        functions=[tool1, tool2],
        tool_choice="required"
    )
```

### Agent Transfer
```python
def transfer_to_other_agent(task: str):
    return Result(value=task, agent=other_agent)
```

---

*Document Version: 1.0*
*Last Updated: November 2025*
*Framework Version: AutoAgent*
