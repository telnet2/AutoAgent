# Technical Guide: Tool Management & Execution in AutoAgent

## Overview

This guide provides comprehensive documentation on AutoAgent's tool management system, covering tool registration, schema generation, execution pipelines, and dynamic tool creation. Understanding these mechanisms is essential for building robust, extensible agents.

---

## 1. Tool System Architecture

### 1.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Tool Registry                               │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │   tools     │  │   agents    │  │     plugin_tools        │ │
│  │  (built-in) │  │  (built-in) │  │   (user-created)        │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘ │
│  ┌─────────────────────┐  ┌─────────────────────────────────┐ │
│  │   plugin_agents     │  │        workflows                │ │
│  │   (user-created)    │  │    (task pipelines)            │ │
│  └─────────────────────┘  └─────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Schema Generator                               │
│         Python Function → OpenAI JSON Schema                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  • Type annotation parsing                               │   │
│  │  • Docstring extraction                                  │   │
│  │  • Parameter validation                                  │   │
│  │  • context_variables hiding                              │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Execution Pipeline                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │   Parse     │  │   Inject    │  │      Execute            │ │
│  │ Arguments   │→ │  Context    │→ │   & Handle Results      │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### 1.2 Tool Lifecycle

```
1. DEFINITION
   │  @register_tool("tool_name")
   │  def my_tool(args, context_variables): ...
   │
   ▼
2. REGISTRATION
   │  Registry stores function + metadata
   │  FunctionInfo captures signature, docstring, body
   │
   ▼
3. SCHEMA GENERATION
   │  function_to_json() creates OpenAI schema
   │  context_variables removed from public interface
   │
   ▼
4. INVOCATION
   │  LLM generates tool_call with arguments
   │  Arguments parsed from JSON
   │
   ▼
5. EXECUTION
   │  context_variables injected
   │  Function called with full arguments
   │
   ▼
6. RESULT HANDLING
   │  Result → string, Result object, or Agent
   │  Context updates merged
   │  Agent switches processed
```

---

## 2. Tool Registration System

### 2.1 Registry Singleton

```python
# From: autoagent/registry.py

class Registry:
    _instance = None  # Singleton instance

    _registry: Dict[str, Dict[str, Callable]] = {
        "tools": {},           # Built-in tools
        "agents": {},          # Built-in agents
        "plugin_tools": {},    # User-created tools
        "plugin_agents": {},   # User-created agents
        "workflows": {}        # Task workflows
    }

    _registry_info: Dict[str, Dict[str, FunctionInfo]] = {
        "tools": {},
        "agents": {},
        "plugin_tools": {},
        "plugin_agents": {},
        "workflows": {}
    }

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
```

### 2.2 FunctionInfo Metadata

```python
@dataclass
class FunctionInfo:
    name: str                    # Display name
    func_name: str               # Actual function name
    func: Callable               # Function reference
    args: List[str]              # Parameter names
    docstring: Optional[str]     # Documentation
    body: str                    # Source code
    return_type: Optional[str]   # Return type annotation
    file_path: Optional[str]     # Source file location

    def to_dict(self) -> dict:
        """Serialize for display (excludes func)."""
        d = asdict(self)
        d.pop('func')
        return d
```

### 2.3 Registration Decorator Implementation

```python
def register(self, type, name=None, func_name=None):
    """Universal registration decorator."""
    def decorator(func: Callable):
        nonlocal name
        if name is None:
            name = func.__name__

        # Plugin tools get auto-truncation wrapper
        if type == "plugin_tool":
            original_func = func
            @functools.wraps(original_func)
            def wrapped_func(*args, **kwargs):
                result = original_func(*args, **kwargs)
                if isinstance(result, str):
                    return truncate_output(result)
                return result
            wrapped_func = wrapped_func
        else:
            wrapped_func = func

        # Extract metadata
        try:
            file_path = os.path.abspath(inspect.getfile(func))
        except:
            file_path = "Unknown"

        signature = inspect.signature(func)
        args = list(signature.parameters.keys())
        docstring = inspect.getdoc(func)

        # Extract function body
        source_lines = inspect.getsource(func)
        body_lines = source_lines.split('\n')[1:]
        while body_lines and (body_lines[0].strip().startswith('@') or 'def ' in body_lines[0]):
            body_lines = body_lines[1:]
        body = '\n'.join(body_lines)

        # Get return type
        return_type = None
        if signature.return_annotation != inspect.Signature.empty:
            return_type = str(signature.return_annotation)

        # Create and store FunctionInfo
        func_info = FunctionInfo(
            name=name,
            func_name=func_name,
            func=wrapped_func if type == "plugin_tool" else func,
            args=args,
            docstring=docstring,
            body=body,
            return_type=return_type,
            file_path=file_path
        )

        registry_type = f"{type}s"
        self._registry[registry_type][func_name] = wrapped_func if type == "plugin_tool" else func
        self._registry_info[registry_type][name] = func_info

        return wrapped_func if type == "plugin_tool" else func
    return decorator
```

### 2.4 Convenience Decorators

```python
# Global registry instance
registry = Registry()

def register_tool(name: str = None):
    """Register a built-in tool."""
    func_name = name
    return registry.register(type="tool", name=name, func_name=func_name)

def register_agent(name: str = None, func_name: str = None):
    """Register a built-in agent."""
    return registry.register(type="agent", name=name, func_name=func_name)

def register_plugin_tool(name: str = None):
    """Register a user-created tool with auto-truncation."""
    func_name = name
    return registry.register(type="plugin_tool", name=name, func_name=func_name)

def register_plugin_agent(name: str = None, func_name: str = None):
    """Register a user-created agent."""
    return registry.register(type="plugin_agent", name=name, func_name=func_name)

def register_workflow(name: str = None):
    """Register a workflow."""
    func_name = name
    return registry.register(type="workflow", name=name, func_name=func_name)
```

---

## 3. Function-to-Schema Conversion

### 3.1 Core Conversion Function

```python
# From: autoagent/util.py

def function_to_json(func) -> dict:
    """Convert Python function to OpenAI function calling schema."""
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
        # Skip internal context_variables parameter
        if param.name == "context_variables":
            continue

        param_info = get_type_info(param.annotation, type_map)

        # Remove additionalProperties for cleaner schema
        if isinstance(param_info, dict) and "additionalProperties" in param_info:
            del param_info["additionalProperties"]

        parameters[param.name] = param_info

    # Identify required parameters (no default value)
    required = [
        param.name
        for param in signature.parameters.values()
        if param.default == inspect._empty and param.name != "context_variables"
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

### 3.2 Type Information Extraction

```python
def get_type_info(annotation, base_type_map):
    """Extract JSON schema type info from Python type annotation."""

    # Basic types
    if annotation in base_type_map:
        return {"type": base_type_map[annotation]}

    origin = get_origin(annotation)
    args = get_args(annotation)

    # List[T] → {"type": "array", "items": {...}}
    if origin is list or origin is List:
        item_type = args[0] if args else str
        return {
            "type": "array",
            "items": get_type_info(item_type, base_type_map)
        }

    # Dict[str, T] → {"type": "object", "additionalProperties": {...}}
    elif origin is dict or origin is Dict:
        if args:
            key_type, value_type = args
            if key_type != str:
                raise ValueError("Dictionary keys must be strings")
            return {
                "type": "object",
                "additionalProperties": get_type_info(value_type, base_type_map)
            }
        return {"type": "object"}

    # Union[A, B] → {"oneOf": [...]}
    elif origin is Union:
        types = [
            get_type_info(arg, base_type_map)
            for arg in args
            if arg != type(None)
        ]
        if len(types) == 1:
            return types[0]
        return {"oneOf": types}

    # Pydantic models
    if isinstance(annotation, type):
        try:
            if issubclass(annotation, BaseModel):
                schema = annotation.model_json_schema()
                return {
                    "type": "object",
                    "properties": schema.get("properties", {}),
                    "required": schema.get("required", []),
                    "additionalProperties": False
                }
        except TypeError:
            pass

    # Dataclasses
    if is_dataclass(annotation):
        properties = {}
        required = []
        for field in fields(annotation):
            properties[field.name] = get_type_info(field.type, base_type_map)
            if field.default == field.default_factory == MISSING:
                required.append(field.name)
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False
        }

    # TypedDict
    if hasattr(annotation, "__annotations__"):
        properties = {}
        required = getattr(annotation, "__required_keys__", annotation.__annotations__.keys())
        for key, field_type in annotation.__annotations__.items():
            properties[key] = get_type_info(field_type, base_type_map)
        return {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False
        }

    # Default fallback
    return {"type": "string"}
```

### 3.3 Schema Examples

**Simple Tool:**
```python
@register_tool("read_file")
def read_file(file_path: str, context_variables) -> str:
    """Read the contents of a file and return it as a string."""
    ...
```

Generated Schema:
```json
{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read the contents of a file and return it as a string.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"}
            },
            "required": ["file_path"]
        }
    }
}
```

**Complex Tool with Optional Parameters:**
```python
@register_tool("run_python")
def run_python(
    context_variables,
    code_path: str,
    cwd: str = None,
    env_vars: Optional[Dict[str, str]] = None,
) -> str:
    """Run a python script."""
    ...
```

Generated Schema:
```json
{
    "type": "function",
    "function": {
        "name": "run_python",
        "description": "Run a python script.",
        "parameters": {
            "type": "object",
            "properties": {
                "code_path": {"type": "string"},
                "cwd": {"type": "string"},
                "env_vars": {
                    "type": "object",
                    "additionalProperties": {"type": "string"}
                }
            },
            "required": ["code_path"]
        }
    }
}
```

---

## 4. Tool Execution Pipeline

### 4.1 Complete Execution Flow

```python
# From: autoagent/core.py

def handle_tool_calls(
    self,
    tool_calls: List[ChatCompletionMessageToolCall],
    functions: List[AgentFunction],
    context_variables: dict,
    debug: bool,
    handle_mm_func: Callable = None,
) -> Response:
    """Execute tool calls and collect results."""

    # Build function lookup map
    function_map = {f.__name__: f for f in functions}

    partial_response = Response(
        messages=[],
        agent=None,
        context_variables={}
    )

    for tool_call in tool_calls:
        name = tool_call.function.name

        # 1. Handle missing tool
        if name not in function_map:
            self.logger.info(f"Tool {name} not found", title="Tool Call Error")
            partial_response.messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": name,
                "content": f"Error: Tool {name} not found.",
            })
            continue

        # 2. Parse arguments
        args = json.loads(tool_call.function.arguments)

        # 3. Get function reference
        func = function_map[name]

        # 4. Inject context_variables if function accepts it
        if "context_variables" in inspect.signature(func).parameters.keys():
            args["context_variables"] = context_variables

        # 5. Execute the tool
        raw_result = func(**args)

        # 6. Handle result type conversion
        result: Result = self.handle_function_result(raw_result, debug)

        # 7. Add tool response message
        partial_response.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": name,
            "content": result.value,
        })

        # 8. Log the result
        self.logger.pretty_print_messages(partial_response.messages[-1])

        # 9. Handle multimodal results (images)
        if result.image:
            assert handle_mm_func, f"Multimodal handler required for {name}"
            partial_response.messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": handle_mm_func(name, tool_call.function.arguments)},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{result.image}"}}
                ]
            })

        # 10. Merge context variable updates
        partial_response.context_variables.update(result.context_variables)

        # 11. Handle agent switching
        if result.agent:
            partial_response.agent = result.agent

    return partial_response
```

### 4.2 Result Type Handling

```python
def handle_function_result(self, result, debug) -> Result:
    """Convert various return types to Result object."""
    match result:
        # Already a Result object
        case Result() as result:
            return result

        # Agent object (triggers agent switch)
        case Agent() as agent:
            return Result(
                value=json.dumps({"assistant": agent.name}),
                agent=agent,
            )

        # Any other type (convert to string)
        case _:
            try:
                return Result(value=str(result))
            except Exception as e:
                error_message = f"Failed to cast response to string: {result}"
                raise TypeError(error_message)
```

---

## 5. Tool Definition Patterns

### 5.1 Basic Tool Pattern

```python
@register_tool("tool_name")
def tool_name(required_param: str, optional_param: int = 10, context_variables) -> str:
    """
    Brief description of what this tool does.

    Args:
        required_param: Description of the required parameter.
        optional_param: Description of the optional parameter.

    Returns:
        A string describing the result.
    """
    env = context_variables.get("code_env", LocalEnv())

    # Tool logic here
    result = env.run_command(f"some_command {required_param}")

    if result['status'] != 0:
        return f"[ERROR] {result['result']}"

    return f"[SUCCESS] {result['result']}"
```

### 5.2 Tool with Result Object

```python
@register_tool("tool_with_context_update")
def tool_with_context_update(file_path: str, context_variables) -> Result:
    """Tool that updates context variables."""
    env = context_variables.get("code_env", LocalEnv())

    # Perform operation
    content = env.run_command(f"cat {file_path}")

    if content['status'] != 0:
        return Result(value=f"Error reading file: {content['result']}")

    # Update context
    files_read = context_variables.get("files_read", [])
    files_read.append(file_path)

    return Result(
        value=content['result'],
        context_variables={"files_read": files_read}
    )
```

### 5.3 Agent Transfer Tool

```python
def create_transfer_tool(target_agent: Agent):
    """Create a tool that transfers to another agent."""
    def transfer_to_agent(task_description: str) -> Result:
        f"""
        Transfer the conversation to {target_agent.name}.

        Args:
            task_description: Detailed description of the task for the target agent.
        """
        return Result(
            value=task_description,
            agent=target_agent
        )

    transfer_to_agent.__name__ = f"transfer_to_{target_agent.name.lower().replace(' ', '_')}"
    return transfer_to_agent
```

### 5.4 Tool with Response Decorator

```python
def process_terminal_response(func):
    """Decorator for terminal command tools with viewport support."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)

        if isinstance(result, dict) and 'status' in result and 'result' in result:
            res_output = result['result'] or " "

            # Prefix with status
            if result['status'] != 0:
                res_output = f"[ERROR] {res_output}"
            else:
                res_output = f"[SUCCESS] {res_output}"

            # Save to temporary file for viewport
            tmp_file = os.path.join(
                os.getcwd(),
                "terminal_tmp",
                f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}___{func.__name__}.txt"
            )
            Path(tmp_file).parent.mkdir(parents=True, exist_ok=True)
            with open(tmp_file, "w") as f:
                f.write(res_output)

            # Return viewport view
            return open_local_terminal_output(tmp_file)

        return result
    return wrapper

@register_tool("execute_command")
@process_terminal_response
def execute_command(command: str, context_variables) -> str:
    """Execute a command in the system shell."""
    env = context_variables.get("code_env", LocalEnv())
    return env.run_command(command)
```

---

## 6. Dynamic Tool Creation

### 6.1 Meta-Tool: Create Tool

```python
# From: autoagent/tools/meta/edit_tools.py

@register_tool("create_tool")
def create_tool(tool_name: str, tool_code: str, context_variables):
    """
    Create a plugin tool dynamically.

    Args:
        tool_name: The name of the tool to create.
        tool_code: Python code defining the tool (must use @register_plugin_tool).

    Returns:
        Success or error message.
    """
    env = context_variables.get("code_env", LocalEnv())

    # Protect built-in tools
    if tool_name in registry.tools_info.keys():
        return f"[ERROR] Cannot overwrite built-in tool: {tool_name}"

    # Get AutoAgent installation path
    path = get_metachain_path(env)
    tools_dir = f"{path}/autoagent/tools"

    # Ensure proper imports
    if "from autoagent.registry import register_plugin_tool" not in tool_code:
        tool_code = "from autoagent.registry import register_plugin_tool\n" + tool_code

    # Write tool file
    tool_path = f"{tools_dir}/{tool_name}.py"
    create_file(tool_path, tool_code, context_variables)

    # Validate by executing
    results = env.run_command(f'cd {path} && python {tool_path}')
    if results['status'] != 0:
        return f"[ERROR] Tool code has errors: {results['result']}"

    return f"[SUCCESS] Created tool '{tool_name}' at {tool_path}"
```

### 6.2 Meta-Tool: Run Tool

```python
@register_tool("run_tool")
@process_terminal_response
def run_tool(tool_name: str, run_code: str, context_variables):
    """
    Run a tool with test code.

    Args:
        tool_name: Name of the tool to run.
        run_code: Python code that imports and calls the tool.

    Returns:
        Execution result.
    """
    env = context_variables.get("code_env", LocalEnv())
    path = get_metachain_path(env)

    # Create test directory
    test_dir = f"{path}/test_tools"
    create_directory(test_dir, context_variables)

    # Write test file
    test_file_path = f"{test_dir}/test_{tool_name}.py"
    create_file(test_file_path, run_code, context_variables)

    # Execute test
    run_cmd = f"cd {path} && DEFAULT_LOG=False python {test_file_path}"
    result = env.run_command(run_cmd)

    return result
```

### 6.3 Meta-Tool: Delete Tool

```python
@register_tool("delete_tool")
def delete_tool(tool_name: str, context_variables):
    """
    Delete a plugin tool.

    Args:
        tool_name: Name of the tool to delete.

    Returns:
        Success or error message.
    """
    env = context_variables.get("code_env", LocalEnv())

    # Protect built-in tools
    if tool_name in registry.tools_info.keys():
        return f"[ERROR] Cannot delete built-in tool: {tool_name}"

    # Get tool info
    list_res = list_tools(context_variables)
    tool_dict = json.loads(list_res)

    if tool_name not in tool_dict:
        return f"[ERROR] Tool '{tool_name}' does not exist"

    # Delete file
    tool_path = tool_dict[tool_name]['file_path']
    result = env.run_command(f"rm {tool_path}")

    if result['status'] != 0:
        return f"[ERROR] Failed to delete: {result['result']}"

    return f"[SUCCESS] Deleted tool '{tool_name}'"
```

---

## 7. Tool Validation and Protection

### 7.1 Built-in Tool Protection

```python
def protect_tools(tool_name: str):
    """Prevent modification of built-in tools."""
    if tool_name in registry.tools_info.keys():
        raise Exception(
            f"The tool `{tool_name}` cannot be modified. "
            f"Use `run_tool` to execute it, or import it in your custom tool."
        )
```

### 7.2 Tool Existence Check

```python
def tool_exists(tool_name: str, context_variables) -> Tuple[bool, dict]:
    """Check if a plugin tool exists."""
    try:
        list_res = list_tools(context_variables)
        tool_dict = json.loads(list_res)
        return tool_name in tool_dict, tool_dict
    except Exception as e:
        return False, {}
```

### 7.3 Function Signature Validation

```python
def validate_tool_signature(func: Callable) -> List[str]:
    """Validate tool function signature."""
    issues = []
    sig = inspect.signature(func)

    # Check for docstring
    if not func.__doc__:
        issues.append("Missing docstring (used as tool description)")

    # Check for type annotations
    for param in sig.parameters.values():
        if param.name == "context_variables":
            continue
        if param.annotation == inspect.Parameter.empty:
            issues.append(f"Parameter '{param.name}' missing type annotation")

    # Check return type
    if sig.return_annotation == inspect.Signature.empty:
        issues.append("Missing return type annotation")

    return issues
```

---

## 8. Model-Specific Tool Adaptations

### 8.1 Gemini Compatibility

```python
def adapt_tools_for_gemini(tools: List[dict]) -> List[dict]:
    """Ensure object parameters have properties for Gemini."""
    adapted_tools = []

    for tool in tools:
        adapted_tool = copy.deepcopy(tool)

        if "parameters" in adapted_tool["function"]:
            params = adapted_tool["function"]["parameters"]

            # Top-level object needs properties
            if params.get("type") == "object":
                if "properties" not in params or not params["properties"]:
                    params["properties"] = {
                        "dummy": {
                            "type": "string",
                            "description": "Placeholder for Gemini compatibility"
                        }
                    }

            # Nested object properties
            if "properties" in params:
                for prop_name, prop in params["properties"].items():
                    if isinstance(prop, dict) and prop.get("type") == "object":
                        if "properties" not in prop or not prop["properties"]:
                            prop["properties"] = {
                                "dummy": {
                                    "type": "string",
                                    "description": "Placeholder"
                                }
                            }

        adapted_tools.append(adapted_tool)

    return adapted_tools
```

### 8.2 Context Variable Hiding

```python
def hide_context_variables(tools: List[dict]) -> List[dict]:
    """Remove context_variables from tool schemas before sending to LLM."""
    for tool in tools:
        params = tool["function"]["parameters"]

        # Remove from properties
        params["properties"].pop("context_variables", None)

        # Remove from required
        if "context_variables" in params.get("required", []):
            params["required"].remove("context_variables")

    return tools
```

---

## 9. Tool Debugging and Testing

### 9.1 Tool Inspection

```python
def inspect_tool(tool_name: str):
    """Debug helper to inspect a registered tool."""
    print(f"Inspecting tool: {tool_name}")
    print("=" * 50)

    # Check built-in tools
    if tool_name in registry.tools:
        func = registry.tools[tool_name]
        info = registry.tools_info.get(tool_name)
        source = "built-in"
    # Check plugin tools
    elif tool_name in registry.plugin_tools:
        func = registry.plugin_tools[tool_name]
        info = registry.plugin_tools_info.get(tool_name)
        source = "plugin"
    else:
        print(f"Tool '{tool_name}' not found")
        return

    print(f"Source: {source}")
    print(f"Function: {func.__name__}")
    print(f"File: {info.file_path if info else 'Unknown'}")
    print(f"\nDocstring:\n{func.__doc__}")

    # Generate and display schema
    schema = function_to_json(func)
    print(f"\nGenerated Schema:")
    print(json.dumps(schema, indent=2))

    # Signature details
    sig = inspect.signature(func)
    print(f"\nParameters:")
    for name, param in sig.parameters.items():
        print(f"  {name}: {param.annotation} = {param.default}")
```

### 9.2 Tool Testing Framework

```python
def test_tool(
    tool_func: Callable,
    test_args: dict,
    context_variables: dict = None,
    expected_contains: str = None
):
    """Test a tool with given arguments."""
    context_variables = context_variables or {}

    # Inject context if needed
    sig = inspect.signature(tool_func)
    if "context_variables" in sig.parameters:
        test_args["context_variables"] = context_variables

    print(f"Testing {tool_func.__name__}")
    print(f"Args: {test_args}")

    try:
        result = tool_func(**test_args)
        print(f"Result: {result[:200]}..." if len(str(result)) > 200 else f"Result: {result}")

        if expected_contains:
            assert expected_contains in str(result), \
                f"Expected '{expected_contains}' in result"
            print("PASSED")
        return result

    except Exception as e:
        print(f"ERROR: {e}")
        raise
```

### 9.3 Schema Validation

```python
def validate_schema(schema: dict) -> List[str]:
    """Validate generated tool schema."""
    issues = []

    if schema.get("type") != "function":
        issues.append("Schema must have type 'function'")

    func = schema.get("function", {})

    if not func.get("name"):
        issues.append("Missing function name")

    if not func.get("description"):
        issues.append("Missing function description")

    params = func.get("parameters", {})

    if params.get("type") != "object":
        issues.append("Parameters must be type 'object'")

    if "properties" not in params:
        issues.append("Parameters missing 'properties'")

    return issues
```

---

## 10. Best Practices Checklist

### Tool Design
- [ ] Clear, descriptive function name
- [ ] Comprehensive docstring
- [ ] Full type annotations for all parameters
- [ ] Accept `context_variables` for environment access
- [ ] Return meaningful error messages
- [ ] Handle edge cases gracefully

### Registration
- [ ] Use appropriate decorator (`register_tool` vs `register_plugin_tool`)
- [ ] Unique tool names
- [ ] Validate signature before registration
- [ ] Test schema generation

### Execution
- [ ] Validate arguments before use
- [ ] Use appropriate execution environment
- [ ] Handle timeouts and failures
- [ ] Return structured results

### Testing
- [ ] Unit tests for each tool
- [ ] Integration tests with mock LLM
- [ ] Schema validation tests
- [ ] Error handling tests

### Security
- [ ] Protect built-in tools from modification
- [ ] Validate file paths
- [ ] Sanitize shell commands
- [ ] Use isolated environments for untrusted code

---

*Document Version: 1.0*
*Technical Guide for AutoAgent Tool Management*
